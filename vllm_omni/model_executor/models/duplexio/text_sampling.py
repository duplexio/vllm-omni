# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batched factorized sampling of the agent, tool-call and user text streams."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True)
class TokenSamplingOptions:
    temperature: float
    top_k: int | None
    top_p: float | None
    repetition_penalty: float = 1.0
    repetition_window: int = 0  # How many of the stream's recent words the penalty reads.


# Columns of the per-row parameters that ``sample_streams`` reads; each setting
# holds one value per stream, in logits order (agent, tool, user).
TEMPERATURE, TOP_K, TOP_P, EMIT_TEMPERATURE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
REPETITION_PENALTY = slice(12, 15)
EMIT_BIAS = slice(15, 18)
# The flow-map audio head's temperature, read after text sampling.
FLOW_TEMPERATURE = 18
# 0: no tool grammar, 1: inside or forced into a call, 2: idle and free to start one.
TOOL_STATE = 19
# Live classifier-free guidance scales for the agent-audio flow head.
TEXT_GUIDANCE = 20
VOICE_GUIDANCE = 21
GUIDANCE_RESCALE = 22
# Non-zero on an assistant-first prefix-query frame (samples word 0 for live row 0).
PREFIX_QUERY = 23
NO_TOP_P = 2.0  # A cumulative probability never exceeds it.


def rescaled_guidance_batched(
    guided: Tensor,
    conditioned: Tensor,
    rescale: Tensor,
) -> Tensor:
    """Batched guidance rescale (Lin et al. 2023), matching ``duplexio.decode.rescaled_guidance``.

    ``guided`` and ``conditioned`` are ``[rows, hidden]``; ``rescale`` is ``[rows]``.
    """
    ratio = conditioned.float().std(dim=-1, keepdim=True) / guided.float().std(dim=-1, keepdim=True).clamp_min(1e-6)
    alpha = rescale.to(torch.float32).unsqueeze(-1)
    guided_f = guided.float()
    return (alpha * guided_f * ratio + (1.0 - alpha) * guided_f).to(guided.dtype)


def sampling_parameters(
    agent: TokenSamplingOptions,
    user: TokenSamplingOptions,
    emit: tuple[float, float, float],
    vocab_size: int,
    *,
    tool: TokenSamplingOptions | None = None,
    emit_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, ...]:
    """A request's row of ``sample_streams`` parameters, without its tool state."""
    streams = (agent, agent if tool is None else tool, user)
    return (
        *(options.temperature for options in streams),
        *(float(options.top_k or vocab_size) for options in streams),
        *(NO_TOP_P if options.top_p is None else options.top_p for options in streams),
        *emit,
        # The tool stream's grammar repeats structural tokens; it is never penalized.
        agent.repetition_penalty,
        1.0,
        user.repetition_penalty,
        *emit_bias,
    )


def penalize_repetitions(logits: Tensor, recent_ids: Tensor, penalty: Tensor) -> Tensor:
    """Apply each stream's repetition penalty to the tokens it said recently.

    ``recent_ids`` is ``[rows, 3, window]`` in logits order, padded with -1, and
    ``penalty`` ``[rows, 3]``; a penalty of one leaves its stream unchanged.
    """
    vocab_size = logits.shape[-1]
    # Padding lands in an extra column, so it never clears a real token's mark.
    seen = torch.zeros(*logits.shape[:-1], vocab_size + 1, dtype=torch.bool, device=logits.device)
    seen.scatter_(-1, recent_ids.masked_fill(recent_ids < 0, vocab_size), True)
    penalty = penalty.unsqueeze(-1)
    penalized = torch.where(logits > 0, logits / penalty, logits * penalty)
    return torch.where(seen[..., :vocab_size], penalized, logits)


def sampled_top_k(streams: list[TokenSamplingOptions], vocab_size: int) -> int | None:
    """The one top-k width a batch shares; ``None`` samples the whole softmax.

    Greedy rows take the distribution's mode at any width.
    """
    sampled = [options for options in streams if options.temperature != 0]
    if not sampled:
        return 1
    if all(options.top_k is None and options.top_p is None for options in sampled):
        return None
    return min(vocab_size, max(options.top_k or vocab_size for options in sampled))


def support_width(agents: list[TokenSamplingOptions], top_k: int | None) -> int:
    """Width of the agent and tool content supports a batch records; 0 records none.

    Supports are recorded only when every sampled agent stream is top-k truncated,
    so each fits the widest one. A greedy stream's support is its argmax.
    """
    sampled = [options for options in agents if options.temperature != 0]
    if top_k is None or any(options.top_k is None for options in sampled):
        return 0
    return min(top_k, max((options.top_k for options in sampled), default=1))


def sample_streams(
    logits: Tensor,
    emit_logits: Tensor,
    parameters: Tensor,
    blocked: Tensor,
    recent_ids: Tensor,
    *,
    top_k: int | None,
    support_width: int,
    silence_token_id: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Draw every row's three emit decisions and content tokens in one pass.

    ``logits`` is ``[rows, 3, vocab]`` and ``emit_logits`` ``[rows, 3]``, in stream order
    (agent, tool, user); ``blocked`` marks suppressed and grammar-forbidden ids, and
    ``recent_ids`` each stream's recent words (see ``penalize_repetitions``). Each row
    brings its own settings in ``parameters``; only the widest ``top_k`` is shared.

    Returns the ``[rows, 3]`` ids in text-input order (user, agent, tool), the idle rows
    that started a call, the six ``[rows, 6]`` frame log probabilities, and the
    ``[rows, 2, support_width]`` agent and tool content supports: the ids the draw
    could pick, best first and padded with -1. A consumer that renormalizes over a
    recorded support scores exactly the distribution sampled, even where its own
    logits would move a top-p or top-k boundary; under a repetition penalty, only once
    it penalizes its logits the same way.
    """
    temperature, emit_temperature = parameters[:, TEMPERATURE], parameters[:, EMIT_TEMPERATURE]
    greedy = temperature == 0
    logits = penalize_repetitions(logits.float(), recent_ids, parameters[:, REPETITION_PENALTY])
    scaled = (logits / temperature.masked_fill(greedy, 1).unsqueeze(-1)).masked_fill(
        blocked,
        torch.finfo(torch.float32).min,
    )
    if top_k is None:
        indices, probabilities = None, torch.softmax(scaled, dim=-1)
    else:
        values, indices = torch.topk(scaled, k=top_k, dim=-1)
        rank = torch.arange(top_k, device=values.device)
        values = values.masked_fill(rank >= parameters[:, TOP_K, None], torch.finfo(values.dtype).min)
        # Keep the smallest prefix reaching top-p, including the token that crosses it.
        crossed = torch.softmax(values, dim=-1).cumsum(dim=-1) > parameters[:, TOP_P, None]
        remove = F.pad(crossed[..., :-1], (1, 0))
        probabilities = torch.softmax(values.masked_fill(remove, torch.finfo(values.dtype).min), dim=-1)
    # The exponential race samples as vLLM does, without multinomial's validation sync.
    raced = probabilities.div(torch.empty_like(probabilities).exponential_()).argmax(dim=-1)
    selected = torch.where(greedy, probabilities.argmax(dim=-1), raced).unsqueeze(-1)
    token_logprobs = probabilities.gather(-1, selected).squeeze(-1).log().masked_fill(greedy, 0)
    content = selected.squeeze(-1) if indices is None else indices.gather(-1, selected).squeeze(-1)
    if indices is None or not support_width:
        support = torch.full((logits.shape[0], 2, 0), -1, dtype=torch.int32, device=logits.device)
    else:
        kept = probabilities[:, :2, :support_width] > 0
        kept[..., 1:] &= ~greedy[:, :2, None]
        support = indices[:, :2, :support_width].masked_fill(~kept, -1).int()

    emit_greedy = emit_temperature == 0
    tempered = (emit_logits.float() + parameters[:, EMIT_BIAS]) / emit_temperature.masked_fill(emit_greedy, 1)
    emitted = torch.where(emit_greedy, tempered >= 0, torch.rand_like(tempered) < torch.sigmoid(tempered))
    # A call's rows always emit; an idle row's emit draw decides whether one starts.
    # A prefix-query row emits only the opening agent token (word 0 for live row 0).
    tool_state = parameters[:, TOOL_STATE]
    tool_starts = emitted[:, 1] & (tool_state == 2)
    prefix_query = parameters[:, PREFIX_QUERY] != 0
    emitted = torch.stack(
        (
            emitted[:, 0] | prefix_query,
            ((tool_state == 1) | tool_starts) & ~prefix_query,
            emitted[:, 2] & ~prefix_query,
        ),
        dim=1,
    )
    # Every stream scores the decision it took, drawn or forced, under its
    # tempered head; a greedy decision has probability one.
    emit_logprobs = F.logsigmoid(torch.where(emitted, tempered, -tempered)).masked_fill(emit_greedy, 0)
    ids = torch.where(emitted, content, silence_token_id)
    # A discarded content draw on a wait frame is not an action.
    token_logprobs = torch.where(emitted, token_logprobs, 0)
    return (
        torch.stack((ids[:, 2], ids[:, 0], ids[:, 1]), dim=1),
        tool_starts,
        torch.stack((emit_logprobs, token_logprobs), dim=-1).flatten(1),
        support,
    )
