# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Invariants for causal K-frame previous-latent conditioning in DuplexIO's FlowMap head."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.models.duplexio.flowmap import FlowMap


@pytest.mark.parametrize(("window", "hidden_dim"), [(1, 0), (4, 0), (4, 256), (8, 0)])
def test_prev_latent_zero_init_matches_baseline_bitwise(window: int, hidden_dim: int) -> None:
    """With zeroed output projection, FlowMap(prev_latent_window=K) matches window=0 bitwise."""
    torch.manual_seed(0)
    base = FlowMap(32, 128, 256, 2, inference_steps=8, prev_latent_window=0)
    with_prev = FlowMap(
        32,
        128,
        256,
        2,
        inference_steps=8,
        prev_latent_window=window,
        prev_latent_hidden_dim=hidden_dim,
    )
    with_prev.load_state_dict(base.state_dict(), strict=False)
    emb = with_prev.prev_latent_embedding
    assert emb is not None
    last = emb[-1] if isinstance(emb, torch.nn.Sequential) else emb
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)

    cond = torch.randn(4, 256)
    noise = torch.randn(4, 32)
    temp = torch.full((4,), 0.8)
    prev = torch.randn(4, 32 * window)

    out_base = base.sample(cond, noise, temp)
    out_prev = with_prev.sample(cond, noise, temp, prev_latent=prev)
    assert torch.equal(out_base, out_prev)


@pytest.mark.parametrize(("window", "hidden_dim"), [(1, 0), (4, 0), (4, 256)])
def test_prev_latent_conditioning_requires_input_and_modulates_sample(window: int, hidden_dim: int) -> None:
    """Non-zero prev_latent_embedding modulates FlowMap sampling and fails fast if prev_latent is omitted."""
    torch.manual_seed(7)
    flow = FlowMap(
        32,
        128,
        256,
        2,
        inference_steps=4,
        prev_latent_window=window,
        prev_latent_hidden_dim=hidden_dim,
    )
    cond = torch.randn(3, 256)
    noise = torch.randn(3, 32)
    temp = torch.full((3,), 0.8)
    prev_a = torch.randn(3, 32 * window)
    prev_b = torch.zeros(3, 32 * window)

    with pytest.raises(AssertionError, match="prev_latent is required"):
        flow.sample(cond, noise, temp)

    out_a = flow.sample(cond, noise, temp, prev_latent=prev_a)
    out_b = flow.sample(cond, noise, temp, prev_latent=prev_b)
    assert (out_a - out_b).abs().max().item() > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("window", "hidden_dim"), [(4, 0), (4, 256)])
@torch.inference_mode()
def test_prev_latent_flowmap_compiles_fullgraph_on_gpu(window: int, hidden_dim: int) -> None:
    """FlowMap with K-frame causal prev_latent compiles fullgraph on CUDA and matches eager output."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    flow = (
        FlowMap(
            32,
            128,
            256,
            2,
            inference_steps=8,
            prev_latent_window=window,
            prev_latent_hidden_dim=hidden_dim,
        )
        .to(device)
        .eval()
    )
    compiled = torch.compile(flow.sample, fullgraph=True, dynamic=True)

    cond = torch.randn(2, 256, device=device)
    noise = torch.randn(2, 32, device=device)
    temp = torch.full((2,), 0.8, device=device)
    prev = torch.randn(2, 32 * window, device=device)

    eager_out = flow.sample(cond, noise, temp, prev_latent=prev)
    compiled_out = compiled(cond, noise, temp, prev_latent=prev)
    torch.testing.assert_close(compiled_out, eager_out, atol=1e-4, rtol=1e-4)


def test_plan_frames_record_recent_false_preserves_prev_latent_ring() -> None:
    """Extra CFG branches calling plan_frames(..., record_recent=False) must not mutate prev_latent_ring."""
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.duplexio.frame_plan import Cursor, Frame, FrameKind
    from vllm_omni.model_executor.models.duplexio.modeling_duplexio import (
        DuplexIOForConditionalGeneration,
        PassInputs,
        PreparedAudio,
    )

    k = 4
    ring_init = tuple(torch.full((32,), float(i)) for i in range(k))
    new_latent = torch.full((32,), 99.0)
    state = SimpleNamespace(
        agent_latent=new_latent,
        prev_latent_ring=ring_init,
        frames=[Frame(kind=FrameKind.LIVE)],
        cursor=Cursor(),
        text_input_ids=(0, 0, 0, 0),
        recent_text_ids=((), ()),
        sampling=SimpleNamespace(
            agent=SimpleNamespace(repetition_window=64),
            user=SimpleNamespace(repetition_window=64),
        ),
    )
    stub = SimpleNamespace(
        config=SimpleNamespace(audio_attention_window_frames=256, frame_block_causal_rubato=False),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096)),
        silence_token_id=0,
        pad_token_id=1,
        prev_latent_window=k,
        user_asr=SimpleNamespace(output_dim=8),
        channel_emb=torch.zeros(4, 8),
        live_tokens=lambda st, given: (0, 0, 0),
        record_recent_words=lambda st, toks: None,
    )
    item = PreparedAudio(
        state=state,
        frame_start=0,
        frame_count=1,
        prompt_start=0,
        prompt_count=0,
        live_frame=None,
        user_feature=torch.zeros(8),
        given=None,
        given_latent=None,
    )

    # Extra CFG branch (record_recent=False) MUST leave prev_latent_ring untouched!
    DuplexIOForConditionalGeneration.plan_frames(
        stub, PassInputs(), 0, item, [Frame(kind=FrameKind.LIVE)], None, record_recent=False
    )
    assert all(torch.equal(a, b) for a, b in zip(state.prev_latent_ring, ring_init, strict=True))

    # Branch 0 (record_recent=True) MUST push new_latent exactly once!
    state.cursor = Cursor()
    DuplexIOForConditionalGeneration.plan_frames(
        stub, PassInputs(), 0, item, [Frame(kind=FrameKind.LIVE)], None, record_recent=True
    )
    expected = (*ring_init[1:], new_latent)
    assert all(torch.equal(a, b) for a, b in zip(state.prev_latent_ring, expected, strict=True))
