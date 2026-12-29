# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3.5 backbone layers over DuplexIO's packed frame sequence."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from vllm._custom_ops import reshape_and_cache_flash
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    extract_layer_index,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec, KVCacheSpec

from vllm_omni.model_executor.models.duplexio.frame_layout import FRAME_POSITIONS, NUM_GDN_STREAMS
from vllm_omni.model_executor.models.duplexio.kv_reclamation import (
    DuplexIOKVCacheSpec,
    DuplexIOKVLayout,
    make_duplexio_kv_cache_spec,
)
from vllm_omni.model_executor.models.duplexio.sampling_config import cfg_branches_from_additional_config
from vllm_omni.model_executor.models.duplexio.stream_attention import (
    ATTENTION_COLUMNS,
    REQUEST,
    SELF_KEY,
    attention_splits,
    duplexio_paged_attention,
)
from vllm_omni.model_executor.models.duplexio.stream_gdn import (
    GDN_COLUMNS,
    GDN_REQUEST_COLUMNS,
    duplexio_gdn,
    gdn_cache_dtypes,
    gdn_cache_shapes,
    gdn_gates,
)

# Columns of a pass's packed per-position addressing: the two RoPE clocks
# (T = audio, H/W = text), the KV write (a slot within a region, -1 for none,
# and the region: ``frame_plan.Region``), then attention and GDN metadata.
ROPE_AUDIO, ROPE_TEXT, WRITE, WRITE_REGION = 0, 1, 2, 3
ATTENTION = slice(4, 4 + ATTENTION_COLUMNS)
GDN = slice(4 + ATTENTION_COLUMNS, 4 + ATTENTION_COLUMNS + GDN_COLUMNS)
STEP_COLUMNS = 4 + ATTENTION_COLUMNS + GDN_COLUMNS


class DuplexIOStepMetadata:
    """One backbone pass's step addressing, at stable device addresses.

    The model installs a pass's positions before running it; every layer
    reads them. A request's positions in a pass are contiguous and whole
    frames. Uninstalled, the step is inert, for vLLM's warm-up and capture
    runs: no position writes a key or commits a GDN step, and each frame is its
    own request.
    """

    def __init__(self, max_tokens: int, device: torch.device, *, cfg_branches: int = 1) -> None:
        self.cfg_branches = cfg_branches
        self.positions = torch.zeros(max_tokens * cfg_branches, STEP_COLUMNS, dtype=torch.int32, device=device)
        self.rope = torch.zeros(max_tokens * cfg_branches, 3, dtype=torch.long, device=device)
        self.requests = torch.zeros(
            cfg_branches,
            max_tokens // FRAME_POSITIONS + 1,
            GDN_REQUEST_COLUMNS,
            dtype=torch.int32,
            device=device,
        )
        self.num_requests: int | None = None
        self.active_branch: int | None = None
        self.reset()

    def install(self, positions: Tensor, requests: Tensor) -> None:
        """Install ``positions`` ``(tokens, STEP_COLUMNS)`` and ``requests`` ``([K,] reqs, GDN_REQUEST_COLUMNS)``."""
        tokens = positions.shape[0]
        self.positions[:tokens].copy_(positions)
        self.rope[:tokens, 0].copy_(positions[:, ROPE_AUDIO])
        self.rope[:tokens, 1].copy_(positions[:, ROPE_TEXT])
        self.rope[:tokens, 2].copy_(positions[:, ROPE_TEXT])
        if requests.ndim == 2:
            requests = requests.unsqueeze(0)
        assert requests.shape[0] == self.cfg_branches
        self.requests[:, : requests.shape[1]].copy_(requests)
        self.num_requests = requests.shape[1]

    def reset(self) -> None:
        """Make every position inert: a no-op of its own frame's request."""
        tokens = self.positions.shape[0]
        self.positions.zero_()
        self.positions[:, WRITE] = -1
        self.positions[:, ATTENTION.start + SELF_KEY] = 1  # Each sees only its own key.
        self.rope.zero_()
        max_reqs = self.requests.shape[1]
        frames = torch.arange(max_reqs, device=self.requests.device, dtype=torch.int32)
        self.positions[:, ATTENTION.start + REQUEST] = torch.arange(
            tokens, device=frames.device, dtype=torch.int32
        ).div(FRAME_POSITIONS, rounding_mode="floor")
        default_reqs = torch.stack(
            (
                frames * FRAME_POSITIONS,
                frames * FRAME_POSITIONS + FRAME_POSITIONS,
                frames,
                torch.zeros_like(frames),
            ),
            dim=1,
        )
        self.requests.copy_(default_reqs.unsqueeze(0).expand(self.cfg_branches, -1, -1))
        self.num_requests = None
        self.active_branch = None

    def request_count(self, branch_tokens: int) -> int:
        return branch_tokens // FRAME_POSITIONS if self.num_requests is None else self.num_requests


@dataclass
class DuplexIOAttentionMetadata:
    block_table: Tensor
    layout: DuplexIOKVLayout


class DuplexIOFlashAttentionMetadataBuilder(AttentionMetadataBuilder[DuplexIOAttentionMetadata]):
    """Hand the step's block table to the impl; the model's ``DuplexIOStepMetadata`` holds all addressing."""

    _cudagraph_support = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: DuplexIOKVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if kv_cache_spec.sliding_window is not None:
            raise ValueError("DuplexIO applies its own audio window, not a sliding window")
        # vLLM settles a hybrid model's block size only after building it, so
        # the cache spec, not the model, owns the layout.
        self.layout = kv_cache_spec.layout

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DuplexIOAttentionMetadata:
        if common_prefix_len:
            raise NotImplementedError("DuplexIO attention does not support cascade prefixes")
        return DuplexIOAttentionMetadata(common_attn_metadata.block_table_tensor, self.layout)

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> DuplexIOAttentionMetadata:
        return self.build(0, common_attn_metadata)


class DuplexIOFlashAttentionImpl(FlashAttentionImpl):
    """Paged attention of packed frame positions over their request's cache layout."""

    def forward(
        self,
        layer: nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        kv_cache: Tensor,
        attn_metadata: DuplexIOAttentionMetadata,
        output: Tensor,
        output_scale: Tensor | None = None,
        output_block_scale: Tensor | None = None,
    ) -> Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("DuplexIO attention does not support output quantization")
        if attn_metadata is None:
            return output.fill_(0)
        tokens = query.shape[0]
        layout = attn_metadata.layout
        branch_offset = 0 if layer.step.active_branch is None else layer.step.active_branch * tokens
        step = layer.step.positions[branch_offset : branch_offset + tokens]
        tables = attn_metadata.block_table
        if layout.cfg_branches > 1:
            # Each admitted request reserves ``cfg_branches * branch_blocks`` blocks;
            # reshaping exposes branch ``b`` of request ``r`` as row ``r * cfg_branches + b``.
            branch_blocks = layout.branch_blocks
            tables = tables[:, : layout.cfg_branches * branch_blocks].reshape(-1, branch_blocks)
        keys, values = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        key = key.view(tokens, self.num_kv_heads, self.head_size)
        value = value.view(tokens, self.num_kv_heads, self.head_size)
        # Region bases: the audio ring, the BOS ring, the persistent keys.
        logical = step[:, WRITE] + torch.where(
            step[:, WRITE_REGION] == 0,
            0,
            torch.where(step[:, WRITE_REGION] == 1, layout.bos_base, layout.persistent_base),
        )
        written = step[:, WRITE] >= 0
        logical = logical.masked_fill(~written, 0)
        request = step[:, ATTENTION.start + REQUEST].clamp(0, tables.shape[0] - 1)
        pages = tables[request.long(), torch.div(logical, layout.block_size, rounding_mode="floor").long()]
        slots = (pages.long() * layout.block_size + logical % layout.block_size).masked_fill(~written, -1)
        reshape_and_cache_flash(key, value, keys, values, slots, self.kv_cache_dtype, layer._k_scale, layer._v_scale)
        duplexio_paged_attention(
            query.view(tokens, self.num_heads, self.head_size),
            key,
            value,
            keys,
            values,
            tables,
            step[:, ATTENTION],
            output[:tokens].view(tokens, self.num_heads, self.head_size),
            scale=self.scale,
            ring_slots=layout.ring_slots,
            bos_base=layout.bos_base,
            persistent_base=layout.persistent_base,
            block_size=layout.block_size,
        )
        return output


class DuplexIOFlashAttentionBackend(FlashAttentionBackend):
    """Model-selected backend for DuplexIO full-attention layers; it writes its own keys."""

    forward_includes_kv_cache_update = True

    @staticmethod
    def get_impl_cls() -> type[DuplexIOFlashAttentionImpl]:
        return DuplexIOFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[DuplexIOFlashAttentionMetadataBuilder]:
        return DuplexIOFlashAttentionMetadataBuilder


@dataclass
class DuplexIOGDNMetadata:
    state_indices: Tensor  # The step's GDN cache slot per request, in batch order.


class DuplexIOGDNAttentionMetadataBuilder(AttentionMetadataBuilder[DuplexIOGDNMetadata]):
    """Each request's GDN cache slot, at a stable address; the model's ``DuplexIOStepMetadata`` holds the rest."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.state_indices = torch.full(
            (vllm_config.scheduler_config.max_num_seqs,), -1, dtype=torch.int32, device=device
        )

    @classmethod
    def get_cudagraph_support(cls, vllm_config: VllmConfig, kv_cache_spec: AttentionSpec) -> AttentionCGSupport:
        # A graph runs one program per request and stream, so it replays only
        # batches split into requests as at capture: one frame each.
        if vllm_config.scheduler_config.max_num_seqs == 1:
            return AttentionCGSupport.ALWAYS
        return AttentionCGSupport.UNIFORM_BATCH

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DuplexIOGDNMetadata:
        common = common_attn_metadata
        indices = mamba_get_block_table_tensor(
            common.block_table_tensor,
            common.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.mamba_cache_mode,
        )[:, 0]
        self.state_indices[: indices.shape[0]].copy_(indices)
        self.state_indices[indices.shape[0] :].fill_(-1)
        return DuplexIOGDNMetadata(self.state_indices)

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> DuplexIOGDNMetadata:
        return self.build(0, common_attn_metadata)


class DuplexIOGDNAttentionBackend(GDNAttentionBackend):
    """GDN cache slots for DuplexIO's per-stream recurrence."""

    @staticmethod
    def get_name() -> str:
        return "DUPLEXIO_GDN_ATTN"

    @staticmethod
    def get_builder_cls() -> type[DuplexIOGDNAttentionMetadataBuilder]:
        return DuplexIOGDNAttentionMetadataBuilder


class DuplexIOPagedAttention(Attention):
    """Attention layer that declares DuplexIO's cache layout; its impl addresses slots from ``step``."""

    def __init__(self, *args: Any, step: DuplexIOStepMetadata, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.step = step

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        base = super().get_kv_cache_spec(vllm_config)
        assert isinstance(base, FullAttentionSpec)
        config = vllm_config.model_config.hf_config
        return make_duplexio_kv_cache_spec(
            base,
            audio_window_frames=config.audio_attention_window_frames,
            max_model_len=vllm_config.model_config.max_model_len,
            cfg_branches=self.step.cfg_branches,
        )


class DuplexIOQwenAttention(nn.Module):
    """Qwen3.5 attention with exact compact-cache metadata."""

    def __init__(
        self,
        config: Any,
        *,
        vllm_config: VllmConfig,
        step: DuplexIOStepMetadata,
        prefix: str,
    ) -> None:
        super().__init__()
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        tp_size = get_tensor_model_parallel_world_size()

        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # Qwen3.5 attention is gated and bias-free: queries carry their gates.
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * 2,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.attn = DuplexIOPagedAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=None,
            prefix=f"{prefix}.attn",
            attn_backend=DuplexIOFlashAttentionBackend,
            step=step,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=getattr(config, "duplexio_rope_parameters", config.rope_parameters),
        )

    def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q_gate, key, value = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        query, gate = torch.chunk(q_gate.view(-1, self.num_heads, 2 * self.head_dim), 2, dim=-1)
        query = query.reshape(-1, self.q_size)
        gate = gate.reshape(-1, self.q_size)

        query = self.q_norm(query.view(-1, self.num_heads, self.head_dim)).view(-1, self.q_size)
        key = self.k_norm(key.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.kv_size)
        query, key = self.rotary_emb(positions, query, key)
        attended = self.attn(query, key, value)
        output, _ = self.o_proj(attended * gate.sigmoid())
        return output

    def forward_mot(
        self,
        positions: Tensor,
        h_text: Tensor,
        h_agent: Tensor,
        agent_attn: DuplexIOAgentAttention,
        is_agent: Tensor,
    ) -> tuple[Tensor, Tensor]:
        qkv, _ = self.qkv_proj(h_text)
        q_gate, key_t, val_t = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        query_t, gate_t = torch.chunk(q_gate.view(-1, self.num_heads, 2 * self.head_dim), 2, dim=-1)
        query_t = self.q_norm(query_t).reshape(-1, self.q_size)
        gate_t = gate_t.reshape(-1, self.q_size)
        key_t = self.k_norm(key_t.view(-1, self.num_kv_heads, self.head_dim)).reshape(-1, self.kv_size)

        query_a, key_a, val_a, gate_a = agent_attn.project(h_agent)
        mask = is_agent.unsqueeze(-1)
        query = torch.where(mask, query_a, query_t)
        key = torch.where(mask, key_a, key_t)
        value = torch.where(mask, val_a, val_t)
        query, key = self.rotary_emb(positions, query, key)
        attended = self.attn(query, key, value)
        out_t, _ = self.o_proj(attended * gate_t.sigmoid())
        out_a = agent_attn.o_proj(attended * gate_a.sigmoid())
        return out_t, out_a


class DuplexIOQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    """Qwen GDN whose positions each step their own stream (``stream_gdn.duplexio_gdn``)."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        step: DuplexIOStepMetadata,
        prefix: str,
    ) -> None:
        super().__init__(
            config=config,
            vllm_config=vllm_config,
            prefix=prefix,
            gqa_interleaved_layout=False,
        )
        assert self.activation == "silu"
        self.step = step
        # The fused CUDA decode kernel knows one state per request, not per stream.
        self.enable_fused_gdn_decode = False

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return gdn_cache_dtypes(self.model_config.dtype)

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        assert self.num_spec == 0
        return gdn_cache_shapes(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            cfg_branches=self.step.cfg_branches,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DuplexIOGDNAttentionBackend

    def _forward_core(
        self,
        mixed_qkv: Tensor,
        b: Tensor,
        a: Tensor,
        core_attn_out: Tensor,
    ) -> None:
        tokens = mixed_qkv.shape[0]
        cfg_branches = self.step.cfg_branches
        active = self.step.active_branch
        branches = (active,) if active is not None else tuple(range(cfg_branches))
        branch_tokens = tokens if active is not None else tokens // cfg_branches
        assert active is not None or tokens % cfg_branches == 0
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            # vLLM profiles before allocating request caches. Exercise the real
            # kernels with a temporary slot so their workspace is included.
            slots = torch.zeros(1, device=mixed_qkv.device, dtype=torch.int32)
            cache = tuple(
                torch.zeros((1, *shape), device=mixed_qkv.device, dtype=dtype)
                for shape, dtype in zip(self.get_state_shape(), self.get_state_dtype(), strict=True)
            )
            requests = torch.tensor(
                [[[0, branch_tokens, 0, 1]]] * cfg_branches, device=mixed_qkv.device, dtype=torch.int32
            )
            num_requests = 1
        else:
            assert isinstance(metadata, dict)
            gdn_metadata = metadata[self.prefix]
            assert isinstance(gdn_metadata, DuplexIOGDNMetadata)
            slots = gdn_metadata.state_indices
            cache = self.kv_cache
            num_requests = self.step.request_count(branch_tokens)
            requests = self.step.requests[:, :num_requests]
        conv_state, recurrent_state = cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        g, beta = gdn_gates(a[:tokens], b[:tokens], self.A_log, self.dt_bias)
        weight = self.conv1d.weight.squeeze(1)
        if cfg_branches == 1:
            duplexio_gdn(
                mixed_qkv,
                weight,
                g,
                beta,
                conv_state,
                recurrent_state,
                slots,
                self.step.positions[:tokens, GDN],
                requests[0],
                num_requests,
                core_attn_out[:tokens],
                key_heads=self.num_k_heads // self.tp_size,
                key_dim=self.head_k_dim,
                value_dim=self.head_v_dim,
                num_active_streams=2 if self.prefix in _AGENT_GDN_REGISTRY else NUM_GDN_STREAMS,
            )
            return
        conv_cols = (self.conv_kernel_size - 1) * NUM_GDN_STREAMS
        rec_heads = NUM_GDN_STREAMS * (self.num_v_heads // self.tp_size)
        for idx, branch in enumerate(branches):
            sl = slice(idx * branch_tokens, (idx + 1) * branch_tokens)
            pos_sl = slice(branch * branch_tokens, (branch + 1) * branch_tokens)
            duplexio_gdn(
                mixed_qkv[sl],
                weight,
                g[sl],
                beta[sl],
                conv_state[:, :, branch * conv_cols : (branch + 1) * conv_cols],
                recurrent_state[:, branch * rec_heads : (branch + 1) * rec_heads],
                slots,
                self.step.positions[pos_sl, GDN],
                requests[branch],
                num_requests,
                core_attn_out[sl],
                key_heads=self.num_k_heads // self.tp_size,
                key_dim=self.head_k_dim,
                value_dim=self.head_v_dim,
                num_active_streams=2 if self.prefix in _AGENT_GDN_REGISTRY else NUM_GDN_STREAMS,
            )


_AGENT_GDN_REGISTRY: dict[str, tuple[DuplexIOAgentGDN, DuplexIOQwenGatedDeltaNetAttention]] = {}


@torch.library.custom_op("duplexio_mot::agent_gdn_core", mutates_args=("output",))
def _agent_gdn_core_op(
    mixed_qkv: Tensor,
    b: Tensor,
    a: Tensor,
    output: Tensor,
    parent_prefix: str,
) -> None:
    agent_gdn, parent = _AGENT_GDN_REGISTRY[parent_prefix]
    agent_gdn._run_core_impl(mixed_qkv, b, a, output, parent)


@_agent_gdn_core_op.register_fake
def _agent_gdn_core_fake(
    mixed_qkv: Tensor,
    b: Tensor,
    a: Tensor,
    output: Tensor,
    parent_prefix: str,
) -> None:
    return None


class DuplexIOAgentRMSNormGated(nn.Module):
    """Matches Qwen3_5RMSNormGated exactly (direct weight multiply, NOT 1+weight)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = self.weight * x.to(input_dtype)
        return (x * torch.nn.functional.silu(gate.to(torch.float32))).to(input_dtype)


class DuplexIOAgentGDN(nn.Module):
    """Narrow AGENT_AUDIO GDN expert reusing stream-2 slice of parent layer's GDN cache."""

    def __init__(self, config: Any, mot_config: dict[str, Any]) -> None:
        super().__init__()
        w = int(mot_config["audio_width"])
        h = int(mot_config["audio_gdn_heads"])
        self.num_k_heads = h
        self.num_v_heads = h
        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        self.key_dim = h * self.head_k_dim
        self.value_dim = h * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.in_proj_qkv = nn.Linear(w, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(w, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(w, h, bias=False)
        self.in_proj_a = nn.Linear(w, h, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
            padding=self.conv_kernel_size - 1,
        )
        self.A_log = nn.Parameter(torch.empty(h, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.ones(h, dtype=torch.float32))
        self.norm = DuplexIOAgentRMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, w, bias=False)

    def _run_core_impl(
        self,
        mixed_qkv: Tensor,
        b: Tensor,
        a: Tensor,
        output: Tensor,
        parent: DuplexIOQwenGatedDeltaNetAttention,
    ) -> None:
        tokens = mixed_qkv.shape[0]
        cfg_branches = parent.step.cfg_branches
        active = parent.step.active_branch
        branches = (active,) if active is not None else tuple(range(cfg_branches))
        branch_tokens = tokens if active is not None else tokens // cfg_branches
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            slots = torch.zeros(1, device=mixed_qkv.device, dtype=torch.int32)
            cache = tuple(
                torch.zeros((1, *shape), device=mixed_qkv.device, dtype=dtype)
                for shape, dtype in zip(parent.get_state_shape(), parent.get_state_dtype(), strict=True)
            )
            requests = torch.tensor(
                [[[0, branch_tokens, 0, 1]]] * cfg_branches, device=mixed_qkv.device, dtype=torch.int32
            )
            num_requests = 1
        else:
            assert isinstance(metadata, dict)
            gdn_metadata = metadata[parent.prefix]
            assert isinstance(gdn_metadata, DuplexIOGDNMetadata)
            slots = gdn_metadata.state_indices
            cache = parent.kv_cache
            num_requests = parent.step.request_count(branch_tokens)
            requests = parent.step.requests[:, :num_requests]

        conv_state, recurrent_state = cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        full_hv = parent.num_v_heads // parent.tp_size
        g, beta = gdn_gates(a[:tokens], b[:tokens], self.A_log, self.dt_bias)
        w = self.conv1d.weight.squeeze(1).contiguous()
        conv_cols = (parent.conv_kernel_size - 1) * NUM_GDN_STREAMS
        rec_heads = NUM_GDN_STREAMS * full_hv
        for idx, branch in enumerate(branches):
            sl = slice(idx * branch_tokens, (idx + 1) * branch_tokens)
            pos_sl = slice(branch * branch_tokens, (branch + 1) * branch_tokens)
            agent_conv = conv_state[:, : self.conv_dim, branch * conv_cols + 6 : branch * conv_cols + 9]
            agent_rec = recurrent_state[
                :, branch * rec_heads + 2 * full_hv : branch * rec_heads + 2 * full_hv + self.num_v_heads, :, :
            ]
            duplexio_gdn(
                mixed_qkv[sl].contiguous(),
                w,
                g[sl].contiguous(),
                beta[sl].contiguous(),
                agent_conv,
                agent_rec,
                slots,
                parent.step.positions[pos_sl, GDN],
                requests[branch],
                num_requests,
                output[sl],
                key_heads=self.num_k_heads,
                key_dim=self.head_k_dim,
                value_dim=self.head_v_dim,
                stream_offset=2,
                num_active_streams=1,
                cache_stream_offset=0,
            )

    def forward(
        self,
        hidden_states: Tensor,
        parent: DuplexIOQwenGatedDeltaNetAttention,
    ) -> Tensor:
        tokens = hidden_states.shape[0]
        mixed_qkv = self.in_proj_qkv(hidden_states).contiguous()
        z = self.in_proj_z(hidden_states)
        b = self.in_proj_b(hidden_states).contiguous()
        a = self.in_proj_a(hidden_states).contiguous()
        core = torch.zeros((tokens, self.num_v_heads, self.head_v_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        torch.ops.duplexio_mot.agent_gdn_core(mixed_qkv, b, a, core, parent.prefix)
        normed = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(normed.reshape(tokens, self.value_dim))


class DuplexIOAgentAttention(nn.Module):
    """Narrow AGENT_AUDIO projections sharing full attention KV cache with Qwen text."""

    def __init__(self, config: Any, mot_config: dict[str, Any]) -> None:
        super().__init__()
        w = int(mot_config["audio_width"])
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // self.num_heads))
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(w, self.q_size * 2, bias=False)
        self.k_proj = nn.Linear(w, self.kv_size, bias=False)
        self.v_proj = nn.Linear(w, self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, w, bias=False)
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def project(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        q_gate = self.q_proj(hidden_states)
        query, gate = torch.chunk(q_gate.view(-1, self.num_heads, 2 * self.head_dim), 2, dim=-1)
        query = self.q_norm(query).reshape(-1, self.q_size)
        gate = gate.reshape(-1, self.q_size)
        key = self.k_norm(self.k_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)).reshape(
            -1, self.kv_size
        )
        value = self.v_proj(hidden_states)
        return query, key, value, gate


class DuplexIOAgentMLP(nn.Module):
    """Narrow SwiGLU MLP for AGENT_AUDIO expert."""

    def __init__(self, mot_config: dict[str, Any]) -> None:
        super().__init__()
        w = int(mot_config["audio_width"])
        mw = int(mot_config["audio_mlp_width"])
        self.gate_proj = nn.Linear(w, mw, bias=False)
        self.up_proj = nn.Linear(w, mw, bias=False)
        self.down_proj = nn.Linear(mw, w, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class DuplexIOAgentExpertLayer(nn.Module):
    """One layer's AGENT_AUDIO expert (exact HF submodule names for direct loading)."""

    def __init__(self, config: Any, mot_config: dict[str, Any], layer_type: str) -> None:
        super().__init__()
        w = int(mot_config["audio_width"])
        self.layer_type = layer_type
        self.input_layernorm = GemmaRMSNorm(w, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(w, eps=config.rms_norm_eps)
        if layer_type == "linear_attention":
            self.linear_attn = DuplexIOAgentGDN(config, mot_config)
        else:
            self.self_attn = DuplexIOAgentAttention(config, mot_config)
        self.mlp = DuplexIOAgentMLP(mot_config)


class DuplexIOAgentBridge(nn.Module):
    """Boundary down/norm/up bridge for AGENT_AUDIO expert."""

    def __init__(self, hidden_size: int, mot_config: dict[str, Any], eps: float) -> None:
        super().__init__()
        w = int(mot_config["audio_width"])
        self.down = nn.Linear(hidden_size, w, bias=False)
        self.norm = GemmaRMSNorm(w, eps=eps)
        self.up = nn.Linear(w, hidden_size, bias=False)


class DuplexIOQwenDecoderLayer(nn.Module):
    """Dense Qwen3.5 decoder layer with explicit DuplexIO metadata flow."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        step: DuplexIOStepMetadata,
        prefix: str,
        mot_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        if layer_type == "linear_attention":
            self.linear_attn = DuplexIOQwenGatedDeltaNetAttention(
                config,
                vllm_config,
                step,
                prefix=f"{prefix}.linear_attn",
            )
        elif layer_type == "full_attention":
            self.self_attn = DuplexIOQwenAttention(
                config,
                vllm_config=vllm_config,
                step=step,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid Qwen3.5 layer type {layer_type!r}")
        self.mlp = Qwen3NextMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.agent: DuplexIOAgentExpertLayer | None = None
        if mot_config is not None:
            self.agent = DuplexIOAgentExpertLayer(config, mot_config, layer_type)
            if layer_type == "linear_attention":
                _AGENT_GDN_REGISTRY[self.linear_attn.prefix] = (self.agent.linear_attn, self.linear_attn)

    def forward(
        self,
        hidden_states: Tensor,
        residual: Tensor | None,
        positions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def forward_mot(
        self,
        h_text: Tensor,
        res_text: Tensor | None,
        h_agent: Tensor,
        res_agent: Tensor | None,
        positions: Tensor,
        is_agent: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert self.agent is not None
        if res_text is None:
            res_text = h_text
            h_text = self.input_layernorm(h_text)
        else:
            h_text, res_text = self.input_layernorm(h_text, res_text)
        if res_agent is None:
            res_agent = h_agent
            h_agent = self.agent.input_layernorm(h_agent)
        else:
            h_agent, res_agent = self.agent.input_layernorm(h_agent, res_agent)

        if self.layer_type == "linear_attention":
            h_text = self.linear_attn(h_text)
            h_agent = self.agent.linear_attn(h_agent, self.linear_attn)
        else:
            h_text, h_agent = self.self_attn.forward_mot(positions, h_text, h_agent, self.agent.self_attn, is_agent)

        h_text, res_text = self.post_attention_layernorm(h_text, res_text)
        h_text = self.mlp(h_text)
        h_agent, res_agent = self.agent.post_attention_layernorm(h_agent, res_agent)
        h_agent = self.agent.mlp(h_agent)
        return h_text, res_text, h_agent, res_agent


@support_torch_compile(
    dynamic_arg_dims={
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class DuplexIOQwenModel(nn.Module):
    """Inference-only dense Qwen3.5 backbone of DuplexIO."""

    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )
        # One pass's step addressing, shared by every layer and installed by
        # the model before each backbone pass.
        cfg_branches = cfg_branches_from_additional_config(vllm_config.additional_config)
        self.step = DuplexIOStepMetadata(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.device_config.device,
            cfg_branches=cfg_branches,
        )

        self.mot_config: dict[str, Any] | None = getattr(vllm_config.model_config.hf_config, "mot_config", None)

        def get_layer(prefix: str) -> DuplexIOQwenDecoderLayer:
            layer_index = extract_layer_index(prefix)
            return DuplexIOQwenDecoderLayer(
                vllm_config,
                config.layer_types[layer_index],
                self.step,
                prefix,
                mot_config=self.mot_config,
            )

        self.layers = nn.ModuleList(get_layer(f"{prefix}.layers.{index}") for index in range(config.num_hidden_layers))
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.agent_bridge: DuplexIOAgentBridge | None = (
            DuplexIOAgentBridge(config.hidden_size, self.mot_config, config.rms_norm_eps)
            if self.mot_config is not None
            else None
        )

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        positions: Tensor,
        inputs_embeds: Tensor,
    ) -> Tensor:
        positions = positions.transpose(0, 1)
        if self.agent_bridge is None:
            hidden_states, residual = inputs_embeds, None
            for layer in self.layers:
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states

        tokens = inputs_embeds.shape[0]
        active = self.step.active_branch
        pos_sl = slice(active * tokens, (active + 1) * tokens) if active is not None else slice(0, tokens)
        is_agent = self.step.positions[pos_sl, GDN.start] == 2
        h_text, res_text = inputs_embeds, None
        h_agent, res_agent = self.agent_bridge.down(inputs_embeds), None
        for layer in self.layers:
            h_text, res_text, h_agent, res_agent = layer.forward_mot(
                h_text=h_text,
                res_text=res_text,
                h_agent=h_agent,
                res_agent=res_agent,
                positions=positions,
                is_agent=is_agent,
            )
        out_text, _ = self.norm(h_text, res_text)
        norm_agent, _ = self.agent_bridge.norm(h_agent, res_agent)
        out_agent = self.agent_bridge.up(norm_agent)
        return torch.where(is_agent.unsqueeze(-1), out_agent, out_text)

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        if self.agent_bridge is None:
            return AutoWeightsLoader(self).load_weights(
                weights,
                mapper=self.hf_to_vllm_mapper,
            )
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        standard: list[tuple[str, Tensor]] = []
        for name, tensor in weights:
            if name.startswith("agent_bridge.") or ".agent." in name:
                if name not in params:
                    raise KeyError(f"Unexpected Agent-Only MoT weight in vLLM backbone: {name}")
                p = params[name]
                assert p.shape == tensor.shape, f"Shape mismatch for {name}: {p.shape} vs {tensor.shape}"
                with torch.no_grad():
                    p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                loaded.add(name)
            else:
                standard.append((name, tensor))
        loaded |= AutoWeightsLoader(self).load_weights(
            standard,
            mapper=self.hf_to_vllm_mapper,
        )
        return loaded

    @torch.inference_mode()
    def warmup_attention_splits(self, vllm_config: VllmConfig) -> None:
        """Compile every reachable ``SPLITS`` specialization of ``duplexio_paged_attention`` on real cache strides."""
        full_layer = next((layer.self_attn for layer in self.layers if layer.layer_type == "full_attention"), None)
        if full_layer is None or full_layer.attn.kv_cache.numel() == 0:
            return
        self.step.reset()
        device = full_layer.attn.kv_cache.device
        hidden = torch.zeros(
            (FRAME_POSITIONS, full_layer.hidden_size), dtype=vllm_config.model_config.dtype, device=device
        )
        qkv, _ = full_layer.qkv_proj(hidden)
        q_gate, key, value = qkv.split([full_layer.q_size * 2, full_layer.kv_size, full_layer.kv_size], dim=-1)
        query, _ = torch.chunk(q_gate.view(-1, full_layer.num_heads, 2 * full_layer.head_dim), 2, dim=-1)
        query = full_layer.q_norm(query.contiguous()).view(FRAME_POSITIONS, full_layer.num_heads, full_layer.head_dim)
        key = full_layer.k_norm(key.view(FRAME_POSITIONS, full_layer.num_kv_heads, full_layer.head_dim))
        value = value.view(FRAME_POSITIONS, full_layer.num_kv_heads, full_layer.head_dim)
        keys, values = full_layer.attn.kv_cache.transpose(1, 2).split(full_layer.head_dim, dim=-1)
        spec = full_layer.attn.get_kv_cache_spec(vllm_config)
        assert isinstance(spec, DuplexIOKVCacheSpec)
        layout = spec.layout
        tables = torch.zeros(
            (vllm_config.scheduler_config.max_num_seqs, layout.max_blocks), dtype=torch.int32, device=device
        )
        max_splits = attention_splits(1, full_layer.num_kv_heads)
        warmup_output = torch.empty_like(query)
        splits = 1
        while splits <= max_splits:
            duplexio_paged_attention(
                query,
                key,
                value,
                keys,
                values,
                tables,
                self.step.positions[:FRAME_POSITIONS, ATTENTION],
                warmup_output,
                scale=full_layer.attn.impl.scale,
                ring_slots=layout.ring_slots,
                bos_base=layout.bos_base,
                persistent_base=layout.persistent_base,
                block_size=layout.block_size,
                splits=splits,
            )
            splits *= 2


__all__ = [
    "DuplexIOStepMetadata",
    "DuplexIOFlashAttentionBackend",
    "DuplexIOFlashAttentionMetadataBuilder",
    "DuplexIOGDNAttentionBackend",
    "DuplexIOGDNAttentionMetadataBuilder",
    "DuplexIOPagedAttention",
    "DuplexIOQwenAttention",
    "DuplexIOQwenDecoderLayer",
    "DuplexIOQwenGatedDeltaNetAttention",
    "DuplexIOQwenModel",
]
