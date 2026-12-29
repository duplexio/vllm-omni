# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) Kyutai, all rights reserved.
# See PocketTTSLicense.txt in this directory.
"""Inference-only Pocket Mimi, with explicit functional stream state."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

LATENT_DIM = 32  # Channels of the continuous latent between encoder and decoder.
FRAME_SAMPLES = 1_920  # 24 kHz samples per 80 ms frame.
GRAPH_BATCH_SIZES = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)


def graph_batch_size(rows: int) -> int:
    return next((size for size in GRAPH_BATCH_SIZES if size >= rows), ((rows + 3) // 4) * 4)


def graph_batch_sizes(max_rows: int) -> tuple[int, ...]:
    """The sizes that batches of at most ``max_rows`` replay."""
    return tuple(sorted({graph_batch_size(rows) for rows in range(1, max_rows + 1)}))


@dataclass
class Conv1dState:
    previous: Tensor | None
    first: bool


class StreamingConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_mode: str = "constant",
    ):
        super().__init__()
        self.pad_mode = pad_mode
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def get_initial_state(self) -> Conv1dState:
        return Conv1dState(previous=None, first=True)

    def step(self, x: Tensor, state: Conv1dState) -> tuple[Tensor, Conv1dState]:
        kernel = (self.conv.kernel_size[0] - 1) * self.conv.dilation[0] + 1
        stride = self.conv.stride[0]
        previous_len = kernel - stride
        if previous_len:
            if state.previous is None:
                previous = torch.zeros(
                    x.shape[0],
                    self.conv.in_channels,
                    previous_len,
                    device=x.device,
                    dtype=x.dtype,
                )
            else:
                previous = state.previous
            if self.pad_mode == "replicate" and state.first:
                previous = x[..., :1].expand(-1, -1, previous_len).clone()
            x_padded = torch.cat([previous, x], dim=-1)
        else:
            x_padded = x
        y = self.conv(x_padded)
        new_previous = x_padded[..., -previous_len:].clone() if previous_len else None
        return (y, Conv1dState(previous=new_previous, first=False))


@dataclass
class ConvTranspose1dState:
    partial: Tensor | None


class StreamingConvTranspose1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.convtr = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride, groups=groups, bias=bias)

    def get_initial_state(self) -> ConvTranspose1dState:
        return ConvTranspose1dState(partial=None)

    def step(self, x: Tensor, state: ConvTranspose1dState) -> tuple[Tensor, ConvTranspose1dState]:
        y = self.convtr(x)
        crop = self.convtr.kernel_size[0] - self.convtr.stride[0]
        if not crop:
            return (y, ConvTranspose1dState(partial=None))
        if state.partial is not None:
            y[..., :crop] += state.partial
        partial = y[..., -crop:].clone()
        if self.convtr.bias is not None:
            partial = partial - self.convtr.bias[:, None]
        return (y[..., :-crop], ConvTranspose1dState(partial=partial))


@dataclass
class SEANetResnetBlockState:
    conv_states: list[Conv1dState]


class SEANetResnetBlock(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, compress: int = 2):
        super().__init__()
        hidden = dim // compress
        self.block = nn.ModuleList(
            [
                nn.ELU(alpha=1.0),
                StreamingConv1d(dim, hidden, kernel_size=3, dilation=dilation),
                nn.ELU(alpha=1.0),
                StreamingConv1d(hidden, dim, kernel_size=1),
            ]
        )

    def get_initial_state(self) -> SEANetResnetBlockState:
        return SEANetResnetBlockState(
            conv_states=[layer.get_initial_state() for layer in self.block if isinstance(layer, StreamingConv1d)]
        )

    def step(self, x: Tensor, state: SEANetResnetBlockState) -> tuple[Tensor, SEANetResnetBlockState]:
        y = x
        conv_states = []
        idx = 0
        for layer in self.block:
            if isinstance(layer, StreamingConv1d):
                y, conv_state = layer.step(y, state.conv_states[idx])
                conv_states.append(conv_state)
                idx += 1
            else:
                y = layer(y)
        return (x + y, SEANetResnetBlockState(conv_states=conv_states))


SEANetLayerState = Conv1dState | ConvTranspose1dState | SEANetResnetBlockState


@dataclass
class SEANetState:
    layer_states: list[SEANetLayerState]


class SEANetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        n_filters = 64
        ratios = [6, 5, 4]
        mult = 1
        model: list[nn.Module] = [StreamingConv1d(1, n_filters, kernel_size=7)]
        for ratio in reversed(ratios):
            model.append(SEANetResnetBlock(mult * n_filters))
            model.append(nn.ELU(alpha=1.0))
            model.append(
                StreamingConv1d(
                    mult * n_filters,
                    mult * n_filters * 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                )
            )
            mult *= 2
        model.append(nn.ELU(alpha=1.0))
        model.append(StreamingConv1d(mult * n_filters, 512, kernel_size=3))
        self.model = nn.ModuleList(model)

    def get_initial_state(self) -> SEANetState:
        return SEANetState(
            layer_states=[
                layer.get_initial_state()
                for layer in self.model
                if isinstance(layer, (StreamingConv1d, SEANetResnetBlock))
            ]
        )

    def step(self, x: Tensor, state: SEANetState) -> tuple[Tensor, SEANetState]:
        layer_states = []
        idx = 0
        for layer in self.model:
            if isinstance(layer, StreamingConv1d):
                layer_state = state.layer_states[idx]
                assert isinstance(layer_state, Conv1dState)
                x, layer_state = layer.step(x, layer_state)
                layer_states.append(layer_state)
                idx += 1
            elif isinstance(layer, SEANetResnetBlock):
                layer_state = state.layer_states[idx]
                assert isinstance(layer_state, SEANetResnetBlockState)
                x, layer_state = layer.step(x, layer_state)
                layer_states.append(layer_state)
                idx += 1
            else:
                x = layer(x)
        return (x, SEANetState(layer_states=layer_states))


class SEANetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        n_filters = 64
        ratios = [6, 5, 4]
        mult = 2 ** len(ratios)
        model: list[nn.Module] = [StreamingConv1d(512, mult * n_filters, kernel_size=7)]
        for ratio in ratios:
            model.append(nn.ELU(alpha=1.0))
            model.append(
                StreamingConvTranspose1d(
                    mult * n_filters,
                    mult * n_filters // 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                )
            )
            model.append(SEANetResnetBlock(mult * n_filters // 2))
            mult //= 2
        model.append(nn.ELU(alpha=1.0))
        model.append(StreamingConv1d(n_filters, 1, kernel_size=3))
        self.model = nn.ModuleList(model)

    def get_initial_state(self) -> SEANetState:
        return SEANetState(
            layer_states=[
                layer.get_initial_state()
                for layer in self.model
                if isinstance(
                    layer,
                    (StreamingConv1d, StreamingConvTranspose1d, SEANetResnetBlock),
                )
            ]
        )

    def step(self, x: Tensor, state: SEANetState) -> tuple[Tensor, SEANetState]:
        layer_states = []
        idx = 0
        for layer in self.model:
            if isinstance(layer, StreamingConv1d):
                layer_state = state.layer_states[idx]
                assert isinstance(layer_state, Conv1dState)
                x, layer_state = layer.step(x, layer_state)
                layer_states.append(layer_state)
                idx += 1
            elif isinstance(layer, StreamingConvTranspose1d):
                layer_state = state.layer_states[idx]
                assert isinstance(layer_state, ConvTranspose1dState)
                x, layer_state = layer.step(x, layer_state)
                layer_states.append(layer_state)
                idx += 1
            elif isinstance(layer, SEANetResnetBlock):
                layer_state = state.layer_states[idx]
                assert isinstance(layer_state, SEANetResnetBlockState)
                x, layer_state = layer.step(x, layer_state)
                layer_states.append(layer_state)
                idx += 1
            else:
                x = layer(x)
        return (x, SEANetState(layer_states=layer_states))


def apply_rope(q: Tensor, k: Tensor, positions: Tensor, max_period: float = 10000.0) -> tuple[Tensor, Tensor]:
    b, t, h, d = q.shape
    assert (b, t, d) == (k.shape[0], k.shape[1], k.shape[3])
    freqs = torch.exp(torch.arange(d // 2, device=q.device, dtype=torch.float32) * (-math.log(max_period) * 2 / d))
    ts = positions[..., None, None]
    q = q.view(b, t, h, d // 2, 2)
    k = k.view(b, t, k.shape[2], d // 2, 2)
    cos = torch.cos(freqs * ts)
    sin = torch.sin(freqs * ts)

    def rotate(x: Tensor) -> Tensor:
        real = x[..., 0].float()
        imag = x[..., 1].float()
        return torch.stack(
            [
                (real * cos - imag * sin).to(x.dtype),
                (real * sin + imag * cos).to(x.dtype),
            ],
            dim=-1,
        ).view(*x.shape[:-2], d)

    return (rotate(q), rotate(k))


class LayerScale(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * x


@dataclass
class AttentionState:
    k: Tensor
    v: Tensor
    seq_len: Tensor  # (batch,), independently advancing acoustic positions


class StreamingMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8, context: int = 250):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.context = context
        self.dim_per_head = embed_dim // num_heads
        self.in_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def get_initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> AttentionState:
        shape = (batch_size, 0, self.num_heads, self.dim_per_head)
        return AttentionState(
            k=torch.empty(shape, device=device, dtype=dtype),
            v=torch.empty(shape, device=device, dtype=dtype),
            seq_len=torch.zeros(batch_size, device=device, dtype=torch.long),
        )

    def step(self, x: Tensor, state: AttentionState) -> tuple[Tensor, AttentionState]:
        b, t, _ = x.shape
        q, k, v = self.in_proj(x).view(b, t, 3, self.num_heads, self.dim_per_head).unbind(dim=2)
        positions = state.seq_len[:, None] + torch.arange(t, device=x.device)
        q, k = apply_rope(q, k, positions)
        k_cache = torch.cat([state.k, k], dim=1) if state.k.shape[1] else k
        v_cache = torch.cat([state.v, v], dim=1) if state.v.shape[1] else v
        pos_q = torch.arange(t, device=x.device)
        pos_k = torch.arange(k_cache.shape[1], device=x.device) - state.k.shape[1]
        delta = pos_q[:, None] - pos_k[None, :]
        mask = (delta >= 0) & (delta < self.context)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_cache.transpose(1, 2),
            v_cache.transpose(1, 2),
            mask.view(1, 1, t, k_cache.shape[1]),
            dropout_p=0.0,
        )
        # cat already owns fresh storage. Only copy when dropping old keys
        # so a short retained window cannot pin an entire prefill allocation.
        start = k_cache.shape[1] - (self.context - 1)
        if start > 0:
            k_cache = k_cache[:, start:].clone()
            v_cache = v_cache[:, start:].clone()
        new_state = AttentionState(k=k_cache, v=v_cache, seq_len=state.seq_len + t)
        return (
            self.out_proj(y.transpose(1, 2).reshape(b, t, self.embed_dim)),
            new_state,
        )


@dataclass
class TransformerLayerState:
    self_attn: AttentionState


class StreamingTransformerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = StreamingMultiheadAttention()
        self.norm1 = nn.LayerNorm(512, eps=1e-05)
        self.norm2 = nn.LayerNorm(512, eps=1e-05)
        self.linear1 = nn.Linear(512, 2048, bias=False)
        self.linear2 = nn.Linear(2048, 512, bias=False)
        self.layer_scale_1 = LayerScale(512)
        self.layer_scale_2 = LayerScale(512)

    def get_initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> TransformerLayerState:
        return TransformerLayerState(self_attn=self.self_attn.get_initial_state(batch_size, device, dtype))

    def step(self, x: Tensor, state: TransformerLayerState) -> tuple[Tensor, TransformerLayerState]:
        attn, attn_state = self.self_attn.step(self.norm1(x), state.self_attn)
        x = x + self.layer_scale_1(attn)
        x = x + self.layer_scale_2(self.linear2(F.gelu(self.linear1(self.norm2(x)))))
        return (x, TransformerLayerState(self_attn=attn_state))


@dataclass
class TransformerState:
    layers: list[TransformerLayerState]


class StreamingTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([StreamingTransformerLayer() for _ in range(2)])

    def get_initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> TransformerState:
        return TransformerState(
            layers=[
                layer.get_initial_state(batch_size, device, dtype)
                for layer in self.layers
                if isinstance(layer, StreamingTransformerLayer)
            ]
        )

    def step(self, x: Tensor, state: TransformerState) -> tuple[Tensor, TransformerState]:
        states = []
        for layer, layer_state in zip(self.layers, state.layers):
            assert isinstance(layer, StreamingTransformerLayer)
            x, new_state = layer.step(x, layer_state)
            states.append(new_state)
        return (x, TransformerState(layers=states))


@dataclass
class ProjectedTransformerState:
    transformer: TransformerState


class ProjectedTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = StreamingTransformer()

    def get_initial_state(self, x: Tensor) -> ProjectedTransformerState:
        return ProjectedTransformerState(transformer=self.transformer.get_initial_state(x.shape[0], x.device, x.dtype))

    def step(self, x: Tensor, state: ProjectedTransformerState) -> tuple[list[Tensor], ProjectedTransformerState]:
        y, new_state = self.transformer.step(x.transpose(1, 2), state.transformer)
        return ([y.transpose(1, 2)], ProjectedTransformerState(transformer=new_state))


class ConvDownsample1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = StreamingConv1d(512, 32, kernel_size=32, stride=16, bias=False, pad_mode="replicate")

    def get_initial_state(self) -> Conv1dState:
        return self.conv.get_initial_state()

    def step(self, x: Tensor, state: Conv1dState) -> tuple[Tensor, Conv1dState]:
        return self.conv.step(x, state)


class ConvTrUpsample1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.convtr = StreamingConvTranspose1d(512, 512, kernel_size=32, stride=16, groups=512, bias=False)

    def get_initial_state(self) -> ConvTranspose1dState:
        return self.convtr.get_initial_state()

    def step(self, x: Tensor, state: ConvTranspose1dState) -> tuple[Tensor, ConvTranspose1dState]:
        return self.convtr.step(x, state)


class DummyQuantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_proj = nn.Conv1d(LATENT_DIM, 512, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.output_proj(x)


def map_mimi_tensors(function: Callable[..., Tensor], *states):
    """Map the codec's explicit state tree when stacking/splitting requests."""
    first = states[0]
    if first is None:
        assert all(state is None for state in states)
        return None
    if isinstance(first, Tensor):
        return function(*states)
    if isinstance(first, tuple):
        return tuple(map_mimi_tensors(function, *(state[i] for state in states)) for i in range(len(first)))
    if isinstance(first, Conv1dState):
        assert all(state.first == first.first for state in states)
        return Conv1dState(map_mimi_tensors(function, *(state.previous for state in states)), first.first)
    if isinstance(first, ConvTranspose1dState):
        return ConvTranspose1dState(map_mimi_tensors(function, *(state.partial for state in states)))
    if isinstance(first, SEANetResnetBlockState):
        return SEANetResnetBlockState(
            [
                map_mimi_tensors(function, *(state.conv_states[i] for state in states))
                for i in range(len(first.conv_states))
            ]
        )
    if isinstance(first, SEANetState):
        return SEANetState(
            [
                map_mimi_tensors(function, *(state.layer_states[i] for state in states))
                for i in range(len(first.layer_states))
            ]
        )
    if isinstance(first, AttentionState):
        return AttentionState(
            function(*(state.k for state in states)),
            function(*(state.v for state in states)),
            function(*(state.seq_len for state in states)),
        )
    if isinstance(first, TransformerLayerState):
        return TransformerLayerState(map_mimi_tensors(function, *(state.self_attn for state in states)))
    if isinstance(first, TransformerState):
        return TransformerState(
            [map_mimi_tensors(function, *(state.layers[i] for state in states)) for i in range(len(first.layers))]
        )
    if isinstance(first, ProjectedTransformerState):
        return ProjectedTransformerState(map_mimi_tensors(function, *(state.transformer for state in states)))
    assert isinstance(first, ContinuousMimiState)
    return ContinuousMimiState(
        encoder=map_mimi_tensors(function, *(state.encoder for state in states)),
        decoder=map_mimi_tensors(function, *(state.decoder for state in states)),
        downsample=map_mimi_tensors(function, *(state.downsample for state in states)),
        upsample=map_mimi_tensors(function, *(state.upsample for state in states)),
        encoder_transformer=map_mimi_tensors(function, *(state.encoder_transformer for state in states)),
        decoder_transformer=map_mimi_tensors(function, *(state.decoder_transformer for state in states)),
    )


DecoderTree = tuple[ConvTranspose1dState, ProjectedTransformerState, SEANetState]


def decoder_state_tensors(tree: DecoderTree) -> tuple[list[Tensor], list[Tensor]]:
    """Initialized floating-point and ``seq_len`` tensors of a decoder state, in tree order."""
    floats: list[Tensor] = []
    seq_lens: list[Tensor] = []
    map_mimi_tensors(lambda t: (floats if t.is_floating_point() else seq_lens).append(t) or t, tree)
    return floats, seq_lens


class DecoderCacheLayout:
    """Where each steady-state decoder cache sits within flat ``[batch, elements]`` buffers."""

    def __init__(self, tree: DecoderTree) -> None:
        floats, seq_lens = decoder_state_tensors(tree)
        if len({tensor.dtype for tensor in floats}) != 1:
            raise ValueError("Packed PocketMimi decoder caches need one floating-point dtype")
        self.dtype = floats[0].dtype
        self.shapes = [tensor.shape[1:] for tensor in floats]
        self.sizes = [tensor[0].numel() for tensor in floats]
        self.num_seq_lens = len(seq_lens)
        self.cached_frames = tree[1].transformer.layers[0].self_attn.k.shape[1]
        # Keep only the state tree's structure and dtype tags, not the template's storage.
        self.template: DecoderTree = map_mimi_tensors(lambda t: t.new_empty(0), tree)
        self.key = (self.dtype, tuple(self.shapes), self.num_seq_lens)

    @staticmethod
    def pack(floats: list[Tensor], seq_lens: list[Tensor]) -> tuple[Tensor, Tensor]:
        return (
            torch.cat([tensor.reshape(tensor.shape[0], -1) for tensor in floats], dim=1),
            torch.stack(seq_lens, dim=1),
        )

    def unpack(self, flat_floats: Tensor, flat_seq_lens: Tensor) -> DecoderTree:
        pieces = iter(
            piece.view(-1, *shape)
            for piece, shape in zip(flat_floats.split(self.sizes, dim=1), self.shapes, strict=True)
        )
        seqs = iter(flat_seq_lens.unbind(1))
        return map_mimi_tensors(lambda t: next(pieces) if t.is_floating_point() else next(seqs), self.template)

    def copy_rows(self, states: list[ContinuousMimiState], dst_floats: Tensor, dst_seq_lens: Tensor) -> None:
        """Write each state's decoder caches into ``dst_floats`` and ``dst_seq_lens``."""
        runs: list[tuple[int, PackedDecoderBatch | None, int, int]] = []
        for row, state in enumerate(states):
            packed = state._packed_decoder
            if packed is not None and packed[0].layout.key == self.key:
                batch, index = packed
                if runs and runs[-1][1] is batch and runs[-1][2] + runs[-1][3] == index:
                    start, _, first, length = runs[-1]
                    runs[-1] = (start, batch, first, length + 1)
                else:
                    runs.append((row, batch, index, 1))
            else:
                runs.append((row, None, row, 1))
        targets: list[Tensor] = []
        values: list[Tensor] = []
        dst_views: tuple[Tensor, ...] | None = None
        for start, batch, first, length in runs:
            if batch is not None:
                targets.append(dst_floats[start : start + length])
                values.append(batch.floats[first : first + length])
                targets.append(dst_seq_lens[start : start + length])
                values.append(batch.seq_lens[first : first + length])
                continue
            if dst_views is None:
                dst_views = dst_floats.split(self.sizes, dim=1)
            state = states[start]
            floats, seq_lens = decoder_state_tensors((state.upsample, state.decoder_transformer, state.decoder))
            targets.extend(view[start : start + 1] for view in dst_views)
            values.extend(tensor.reshape(1, -1) for tensor in floats)
            for idx, seq_len in enumerate(seq_lens):
                targets.append(dst_seq_lens[start : start + 1, idx])
                values.append(seq_len)
        torch._foreach_copy_(targets, values)


@dataclass(frozen=True)
class PackedDecoderBatch:
    """Immutable output of one steady-state decode graph replay."""

    layout: DecoderCacheLayout
    floats: Tensor
    seq_lens: Tensor

    def slice_row(self, row: int) -> DecoderTree:
        return self.layout.unpack(self.floats[row : row + 1], self.seq_lens[row : row + 1])


class ContinuousMimiState:
    """Explicit encoder and decoder stream state, with lazy packed-batch decoder views."""

    def __init__(
        self,
        encoder: SEANetState,
        decoder: SEANetState | None,
        downsample: Conv1dState,
        upsample: ConvTranspose1dState | None,
        encoder_transformer: ProjectedTransformerState,
        decoder_transformer: ProjectedTransformerState | None,
        *,
        packed_decoder: tuple[PackedDecoderBatch, int] | None = None,
    ) -> None:
        self.encoder = encoder
        self._decoder = decoder
        self.downsample = downsample
        self._upsample = upsample
        self.encoder_transformer = encoder_transformer
        self._decoder_transformer = decoder_transformer
        self._packed_decoder = packed_decoder

    def materialize_decoder(self) -> None:
        if self._packed_decoder is None:
            return
        batch, row = self._packed_decoder
        self._upsample, self._decoder_transformer, self._decoder = batch.slice_row(row)
        self._packed_decoder = None

    @property
    def decoder(self) -> SEANetState:
        self.materialize_decoder()
        assert self._decoder is not None
        return self._decoder

    @property
    def upsample(self) -> ConvTranspose1dState:
        self.materialize_decoder()
        assert self._upsample is not None
        return self._upsample

    @property
    def decoder_transformer(self) -> ProjectedTransformerState:
        self.materialize_decoder()
        assert self._decoder_transformer is not None
        return self._decoder_transformer

    @property
    def decoder_cached_frames(self) -> int:
        if self._packed_decoder is not None:
            return self._packed_decoder[0].layout.cached_frames
        assert self._decoder_transformer is not None
        return self._decoder_transformer.transformer.layers[0].self_attn.k.shape[1]

    def with_packed_decoder(self, batch: PackedDecoderBatch, row: int) -> ContinuousMimiState:
        return ContinuousMimiState(
            encoder=self.encoder,
            decoder=None,
            downsample=self.downsample,
            upsample=None,
            encoder_transformer=self.encoder_transformer,
            decoder_transformer=None,
            packed_decoder=(batch, row),
        )


class PocketMimiDecodeGraph:
    """Replay one steady-state decode batch without retaining request-owned state."""

    def __init__(
        self,
        decode_core: Callable[
            [Tensor, ConvTranspose1dState, ProjectedTransformerState, SEANetState],
            tuple[Tensor, ConvTranspose1dState, ProjectedTransformerState, SEANetState],
        ],
        latents: Tensor,
        tree: DecoderTree,
        pool: tuple[int, int] | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.latents = latents.clone()
        self.layout = DecoderCacheLayout(tree)
        floats, seq_lens = decoder_state_tensors(tree)
        self.floats, self.seq_lens = self.layout.pack(floats, seq_lens)

        def run() -> tuple[Tensor, Tensor]:
            upsample, decoder_transformer, decoder = self.layout.unpack(self.floats, self.seq_lens)
            waveform, out_upsample, out_transformer, out_decoder = decode_core(
                self.latents, upsample, decoder_transformer, decoder
            )
            out_floats, out_seq_lens = decoder_state_tensors((out_upsample, out_transformer, out_decoder))
            return DecoderCacheLayout.pack([waveform, *out_floats], out_seq_lens)

        self.stream = stream or torch.cuda.Stream(device=latents.device)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=self.stream):
            self.output_floats, self.output_seq_lens = run()
        self.waveform_samples = FRAME_SAMPLES

    def __call__(
        self,
        latents: Tensor,
        states: list[ContinuousMimiState],
    ) -> tuple[Tensor, PackedDecoderBatch]:
        rows = latents.shape[0]
        self.latents[:rows].copy_(latents.to(dtype=self.latents.dtype))
        self.layout.copy_rows(states, self.floats, self.seq_lens)
        self.graph.replay()
        packed_floats = self.output_floats[:rows].clone()
        packed_seq_lens = self.output_seq_lens[:rows].clone()
        waveforms = packed_floats[:, : self.waveform_samples].view(rows, 1, self.waveform_samples)
        return (
            waveforms,
            PackedDecoderBatch(self.layout, packed_floats[:, self.waveform_samples :], packed_seq_lens),
        )


class PocketMimi(nn.Module):
    """The checkpoint's 32-dimensional, 24 kHz continuous codec.

    State updates return new containers and tensors: sharing a state between
    speculative appends cannot mutate the accepted conversation history.
    """

    def __init__(
        self,
        *,
        use_cuda_graph: bool = False,
        max_rows: int = GRAPH_BATCH_SIZES[-1],
    ) -> None:
        super().__init__()
        self.use_cuda_graph = use_cuda_graph
        self.graph_batch_sizes = graph_batch_sizes(max_rows)
        self.decode_graphs: dict[int, PocketMimiDecodeGraph] = {}
        self.encoder = SEANetEncoder()
        self.encoder_transformer = ProjectedTransformer()
        self.downsample = ConvDownsample1d()
        self.quantizer = DummyQuantizer()
        self.upsample = ConvTrUpsample1d()
        self.decoder_transformer = ProjectedTransformer()
        self.decoder = SEANetDecoder()

    def configure_precision(self) -> PocketMimi:
        """Run the encoder half in BF16 (matching training) and the waveform decoder half in FP32."""
        self.encoder.to(dtype=torch.bfloat16)
        self.encoder_transformer.to(dtype=torch.bfloat16)
        self.downsample.to(dtype=torch.bfloat16)
        self.quantizer.to(dtype=torch.float32)
        self.upsample.to(dtype=torch.float32)
        self.decoder_transformer.to(dtype=torch.float32)
        self.decoder.to(dtype=torch.float32)
        return self

    def new_state(self, batch_size: int) -> ContinuousMimiState:
        enc_param = next(self.encoder.parameters())
        dec_param = self.quantizer.output_proj.weight
        return ContinuousMimiState(
            encoder=self.encoder.get_initial_state(),
            decoder=self.decoder.get_initial_state(),
            downsample=self.downsample.get_initial_state(),
            upsample=self.upsample.get_initial_state(),
            encoder_transformer=self.encoder_transformer.get_initial_state(enc_param.new_empty(batch_size, 512, 0)),
            decoder_transformer=self.decoder_transformer.get_initial_state(dec_param.new_empty(batch_size, 512, 0)),
        )

    def encode_batch(
        self,
        waveforms: list[Tensor],
        states: list[ContinuousMimiState],
    ) -> tuple[list[Tensor], list[ContinuousMimiState]]:
        """Encode independent requests together, without padding audio."""
        return self.run_batch(self.encode, waveforms, states)

    def decode_batch(
        self,
        latents: list[Tensor],
        states: list[ContinuousMimiState],
    ) -> tuple[list[Tensor], list[ContinuousMimiState]]:
        """Decode independent requests together, retaining per-request positions."""
        steady_window = self.decoder_transformer.transformer.layers[0].self_attn.context - 1
        groups = defaultdict(list)
        for index, (value, state) in enumerate(zip(latents, states, strict=True)):
            groups[(value.shape, state.decoder_cached_frames)].append(index)
        outputs: dict[int, Tensor] = {}
        updated: dict[int, ContinuousMimiState] = {}
        dtype = self.quantizer.output_proj.weight.dtype
        for (shape, cached_frames), indices in groups.items():
            steady = (
                self.use_cuda_graph
                and latents[0].is_cuda
                and shape == (1, LATENT_DIM, 1)
                and cached_frames == steady_window
            )
            if steady:
                batch_latents = torch.cat([latents[index] for index in indices]).to(dtype=dtype)
                previous = [states[index] for index in indices]
                batch_size = graph_batch_size(len(indices))
                if batch_size not in self.decode_graphs:
                    first = next(iter(self.decode_graphs.values()), None)
                    padding = batch_size - len(indices)
                    padded_states = previous + previous[-1:] * padding
                    template: DecoderTree = map_mimi_tensors(
                        lambda *vals: torch.cat(vals),
                        *((s.upsample, s.decoder_transformer, s.decoder) for s in padded_states),
                    )
                    self.decode_graphs[batch_size] = PocketMimiDecodeGraph(
                        partial(steady_decode, self),
                        torch.cat([batch_latents, batch_latents[-1:].expand(padding, -1, -1)]),
                        template,
                        first and first.graph.pool(),
                        first and first.stream,
                    )
                with torch.profiler.record_function("duplexio.mimi_decode_graph"):
                    waveforms, batch_cache = self.decode_graphs[batch_size](batch_latents, previous)
                for row, index in enumerate(indices):
                    outputs[index] = waveforms[row : row + 1]
                    updated[index] = states[index].with_packed_decoder(batch_cache, row)
            else:
                with torch.profiler.record_function("duplexio.mimi_cache_pack"):
                    state = map_mimi_tensors(lambda *values: torch.cat(values), *(states[index] for index in indices))
                with torch.profiler.record_function("duplexio.mimi_compute"):
                    batch, state = self.decode(torch.cat([latents[index] for index in indices]), state)
                with torch.profiler.record_function("duplexio.mimi_cache_split"):
                    for row, index in enumerate(indices):
                        outputs[index] = batch[row : row + 1]
                        updated[index] = map_mimi_tensors(lambda value: value[row : row + 1], state)
        return [outputs[index] for index in range(len(latents))], [updated[index] for index in range(len(latents))]

    def run_batch(
        self,
        operation: Callable[[Tensor, ContinuousMimiState], tuple[Tensor, ContinuousMimiState]],
        inputs: list[Tensor],
        states: list[ContinuousMimiState],
    ) -> tuple[list[Tensor], list[ContinuousMimiState]]:
        groups = defaultdict(list)
        for index, (value, state) in enumerate(zip(inputs, states, strict=True)):
            key = (
                value.shape,
                state.encoder_transformer.transformer.layers[0].self_attn.k.shape[1],
                state.decoder_cached_frames,
            )
            groups[key].append(index)
        outputs = {}
        updated = {}
        for indices in groups.values():
            # A request alone at its cache length already has batch dimension one.
            if len(indices) == 1:
                (index,) = indices
                outputs[index], updated[index] = operation(inputs[index], states[index])
                continue
            with torch.profiler.record_function("duplexio.mimi_cache_pack"):
                state = map_mimi_tensors(lambda *values: torch.cat(values), *(states[index] for index in indices))
            with torch.profiler.record_function("duplexio.mimi_compute"):
                batch, state = operation(torch.cat([inputs[index] for index in indices]), state)
            with torch.profiler.record_function("duplexio.mimi_cache_split"):
                for row, index in enumerate(indices):
                    outputs[index] = batch[row : row + 1]
                    updated[index] = map_mimi_tensors(lambda value: value[row : row + 1], state)
        return [outputs[index] for index in range(len(inputs))], [updated[index] for index in range(len(inputs))]

    def encode(
        self,
        waveform: Tensor,
        state: ContinuousMimiState,
    ) -> tuple[Tensor, ContinuousMimiState]:
        """Consume (batch, 1, frames * 1920); return (batch, 32, frames)."""
        dtype = next(self.encoder.parameters()).dtype
        with torch.autocast(waveform.device.type, enabled=False):
            hidden, encoder = self.encoder.step(waveform.to(dtype=dtype), state.encoder)
            (hidden,), transformer = self.encoder_transformer.step(
                hidden,
                state.encoder_transformer,
            )
            latent, downsample = self.downsample.step(hidden, state.downsample)
        return latent, ContinuousMimiState(
            encoder=encoder,
            decoder=state._decoder,
            downsample=downsample,
            upsample=state._upsample,
            encoder_transformer=transformer,
            decoder_transformer=state._decoder_transformer,
            packed_decoder=state._packed_decoder,
        )

    def _decode_core(
        self,
        latent: Tensor,
        upsample: ConvTranspose1dState,
        decoder_transformer: ProjectedTransformerState,
        decoder: SEANetState,
    ) -> tuple[Tensor, ConvTranspose1dState, ProjectedTransformerState, SEANetState]:
        dtype = self.quantizer.output_proj.weight.dtype
        with torch.autocast(latent.device.type, enabled=False):
            hidden = self.quantizer(latent.to(dtype=dtype))
            hidden, upsample = self.upsample.step(hidden, upsample)
            (hidden,), transformer = self.decoder_transformer.step(hidden, decoder_transformer)
            waveform, decoder = self.decoder.step(hidden, decoder)
        return waveform, upsample, transformer, decoder

    def decode(
        self,
        latent: Tensor,
        state: ContinuousMimiState,
    ) -> tuple[Tensor, ContinuousMimiState]:
        """Consume (batch, 32, frames); return (batch, 1, frames * 1920)."""
        waveform, upsample, transformer, decoder = self._decode_core(
            latent, state.upsample, state.decoder_transformer, state.decoder
        )
        return waveform, ContinuousMimiState(
            encoder=state.encoder,
            decoder=decoder,
            downsample=state.downsample,
            upsample=upsample,
            encoder_transformer=state.encoder_transformer,
            decoder_transformer=transformer,
        )

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        """Compile and capture every steady decode batch size before serving starts."""
        if not self.use_cuda_graph or self.decode_graphs:
            return
        param = self.quantizer.output_proj.weight
        if not param.is_cuda:
            return
        streams = self.graph_batch_sizes[-1]
        steady_window = self.decoder_transformer.transformer.layers[0].self_attn.context - 1
        states = [self.new_state(1) for _ in range(streams)]
        silent = [param.new_zeros(1, LATENT_DIM, 1) for _ in range(streams)]
        self.use_cuda_graph = False
        try:
            while states[0].decoder_cached_frames < steady_window:
                _, states = self.decode_batch(silent, states)
        finally:
            self.use_cuda_graph = True
        for size in self.graph_batch_sizes:
            _, states[:size] = self.decode_batch(silent[:size], states[:size])
        assert set(self.decode_graphs) == set(self.graph_batch_sizes)


steady_decode = torch.compile(PocketMimi._decode_core, fullgraph=True)
