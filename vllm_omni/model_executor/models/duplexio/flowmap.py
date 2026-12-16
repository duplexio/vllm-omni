# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) Kyutai, all rights reserved.
# See PocketTTSLicense.txt in this directory.
"""Batched inference for DuplexIO's Pocket-TTS FlowMap checkpoints."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PocketRMSNorm(nn.Module):
    """Pocket's time-embedding norm: sample variance, not mean square, in FP32."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))

    def forward(self, hidden: Tensor) -> Tensor:
        value = hidden.float()
        variance = value.var(dim=-1, keepdim=True) + 1e-5
        return (value * torch.rsqrt(variance) * self.alpha.float()).to(hidden.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(10_000.0) * torch.arange(128, dtype=torch.float32) / 128),
            persistent=False,
        )
        self.input_projection = nn.Linear(256, dim)
        self.output_projection = nn.Linear(dim, dim)
        self.norm = PocketRMSNorm(dim)

    def forward(self, time: Tensor) -> Tensor:
        angles = time.unsqueeze(-1) * self.frequencies
        embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        return self.norm(self.output_projection(F.silu(self.input_projection(embedding))))


class AdaLNResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.adaln_projection = nn.Linear(dim, 3 * dim)

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        shift, scale, gate = self.adaln_projection(F.silu(conditioning)).chunk(3, dim=-1)
        residual = self.norm(hidden) * (1 + scale) + shift
        return hidden + gate * self.linear2(F.silu(self.linear1(residual)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, output_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(dim, output_dim)
        self.adaln_projection = nn.Linear(dim, 2 * dim)

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        shift, scale = self.adaln_projection(F.silu(conditioning)).chunk(2, dim=-1)
        return self.linear(self.norm(hidden) * (1 + scale) + shift)


class FlowMap(nn.Module):
    """A one-to-few-step flow map from noise to the agent's next audio latent, with FP32 parameters.

    Rows are independent conversations. The caller supplies standard-normal
    noise per row; linear layers follow the ambient autocast.
    """

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        num_res_blocks: int,
        *,
        inference_steps: int = 1,
        prev_latent_window: int = 0,
        prev_latent_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.inference_steps = inference_steps
        self.prev_latent_window = prev_latent_window
        self.prev_latent_hidden_dim = prev_latent_hidden_dim
        self.input_projection = nn.Linear(in_channels, model_channels)
        self.start_time_embedding = TimestepEmbedder(model_channels)
        self.target_time_embedding = TimestepEmbedder(model_channels)
        self.conditioning_embedding = nn.Linear(cond_channels, model_channels)
        prev_in = in_channels * prev_latent_window
        if prev_latent_window <= 0:
            self.prev_latent_embedding: nn.Module | None = None
        elif prev_latent_hidden_dim > 0:
            self.prev_latent_embedding = nn.Sequential(
                nn.Linear(prev_in, prev_latent_hidden_dim),
                nn.SiLU(),
                nn.Linear(prev_latent_hidden_dim, model_channels),
            )
        else:
            self.prev_latent_embedding = nn.Linear(prev_in, model_channels)
        self.blocks = nn.ModuleList([AdaLNResBlock(model_channels) for _ in range(num_res_blocks)])
        self.final_layer = FinalLayer(model_channels, in_channels)
        # vLLM constructs the backbone under a BF16 default; FlowMap parameters
        # and integration stay FP32, and its linears follow the ambient autocast.
        self.float()

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        s: Tensor,
        t: Tensor,
        prev_latent: Tensor | None = None,
    ) -> Tensor:
        modulation = (self.start_time_embedding(s) + self.target_time_embedding(t)) / 2 + self.conditioning_embedding(
            cond
        )
        if self.prev_latent_embedding is not None:
            assert prev_latent is not None, "prev_latent is required when prev_latent_window > 0"
            modulation = modulation + self.prev_latent_embedding(prev_latent)
        hidden = self.input_projection(x)
        for block in self.blocks:
            hidden = block(hidden, modulation)
        return self.final_layer(hidden, modulation)

    def sample(
        self,
        conditioning: Tensor,
        noise: Tensor,
        temperature: Tensor,
        prev_latent: Tensor | None = None,
    ) -> Tensor:
        """Integrate from noise (time zero) to a normalized latent (time one).

        ``temperature`` holds one value per row: the variance of its noise.
        """
        prev = (
            prev_latent.to(device=conditioning.device, dtype=conditioning.dtype)
            if prev_latent is not None
            else None
        )
        current = temperature.sqrt().unsqueeze(-1) * noise
        for step in range(self.inference_steps):
            s = conditioning.new_full(conditioning.shape[:-1], step / self.inference_steps)
            t = conditioning.new_full(conditioning.shape[:-1], (step + 1) / self.inference_steps)
            current = current + self(current, conditioning, s, t, prev) / self.inference_steps
        return current
