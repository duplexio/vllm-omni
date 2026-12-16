# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Invariants for previous-latent conditioning in DuplexIO's FlowMap head."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.models.duplexio.flowmap import FlowMap


def test_prev_latent_zero_init_matches_baseline_bitwise() -> None:
    """With zeroed prev_latent_embedding, FlowMap is bitwise identical to use_prev_latent=False."""
    torch.manual_seed(0)
    base = FlowMap(32, 128, 256, 2, inference_steps=8, use_prev_latent=False)
    with_prev = FlowMap(32, 128, 256, 2, inference_steps=8, use_prev_latent=True)
    with_prev.load_state_dict(base.state_dict(), strict=False)
    assert with_prev.prev_latent_embedding is not None
    torch.nn.init.zeros_(with_prev.prev_latent_embedding.weight)
    torch.nn.init.zeros_(with_prev.prev_latent_embedding.bias)

    cond = torch.randn(4, 256)
    noise = torch.randn(4, 32)
    temp = torch.full((4,), 0.8)
    prev = torch.randn(4, 32)

    out_base = base.sample(cond, noise, temp)
    out_prev = with_prev.sample(cond, noise, temp, prev_latent=prev)
    assert torch.equal(out_base, out_prev)


def test_prev_latent_conditioning_requires_input_and_modulates_sample() -> None:
    """Non-zero prev_latent_embedding modulates FlowMap sampling and fails fast if prev_latent is omitted."""
    torch.manual_seed(7)
    flow = FlowMap(32, 128, 256, 2, inference_steps=4, use_prev_latent=True)
    cond = torch.randn(3, 256)
    noise = torch.randn(3, 32)
    temp = torch.full((3,), 0.8)
    prev_a = torch.randn(3, 32)
    prev_b = torch.zeros(3, 32)

    with pytest.raises(AssertionError, match="prev_latent is required"):
        flow.sample(cond, noise, temp)

    out_a = flow.sample(cond, noise, temp, prev_latent=prev_a)
    out_b = flow.sample(cond, noise, temp, prev_latent=prev_b)
    assert (out_a - out_b).abs().max().item() > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_prev_latent_flowmap_compiles_fullgraph_on_gpu() -> None:
    """FlowMap with prev_latent compiles fullgraph on CUDA and matches eager output."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    flow = FlowMap(32, 128, 256, 2, inference_steps=8, use_prev_latent=True).to(device).eval()
    compiled = torch.compile(flow.sample, fullgraph=True, dynamic=True)

    cond = torch.randn(2, 256, device=device)
    noise = torch.randn(2, 32, device=device)
    temp = torch.full((2,), 0.8, device=device)
    prev = torch.randn(2, 32, device=device)

    eager_out = flow.sample(cond, noise, temp, prev_latent=prev)
    compiled_out = compiled(cond, noise, temp, prev_latent=prev)
    torch.testing.assert_close(compiled_out, eager_out, atol=1e-4, rtol=1e-4)
