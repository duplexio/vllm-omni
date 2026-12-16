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
