# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Invariants for live batched classifier-free guidance (CFG) in DuplexIO serving."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.models.duplexio.flat_plan import (
    Cursor,
    Embed,
    FrameKind,
    FramePlanner,
    append_frames,
)
from vllm_omni.model_executor.models.duplexio.frame_layout import (
    AGENT,
    FRAME_POSITIONS,
    NUM_GDN_STREAMS,
    TOOL_CALL,
    USER,
)
from vllm_omni.model_executor.models.duplexio.kv_reclamation import DuplexIOKVLayout
from vllm_omni.model_executor.models.duplexio.sampling_config import (
    SamplingConfig,
    cfg_branches_from_additional_config,
)
from vllm_omni.model_executor.models.duplexio.stream_gdn import gdn_cache_shapes
from vllm_omni.model_executor.models.duplexio.text_sampling import rescaled_guidance_batched


def test_frame_planner_cfg_branches_preserve_frame_parity_and_isolation() -> None:
    """Branches 0 (cond), 1 (text_free), and 2 (voiceless) emit identical frame counts with exact masking."""
    opening = append_frames(prompt_rows=7, system_token_ids=(10, 11, 12), tool_token_ids=(), opening=True)
    live_tokens = {USER: 42, AGENT: 99, TOOL_CALL: 77}

    c0, c1, c2 = Cursor(), Cursor(), Cursor()
    p0 = FramePlanner(c0, audio_window_frames=16, max_persistent_keys=1024)
    p1 = FramePlanner(c1, audio_window_frames=16, max_persistent_keys=1024, hide_agent_text=True)
    p2 = FramePlanner(
        c2, audio_window_frames=16, max_persistent_keys=1024, hide_agent_text=True, skip_voice_prompt=True
    )

    for frame in opening:
        args = (frame, live_tokens) if frame.kind == FrameKind.LIVE else (frame,)
        pos0, pos1, pos2 = p0.plan(*args), p1.plan(*args), p2.plan(*args)
        assert len(pos0) == len(pos1) == len(pos2) == FRAME_POSITIONS

        if frame.kind == FrameKind.LIVE:
            # Branch 0 commits AGENT token 99; branches 1 & 2 leave AGENT as invisible CELL query.
            assert pos0[1].embed == Embed.TOKEN and pos0[1].value == 99 and pos0[1].write >= 0 and pos0[1].gdn_real
            for hidden_pos in (pos1[1], pos2[1]):
                assert hidden_pos.embed == Embed.CELL
                assert hidden_pos.value == AGENT
                assert hidden_pos.write == -1
                assert not hidden_pos.gdn_real
                assert hidden_pos.own_key
            # USER & TOOL_CALL remain visible on all branches.
            assert pos0[0].value == pos1[0].value == pos2[0].value == 42
            assert pos0[2].value == pos1[2].value == pos2[2].value == 77

    # Voiceless branch skipped all 7 voice-prompt rows and did not advance its persistent keys or clock for them.
    assert c0.row == c1.row == 7 + 3 + 1
    assert c2.row == 3 + 1
    assert c0.persistent_keys == 7 + 3 + 3  # 7 prompt + 3 system + 3 live tokens
    assert c1.persistent_keys == 7 + 3 + 2  # AGENT token hidden
    assert c2.persistent_keys == 3 + 2  # prompt & AGENT token hidden

    # RUBATO parity (duplexio.decode.Decoder.live_row): agent-only live tokens still advance text_pos on hidden branches.
    agent_only = append_frames(prompt_rows=0, system_token_ids=(), tool_token_ids=(), opening=False)[0]
    p0.plan(agent_only, {AGENT: 123})
    p1.plan(agent_only, {AGENT: 123})
    p2.plan(agent_only, {AGENT: 123})
    assert c0.text_pos == c1.text_pos == c2.text_pos == 3 + 2


def test_kv_layout_and_gdn_shapes_scale_with_cfg_branches() -> None:
    """KV block reservation and GDN cache slots scale strictly by cfg_branches with disjoint branch indexing."""
    base_layout = DuplexIOKVLayout(block_size=16, audio_window_frames=64, max_model_len=1024, cfg_branches=1)
    for k in (1, 2, 3):
        layout = DuplexIOKVLayout(block_size=16, audio_window_frames=64, max_model_len=1024, cfg_branches=k)
        assert layout.branch_blocks == base_layout.branch_blocks
        assert layout.max_blocks == k * base_layout.branch_blocks

        # Verify block-table reshape maps request r, branch b -> row r * k + b cleanly without overlap.
        num_reqs = 2
        tables = torch.arange(num_reqs * layout.max_blocks, dtype=torch.int32).view(num_reqs, layout.max_blocks)
        by_branch = tables[:, : k * layout.branch_blocks].reshape(-1, layout.branch_blocks)
        for r in range(num_reqs):
            for b in range(k):
                expected = tables[r, b * layout.branch_blocks : (b + 1) * layout.branch_blocks]
                assert torch.equal(by_branch[r * k + b], expected)

    base_conv, base_rec = gdn_cache_shapes(1, 4, 8, 64, 64, 4, cfg_branches=1)
    for k in (2, 3):
        conv, rec = gdn_cache_shapes(1, 4, 8, 64, 64, 4, cfg_branches=k)
        # Depending on is_conv_state_dim_first(), either axis 0 or axis 1 holds the time taps (3 * NUM_GDN_STREAMS * k).
        assert sorted(conv) == sorted((base_conv[0] * k, base_conv[1])) or sorted(conv) == sorted(
            (base_conv[0], base_conv[1] * k)
        )
        assert rec == (base_rec[0] * k, base_rec[1], base_rec[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cfg_branches_gdn_state_isolation_on_gpu() -> None:
    """In-place branch slicing of GDN conv/recurrent caches keeps branches strictly isolated on GPU."""
    from vllm_omni.model_executor.models.duplexio.stream_gdn import flat_gdn, gdn_gates

    device = torch.device("cuda")
    torch.manual_seed(123)
    k_branches = 3
    h, hv, kd, vd = 2, 4, 32, 32
    conv_dim = 2 * h * kd + hv * vd
    tokens = FRAME_POSITIONS
    conv_cols = 3 * NUM_GDN_STREAMS
    rec_heads = NUM_GDN_STREAMS * hv

    conv_state = torch.zeros(1, conv_dim, conv_cols * k_branches, dtype=torch.bfloat16, device=device)
    rec_state = torch.zeros(1, rec_heads * k_branches, kd, vd, dtype=torch.float32, device=device)
    weight = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device)
    a_log = torch.zeros(hv, dtype=torch.float32, device=device)
    dt_bias = torch.ones(hv, dtype=torch.float32, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    gdn_pos = torch.tensor([[0, 1], [0, 1], [0, 0], [1, 1], [2, 1]], dtype=torch.int32, device=device)
    reqs = torch.tensor([[0, tokens, 0, 1]], dtype=torch.int32, device=device)

    x_shared = torch.randn(tokens, conv_dim, dtype=torch.bfloat16, device=device)
    a = torch.randn(tokens, hv, dtype=torch.bfloat16, device=device)
    b = torch.randn(tokens, hv, dtype=torch.bfloat16, device=device)
    g, beta = gdn_gates(a, b, a_log, dt_bias)

    # Branch 0 receives a perturbed token on position 1 (AGENT); branches 1 and 2 receive identical inputs.
    x_b0 = x_shared.clone()
    x_b0[1] += 5.0
    xs = [x_b0, x_shared.clone(), x_shared.clone()]
    outs = []
    for br in range(k_branches):
        out = flat_gdn(
            xs[br],
            weight,
            g,
            beta,
            conv_state[:, :, br * conv_cols : (br + 1) * conv_cols],
            rec_state[:, br * rec_heads : (br + 1) * rec_heads],
            slots,
            gdn_pos,
            reqs,
            1,
            key_heads=h,
            key_dim=kd,
            value_dim=vd,
        )
        outs.append(out)

    # Branch 1 and branch 2 must be bitwise identical and strictly isolated from branch 0's perturbation.
    assert torch.equal(outs[1], outs[2])
    assert not torch.allclose(outs[0], outs[1])
    assert torch.equal(
        conv_state[:, :, conv_cols : 2 * conv_cols],
        conv_state[:, :, 2 * conv_cols : 3 * conv_cols],
    )
    assert torch.equal(
        rec_state[:, rec_heads : 2 * rec_heads],
        rec_state[:, 2 * rec_heads : 3 * rec_heads],
    )


def test_rescaled_guidance_batched_matches_reference_and_identity() -> None:
    """Batched rescaled guidance matches scalar duplexio.decode math and is exact identity at guidance=1.0."""
    torch.manual_seed(0)
    cond = torch.randn(4, 1024)
    text_free = torch.randn(4, 1024)
    voiceless = torch.randn(4, 1024)

    # Exact identity when guidance=1.0 and rescale=0.0.
    base = voiceless + 1.0 * (text_free - voiceless)
    guided = base + 1.0 * (cond - text_free)
    out_id = rescaled_guidance_batched(guided, cond, torch.zeros(4))
    assert torch.allclose(out_id, cond, atol=1e-6)

    # Parity with scalar Lin et al. 2023 rescale across mixed per-row rescale factors.
    guided_15 = (voiceless + 1.5 * (text_free - voiceless)) + 1.5 * (cond - text_free)
    rescales = torch.tensor([0.0, 0.3, 0.7, 1.0])
    batched = rescaled_guidance_batched(guided_15, cond, rescales)
    for i, r in enumerate(rescales.tolist()):
        ratio = cond[i].std(dim=-1, keepdim=True) / guided_15[i].std(dim=-1, keepdim=True).clamp_min(1e-6)
        ref = r * guided_15[i] * ratio + (1.0 - r) * guided_15[i]
        assert torch.allclose(batched[i], ref, atol=1e-5)


def test_cfg_config_validation() -> None:
    assert cfg_branches_from_additional_config(None) == 1
    assert cfg_branches_from_additional_config({"duplexio_cfg_branches": 2}) == 2
    assert cfg_branches_from_additional_config({"duplexio_cfg_branches": 3}) == 3
    with pytest.raises(ValueError, match="duplexio_cfg_branches"):
        cfg_branches_from_additional_config({"duplexio_cfg_branches": 4})

    cfg = SamplingConfig.model_validate(
        {"audio": {"text_guidance": 1.5, "voice_guidance": 1.5, "guidance_rescale": 0.7}}
    )
    assert cfg.audio.text_guidance == 1.5
    assert cfg.audio.voice_guidance == 1.5
    assert cfg.audio.guidance_rescale == 0.7
