"""Packed position embedding preserves numerical results and graph output ownership."""

from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.models.duplexio.test_bulk_prefill import model_fixture, request_state
from vllm_omni.model_executor.models.duplexio.flowmap import FlowMap
from vllm_omni.model_executor.models.duplexio.frame_layout import AGENT, TOOL_CALL
from vllm_omni.model_executor.models.duplexio.frame_plan import Embed
from vllm_omni.model_executor.models.duplexio.modeling_duplexio import CUDAGraphRunner
from vllm_omni.model_executor.models.duplexio.pocket_mimi import LATENT_DIM


def live_frames(size: int, device: str) -> torch.Tensor:
    """One live frame per request: a user token, an agent query, a tool token, then the frame's audio."""
    rows = []
    for request in range(size):
        rows += [
            (Embed.TOKEN, 3 + request, 1, 0, 0),
            (Embed.CELL, AGENT, 0, 0, 0),
            (Embed.TOKEN, 9, TOOL_CALL, 0, 0),
            (Embed.USER_AUDIO, 0, 0, request + 1, 0),
            (Embed.AGENT_AUDIO, 0, 0, 0, request + 1),
        ]
    return torch.tensor(rows, dtype=torch.long, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_frame_embedding_graph_matches_independent_requests_and_weight_refresh() -> None:
    model = model_fixture().cuda()
    model.vllm_config.model_config.dtype = torch.bfloat16
    model.project_positions = torch.compile(model.project_positions, fullgraph=True, dynamic=True)
    for size in (1, 3, 15):
        packed = live_frames(size, "cuda")
        user = torch.randn(size + 1, 8, device="cuda")
        agent = torch.randn(size + 1, LATENT_DIM, device="cuda")
        user[0] = agent[0] = 0
        references = []
        for request in range(size):
            single = packed[5 * request : 5 * request + 5].clone()
            single[3, 3] = single[4, 4] = 1
            sources = (user[[0, request + 1]], agent[[0, request + 1]])
            references.append(model.project_positions(single, *sources)[0])
        inputs = (packed, user, agent)
        graph = CUDAGraphRunner(model.project_positions, inputs)
        (actual,) = graph(inputs)
        torch.testing.assert_close(actual, torch.cat(references), rtol=0.02, atol=0.02)
        saved = actual.clone()
        packed[:, 1] = torch.where(packed[:, 0] == Embed.TOKEN, 21, packed[:, 1])
        user.mul_(2)
        model.user_audio_input_adapter.output_proj.weight.mul_(0.75)
        (refreshed,) = graph(inputs)
        (eager,) = model.project_positions(*inputs)
        torch.testing.assert_close(refreshed, eager, rtol=0, atol=0)
        torch.testing.assert_close(actual, saved, rtol=0, atol=0)


def graph_model():
    model = model_fixture()
    model.full_cudagraph_enabled = True
    model.cfg_branches = 1
    model.prev_latent_window = 0
    model.frame_input_graphs = {}
    model.sampling_graphs = {}
    model.vllm_config.additional_config = {}
    model.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=2)
    model.vllm_config.model_config.enforce_eager = True
    model.text_config.hidden_size = 11
    model.agent_suppressed_token_ids = model.user_suppressed_token_ids = model.tool_suppressed_token_ids = torch.tensor(
        [2]
    )
    model.init_text_sampling(32, 2)
    model.lm_head = torch.nn.Linear(11, 32)
    model.logits_processor = lambda head, hidden: head(hidden)
    model.agent_emit_head = torch.nn.Linear(11, 1)
    model.tool_call_emit_head = torch.nn.Linear(11, 1)
    model.user_emit_head = torch.nn.Linear(11, 1)
    model.audio_sampler = FlowMap(LATENT_DIM, 32, 11, 2)
    model.audio_codec.capture_graphs = lambda: None
    return model


@torch.inference_mode()
def test_undeclared_sampling_policy_does_not_capture_during_a_request() -> None:
    model = graph_model()
    state = request_state(model)
    state.sampling = model.resolve_sampling({"agent": {"content": {"temperature": 0.6, "top_k": 7}}})
    info = {"duplexio_working_state": state, "duplex": {"duplexio_prefix_only": False}}
    result = model.sample_frames(torch.randn(5, 11), [(0, 5)], [info], [True])
    assert result.text.support_ids.shape == (1, 2, 7)
    assert not model.sampling_graphs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_startup_graphs_survive_variable_prompts_and_policy_changes() -> None:
    model = graph_model().cuda()
    model.capture_frame_graphs()
    assert set(model.sampling_graphs) == {(1, 20, 20), (2, 20, 20)}
    state = request_state(model)
    infos = [{"duplexio_working_state": state, "duplex": {"duplexio_prefix_only": False}}]
    with torch.compiler.set_stance("fail_on_recompile"):
        for size in (1, 2, 1):
            inputs = (
                live_frames(size, "cuda"),
                torch.randn(size + 1, 8, device="cuda"),
                torch.randn(size + 1, LATENT_DIM, device="cuda"),
            )
            (expected,) = model.project_positions(*inputs)
            (actual,) = model.frame_input_graphs[5 * size](inputs)
            torch.testing.assert_close(actual, expected)
            result = model.sample_frames(actual, [(5 * i, 5 * i + 5) for i in range(size)], infos * size, [True] * size)
            assert result.text.support_ids.shape == (size, 2, 20)
            # A voice prompt has no live user rows and an independent number of agent rows.
            model.project_positions(
                torch.zeros(45, 5, device="cuda", dtype=torch.long),
                inputs[1][:1],
                torch.zeros(7, LATENT_DIM, device="cuda"),
            )
            torch.testing.assert_close(actual, expected)
