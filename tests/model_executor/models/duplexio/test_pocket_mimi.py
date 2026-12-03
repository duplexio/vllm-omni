"""Long-lived codec state must retain only its declared attention window."""

import pytest
import torch

from vllm_omni.model_executor.models.duplexio.pocket_mimi import (
    PocketMimi,
    StreamingMultiheadAttention,
)


@torch.inference_mode()
def test_attention_cache_is_bounded_by_its_window() -> None:
    attention = StreamingMultiheadAttention(32, 4, context=7).eval()
    state = attention.get_initial_state(2, torch.device("cpu"), torch.float32)
    for _ in range(10):
        _, state = attention.step(torch.randn(2, 3, 32), state)
        assert state.k.shape[1] <= 6
        assert state.v.shape == state.k.shape
    assert state.seq_len.tolist() == [30, 30]


@torch.inference_mode()
def test_configure_precision_splits_bf16_encoder_and_fp32_decoder() -> None:
    codec = PocketMimi().configure_precision().eval()
    state = codec.new_state(1)
    assert state.encoder_transformer.transformer.layers[0].self_attn.k.dtype == torch.bfloat16
    assert state.decoder_transformer.transformer.layers[0].self_attn.k.dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        latent, state = codec.encode(torch.randn(1, 1, 1920, dtype=torch.float32), state)
        waveform, state = codec.decode(latent, state)
    assert latent.dtype == torch.bfloat16
    assert waveform.dtype == torch.float32
    assert state.encoder_transformer.transformer.layers[0].self_attn.k.dtype == torch.bfloat16
    assert state.decoder_transformer.transformer.layers[0].self_attn.k.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA codec")
@pytest.mark.parametrize("operation", ["encode", "decode"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_cuda_graph", [False, True])
@torch.inference_mode()
@torch.backends.cudnn.flags(allow_tf32=False)
def test_request_batching_preserves_different_ages_and_forks(operation, dtype, use_cuda_graph):
    if use_cuda_graph and operation == "encode":
        pytest.skip("only steady-state decode captures CUDA graphs")
    torch.manual_seed(82)
    codec = PocketMimi(use_cuda_graph=use_cuda_graph, max_rows=4).to(device="cuda", dtype=dtype).eval()
    if use_cuda_graph:
        codec.capture_graphs()
        assert set(codec.decode_graphs) == {1, 2, 4}
    forward = getattr(codec, operation)
    batch_forward = getattr(codec, operation + "_batch")
    channels, samples = (1, 1920) if operation == "encode" else (32, 1)
    states = []
    for age in (0, 2, 17, 23):
        state = codec.new_state(1)
        if age:
            _, state = forward(torch.randn(1, channels, samples * age, device="cuda", dtype=dtype) * 0.1, state)
        states.append(state)
    for order in ([3, 0, 2, 1], [1, 3, 2], [2, 3]):
        inputs = [torch.randn(1, channels, samples, device="cuda", dtype=dtype) * 0.1 for _ in order]
        previous = [states[index] for index in order]
        expected = [forward(value, state)[0] for value, state in zip(inputs, previous, strict=True)]
        actual, updated = batch_forward(inputs, previous)
        for index, value, reference, state in zip(order, actual, expected, updated, strict=True):
            torch.testing.assert_close(
                value,
                reference,
                atol=0.005 if dtype == torch.bfloat16 else 1e-5,
                rtol=0.04 if dtype == torch.bfloat16 else 1e-3,
            )
            states[index] = state
        # A speculative batch must not change the accepted states it read.
        replay, _ = batch_forward(inputs, previous)
        for first, second in zip(actual, replay, strict=True):
            torch.testing.assert_close(first, second, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA codec")
@torch.inference_mode()
@torch.backends.cudnn.flags(allow_tf32=False)
def test_combined_prefix_preserves_continuous_codec_state() -> None:
    torch.manual_seed(44)
    codec = PocketMimi().cuda().eval()
    speaker = torch.randn(1, 1, 3 * 1920, device="cuda")
    silence = torch.zeros(1, 1, 11 * 1920, device="cuda")
    bulk, bulk_state = codec.encode(torch.cat((speaker, silence), dim=-1), codec.new_state(1))
    serial_state = codec.new_state(1)
    outputs = []
    for chunk in (speaker, *silence.split(1920, dim=-1)):
        output, serial_state = codec.encode(chunk, serial_state)
        outputs.append(output)
    torch.testing.assert_close(bulk, torch.cat(outputs, dim=-1), atol=1e-4, rtol=1e-3)
    for chunk in (speaker[..., :1920], silence[..., :1920]):
        actual, bulk_state = codec.encode(chunk, bulk_state)
        expected, serial_state = codec.encode(chunk, serial_state)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)
