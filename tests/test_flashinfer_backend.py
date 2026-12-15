import pytest
import torch
from dataclasses import replace

from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
    PackedPrefillMetadata,
)
from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)
from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
    FlashInferPackedPrefillBackend,
)
from mini_infer.kv_cache import TokenToKVPool

from mini_infer.attention.packed_reference import (
    ReferencePackedPrefillAttentionBackend,
)
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams

from test_kv_cache import tiny_config


@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_flashinfer_matches_reference():

    pytest.importorskip("flashinfer")

    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.bfloat16

    config = replace(
        tiny_config(),
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2048,
    )

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=32,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=device,
    )

    # Populate KV memory pool.
    for layer_id in range(config.num_hidden_layers):
        k, v = memory_pool.get_paged_kv(layer_id)

        k.normal_()
        v.normal_()

    slot_lists = [
        [3, 7, 2, 11, 9],
        [5, 8],
        [10, 4, 13, 6],
    ]

    metadata = PagedAttentionMetadata.from_slot_lists(
        slot_lists,
        device=device,
    )

    reference = ReferencePagedAttentionBackend()

    backend = FlashInferAttentionBackend(
        config=config,
        dtype=dtype,
        device=device,
    )

    reference.prepare(metadata)
    backend.prepare(metadata)

    for layer_id in range(config.num_hidden_layers):

        q = torch.randn(
            3, config.num_attention_heads, 1, config.head_dim,
            dtype=dtype,
            device=device,
        )

        expected = reference.forward(
            q, memory_pool, layer_id
        )

        actual = backend.forward(
            q, memory_pool, layer_id
        )

        assert actual.shape == expected.shape

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-2,
            rtol=2e-2,
        )


@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_flashinfer_packed_prefill_matches_reference():

    pytest.importorskip("flashinfer")

    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.bfloat16

    config = replace(
        tiny_config(),
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2048,
    )

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=32,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=device,
    )

    for layer_id in range(config.num_hidden_layers):

        k, v = memory_pool.get_paged_kv(layer_id)

        k.normal_()
        v.normal_()

    # Three requests with different lengths.
    slot_lists = [
        [3, 7, 2, 11, 9],
        [5, 8],
        [10, 4, 13, 6],
    ]

    metadata = PackedPrefillMetadata.from_slot_lists(
        slot_lists,
        device=device,
    )

    reference = ReferencePackedPrefillAttentionBackend()

    backend = FlashInferPackedPrefillBackend(
        config=config,
        device=device,
        dtype=dtype,
    )

    reference.prepare(metadata)
    backend.prepare(metadata)

    num_tokens = sum(
        len(slots) for slots in slot_lists
    )

    for layer_id in range(config.num_hidden_layers):

        q = torch.randn(
            1,
            config.num_attention_heads,
            num_tokens,
            config.head_dim,
            dtype=dtype,
            device=device,
        )

        expected = reference.forward(
            q, memory_pool, layer_id
        )

        actual = backend.forward(
            q, memory_pool, layer_id
        )

        assert actual.shape == expected.shape

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-2,
            rtol=2e-2,
        )


@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
def test_flashinfer_prefill_decode_lifecycle():

    pytest.importorskip("flashinfer")

    engine = Engine(
        EngineConfig(
            device="cuda",
            dtype=torch.bfloat16,
            enable_kv_cache=True,
            kv_cache_type="paged",
            kv_cache_capacity=4096,
            max_running_requests=4,
            enable_padded_decode=True,
            attention_backend="flashinfer",
            prefill_backend="flashinfer",
        )
    )

    prompts = [
        "The capital of France is",
        "The largest ocean in the world is",
        "Explain how an operating system manages memory.",
    ]

    output_lens = [8, 16, 32]

    requests = [
        engine.add_request(
            prompt,
            SamplingParams(
                temperature=0,
                max_new_tokens=output_len,
                ignore_eos=True,
            ),
        )
        for prompt, output_len in zip(
            prompts, output_lens
        )
    ]

    # All requests should be prefetched in one
    # packed prefill model forward.
    engine.step()

    assert engine.model_runner.forward_count == 1

    for req in requests:
        assert len(req.output_ids) == 1

        for layer_id in range(
            engine.model.config.num_hidden_layers
        ):
            assert req.kv_cache.get_seq_length(
                layer_id
            ) == req.prompt_len

    # Complete all requests.
    finished = []

    while engine.has_pending_requests():
        finished.extend(engine.step())

    assert len(finished) == len(requests)

    for req, output_len in zip(requests, output_lens):
        assert len(req.output_ids) == output_len
        assert req.kv_cache is None

    # Verify that there are no KV cache leaks.
    assert (
        engine.allocator.available_size
        == engine.config.kv_cache_capacity
    )

    assert engine.request_pool.mapping == {}