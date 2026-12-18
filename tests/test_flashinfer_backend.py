from dataclasses import replace

import pytest
import torch
from test_kv_cache import tiny_config

from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
    FlashInferPackedPrefillBackend,
)
from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
    PagedAttentionMetadata,
)
from mini_infer.attention.packed_reference import (
    ReferencePackedPrefillAttentionBackend,
)
from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.kv_cache import TokenToKVPool
from mini_infer.sampling import SamplingParams


@pytest.mark.cuda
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


@pytest.mark.cuda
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


@pytest.mark.cuda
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


@pytest.mark.cuda
@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_flashinfer_cuda_graph():

    pytest.importorskip("flashinfer")

    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.bfloat16

    batch_size = 3
    max_seq_len = 512
    capacity = 2048

    config = replace(
        tiny_config(),
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2048,
    )

    # 1. Prepare shared KV memory pool.
    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=capacity,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=device,
    )

    for layer_id in range(config.num_hidden_layers):

        k, v = memory_pool.get_paged_kv(layer_id)

        k.normal_()
        v.normal_()

    # 2. Create two independent backends.
    eager_backend = FlashInferAttentionBackend(
        config=config,
        device=device,
        dtype=dtype,
    )

    graph_backend = FlashInferAttentionBackend(
        config=config,
        device=device,
        dtype=dtype,
        use_cuda_graph=True,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
    )

    # 3. Prepare capture metadata.
    # Use the maximum supported sequence length.
    capture_slots = [
        list(range(
            i * max_seq_len,
            (i + 1) * max_seq_len,
        ))
        for i in range(batch_size)
    ]

    metadata = PagedAttentionMetadata.from_slot_lists(
        capture_slots,
        device=device,
    )

    graph_backend.prepare(metadata)

    # 4. Allocate persistent query buffers.
    # Separate queries for each model layer.
    static_q = torch.randn(
        config.num_hidden_layers,
        batch_size,
        config.num_attention_heads,
        1,
        config.head_dim,
        dtype=dtype,
        device=device,
    )

    def graph_forward():

        return tuple(
            graph_backend.forward(
                static_q[layer_id],
                memory_pool,
                layer_id,
            )
            for layer_id in range(
                config.num_hidden_layers
            )
        )

    # 5. Warmup on a side stream.
    stream = torch.cuda.Stream()

    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        for _ in range(3):
            graph_forward()

    torch.cuda.current_stream().wait_stream(stream)

    # 6. Capture once.
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        static_outputs = graph_forward()

    metadata_buffers = [
        graph_backend.kv_indptr_buffer,
        graph_backend.kv_indices_buffer,
        graph_backend.kv_last_page_len_buffer,
    ]

    metadata_ptrs = [
        buf.data_ptr()
        for buf in metadata_buffers
    ]

    query_ptr = static_q.data_ptr()

    output_ptrs = [
        out.data_ptr()
        for out in static_outputs
    ]

    # 7. Different replay workloads.
    workloads = [

        # Same lengths, different physical slots.
        [
            [
                (slot + 257) % capacity
                for slot in slots
            ]
            for slots in capture_slots
        ],

        # Shorter, variable-length sequences.
        [
            list(range(1, 35, 2)),
            list(range(500, 628)),
            [700, 701, 702],
        ],

        # Sequences grow again, with shared prefixes.
        [
            list(range(2, 513)),
            list(range(2, 259)),
            list(range(1000, 1512)),
        ],

        # New short requests replace old requests.
        [
            [31, 72, 101],
            [719],
            [6, 8, 10, 12, 14, 16, 18],
        ],
    ]

    for slot_lists in workloads:

        metadata = (
            PagedAttentionMetadata.from_slot_lists(
                slot_lists,
                device=device,
            )
        )

        new_q = torch.randn_like(static_q)

        # 8. Compute eager reference.
        eager_backend.prepare(metadata)

        expected = [
            eager_backend.forward(
                new_q[layer_id],
                memory_pool,
                layer_id,
            )
            for layer_id in range(
                config.num_hidden_layers
            )
        ]

        # 9. Update buffers and re-plan.
        static_q.copy_(new_q)

        graph_backend.prepare(metadata)

        # 10. Replay the SAME graph.
        graph.replay()

        torch.cuda.synchronize()

        # 11. Verify output correctness.
        for actual, reference in zip(
            static_outputs,
            expected,
        ):
            torch.testing.assert_close(
                actual,
                reference,
                atol=2e-2,
                rtol=2e-2,
            )

        # 12. Verify updated metadata contents.
        torch.testing.assert_close(
            graph_backend.kv_indptr_buffer,
            metadata.kv_indptr,
        )

        torch.testing.assert_close(
            graph_backend.kv_indices_buffer[
                :metadata.num_page_indices
            ],
            metadata.kv_indices,
        )

        torch.testing.assert_close(
            graph_backend.kv_last_page_len_buffer,
            metadata.kv_last_page_len,
        )

        # 13. Verify stable GPU memory addresses.
        assert static_q.data_ptr() == query_ptr

        assert [
            buf.data_ptr()
            for buf in metadata_buffers
        ] == metadata_ptrs

        assert [
            out.data_ptr()
            for out in static_outputs
        ] == output_ptrs

        print(
            "Replay passed:",
            [len(slots) for slots in slot_lists],
        )