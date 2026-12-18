from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from test_kv_cache import tiny_config

import mini_infer.cuda_graph_runner as graph_module
from mini_infer.attention.context import (
    StaticPagedDecodeContext,
)
from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
)
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.cuda_graph_runner import (
    CUDAGraphManager,
    CUDAGraphRunner,
)
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)
from mini_infer.models.qwen3 import (
    Qwen3ForCausalLM,
)


@pytest.mark.cuda
@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_cuda_graph_model_forward():

    pytest.importorskip("flashinfer")

    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.bfloat16

    batch_size = 2
    max_seq_len = 256
    capacity = 1024

    config = replace(
        tiny_config(),
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2048,
    )

    model = Qwen3ForCausalLM(config).to(
        device=device,
        dtype=dtype,
    ).eval()

    def make_pool():

        return TokenToKVPool(
            num_layers=config.num_hidden_layers,
            capacity=capacity,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=dtype,
            device=device,
        )

    # 1. Two independent memory pools.
    graph_pool = make_pool()
    eager_pool = make_pool()

    graph_pool.keys.normal_()
    graph_pool.values.normal_()

    eager_backend = FlashInferAttentionBackend(
        config=config,
        device=device,
        dtype=dtype,
    )

    runner = CUDAGraphRunner(
        model=model,
        memory_pool=graph_pool,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
    )

    def make_inputs(
        token_ids,
        histories,
        slots,
    ):

        slot_lists = [
            history + [slot]
            for history, slot in zip(
                histories,
                slots,
                strict=True,
            )
        ]

        metadata = (
            PagedAttentionMetadata.from_slot_lists(
                slot_lists,
                device=device,
            )
        )

        input_ids = torch.tensor(
            [[token_id] for token_id in token_ids],
            dtype=torch.long,
            device=device,
        )

        positions = torch.tensor(
            [[len(history)] for history in histories],
            dtype=torch.long,
            device=device,
        )

        write_slots = torch.tensor(
            slots,
            dtype=torch.long,
            device=device,
        )

        return (
            input_ids,
            positions,
            write_slots,
            metadata,
        )

    # 2. Capture using dedicated write slots.
    # Capture at the maximum supported KV length.
    capture_inputs = make_inputs(
        token_ids=[1, 2],
        histories=[
            list(range(255)),
            list(range(256, 511)),
        ],
        slots=[1022, 1023],
    )

    runner.capture(*capture_inputs)

    # Copy the pool after capture warmup.
    # Both pools now have identical initial contents.
    eager_pool.keys.copy_(graph_pool.keys)
    eager_pool.values.copy_(graph_pool.values)

    # 3. Replay workloads.
    workloads = [
        (
            [3, 4],
            [
                list(range(1, 256)),
                list(range(257, 512)),
            ],
            [800, 801],
        ),
        (
            [5, 6],
            [
                [5, 7, 9],
                [6, 8],
            ],
            [802, 803],
        ),
        (
            [7, 8],
            [
                list(range(100, 355)),
                list(range(100, 200)),
            ],
            [804, 805],
        ),
    ]

    output_ptr = runner.static_logits.data_ptr()

    for token_ids, histories, slots in workloads:

        inputs = make_inputs(
            token_ids,
            histories,
            slots,
        )

        (
            input_ids,
            positions,
            write_slots,
            metadata,
        ) = inputs

        # 4. Eager reference.
        eager_backend.prepare(metadata)

        eager_context = StaticPagedDecodeContext(
            memory_pool=eager_pool,
            backend=eager_backend,
            write_slots=write_slots,
        )

        expected = model(
            input_ids,
            positions=positions,
            paged_context=eager_context,
            last_token_only=True,
        )

        # 5. CUDA Graph replay.
        actual = runner.replay(*inputs)

        torch.cuda.synchronize()

        # 6. Verify model output.
        assert actual.shape == expected.shape

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-2,
            rtol=2e-2,
        )

        # 7. Verify the physical KV memory pool.
        torch.testing.assert_close(
            graph_pool.keys,
            eager_pool.keys,
            atol=2e-2,
            rtol=2e-2,
        )

        torch.testing.assert_close(
            graph_pool.values,
            eager_pool.values,
            atol=2e-2,
            rtol=2e-2,
        )

        # 8. Output must remain at the same address.
        assert actual.data_ptr() == output_ptr

        print(
            "Model replay passed:",
            [len(h) + 1 for h in histories],
            "write slots:",
            slots,
        )
    
def test_cuda_graph_manager(monkeypatch):

    # Exercise bucket selection on CPU, including the two timing barriers.
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    fake_runner = Mock()

    factory = Mock(return_value=fake_runner)

    monkeypatch.setattr(
        graph_module,
        "CUDAGraphRunner",
        factory,
    )

    manager = CUDAGraphManager(
        model=Mock(),
        memory_pool=Mock(),
        max_seq_len=128,
        batch_sizes=(1, 2, 4),
    )

    assert manager.captured_batch_sizes == ()

    assert manager.can_run(1, 128)
    assert manager.can_run(2, 64)
    assert manager.can_run(4, 32)

    assert not manager.can_run(3, 64)
    assert not manager.can_run(4, 129)
    assert not manager.can_run(0, 64)

    input_ids = torch.zeros(
        (2, 1),
        dtype=torch.long,
    )

    positions = torch.zeros_like(input_ids)

    write_slots = torch.tensor([10, 20])

    metadata = Mock()

    for _ in range(3):

        manager.run(
            input_ids,
            positions,
            write_slots,
            metadata,
            max_kv_len=64,
        )

    # The graph runner is created only once.
    assert factory.call_count == 1
    assert sync.call_count == 2
    assert set(manager.capture_setup_ms) == {2}

    # The graph is captured only once.
    assert fake_runner.capture.call_count == 1

    # All three executions replay the same graph.
    assert fake_runner.replay.call_count == 3

    assert manager.captured_batch_sizes == (2,)
