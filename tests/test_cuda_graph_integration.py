from unittest.mock import Mock

import pytest
import torch
from test_kv_cache import tiny_config

from mini_infer.attention.context import (
    StaticPagedDecodeContext,
)
from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.forward_batch import ForwardMode
from mini_infer.kv_cache import (
    KVCacheAllocator,
    PagedKVCache,
    ReqToTokenPool,
    TokenToKVPool,
)
from mini_infer.model_runner import ModelRunner
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request, RequestStatus


@torch.inference_mode()
def test_model_runner_cuda_graph_dispatch():

    torch.manual_seed(42)

    config = tiny_config()

    model = Qwen3ForCausalLM(config).eval()

    capacity = 32

    allocator = KVCacheAllocator(capacity)

    request_pool = ReqToTokenPool()

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=capacity,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    params = SamplingParams(
        temperature=0,
        max_new_tokens=8,
        ignore_eos=True,
    )

    requests = []

    for i, ids in enumerate([
        [1, 2, 3, 4],
        [5, 6, 7],
    ]):

        cache = PagedKVCache(
            request_id=i,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        model(
            torch.tensor([ids[:-1]]),
            kv_cache=cache,
        )

        req = Request(
            request_id=i,
            prompt_ids=ids[:-1],
            sampling_params=params,
            max_new_tokens=8,
            output_ids=[ids[-1]],
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        req.advance_prefill(len(ids) - 1)

        requests.append(req)

    # Simulate the graph execution path on CPU.
    graph_backend = ReferencePagedAttentionBackend()

    def fake_graph_run(
        input_ids,
        positions,
        write_slots,
        metadata,
        max_kv_len,
    ):

        graph_backend.prepare(metadata)

        context = StaticPagedDecodeContext(
            memory_pool=memory_pool,
            backend=graph_backend,
            write_slots=write_slots,
        )

        return model(
            input_ids,
            positions=positions,
            paged_context=context,
            last_token_only=True,
        )

    graph_manager = Mock()

    graph_manager.memory_pool = memory_pool

    # Only batch size 2 supports graph execution.
    graph_manager.can_run.side_effect = (
        lambda batch_size, max_kv_len:
        batch_size == 2
    )

    graph_manager.run.side_effect = fake_graph_run

    runner = ModelRunner(
        model,
        "cpu",
        set(),
        paged_backend=ReferencePagedAttentionBackend(),
        cuda_graph_manager=graph_manager,
    )

    # Two graph executions followed by eager fallback.
    for active_requests in [
        requests,
        requests,
        requests[:1],
    ]:

        expected_tokens = []

        for req in active_requests:

            ids = req.prompt_ids + req.output_ids

            logits = model(
                torch.tensor([ids]),
                last_token_only=True,
            )

            expected_tokens.append(
                logits.argmax(dim=-1).item()
            )

        runner.run(
            active_requests,
            ForwardMode.DECODE,
        )

        assert [
            req.output_ids[-1]
            for req in active_requests
        ] == expected_tokens

        # Verify that logical cache lengths and
        # physical slot mappings remain consistent.
        for req in requests:

            expected_len = (
                req.prompt_len
                + len(req.output_ids)
                - 1
            )

            for layer_id in range(
                config.num_hidden_layers
            ):

                assert (
                    req.kv_cache.get_seq_length(
                        layer_id
                    )
                    == expected_len
                )

            assert (
                request_pool.get_seq_length(
                    req.request_id
                )
                == expected_len
            )

    assert graph_manager.run.call_count == 2

    assert runner.forward_count == 3
    assert runner.cuda_graph_forward_count == 2
    assert runner.eager_forward_count == 1

    assert allocator.available_size == capacity - 10

    for req in requests:
        req.kv_cache.release()

    assert allocator.available_size == capacity
    assert request_pool.mapping == {}


@pytest.mark.cuda
@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_engine_cuda_graph():

    pytest.importorskip("flashinfer")

    def run_engine(enable_cuda_graph: bool):

        engine = Engine(
            EngineConfig(
                model_name="Qwen/Qwen3-0.6B",
                device="cuda",
                dtype=torch.bfloat16,

                max_seq_len=128,
                max_running_requests=3,

                enable_kv_cache=True,
                kv_cache_type="paged",
                kv_cache_capacity=512,

                attention_backend="flashinfer",
                prefill_backend="flashinfer",

                enable_prefix_cache=False,
                enable_mixed_batch=False,
                max_num_batched_tokens=None,

                enable_cuda_graph=enable_cuda_graph,
                cuda_graph_batch_sizes=(1, 2),
            )
        )

        prompts = [
            "The capital of France is",
            "Python is a programming language",
            "The largest ocean on Earth is",
        ]

        output_lengths = [2, 4, 6]

        requests = []

        for prompt, output_len in zip(
            prompts,
            output_lengths,
            strict=True,
        ):

            req = engine.add_request(
                prompt,
                SamplingParams(
                    temperature=0,
                    max_new_tokens=output_len,
                    ignore_eos=True,
                ),
            )

            requests.append(req)

        # Execute continuous batching.
        for _ in range(16):

            if not engine.has_pending_requests():
                break

            engine.step()

        assert not engine.has_pending_requests()

        # Verify outputs.
        assert [
            len(req.output_ids)
            for req in requests
        ] == output_lengths

        # Verify memory reclamation.
        assert engine.allocator.available_size == 512

        assert engine.request_pool.mapping == {}

        runner = engine.model_runner

        assert runner.forward_count == (
            runner.cuda_graph_forward_count
            + runner.eager_forward_count
        )

        if enable_cuda_graph:

            manager = engine.cuda_graph_manager

            assert manager.captured_batch_sizes == (
                1, 2
            )

            # B=2 twice, B=1 twice.
            assert runner.cuda_graph_forward_count == 4

            # B=3 must use eager execution.
            assert runner.decode_forward_count == 5

        else:

            assert runner.cuda_graph_forward_count == 0

        outputs = [
            req.output_ids.copy()
            for req in requests
        ]

        return outputs

    expected = run_engine(
        enable_cuda_graph=False
    )

    actual = run_engine(
        enable_cuda_graph=True
    )

    assert actual == expected