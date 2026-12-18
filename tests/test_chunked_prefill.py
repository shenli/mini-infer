from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_kv_cache import tiny_config

from mini_infer.attention.packed_reference import (
    ReferencePackedPrefillAttentionBackend,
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
from mini_infer.scheduler import Scheduler
from mini_infer.scheduler.prefill import (
    PrefillChunk,
    plan_prefill_chunks,
)
from mini_infer.scheduler.request import Request, RequestStatus


class CheckingAttentionBackend:

    def __init__(self, backend, reference):

        self.backend = backend
        self.reference = reference

    def prepare(self, metadata):

        self.metadata = metadata

        self.backend.prepare(metadata)
        self.reference.prepare(metadata)

    def forward(
        self,
        q,
        memory_pool,
        layer_id,
    ):

        # Both backends read the same Q and KV pool.
        expected = self.reference.forward(
            q,
            memory_pool,
            layer_id,
        )

        actual = self.backend.forward(
            q,
            memory_pool,
            layer_id,
        )

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-2,
            rtol=2e-2,
        )

        return actual

def assert_model_logits_close(
    actual,
    expected,
    backend_type,
    atol,
    rtol,
):

    assert actual.shape == expected.shape

    if backend_type != "flashinfer":

        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        )

        return

    actual = actual.float()
    expected = expected.float()

    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()

    diff = actual - expected

    # Relative RMS error per request.
    rmse = diff.square().mean(dim=-1).sqrt()

    reference_rms = (
        expected.square()
        .mean(dim=-1)
        .sqrt()
        .clamp_min(1e-6)
    )

    normalized_rmse = rmse / reference_rms

    # Maximum error relative to logit scale.
    max_abs_error = diff.abs().amax(dim=-1)

    reference_scale = (
        expected.abs()
        .amax(dim=-1)
        .clamp_min(1e-6)
    )

    normalized_max_error = (
        max_abs_error / reference_scale
    )

    assert normalized_rmse.max().item() < 0.02

    assert normalized_max_error.max().item() < 0.02

    # Greedy sampling consistency for this workload.
    assert torch.equal(
        actual.argmax(dim=-1),
        expected.argmax(dim=-1),
    )

class FakeTokenizer:

    def __call__(self, prompts, padding=False):

        return SimpleNamespace(
            input_ids=[
                [int(x) for x in prompt.split()]
                for prompt in prompts
            ]
        )

def make_chunked_engine(enable_prefix_cache=True):

    torch.manual_seed(42)

    config = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        max_running_requests=2,
        max_num_batched_tokens=4,
        max_seq_len=32,
        enable_kv_cache=True,
        kv_cache_type="paged",
        kv_cache_capacity=64,
        enable_prefix_cache=enable_prefix_cache,
        enable_padded_decode=True,
        attention_backend="paged_reference",
        prefill_backend="packed_reference",
    )

    engine = Engine.__new__(Engine)

    engine.config = config
    engine.model = Qwen3ForCausalLM(
        tiny_config()
    ).eval()

    engine.tokenizer = FakeTokenizer()
    engine.eos_token_ids = set()
    engine.cuda_graph_manager = None
    engine._init_kv_pool()
    engine._init_scheduler()

    return engine


def make_request(
    request_id,
    prompt_len,
    cursor=0,
):
    req = Request(
        request_id=request_id,
        prompt_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(
            temperature=0,
            max_new_tokens=8,
        ),
        max_new_tokens=8,
    )

    req.prefill_cursor = cursor

    return req


def test_prefill_progress():
    req = make_request(0, 1024)

    assert req.prefill_cursor == 0
    assert req.remaining_prefill_tokens == 1024
    assert not req.prefill_complete

    req.advance_prefill(768)

    assert req.prefill_cursor == 768
    assert req.remaining_prefill_tokens == 256

    req.advance_prefill(256)

    assert req.prefill_complete
    assert req.remaining_prefill_tokens == 0


def test_prefill_invalid_progress():
    req = make_request(0, 1024)

    with pytest.raises(ValueError):
        req.advance_prefill(1025)

    with pytest.raises(ValueError):
        req.advance_prefill(-1)


def test_single_request_chunk():
    req = make_request(0, 1024)

    chunks = plan_prefill_chunks(
        [req],
        token_budget=256,
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.request is req
    assert chunk.start == 0
    assert chunk.end == 256
    assert chunk.num_tokens == 256
    assert chunk.token_ids == list(range(256))
    assert not chunk.is_last

    # Planning must not change request state.
    assert req.prefill_cursor == 0


def test_multiple_requests_budget():
    req_a = make_request(0, 512, cursor=384)
    req_b = make_request(1, 1024, cursor=768)
    req_c = make_request(2, 2048)

    chunks = plan_prefill_chunks(
        [req_a, req_b, req_c],
        token_budget=512,
    )

    assert len(chunks) == 3

    assert [
        chunk.num_tokens
        for chunk in chunks
    ] == [128, 256, 128]

    assert [
        chunk.is_last
        for chunk in chunks
    ] == [True, True, False]

    assert sum(
        chunk.num_tokens
        for chunk in chunks
    ) == 512

    assert req_a.prefill_cursor == 384
    assert req_b.prefill_cursor == 768
    assert req_c.prefill_cursor == 0


def test_prefill_with_cached_prefix():
    req = make_request(
        0,
        prompt_len=1024,
        cursor=960,
    )

    chunks = plan_prefill_chunks(
        [req],
        token_budget=256,
    )

    assert len(chunks) == 1
    assert chunks[0].start == 960
    assert chunks[0].end == 1024
    assert chunks[0].num_tokens == 64
    assert chunks[0].is_last


def test_zero_budget():
    req = make_request(0, 1024)

    assert plan_prefill_chunks(
        [req],
        token_budget=0,
    ) == []


def test_skip_completed_prefill():
    req_a = make_request(
        0,
        prompt_len=512,
        cursor=512,
    )

    req_b = make_request(1, 1024)

    chunks = plan_prefill_chunks(
        [req_a, req_b],
        token_budget=256,
    )

    assert len(chunks) == 1
    assert chunks[0].request is req_b
    assert chunks[0].num_tokens == 256



@torch.inference_mode()
def test_chunked_prefill_runner():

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

    def create_request(request_id, ids):

        cache = PagedKVCache(
            request_id=request_id,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        return Request(
            request_id=request_id,
            prompt_ids=ids,
            sampling_params=SamplingParams(
                temperature=0,
                max_new_tokens=3,
                ignore_eos=True,
            ),
            max_new_tokens=3,
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

    req_a = create_request(
        0,
        [1, 2, 3, 4, 5, 6],
    )

    req_b = create_request(
        1,
        [7, 8, 9],
    )

    # Reference: independent full forward.

    expected_a = model(
        torch.tensor([req_a.prompt_ids]),
        last_token_only=True,
    )

    expected_b = model(
        torch.tensor([req_b.prompt_ids]),
        last_token_only=True,
    )

    runner = ModelRunner(
        model,
        "cpu",
        set(),
        packed_prefill_backend=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    # First iteration:
    # A: partial prefill
    # B: final prefill

    runner.run_prefill_chunks([
        PrefillChunk(req_a, 0, 2),
        PrefillChunk(req_b, 0, 3),
    ])

    assert req_a.prefill_cursor == 2
    assert req_b.prefill_cursor == 3

    assert not req_a.prefill_complete
    assert req_b.prefill_complete

    # A must not sample.
    assert req_a.output_ids == []

    # B must sample.
    assert len(req_b.output_ids) == 1

    assert req_b.output_ids[0] == (
        expected_b[:, -1, :]
        .argmax(dim=-1)
        .item()
    )

    assert req_a.kv_cache.get_seq_length() == 2
    assert req_b.kv_cache.get_seq_length() == 3

    assert allocator.available_size == capacity - 5

    # Second iteration: A's next chunk.

    runner.run_prefill_chunks([
        PrefillChunk(req_a, 2, 4),
    ])

    assert req_a.prefill_cursor == 4
    assert not req_a.prefill_complete
    assert req_a.output_ids == []

    assert req_a.kv_cache.get_seq_length() == 4

    # Third iteration: A's final chunk.

    runner.run_prefill_chunks([
        PrefillChunk(req_a, 4, 6),
    ])

    assert req_a.prefill_cursor == 6
    assert req_a.prefill_complete

    assert len(req_a.output_ids) == 1

    assert req_a.output_ids[0] == (
        expected_a[:, -1, :]
        .argmax(dim=-1)
        .item()
    )

    # Verify all layers.

    for layer_id in range(config.num_hidden_layers):

        assert (
            req_a.kv_cache.get_seq_length(layer_id)
            == 6
        )

        assert (
            req_b.kv_cache.get_seq_length(layer_id)
            == 3
        )

    assert allocator.available_size == capacity - 9

    req_a.kv_cache.release()
    req_b.kv_cache.release()

    assert allocator.available_size == capacity
    assert request_pool.mapping == {}


def test_chunked_prefill_scheduling():

    scheduler = Scheduler(
        max_running_requests=2,
        max_num_batched_tokens=4,
    )

    req_a = make_request(0, prompt_len=6)
    req_b = make_request(1, prompt_len=4)

    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    # Iteration 1: admit both requests.

    batch = scheduler.schedule()

    assert batch.admitted_requests == [
        req_a,
        req_b,
    ]

    assert batch.prefill_requests == [
        req_a,
        req_b,
    ]

    assert batch.decode_requests == []

    chunks = scheduler.plan_prefill(batch)

    assert len(chunks) == 1

    assert chunks[0].request is req_a
    assert chunks[0].start == 0
    assert chunks[0].end == 4

    # Simulate successful model execution.
    req_a.advance_prefill(4)

    # Iteration 2:
    # Finish A's prefill and start B's prefill.

    batch = scheduler.schedule()

    assert batch.admitted_requests == []
    assert batch.decode_requests == []

    assert batch.prefill_requests == [
        req_a,
        req_b,
    ]

    chunks = scheduler.plan_prefill(batch)

    assert len(chunks) == 2

    assert chunks[0].request is req_a
    assert chunks[0].start == 4
    assert chunks[0].end == 6
    assert chunks[0].is_last

    assert chunks[1].request is req_b
    assert chunks[1].start == 0
    assert chunks[1].end == 2
    assert not chunks[1].is_last

    req_a.advance_prefill(2)
    req_a.append_token(10, set())

    req_b.advance_prefill(2)

    # Iteration 3:
    # A is decoding while B is still prefilling.

    batch = scheduler.schedule()

    assert batch.admitted_requests == []
    assert batch.decode_requests == [req_a]
    assert batch.prefill_requests == [req_b]

    chunks = scheduler.plan_prefill(batch)

    assert len(chunks) == 1

    assert chunks[0].request is req_b
    assert chunks[0].start == 2
    assert chunks[0].end == 4
    assert chunks[0].is_last

    req_b.advance_prefill(2)
    req_b.append_token(10, set())

    # Iteration 4:
    # Both requests are decoding.

    batch = scheduler.schedule()

    assert batch.admitted_requests == []
    assert batch.prefill_requests == []

    assert batch.decode_requests == [
        req_a,
        req_b,
    ]

    assert scheduler.plan_prefill(batch) == []





def test_scheduler_chunked_prefill():

    scheduler = Scheduler(
        max_running_requests=4,
        max_num_batched_tokens=256,
    )

    req = make_request(0, 600)

    scheduler.add_request(req)

    # Iteration 1.
    batch = scheduler.schedule()

    assert batch.admitted_requests == [req]
    assert batch.prefill_requests == [req]
    assert batch.decode_requests == []

    chunks = scheduler.plan_prefill(batch)

    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == 256
    assert not chunks[0].is_last

    # Simulate successful model execution.
    req.advance_prefill(chunks[0].num_tokens)

    # Iteration 2.
    batch = scheduler.schedule()

    assert batch.admitted_requests == []
    assert batch.prefill_requests == [req]
    assert batch.decode_requests == []

    chunks = scheduler.plan_prefill(batch)

    assert chunks[0].start == 256
    assert chunks[0].end == 512

    req.advance_prefill(chunks[0].num_tokens)

    # Iteration 3.
    batch = scheduler.schedule()

    chunks = scheduler.plan_prefill(batch)

    assert chunks[0].start == 512
    assert chunks[0].end == 600
    assert chunks[0].is_last

    req.advance_prefill(chunks[0].num_tokens)
    req.append_token(10, set())

    # Iteration 4: switch to decode.
    batch = scheduler.schedule()

    assert batch.admitted_requests == []
    assert batch.prefill_requests == []
    assert batch.decode_requests == [req]

def test_scheduler_decode_priority():

    scheduler = Scheduler(
        max_running_requests=2,
        max_num_batched_tokens=256,
    )

    req_a = make_request(0, 32)

    scheduler.add_request(req_a)
    scheduler.schedule()

    # A has completed prefill.
    req_a.advance_prefill(32)
    req_a.append_token(10, set())

    req_b = make_request(1, 1024)

    scheduler.add_request(req_b)

    batch = scheduler.schedule()

    assert batch.admitted_requests == [req_b]
    assert batch.decode_requests == [req_a]
    assert batch.prefill_requests == [req_b]

    # Simulate attaching a cached prefix.
    req_b.prefill_cursor = 128

    chunks = scheduler.plan_prefill(batch)

    assert len(chunks) == 1
    assert chunks[0].request is req_b
    assert chunks[0].num_tokens == 255
    assert chunks[0].start == 128
    assert chunks[0].end == 383

    # Total budget includes both decode and prefill.
    assert (
        len(batch.decode_requests)
        + sum(c.num_tokens for c in chunks)
        == 256
    )

    # Planning must not change the cursor.
    assert req_b.prefill_cursor == 128

def test_chunked_scheduler_cache_capacity():

    scheduler = Scheduler(
        max_running_requests=4,
        max_cache_tokens=128,
        max_num_batched_tokens=32,
    )

    req_a = make_request(0, 64)
    req_b = make_request(1, 64)

    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    batch = scheduler.schedule()

    # Each request reserves 64 + 8 tokens.
    # Both requests cannot fit into capacity 128.

    assert batch.admitted_requests == [req_a]
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    assert scheduler.reserved_tokens == 72

    chunks = scheduler.plan_prefill(batch)

    assert chunks[0].num_tokens == 32

def test_scheduler_invalid_token_budget():

    with pytest.raises(ValueError):

        Scheduler(
            max_running_requests=8,
            max_num_batched_tokens=4,
        )

def test_engine_chunked_prefill():

    engine = make_chunked_engine()

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    req_a = engine.add_request(
        "1 2 3 4 5 6",
        params,
    )

    req_b = engine.add_request(
        "7 8 9",
        params,
    )

    # Iteration 1:
    # A computes 4 tokens.
    # B has no remaining budget.

    engine.step()

    assert req_a.prefill_cursor == 4
    assert req_b.prefill_cursor == 0

    assert req_a.output_ids == []
    assert req_b.output_ids == []

    cache_a = req_a.kv_cache
    cache_b = req_b.kv_cache

    # Iteration 2:
    # A computes 2 tokens and samples.
    # B computes 2 tokens.

    engine.step()

    assert req_a.prefill_complete
    assert req_a.prefill_cursor == 6

    assert len(req_a.output_ids) == 1

    assert req_b.prefill_cursor == 2
    assert req_b.output_ids == []

    # Ensure caches were not recreated.
    assert req_a.kv_cache is cache_a
    assert req_b.kv_cache is cache_b

    # Iteration 3:
    # A decodes one token.
    # B finishes prefill and samples.

    engine.step()

    assert len(req_a.output_ids) == 2

    assert req_b.prefill_complete
    assert len(req_b.output_ids) == 1

    # Finish all requests.
    for _ in range(10):

        if not engine.has_pending_requests():
            break

        engine.step()

    assert not engine.has_pending_requests()

    assert len(req_a.output_ids) == 3
    assert len(req_b.output_ids) == 3

    assert req_a.kv_cache is None
    assert req_b.kv_cache is None

    assert engine.request_pool.mapping == {}

    assert engine.model_runner.prefill_token_count == 9

    assert (
        engine.kv_cache_manager.cached_size
        + engine.kv_cache_manager.available_size
        == 64
    )

def test_chunked_prefill_with_prefix_cache():

    engine = make_chunked_engine(
        enable_prefix_cache=True
    )

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    prompt = "1 2 3 4 5 6"

    # First request computes the whole prompt.
    req_a = engine.add_request(prompt, params)

    for _ in range(10):

        if not engine.has_pending_requests():
            break

        engine.step()

    assert not engine.has_pending_requests()

    assert (
        engine.model_runner.prefill_token_count
        == 6
    )

    # Second request reuses the cached prefix.
    req_b = engine.add_request(prompt, params)

    engine.step()

    # Five tokens are reused, one is computed.
    assert req_b.prefill_cursor == 6
    assert req_b.prefill_complete

    assert len(req_b.output_ids) == 1

    assert (
        engine.model_runner.prefill_token_count
        == 7
    )

    for _ in range(10):

        if not engine.has_pending_requests():
            break

        engine.step()

    assert not engine.has_pending_requests()

    assert req_a.output_ids == req_b.output_ids

    assert engine.request_pool.mapping == {}

    manager = engine.kv_cache_manager

    assert (
        manager.cached_size
        + manager.available_size
        == 64
    )

    assert (
        manager.evictable_size
        == manager.cached_size
    )


@pytest.mark.parametrize(
    "backend_type",
    [
        "reference",

        pytest.param(
            "reference_cuda",
            marks=[pytest.mark.integration, pytest.mark.cuda],
        ),

        pytest.param(
            "flashinfer",
            marks=[pytest.mark.integration, pytest.mark.cuda],
        ),
    ],
)
@torch.inference_mode()
def test_chunked_prefill_logits(backend_type):

    torch.manual_seed(42)

    config = tiny_config()

    if backend_type in ("reference_cuda", "flashinfer"):

        if not torch.cuda.is_available():
            pytest.skip("CUDA required")

        device = "cuda"
        dtype = torch.bfloat16

        config = replace(
            config,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=512,
            intermediate_size=1024,
        )

        atol = 1e-1
        rtol = 5e-2

    else:

        device = "cpu"
        dtype = torch.float32

        atol = 1e-5
        rtol = 1e-4


    if backend_type == "flashinfer":

        pytest.importorskip("flashinfer")

        from mini_infer.attention.flashinfer_backend import (
            FlashInferAttentionBackend,
            FlashInferPackedPrefillBackend,
        )

        prefill_backend = CheckingAttentionBackend(
            backend=FlashInferPackedPrefillBackend(
                config=config,
                device=device,
                dtype=dtype,
            ),
            reference=ReferencePackedPrefillAttentionBackend(),
        )

        decode_backend = CheckingAttentionBackend(
            backend=FlashInferAttentionBackend(
                config=config,
                device=device,
                dtype=dtype,
            ),
            reference=ReferencePagedAttentionBackend(),
        )

    else:

        prefill_backend = (
            ReferencePackedPrefillAttentionBackend()
        )

        decode_backend = (
            ReferencePagedAttentionBackend()
        )

    model = Qwen3ForCausalLM(config).to(
        device=device,
        dtype=dtype,
    ).eval()

    capacity = 32

    allocator = KVCacheAllocator(capacity)
    request_pool = ReqToTokenPool()

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=capacity,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=dtype,
        device=device,
    )

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    sequences = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9],
    ]

    requests = []
    references = {}

    for i, ids in enumerate(sequences):

        cache = PagedKVCache(
            request_id=i,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            request_pool=request_pool,
            memory_pool=memory_pool,
        )

        req = Request(
            request_id=i,
            prompt_ids=ids,
            sampling_params=params,
            max_new_tokens=3,
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        requests.append(req)

        # Full forward without KV cache.
        references[i] = model(
            torch.tensor([ids], device=device),
            last_token_only=False,
        )

    runner = ModelRunner(
        model,
        device,
        set(),
        enable_padded_decode=True,
        paged_backend=decode_backend,
        packed_prefill_backend=prefill_backend,
    )

    req_a, req_b = requests

    iterations = [
        [
            PrefillChunk(req_a, 0, 2),
            PrefillChunk(req_b, 0, 1),
        ],
        [
            PrefillChunk(req_a, 2, 3),
            PrefillChunk(req_b, 1, 3),
        ],
        [
            PrefillChunk(req_a, 3, 6),
        ],
    ]

    # Verify logits for each prefill iteration.

    for step_idx, chunks in enumerate(iterations):

        outputs = []

        def hook(module, args, output):
            outputs.append(output.clone())

        handle = model.register_forward_hook(hook)

        try:
            runner.run_prefill_chunks(chunks)
        finally:
            handle.remove()

        assert len(outputs) == 1

        actual = outputs[0][:, -1, :]

        expected = torch.stack([
            references[chunk.request.request_id][
                0,
                chunk.end - 1,
                :,
            ]
            for chunk in chunks
        ])

        assert_model_logits_close(
            actual,
            expected,
            backend_type,
            atol,
            rtol,
        )

        for chunk in chunks:

            req = chunk.request

            assert req.prefill_cursor == chunk.end

            for layer_id in range(
                config.num_hidden_layers
            ):
                assert (
                    req.kv_cache.get_seq_length(layer_id)
                    == chunk.end
                )

            assert len(req.output_ids) == (
                1 if chunk.is_last else 0
            )

    # Both requests have completed prefill.

    assert req_a.prefill_complete
    assert req_b.prefill_complete

    assert allocator.available_size == capacity - 9

    # Verify the first decode after chunked prefill.

    expected_decode = []

    for req in requests:

        ids = req.prompt_ids + req.output_ids

        logits = model(
            torch.tensor([ids], device=device),
            last_token_only=True,
        )

        expected_decode.append(logits)

    expected = torch.cat(
        expected_decode,
        dim=0,
    )

    outputs = []

    handle = model.register_forward_hook(hook)

    try:
        runner.run(
            requests,
            ForwardMode.DECODE,
        )
    finally:
        handle.remove()

    assert len(outputs) == 1

    assert_model_logits_close(
        outputs[0],
        expected,
        backend_type,
        atol,
        rtol,
    )

    assert len(req_a.output_ids) == 2
    assert len(req_b.output_ids) == 2

    assert allocator.available_size == capacity - 11

    # Release all request caches.

    for req in requests:
        req.kv_cache.release()

    assert allocator.available_size == capacity
    assert request_pool.mapping == {}
