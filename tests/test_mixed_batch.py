import torch
import pytest
from types import SimpleNamespace
from dataclasses import replace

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
from mini_infer.scheduler import (
    Request,
    RequestStatus,
)
from mini_infer.scheduler.prefill import PrefillChunk
from mini_infer.attention.packed_reference import (
    ReferencePackedPrefillAttentionBackend,
)

from mini_infer.engine import Engine

from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)
from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)

from test_kv_cache import tiny_config


class RecordingBackend:

    def prepare(self, metadata):
        self.metadata = metadata

@pytest.fixture
@torch.inference_mode()
def mixed_batch_setup(request):

    torch.manual_seed(42)

    config = tiny_config()

    device = getattr(request, "param", "cpu")

    if device == "cuda":

        if not torch.cuda.is_available():
            pytest.skip("CUDA required")

        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 support required")

        pytest.importorskip("flashinfer")

        dtype = torch.bfloat16

        config = replace(
            config,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=512,
            intermediate_size=1024,
        )

    else:

        dtype = torch.float32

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
        max_new_tokens=4,
        ignore_eos=True,
    )

    def make_request(
        request_id,
        prompt_ids,
        cached_len,
        output_ids=None,
    ):

        cache = PagedKVCache(
            request_id=request_id,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        req = Request(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=params,
            max_new_tokens=4,
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        model(
            torch.tensor(
                [prompt_ids[:cached_len]],
                dtype=torch.long,
                device=device,
            ),
            kv_cache=cache,
        )

        req.advance_prefill(cached_len)

        if output_ids is not None:

            req.output_ids.extend(output_ids)

        return req

    req_a = make_request(
        request_id=0,
        prompt_ids=[1, 2, 3],
        cached_len=3,
        output_ids=[4],
    )

    req_b = make_request(
        request_id=1,
        prompt_ids=[5, 6, 7, 8, 9],
        cached_len=2,
    )

    req_c = make_request(
        request_id=2,
        prompt_ids=[10, 11],
        cached_len=1,
    )

    return (
        model,
        allocator,
        request_pool,
        req_a,
        req_b,
        req_c,
    )

@torch.inference_mode()
def test_prepare_mixed_batch(
    mixed_batch_setup,
):

    (
        model,
        allocator,
        request_pool,
        req_a,
        req_b,
        req_c,
    ) = mixed_batch_setup

    capacity = 32

    backend = RecordingBackend()

    runner = ModelRunner(
        model,
        "cpu",
        set(),
        packed_prefill_backend=backend,
    )

    batch = runner._prepare_mixed_batch(
        decode_requests=[req_a],
        prefill_chunks=[
            PrefillChunk(req_b, 2, 4),
            PrefillChunk(req_c, 1, 2),
        ],
    )

    assert batch.mode == ForwardMode.MIXED

    assert batch.requests == [
        req_a,
        req_b,
        req_c,
    ]

    assert batch.input_ids.tolist() == [
        [4, 7, 8, 11]
    ]

    assert batch.positions.tolist() == [
        [3, 2, 3, 1]
    ]

    assert [
        task.query_len
        for task in batch.tasks
    ] == [1, 2, 1]

    assert [
        task.should_sample
        for task in batch.tasks
    ] == [True, False, True]

    # The last query token of each request.
    assert (
        batch.last_token_indices
        .reshape(-1)
        .tolist()
    ) == [0, 2, 3]

    # 6 historical slots + 4 newly reserved slots.
    assert allocator.available_size == capacity - 10

    assert [
        len(request_pool.get(req.request_id))
        for req in batch.requests
    ] == [4, 4, 2]

    # Slot reservation must not advance KV lengths.
    for layer_id in range(model.config.num_hidden_layers):

        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in batch.requests
        ] == [3, 2, 1]

    # Preparing a batch must not advance requests.
    assert req_b.prefill_cursor == 2
    assert req_c.prefill_cursor == 1

    assert req_a.output_ids == [4]
    assert req_b.output_ids == []
    assert req_c.output_ids == []

    # No model forward has been executed by the runner.
    assert runner.forward_count == 0


@torch.inference_mode()
def test_mixed_forward(
    mixed_batch_setup,
):

    (
        model,
        allocator,
        request_pool,
        req_a,
        req_b,
        req_c,
    ) = mixed_batch_setup

    capacity = 32

    # 1. Independent full forward references.
    sequences = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [10, 11],
    ]

    expected = torch.cat([
        model(
            torch.tensor([ids]),
            last_token_only=True,
        )[:, -1, :]
        for ids in sequences
    ], dim=0)

    # 2. Configure packed attention backend.
    runner = ModelRunner(
        model,
        "cpu",
        set(),
        packed_prefill_backend=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    # 3. Capture actual mixed forward logits.
    actual_logits = []

    def hook(module, args, output):

        actual_logits.append(
            output.clone()
        )

    handle = model.register_forward_hook(hook)

    try:

        runner.run_mixed(
            decode_requests=[req_a],
            prefill_chunks=[
                PrefillChunk(req_b, 2, 4),
                PrefillChunk(req_c, 1, 2),
            ],
        )

    finally:

        handle.remove()

    # 4. Exactly one model forward.
    assert len(actual_logits) == 1

    actual = actual_logits[0][:, -1, :]

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # 5. Verify sampling.
    expected_tokens = expected.argmax(
        dim=-1
    ).tolist()

    # Request A: decode produces another token.
    assert req_a.output_ids == [
        4,
        expected_tokens[0],
    ]

    # Request B: intermediate chunk.
    assert req_b.output_ids == []

    # Request C: final prefill produces first token.
    assert req_c.output_ids == [
        expected_tokens[2],
    ]

    # 6. Verify prefill progress.
    assert req_a.prefill_cursor == 3
    assert req_b.prefill_cursor == 4
    assert req_c.prefill_cursor == 2

    # 7. Verify KV cache lengths.
    for layer_id in range(
        model.config.num_hidden_layers
    ):

        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in [req_a, req_b, req_c]
        ] == [4, 4, 2]

    # 8. Verify physical slot allocation.
    assert allocator.available_size == (
        capacity - 10
    )

    assert [
        len(request_pool.get(req.request_id))
        for req in [req_a, req_b, req_c]
    ] == [4, 4, 2]

    # 9. Verify runner statistics.
    assert runner.forward_count == 1

    assert runner.mixed_forward_count == 1

    assert runner.decode_forward_count == 1
    assert runner.decode_request_count == 1

    assert runner.prefill_forward_count == 1
    assert runner.prefill_request_count == 2

    assert runner.prefill_token_count == 3

    # 10. Release request caches.
    for req in [req_a, req_b, req_c]:

        req.kv_cache.release()
        req.kv_cache = None

    assert allocator.available_size == capacity
    assert request_pool.mapping == {}


@pytest.mark.parametrize(
    "enable_mixed_batch",
    [False, True],
)
@torch.inference_mode()
def test_engine_mixed_dispatch(
    mixed_batch_setup,
    enable_mixed_batch,
):

    (
        model,
        allocator,
        request_pool,
        req_a,
        req_b,
        req_c,
    ) = mixed_batch_setup

    runner = ModelRunner(
        model,
        "cpu",
        set(),
        paged_backend=(
            ReferencePagedAttentionBackend()
        ),
        packed_prefill_backend=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    # Construct an Engine without loading
    # a pretrained model from Hugging Face.
    engine = Engine.__new__(Engine)

    engine.config = SimpleNamespace(
        enable_mixed_batch=enable_mixed_batch,
    )

    engine.model_runner = runner

    # Independent full forward references.
    sequences = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [10, 11],
    ]

    expected = torch.cat([
        model(
            torch.tensor([ids]),
            last_token_only=True,
        )[:, -1, :]
        for ids in sequences
    ], dim=0)

    expected_tokens = expected.argmax(
        dim=-1
    ).tolist()

    engine._execute_scheduled_batch(
        decode_requests=[req_a],
        prefill_chunks=[
            PrefillChunk(req_b, 2, 4),
            PrefillChunk(req_c, 1, 2),
        ],
    )

    # M8: two forwards.
    # M9: one forward.
    assert runner.forward_count == (
        1 if enable_mixed_batch else 2
    )

    assert runner.mixed_forward_count == (
        1 if enable_mixed_batch else 0
    )

    # Both modes must produce identical results.
    assert req_a.output_ids == [
        4,
        expected_tokens[0],
    ]

    assert req_b.output_ids == []

    assert req_c.output_ids == [
        expected_tokens[2],
    ]

    # Both modes must advance the same amount
    # of prefill computation.
    assert req_a.prefill_cursor == 3
    assert req_b.prefill_cursor == 4
    assert req_c.prefill_cursor == 2

    # Both modes must consume the same KV slots.
    assert allocator.available_size == 22

    for layer_id in range(
        model.config.num_hidden_layers
    ):

        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in [req_a, req_b, req_c]
        ] == [4, 4, 2]

    # Both modes perform the same logical work.
    assert runner.decode_request_count == 1
    assert runner.prefill_request_count == 2
    assert runner.prefill_token_count == 3

    for req in [req_a, req_b, req_c]:

        req.kv_cache.release()
        req.kv_cache = None

    assert allocator.available_size == 32
    assert request_pool.mapping == {}

class CheckedAttentionBackend:

    def __init__(
        self,
        backend,
        reference,
    ):

        self.backend = backend
        self.reference = reference

    def prepare(self, metadata):

        self.reference.prepare(metadata)

        self.backend.prepare(metadata)

    def forward(self, *args, **kwargs):

        actual = self.backend.forward(
            *args,
            **kwargs,
        )

        expected = self.reference.forward(
            *args,
            **kwargs,
        )

        torch.testing.assert_close(
            actual.float(),
            expected.float(),
            atol=2e-2,
            rtol=2e-2,
        )

        return actual


def assert_bf16_logits_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
):

    actual = actual.float()

    expected = expected.float()

    assert actual.shape == expected.shape

    assert torch.isfinite(actual).all()

    error = actual - expected

    # Normalized root mean squared error.
    nrmse = (
        error.square().mean(dim=-1).sqrt()
        / expected.square().mean(dim=-1).sqrt(
        ).clamp_min(1e-6)
    )

    # Normalized maximum absolute error.
    normalized_max_error = (
        error.abs().amax(dim=-1)
        / expected.abs().amax(
            dim=-1
        ).clamp_min(1e-6)
    )

    print("NRMSE:", nrmse.tolist())

    print(
        "Normalized max error:",
        normalized_max_error.tolist(),
    )

    assert (nrmse < 0.02).all()

    assert (normalized_max_error < 0.02).all()

    # Greedy decoding consistency on this fixture.
    assert torch.equal(
        actual.argmax(dim=-1),
        expected.argmax(dim=-1),
    )

@pytest.mark.integration
@pytest.mark.parametrize(
    "mixed_batch_setup",
    ["cuda"],
    indirect=True,
)
@torch.inference_mode()
def test_mixed_forward_flashinfer(
    mixed_batch_setup,
):

    from mini_infer.attention.flashinfer_backend import (
        FlashInferAttentionBackend,
        FlashInferPackedPrefillBackend,
    )

    (
        model,
        allocator,
        request_pool,
        req_a,
        req_b,
        req_c,
    ) = mixed_batch_setup

    device = "cuda"
    dtype = torch.bfloat16

    # 1. Initialize both FlashInfer backends.
    decode_backend = CheckedAttentionBackend(
        backend=FlashInferAttentionBackend(
            config=model.config,
            device=device,
            dtype=dtype,
        ),
        reference=ReferencePagedAttentionBackend(),
    )

    prefill_backend = CheckedAttentionBackend(
        backend=FlashInferPackedPrefillBackend(
            config=model.config,
            device=device,
            dtype=dtype,
        ),
        reference=(
            ReferencePackedPrefillAttentionBackend()
        ),
    )

    runner = ModelRunner(
        model,
        device,
        set(),
        enable_padded_decode=True,
        paged_backend=decode_backend,
        packed_prefill_backend=prefill_backend,
    )

    # 2. Helper for checking one model forward.
    def run_and_check(
        sequences,
        execute,
    ):

        expected = torch.cat([
            model(
                torch.tensor(
                    [ids],
                    device=device,
                    dtype=torch.long,
                ),
                last_token_only=True,
            )[:, -1, :]
            for ids in sequences
        ], dim=0)

        actual_logits = []

        def hook(module, args, output):

            actual_logits.append(
                output.clone()
            )

        handle = model.register_forward_hook(
            hook
        )

        try:

            execute()

        finally:

            handle.remove()

        # Each execution must use exactly
        # one model forward.
        assert len(actual_logits) == 1

        actual = actual_logits[0][:, -1, :]

        assert_bf16_logits_close(
            actual,
            expected,
        )

        return actual.argmax(
            dim=-1
        ).tolist()

    # 3. Mixed batch:
    #    A: decode
    #    B: intermediate prefill
    #    C: final prefill
    print("\nStep 1: Mixed")

    tokens = run_and_check(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [10, 11],
        ],
        lambda: runner.run_mixed(
            decode_requests=[req_a],
            prefill_chunks=[
                PrefillChunk(req_b, 2, 4),
                PrefillChunk(req_c, 1, 2),
            ],
        ),
    )

    assert req_a.output_ids == [
        4,
        tokens[0],
    ]

    assert req_b.output_ids == []

    assert req_c.output_ids == [
        tokens[2],
    ]

    assert req_b.prefill_cursor == 4

    assert req_c.prefill_cursor == 2

    # 4. Pure decode batch.
    #    Switch from packed to decode backend.
    print("\nStep 2: Decode")

    tokens = run_and_check(
        [
            req_a.prompt_ids + req_a.output_ids,
            req_c.prompt_ids + req_c.output_ids,
        ],
        lambda: runner.run(
            [req_a, req_c],
            ForwardMode.DECODE,
        ),
    )

    assert len(req_a.output_ids) == 3

    assert len(req_c.output_ids) == 2

    assert req_a.output_ids[-1] == tokens[0]

    assert req_c.output_ids[-1] == tokens[1]

    # B must not be modified by step 2.
    assert req_b.prefill_cursor == 4

    assert req_b.output_ids == []

    # 5. Mixed batch again.
    #    Switch back to packed backend.
    print("\nStep 3: Mixed")

    tokens = run_and_check(
        [
            req_a.prompt_ids + req_a.output_ids,
            req_c.prompt_ids + req_c.output_ids,
            req_b.prompt_ids,
        ],
        lambda: runner.run_mixed(
            decode_requests=[req_a, req_c],
            prefill_chunks=[
                PrefillChunk(req_b, 4, 5),
            ],
        ),
    )

    assert len(req_a.output_ids) == 4

    assert len(req_c.output_ids) == 3

    assert len(req_b.output_ids) == 1

    assert req_a.output_ids[-1] == tokens[0]

    assert req_c.output_ids[-1] == tokens[1]

    assert req_b.output_ids[-1] == tokens[2]

    assert req_b.prefill_cursor == 5

    assert req_a.status == RequestStatus.FINISHED

    # 6. Verify KV cache lengths.
    for layer_id in range(
        model.config.num_hidden_layers
    ):

        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in [req_a, req_b, req_c]
        ] == [6, 5, 4]

    assert allocator.available_size == 32 - 15

    # 7. Verify statistics.
    assert runner.forward_count == 3

    assert runner.mixed_forward_count == 2

    assert runner.decode_forward_count == 3

    assert runner.decode_request_count == 5

    assert runner.prefill_forward_count == 2

    assert runner.prefill_request_count == 3

    assert runner.prefill_token_count == 4

    # 8. Release all KV caches.
    for req in [req_a, req_b, req_c]:

        req.kv_cache.release()

        req.kv_cache = None

    assert allocator.available_size == 32

    assert request_pool.mapping == {}