import pytest
import torch

from mini_infer.attention.context import (
    StaticPagedDecodeContext,
)
from mini_infer.attention.metadata import PagedAttentionMetadata
from mini_infer.attention.paged_reference import ReferencePagedAttentionBackend
from mini_infer.config import ModelConfig
from mini_infer.forward_batch import ForwardMode
from mini_infer.kv_cache import (
    ContiguousKVCache,
    KVCacheAllocator,
    PaddedDecodeKVCache,
    PagedKVCache,
    ReqToTokenPool,
    TokenToKVPool,
)
from mini_infer.kv_cache.manager import (
    PagedKVCacheManager,
)
from mini_infer.model_runner import ModelRunner
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request, RequestStatus


def tiny_config():
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )

def test_empty_cache():
    cache = ContiguousKVCache(num_layers=2)

    assert cache.get_seq_length(0) == 0
    assert cache.get_seq_length(1) == 0

def test_cache_update():
    cache = ContiguousKVCache(num_layers=2)

    # [B, H_kv, T, D_head]
    k1 = torch.randn(2, 4, 3, 8)
    v1 = torch.randn(2, 4, 3, 8)

    # Prefill
    k, v = cache.update(0, k1, v1)

    assert cache.get_seq_length(0) == 3
    assert k.shape == (2, 4, 3, 8)
    assert v.shape == (2, 4, 3, 8)

    torch.testing.assert_close(k, k1)
    torch.testing.assert_close(v, v1)

    # Decode
    k2 = torch.randn(2, 4, 1, 8)
    v2 = torch.randn(2, 4, 1, 8)

    k, v = cache.update(0, k2, v2)

    assert cache.get_seq_length(0) == 4
    assert k.shape == (2, 4, 4, 8)
    assert v.shape == (2, 4, 4, 8)

    # Historical KV should remain unchanged.
    torch.testing.assert_close(k[:, :, :3, :], k1)
    torch.testing.assert_close(v[:, :, :3, :], v1)

    # New KV should be appended.
    torch.testing.assert_close(k[:, :, 3:, :], k2)
    torch.testing.assert_close(v[:, :, 3:, :], v2)

def test_cache_layer_isolation():
    cache = ContiguousKVCache(num_layers=2)

    k0 = torch.ones(2, 4, 3, 8)
    v0 = torch.ones(2, 4, 3, 8)

    k1 = torch.full((2, 4, 5, 8), 2.0)
    v1 = torch.full((2, 4, 5, 8), 3.0)

    cache.update(0, k0, v0)

    assert cache.get_seq_length(0) == 3
    assert cache.get_seq_length(1) == 0

    cache.update(1, k1, v1)

    assert cache.get_seq_length(0) == 3
    assert cache.get_seq_length(1) == 5

    # Update layer 0 again.
    new_k = torch.zeros(2, 4, 1, 8)
    new_v = torch.zeros(2, 4, 1, 8)

    k, v = cache.update(0, new_k, new_v)

    assert cache.get_seq_length(0) == 4
    assert cache.get_seq_length(1) == 5

    torch.testing.assert_close(k[:, :, :3, :], k0)
    torch.testing.assert_close(v[:, :, :3, :], v0)

@pytest.mark.parametrize(
    "chunk_sizes",
    [
        [6],
        [4, 1, 1],
        [2, 2, 2],
        [1, 1, 1, 1, 1, 1],
        [1, 5],
    ],
)
@torch.inference_mode()
def test_cached_decode_matches_full_forward(chunk_sizes):
    torch.manual_seed(42)

    config = tiny_config()
    model = Qwen3ForCausalLM(config).eval()

    input_ids = torch.tensor([
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
    ])

    # Reference implementation without cache.
    expected = model(input_ids)

    cache = ContiguousKVCache(
        config.num_hidden_layers
    )

    outputs = []
    start = 0

    for chunk_size in chunk_sizes:
        end = start + chunk_size

        logits = model(
            input_ids[:, start:end],
            kv_cache=cache,
        )

        outputs.append(logits)

        # Verify the cache length of every layer.
        for layer_id in range(config.num_hidden_layers):
            assert cache.get_seq_length(layer_id) == end

        start = end

    actual = torch.cat(outputs, dim=1)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

@pytest.mark.parametrize(
    "backend_type",
    ["naive", "paged_reference"],
)
@torch.inference_mode()
def test_variable_length_paged_decode(backend_type):

    torch.manual_seed(42)

    config = tiny_config()
    model = Qwen3ForCausalLM(config).eval()

    allocator = KVCacheAllocator(32)
    request_pool = ReqToTokenPool()

    memory_pool = TokenToKVPool(
        num_layers=config.num_hidden_layers,
        capacity=32,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    sequences = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10],
        [11, 12, 13, 14, 15],
    ]

    requests = []
    expected_logits = []

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    for i, ids in enumerate(sequences):

        cache = PagedKVCache(
            request_id=i,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        # Reference: independent full forward.
        expected = model(
            torch.tensor([ids]),
            last_token_only=True,
        )

        expected_logits.append(expected)

        # Cache all tokens except the last one.
        model(
            torch.tensor([ids[:-1]]),
            kv_cache=cache,
        )

        req = Request(
            request_id=i,
            prompt_ids=ids[:-1],
            sampling_params=params,
            max_new_tokens=3,
            output_ids=[ids[-1]],
            status=RequestStatus.RUNNING,
            kv_cache=cache,
        )

        requests.append(req)

    expected = torch.cat(
        expected_logits,
        dim=0,
    )

    backend = (
        ReferencePagedAttentionBackend()
        if backend_type == "paged_reference"
        else None
    )
    
    runner = ModelRunner(
        model,
        "cpu",
        set(),
        enable_padded_decode=True,
        paged_backend=backend,
    )

    actual_logits = []

    def hook(module, args, output):
        actual_logits.append(output.clone())

    handle = model.register_forward_hook(hook)

    try:
        runner.run(
            requests,
            ForwardMode.DECODE,
        )
    finally:
        handle.remove()

    # All requests must execute in one model forward.
    assert len(actual_logits) == 1

    # Compare actual logits.
    torch.testing.assert_close(
        actual_logits[0],
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # Compare generated token IDs.
    expected_tokens = expected[:, -1, :].argmax(
        dim=-1
    ).tolist()

    assert [
        req.output_ids[-1]
        for req in requests
    ] == expected_tokens

    # Verify actual cache lengths.
    for layer_id in range(config.num_hidden_layers):
        assert [
            req.kv_cache.get_seq_length(layer_id)
            for req in requests
        ] == [6, 4, 5]

    # Padding must not consume physical slots.
    assert allocator.available_size == 32 - 15

    # Release all request caches.
    for req in requests:
        req.kv_cache.release()
        req.kv_cache = None

    assert allocator.available_size == 32
    assert request_pool.mapping == {}


def test_padded_decode_cache():
    a = ContiguousKVCache(num_layers=1)
    b = ContiguousKVCache(num_layers=1)

    # Request A: 3 historical tokens.
    k_a = torch.randn(1, 2, 3, 4)
    v_a = torch.randn_like(k_a)

    a.update(0, k_a, v_a)

    # Request B: 1 historical token.
    k_b = torch.randn(1, 2, 1, 4)
    v_b = torch.randn_like(k_b)

    b.update(0, k_b, v_b)

    batch_cache = PaddedDecodeKVCache([a, b])

    # Each request receives one new token.
    new_k = torch.randn(2, 2, 1, 4)
    new_v = torch.randn_like(new_k)

    k, v = batch_cache.update(0, new_k, new_v)

    assert k.shape == (2, 2, 4, 4)
    assert v.shape == (2, 2, 4, 4)

    # Real sequence lengths must not include padding.
    assert a.get_seq_length() == 4
    assert b.get_seq_length() == 2

    expected_a = torch.cat(
        [k_a, new_k[0:1]], dim=2
    )

    expected_b = torch.cat(
        [k_b, new_k[1:2]], dim=2
    )

    torch.testing.assert_close(
        k[0:1], expected_a
    )

    torch.testing.assert_close(
        k[1:2, :, :2, :], expected_b
    )

    # Padding must be zero.
    assert torch.count_nonzero(
        k[1:2, :, 2:, :]
    ).item() == 0

    # Verify value tensor as well.
    torch.testing.assert_close(
        v[0:1],
        torch.cat([v_a, new_v[0:1]], dim=2),
    )

    torch.testing.assert_close(
        v[1:2, :, :2, :],
        torch.cat([v_b, new_v[1:2]], dim=2),
    )

    assert torch.count_nonzero(
        v[1:2, :, 2:, :]
    ).item() == 0

    # Releasing the adapter must not release
    # the underlying request caches.
    batch_cache.release()

    assert a.get_seq_length() == 4
    assert b.get_seq_length() == 2

    a.release()
    b.release()


@pytest.mark.parametrize(
    "retain_suffix",
    [False, True],
)
@torch.inference_mode()
def test_borrowed_prefix_cache(retain_suffix):

    torch.manual_seed(42)

    config = tiny_config()
    model = Qwen3ForCausalLM(config).eval()

    capacity = 32

    manager = PagedKVCacheManager(
        num_layers=config.num_hidden_layers,
        capacity=capacity,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=torch.float32,
        device="cpu",
        enable_prefix_cache=True,
    )

    prefix_ids = [1, 2, 3]
    suffix_ids = [4, 5]
    all_ids = prefix_ids + suffix_ids

    # 1. Reference: full forward.
    expected = model(
        torch.tensor([all_ids]),
        last_token_only=True,
    )

    # 2. Request A computes the prefix.
    cache_a = manager.admit(
        request_id=0,
        prompt_ids=prefix_ids,
    )

    manager.reserve(
        cache_a,
        len(prefix_ids),
    )

    model(
        torch.tensor([prefix_ids]),
        kv_cache=cache_a,
    )

    prefix_slots = list(
        manager.request_pool.get(0)
    )

    assert len(prefix_slots) == 3
    assert manager.available_size == capacity - 3

    # 3. Request A finishes.
    # Transfer ownership to Radix Cache.
    manager.finish(
        cache_a,
        prefix_ids,
    )

    assert manager.request_pool.mapping == {}
    assert manager.cached_size == 3
    assert manager.evictable_size == 3
    assert manager.available_size == capacity - 3

    # 4. Request B reuses the cached prefix.
    cache_b = manager.admit(
        request_id=1,
        prompt_ids=all_ids,
        reuse_prefix=True,
    )

    assert cache_b.borrowed_prefix_len == 3
    assert cache_b.get_seq_length() == 3

    # Borrowing does not allocate new slots.
    assert manager.available_size == capacity - 3

    # The borrowed prefix must be pinned.
    assert manager.evictable_size == 0

    # 5. Reserve and compute only the suffix.
    manager.reserve(
        cache_b,
        len(suffix_ids),
    )

    actual = model(
        torch.tensor([suffix_ids]),
        kv_cache=cache_b,
        last_token_only=True,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # 6. Verify all layers and memory allocation.
    for layer_id in range(config.num_hidden_layers):
        assert cache_b.get_seq_length(layer_id) == 5

    all_slots = list(
        manager.request_pool.get(1)
    )

    assert all_slots[:3] == prefix_slots

    assert manager.available_size == capacity - 5

    # 7. Request B finishes.
    tokens_to_cache = (
        all_ids
        if retain_suffix
        else prefix_ids
    )

    manager.finish(
        cache_b,
        tokens_to_cache,
    )

    expected_cached_size = (
        5 if retain_suffix else 3
    )

    assert manager.request_pool.mapping == {}

    assert manager.cached_size == expected_cached_size

    assert manager.available_size == (
        capacity - expected_cached_size
    )

    # All cached slots must now be unpinned.
    assert manager.evictable_size == expected_cached_size

    # Verify the actual cached prefix.
    match = manager.radix_cache.match_prefix(
        all_ids
    )

    assert match.matched_len == expected_cached_size

    assert list(match.slot_ids[:3]) == prefix_slots

    # 8. Evict all cached KV.
    manager.ensure_capacity(capacity)

    assert manager.cached_size == 0
    assert manager.available_size == capacity
    assert manager.request_pool.mapping == {}


@torch.inference_mode()
def test_static_paged_decode_context():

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

    sequences = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10],
        [11, 12, 13, 14, 15],
    ]

    caches = []
    expected_logits = []

    # 1. Populate historical KV cache.
    for i, ids in enumerate(sequences):

        cache = PagedKVCache(
            request_id=i,
            num_layers=config.num_hidden_layers,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        # Independent full forward.
        expected = model(
            torch.tensor([ids]),
            last_token_only=True,
        )

        expected_logits.append(expected)

        # Cache all tokens except the last one.
        model(
            torch.tensor([ids[:-1]]),
            kv_cache=cache,
        )

        caches.append(cache)

    expected = torch.cat(
        expected_logits,
        dim=0,
    )

    # 2. Reserve slots for incoming tokens.
    write_slots = []

    for cache in caches:

        slots = cache.reserve_append(1)

        write_slots.extend(slots)

    assert allocator.available_size == capacity - 15

    # 3. Prepare attention metadata.
    slot_lists = [
        request_pool.get(cache.request_id)
        for cache in caches
    ]

    metadata = PagedAttentionMetadata.from_slot_lists(
        slot_lists,
        device="cpu",
    )

    backend = ReferencePagedAttentionBackend()

    backend.prepare(metadata)

    # 4. Construct static decode context.
    context = StaticPagedDecodeContext(
        memory_pool=memory_pool,
        backend=backend,
        write_slots=torch.tensor(
            write_slots,
            dtype=torch.long,
        ),
    )

    input_ids = torch.tensor([
        [ids[-1]]
        for ids in sequences
    ])

    positions = torch.tensor([
        [cache.get_seq_length()]
        for cache in caches
    ])

    # 5. Model forward using the new context.
    actual = model(
        input_ids,
        positions=positions,
        paged_context=context,
        last_token_only=True,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-4,
    )

    # 6. Forward must not mutate CPU cache lengths.
    for layer_id in range(
        config.num_hidden_layers
    ):

        assert [
            cache.get_seq_length(layer_id)
            for cache in caches
        ] == [5, 3, 4]

    # 7. Commit reserved slots.
    for cache in caches:

        cache.commit_append(1)

    for layer_id in range(
        config.num_hidden_layers
    ):

        assert [
            cache.get_seq_length(layer_id)
            for cache in caches
        ] == [6, 4, 5]

    # 8. Double commit must fail.
    with pytest.raises(RuntimeError):

        caches[0].commit_append(1)

    # Commit does not allocate any slots.
    assert allocator.available_size == capacity - 15

    # 9. Release memory.
    for cache in caches:

        cache.release()

    assert allocator.available_size == capacity
    assert request_pool.mapping == {}