import pytest
import torch

from mini_infer.kv_cache.manager import (
    PagedKVCacheManager,
)


def make_manager():

    return PagedKVCacheManager(
        num_layers=2,
        capacity=16,
        num_kv_heads=2,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        enable_prefix_cache=True,
    )


def write_tokens(manager, cache, num_tokens):

    manager.reserve(
        cache,
        num_tokens,
    )

    for layer_id in range(manager.num_layers):

        key = torch.randn(
            1, 2, num_tokens, 8
        )

        value = torch.randn_like(key)

        cache.write(
            layer_id,
            key,
            value,
        )

def test_finish_retains_cache():

    manager = make_manager()

    cache = manager.admit(0)

    write_tokens(manager, cache, 3)

    manager.finish(
        cache,
        [1, 2, 3],
    )

    assert manager.cached_size == 3
    assert manager.available_size == 13

    assert manager.request_pool.mapping == {}

    assert manager.evictable_size == 3

    # Evict all cached tokens.
    manager.ensure_capacity(16)

    assert manager.cached_size == 0
    assert manager.available_size == 16

def test_reuse_prefix():

    manager = make_manager()

    cache_a = manager.admit(0)

    write_tokens(manager, cache_a, 3)

    manager.finish(
        cache_a,
        [1, 2, 3],
    )

    cache_b = manager.admit(
        request_id=1,
        prompt_ids=[1, 2, 3, 4],
        reuse_prefix=True,
    )

    assert cache_b.borrowed_prefix_len == 3

    assert cache_b.get_seq_length() == 3

    # Borrowing does not allocate new slots.
    assert manager.available_size == 13

    # Cached prefix is pinned.
    assert manager.evictable_size == 0

    write_tokens(manager, cache_b, 1)

    assert cache_b.get_seq_length() == 4

    manager.finish(
        cache_b,
        [1, 2, 3, 4],
    )

    assert manager.cached_size == 4
    assert manager.available_size == 12

    # Finish must unpin the prefix.
    assert manager.evictable_size == 4

    assert manager.request_pool.mapping == {}

def test_duplicate_prefix():

    manager = make_manager()

    cache_a = manager.admit(0)

    write_tokens(manager, cache_a, 3)

    manager.finish(
        cache_a,
        [1, 2, 3],
    )

    cache_b = manager.admit(
        request_id=1,
        prompt_ids=[1, 2, 3],
        reuse_prefix=True,
    )

    # The final token must be recomputed.
    assert cache_b.borrowed_prefix_len == 2

    write_tokens(manager, cache_b, 1)

    assert manager.available_size == 12

    manager.finish(
        cache_b,
        [1, 2, 3],
    )

    # Duplicate slot must have been released.
    assert manager.cached_size == 3
    assert manager.available_size == 13

    assert manager.evictable_size == 3

def test_abort_releases_owned_slots():

    manager = make_manager()

    cache_a = manager.admit(0)

    write_tokens(manager, cache_a, 3)

    manager.finish(
        cache_a,
        [1, 2, 3],
    )

    cache_b = manager.admit(
        request_id=1,
        prompt_ids=[1, 2, 3, 4],
        reuse_prefix=True,
    )

    # Pinned cache cannot be evicted.
    with pytest.raises(RuntimeError):
        manager.ensure_capacity(16)

    write_tokens(manager, cache_b, 1)

    manager.abort(cache_b)

    assert manager.cached_size == 3
    assert manager.available_size == 13

    # Abort must unpin the prefix.
    assert manager.evictable_size == 3

    assert manager.request_pool.mapping == {}

    manager.ensure_capacity(16)

    assert manager.available_size == 16

def test_double_release():

    manager = make_manager()

    cache = manager.admit(0)

    write_tokens(manager, cache, 3)

    manager.abort(cache)

    with pytest.raises(RuntimeError):
        manager.abort(cache)

    assert manager.available_size == 16