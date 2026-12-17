import pytest
import torch

from mini_infer.kv_cache import (
    KVCacheAllocator,
    TokenToKVPool,
    ReqToTokenPool,
    PagedKVCache,
)


def test_allocator():
    allocator = KVCacheAllocator(8)

    a = allocator.allocate(3)
    b = allocator.allocate(4)

    assert a == [0, 1, 2]
    assert b == [3, 4, 5, 6]

    assert allocator.available_size == 1

    with pytest.raises(RuntimeError):
        allocator.allocate(2)

    allocator.free(a)

    assert allocator.available_size == 4

    c = allocator.allocate(3)

    assert set(c) == set(a)
    assert not set(c).intersection(b)

    allocator.free(b)
    allocator.free(c)

    assert allocator.available_size == 8


def test_allocator_double_free():
    allocator = KVCacheAllocator(4)

    slots = allocator.allocate(2)
    allocator.free(slots)

    with pytest.raises(ValueError):
        allocator.free(slots)

def test_memory_pool():
    pool = TokenToKVPool(
        num_layers=2,
        capacity=8,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    slots = [1, 4, 6]

    k = torch.randn(3, 2, 4)
    v = torch.randn(3, 2, 4)

    pool.write(0, slots, k, v)

    actual_k, actual_v = pool.read(0, slots)

    torch.testing.assert_close(actual_k, k)
    torch.testing.assert_close(actual_v, v)

    # Read in a different logical order.
    actual_k, actual_v = pool.read(0, [6, 1, 4])

    torch.testing.assert_close(
        actual_k, k[[2, 0, 1]]
    )

    torch.testing.assert_close(
        actual_v, v[[2, 0, 1]]
    )

def test_paged_cache_shared_pool():
    allocator = KVCacheAllocator(8)
    request_pool = ReqToTokenPool()

    memory_pool = TokenToKVPool(
        num_layers=2,
        capacity=8,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    a = PagedKVCache(
        0, 2, allocator,
        memory_pool, request_pool,
    )

    b = PagedKVCache(
        1, 2, allocator,
        memory_pool, request_pool,
    )

    k1 = torch.randn(1, 2, 3, 4)
    v1 = torch.randn_like(k1)

    k2 = torch.randn(1, 2, 2, 4)
    v2 = torch.randn_like(k2)

    # Prefill request A.
    for layer_id in range(2):
        a.update(layer_id, k1, v1)

    assert request_pool.get(0) == [0, 1, 2]

    # Prefill request B.
    for layer_id in range(2):
        b.update(layer_id, k2, v2)

    assert request_pool.get(1) == [3, 4]

    # Five slots, not ten.
    assert allocator.available_size == 3

    # Decode request A.
    new_k = torch.randn(1, 2, 1, 4)
    new_v = torch.randn_like(new_k)

    for layer_id in range(2):
        k, v = a.update(
            layer_id, new_k, new_v
        )

        torch.testing.assert_close(
            k, torch.cat([k1, new_k], dim=2)
        )

        torch.testing.assert_close(
            v, torch.cat([v1, new_v], dim=2)
        )

    # A's cache is physically non-contiguous.
    assert request_pool.get(0) == [0, 1, 2, 5]

    # Release B independently.
    b.release()

    assert allocator.available_size == 4

    # A remains valid.
    assert a.get_seq_length() == 4

    a.release()

    assert allocator.available_size == 8



    def test_paged_cache_reserve_append():

        allocator = KVCacheAllocator(8)
        request_pool = ReqToTokenPool()

        memory_pool = TokenToKVPool(
            num_layers=2,
            capacity=8,
            num_kv_heads=2,
            head_dim=4,
            dtype=torch.float32,
            device="cpu",
        )

        cache = PagedKVCache(
            request_id=0,
            num_layers=2,
            allocator=allocator,
            memory_pool=memory_pool,
            request_pool=request_pool,
        )

        slots = cache.reserve_append(3)

        assert slots == [0, 1, 2]
        assert allocator.available_size == 5

        # Reservation does not change written length.
        assert cache.get_seq_length(0) == 0
        assert cache.get_seq_length(1) == 0

        k = torch.randn(1, 2, 3, 4)
        v = torch.randn_like(k)

        for layer_id in range(2):

            cache.write(layer_id, k, v)

            assert cache.get_seq_length(layer_id) == 3

            # No additional slots should be allocated.
            assert allocator.available_size == 5

            actual_k, actual_v = cache.read(layer_id)

            torch.testing.assert_close(actual_k, k)
            torch.testing.assert_close(actual_v, v)

        cache.release()

        assert allocator.available_size == 8
        assert request_pool.mapping == {}


@pytest.mark.integration
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)
@torch.inference_mode()
def test_paged_kv_write_cuda_graph():

    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.bfloat16

    capacity = 16
    batch_size = 3
    num_heads = 2
    head_dim = 128

    pool = TokenToKVPool(
        num_layers=1,
        capacity=capacity,
        num_kv_heads=num_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )

    pool_k, pool_v = pool.get_paged_kv(0)

    pool_k.zero_()
    pool_v.zero_()

    # 1. Static input buffers.
    static_slots = torch.tensor(
        [0, 1, 2],
        dtype=torch.long,
        device=device,
    )

    static_k = torch.randn(
        batch_size,
        num_heads,
        1,
        head_dim,
        dtype=dtype,
        device=device,
    )

    static_v = torch.randn_like(static_k)

    def write_forward():

        pool.write_decode(
            0,
            static_slots,
            static_k,
            static_v,
        )

    # 2. Warmup.
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(3):
            write_forward()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    # 3. Capture.
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        write_forward()

    # 4. Replay with different write locations.
    for slots in [
        [3, 7, 12],
        [5, 9, 15],
        [4, 8, 13],
    ]:

        new_k = torch.randn_like(static_k)
        new_v = torch.randn_like(static_v)

        # Independent expected result.
        expected_k = pool_k.clone()
        expected_v = pool_v.clone()

        for i, slot in enumerate(slots):

            expected_k[slot].copy_(
                new_k[i].transpose(0, 1)
            )

            expected_v[slot].copy_(
                new_v[i].transpose(0, 1)
            )

        # Update static buffers.
        static_slots.copy_(
            torch.tensor(
                slots,
                dtype=torch.long,
                device=device,
            )
        )

        static_k.copy_(new_k)
        static_v.copy_(new_v)

        graph.replay()

        torch.cuda.synchronize()

        # Verify the entire memory pool.
        torch.testing.assert_close(
            pool_k,
            expected_k,
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            pool_v,
            expected_v,
            atol=0,
            rtol=0,
        )

        print("Replay passed:", slots)