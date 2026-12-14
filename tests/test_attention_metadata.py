import torch

from mini_infer.kv_cache import TokenToKVPool
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)


def test_paged_attention_metadata():

    slots = [
        [0, 3, 6, 9, 12, 17],
        [1, 4, 7, 18],
        [2, 5, 8, 11, 19],
    ]

    metadata = PagedAttentionMetadata.from_slot_lists(
        slots,
        device="cpu",
    )

    assert metadata.kv_indptr.tolist() == [
        0, 6, 10, 15
    ]

    assert metadata.kv_indices.tolist() == [
        0, 3, 6, 9, 12, 17,
        1, 4, 7, 18,
        2, 5, 8, 11, 19,
    ]

    assert metadata.kv_last_page_len.tolist() == [
        1, 1, 1
    ]

    assert metadata.kv_indptr.dtype == torch.int32
    assert metadata.kv_indices.dtype == torch.int32

    # Recover the original request mappings.
    for i, expected in enumerate(slots):

        start = metadata.kv_indptr[i].item()
        end = metadata.kv_indptr[i + 1].item()

        actual = metadata.kv_indices[
            start:end
        ].tolist()

        assert actual == expected

def test_paged_kv_layout():

    pool = TokenToKVPool(
        num_layers=2,
        capacity=8,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    k, v = pool.get_paged_kv(0)

    assert k.shape == (8, 1, 2, 4)
    assert v.shape == (8, 1, 2, 4)

    # Verify that the new tensors share memory.
    assert k.data_ptr() == pool.keys[0].data_ptr()
    assert v.data_ptr() == pool.values[0].data_ptr()