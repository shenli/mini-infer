import pytest
import torch
from dataclasses import replace

from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.attention.paged_reference import (
    ReferencePagedAttentionBackend,
)
from mini_infer.attention.flashinfer_backend import (
    FlashInferAttentionBackend,
)
from mini_infer.kv_cache import TokenToKVPool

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