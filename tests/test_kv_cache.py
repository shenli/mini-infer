import torch
import pytest

from mini_infer.config import ModelConfig
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.kv_cache.contiguous import ContiguousKVCache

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