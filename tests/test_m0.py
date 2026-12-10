import json
from dataclasses import asdict

import torch
from safetensors.torch import save_file

from mini_infer.config import ModelConfig
from mini_infer.models.layers import RotaryEmbedding, apply_rope
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.models.weights import load_model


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


@torch.inference_mode()
def test_forward_and_causality():
    torch.manual_seed(1)

    model = Qwen3ForCausalLM(tiny_config()).eval()

    ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    out = model(ids)

    assert out.shape == (2, 3, 64)
    assert torch.isfinite(out).all()

    torch.testing.assert_close(
        out[:, :2],
        model(ids[:, :2]),
    )

    assert (
        model.model.embed_tokens.weight
        is model.lm_head.weight
    )


def test_rope_zero():
    rope = RotaryEmbedding(8, 1_000_000.0)

    x = torch.randn(2, 4, 1, 8)

    positions = torch.zeros(2, 1, dtype=torch.long)

    cos, sin = rope(positions, x.dtype)

    torch.testing.assert_close(
        apply_rope(x, cos, sin),
        x,
    )


@torch.inference_mode()
def test_local_weights(tmp_path):
    config = tiny_config()
    model = Qwen3ForCausalLM(config).eval()

    (tmp_path / "config.json").write_text(
        json.dumps(asdict(config))
    )

    state = model.state_dict()

    del state["lm_head.weight"]

    save_file(
        state,
        str(tmp_path / "model.safetensors"),
    )

    loaded = load_model(str(tmp_path))

    ids = torch.tensor([[1, 2, 3]])

    torch.testing.assert_close(
        model(ids),
        loaded(ids),
    )

    assert (
        loaded.model.embed_tokens.weight
        is loaded.lm_head.weight
    )

@torch.inference_mode()
def test_last_token_logits():
    torch.manual_seed(42)

    model = Qwen3ForCausalLM(tiny_config()).eval()

    input_ids = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ])

    # Compute logits for all tokens.
    full_logits = model(input_ids)

    # Compute logits only for the last token.
    last_logits = model(
        input_ids,
        last_token_only=True,
    )

    assert full_logits.shape == (2, 4, 64)
    assert last_logits.shape == (2, 1, 64)

    torch.testing.assert_close(
        last_logits,
        full_logits[:, -1:, :],
    )