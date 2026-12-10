from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from mini_infer.config import ModelConfig
from mini_infer.models.qwen3 import Qwen3ForCausalLM


def load_model(
    model_id: str = "Qwen/Qwen3-0.6B",
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    revision: str | None = None,
) -> Qwen3ForCausalLM:
    """Load a model from a local directory or from the Hugging Face Hub."""

    path = Path(model_id)

    if not path.is_dir():
        path = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                ],
            )
        )

    config = ModelConfig.from_json(
        path / "config.json"
    )

    state = load_file(
        str(path / "model.safetensors"),
        device="cpu",
    )

    if config.tie_word_embeddings:
        embed_key = "model.embed_tokens.weight"
        head_key = "lm_head.weight"

        if embed_key not in state and head_key in state:
            state[embed_key] = state[head_key]

        elif head_key not in state and embed_key in state:
            state[head_key] = state[embed_key]

        elif embed_key in state and head_key in state:
            if not torch.equal(
                state[embed_key], state[head_key]
            ):
                raise ValueError(
                    "Inconsistent tied weights"
                )

    model = Qwen3ForCausalLM(config).to(dtype=dtype)

    model.load_state_dict(state, strict=True)

    model = model.to(device=device)

    if config.tie_word_embeddings:
        model.lm_head.weight = (
            model.model.embed_tokens.weight
        )

    return model.eval()