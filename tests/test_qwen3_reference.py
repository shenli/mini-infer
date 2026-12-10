import os
import time

import pytest
import torch

from mini_infer.models.weights import load_model


@pytest.mark.integration
@torch.inference_mode()
def test_qwen3_logits():
    transformers = pytest.importorskip("transformers")

    model_id = "Qwen/Qwen3-0.6B"
    device = os.environ.get("MINI_INFER_DEVICE", "cpu")

    print(f"\nModel: {model_id}")
    print(f"Device: {device}")

    print("\n[1/4] Loading mini-infer model...", flush=True)
    start = time.perf_counter()

    model = load_model(model_id, device=device)

    print(f"Loaded in {time.perf_counter() - start:.2f}s")

    print("\n[2/4] Loading reference model...", flush=True)
    start = time.perf_counter()

    reference = (
        transformers.AutoModelForCausalLM
        .from_pretrained(
            model_id,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )

    print(f"Loaded in {time.perf_counter() - start:.2f}s")

    print("\n[3/4] Loading tokenizer...", flush=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id
    )

    print("\n[4/4] Comparing logits...", flush=True)

    prompts = [
        "Hello",
        "The capital of France is",
        "请解释 KV Cache。",
    ]

    for prompt in prompts:
        ids = tokenizer(
            prompt,
            return_tensors="pt",
        ).input_ids.to(device)

        print(f"\nPrompt: {prompt}")
        print(f"Input tokens: {ids.shape[-1]}")

        start = time.perf_counter()
        expected = reference(ids, use_cache=False).logits
        print(f"Reference forward: {time.perf_counter() - start:.3f}s")

        start = time.perf_counter()
        actual = model(ids)
        print(f"Mini-infer forward: {time.perf_counter() - start:.3f}s")

        diff = (actual - expected).abs()

        print(f"Max absolute error: {diff.max().item():.8f}")
        print(f"Mean absolute error: {diff.mean().item():.8f}")

        torch.testing.assert_close(
            actual,
            expected,
            atol=1e-3,
            rtol=1e-3,
        )

        print("PASS")