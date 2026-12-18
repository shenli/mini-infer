"""Replay the first M9 request at the common prefix, outside both batch plans."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from mini_infer.models.weights import load_model


@torch.inference_mode()
def main():
    root = Path("benchmarks/results/m9")
    a, b = [
        json.loads((root / f"{mode}-budget-512.json").read_text())
        for mode in ("separate", "mixed")
    ]
    assert a["workloads"] == b["workloads"]
    x, y = [r["runs"]["continuous"][0]["outputs"]["0"] for r in (a, b)]
    index = next(i for i in range(len(x)) if x[i] != y[i])
    prompt = " hello" * a["workloads"][0]["prompt_len"]
    assert (
        hashlib.sha256(prompt.encode()).hexdigest()
        == (a["workloads"][0]["prompt_sha256"])
    )
    name = a["environment"]["model"]
    ids = AutoTokenizer.from_pretrained(name)(prompt).input_ids + x[:index]
    report = {"output_index": index, "candidates": [x[index], y[index]]}
    for dtype in (torch.float32, torch.bfloat16):
        model = load_model(name, device="cuda", dtype=dtype)
        tokens = torch.tensor([ids], device="cuda")
        scores = model(tokens, last_token_only=True)[0, 0].float()
        values, indices = scores.topk(2)
        report[str(dtype)] = {
            "top_ids": indices.tolist(),
            "margin": (values[0] - values[1]).item(),
            "candidate_logits": scores[report["candidates"]].tolist(),
        }
        del model
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
