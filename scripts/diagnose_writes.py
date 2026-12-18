"""Time the same fixed-length batch through four existing paths on Ubuntu CUDA."""

import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from benchmarks.benchmark_generation import make_prompts
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams

MODES = ("static", "grouped", "paged", "batched")
BATCH = 16
LENGTH = 128


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def run(engine, mode, prompts):
    params = SamplingParams(max_new_tokens=LENGTH, temperature=0, ignore_eos=True)
    runner = engine.model_runner
    # Both paged runs reuse the same loaded model, pool and FlashInfer wrappers.
    runner.enable_batched_kv_write = mode == "batched"
    before = runner.eager_batched_write_forward_count
    ids = []
    decode = engine.tokenizer.decode

    def record(tokens, **kwargs):
        ids.append(list(tokens))
        return decode(tokens, **kwargs)

    first = None

    def on_step(count):
        nonlocal first
        assert count == BATCH
        if first is None:
            first = now()

    engine.tokenizer.decode = record
    try:
        start = now()
        if mode == "static":
            engine.generate_batch(prompts, params, on_step=on_step)
        else:
            reqs = [engine.add_request(p, params) for p in prompts]
            engine.step()
            first = now()
            assert all(len(req.output_ids) == 1 for req in reqs)
            while engine.has_pending_requests():
                engine.step()
            for req in reqs:
                engine.tokenizer.decode(req.output_ids, skip_special_tokens=True)
        end = now()
    finally:
        engine.tokenizer.decode = decode
    assert len(ids) == BATCH and all(len(row) == LENGTH for row in ids)
    calls = runner.eager_batched_write_forward_count - before
    assert calls == (LENGTH - 1 if mode == "batched" else 0)
    assert not engine.has_pending_requests()
    if engine.kv_cache_manager:
        assert engine.kv_cache_manager.available_size == 32768
    return dict(
        mode=mode,
        first_ms=1000 * (first - start),
        remaining_ms=1000 * (end - first),
        batched_calls=calls,
        ids_sha256=digest(ids),
    )


def main():
    common = dict(device="cuda", dtype=torch.bfloat16, max_running_requests=BATCH)
    dense = Engine(EngineConfig(**common, enable_padded_decode=False))
    paged = Engine(
        EngineConfig(
            **common,
            kv_cache_type="paged",
            kv_cache_capacity=32768,
            attention_backend="flashinfer",
            prefill_backend="flashinfer",
        )
    )
    assert dense.model.config.num_hidden_layers == 28
    prompts = make_prompts(dense.tokenizer, BATCH, LENGTH)
    assert prompts == make_prompts(paged.tokenizer, BATCH, LENGTH)
    rows = []
    for i in range(8):
        for mode in MODES if i % 2 == 0 else reversed(MODES):
            e = dense if mode in ("static", "grouped") else paged
            r = run(e, mode, prompts)
            if i >= 2:
                rows.append(r)
        print("round", i + 1, flush=True)
    data = dict(
        model=dense.config.model_name,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        dtype="bfloat16",
        batch=BATCH,
        prompt=prompts[0],
        output_length=LENGTH,
        warmup=2,
        repeats=6,
        runs=rows,
    )
    out = Path("build/write-costs.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    for mode in MODES:
        runs = [r for r in rows if r["mode"] == mode]
        print(
            mode,
            *[
                statistics.median(r[k] for r in runs)
                for k in ("first_ms", "remaining_ms")
            ],
            runs[0]["ids_sha256"],
        )


if __name__ == "__main__":
    main()
