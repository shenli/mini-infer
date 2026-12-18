"""Compare complete, warmed text generation on the same Ubuntu CUDA workload."""

import gc
import json
import statistics
import time
from pathlib import Path

import torch

from benchmarks.benchmark_generation import make_prompts
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams

BATCH, LENGTH, WARMUP, REPEATS = 16, 128, 2, 5
MODES = ("uncached", "contiguous", "paged", "batched", "graph")


def measure(mode):
    paged = mode in ("paged", "batched", "graph")
    engine = Engine(
        EngineConfig(
            device="cuda",
            dtype=torch.bfloat16,
            max_running_requests=BATCH,
            enable_kv_cache=mode != "uncached",
            kv_cache_type="paged" if paged else "contiguous",
            kv_cache_capacity=32768,
            attention_backend="flashinfer" if paged else "naive",
            prefill_backend="flashinfer" if paged else "grouped",
            enable_batched_kv_write=mode == "batched",
            enable_cuda_graph=mode == "graph",
        )
    )
    prompts = make_prompts(engine.tokenizer, BATCH, LENGTH)
    params = SamplingParams(temperature=0, max_new_tokens=LENGTH, ignore_eos=True)
    # Static generation returns only strings. Record the same IDs at the
    # detokenization boundary in both APIs, before special tokens disappear.
    decode = engine.tokenizer.decode
    outputs = []

    def record(ids, **kwargs):
        outputs.append(list(ids))
        return decode(ids, **kwargs)

    engine.tokenizer.decode = record
    runner = engine.model_runner
    runs = []
    for i in range(WARMUP + REPEATS):
        outputs.clear()
        graphs = runner.cuda_graph_forward_count
        batched = runner.eager_batched_write_forward_count
        manager = engine.cuda_graph_manager
        captures = len(manager.capture_setup_ms) if manager else 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if paged:
            requests = [engine.add_request(p, params) for p in prompts]
            while engine.has_pending_requests():
                engine.step()
            texts = [
                engine.tokenizer.decode(r.output_ids, skip_special_tokens=True)
                for r in requests
            ]
        else:
            texts = engine.generate_batch(prompts, params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(texts) == len(outputs) == BATCH
        assert all(len(ids) == LENGTH for ids in outputs)
        if i < WARMUP:
            continue
        if manager:
            assert len(manager.capture_setup_ms) == captures
        runs.append(
            dict(
                seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                replays=runner.cuda_graph_forward_count - graphs,
                batched_writes=runner.eager_batched_write_forward_count - batched,
                ids=outputs.copy(),
            )
        )
    return runs


def main():
    data = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        model=EngineConfig.model_name,
        dtype="bfloat16",
        prompt=" hello" * LENGTH,
        batch=BATCH,
        output_length=LENGTH,
        warmup=WARMUP,
        repeats=REPEATS,
        runs={},
    )
    path = Path("build/end-to-end.json")
    path.parent.mkdir(exist_ok=True)
    for mode in MODES:
        runs = measure(mode)
        data["runs"][mode] = runs
        ref = data["runs"]["uncached"][0]["ids"]
        matches = sum(r["ids"] == ref for r in runs)
        rate = statistics.median(BATCH * LENGTH / r["seconds"] for r in runs)
        print(f"{mode} {rate:.2f} tok/s, {matches}/{REPEATS} match", flush=True)
        path.write_text(json.dumps(data) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
