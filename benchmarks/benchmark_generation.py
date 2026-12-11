import argparse
import json
import math
import statistics
import time

from dataclasses import replace
from pathlib import Path

import torch

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


def synchronize(device):
    device = torch.device(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def percentile(values, p):
    if not values:
        return 0.0

    values = sorted(values)
    index = math.ceil(len(values) * p) - 1

    return values[index]


def make_prompts(tokenizer, batch_size, prompt_len):
    prompt = " hello" * prompt_len

    ids = tokenizer(prompt).input_ids

    if len(ids) != prompt_len:
        raise ValueError(
            f"Expected {prompt_len} prompt tokens, "
            f"got {len(ids)}"
        )

    return [prompt] * batch_size


def benchmark_once(engine, prompts, params):
    device = torch.device(engine.config.device)

    timestamps = []
    token_counts = []

    def on_step(generated_tokens: int):
        timestamps.append(time.perf_counter())
        token_counts.append(generated_tokens)

    # Ensure previous GPU operations have completed.
    synchronize(device)

    baseline_memory = None

    if device.type == "cuda":
        baseline_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    outputs = engine.generate_batch(
        prompts,
        params,
        on_step=on_step,
    )

    synchronize(device)

    end = time.perf_counter()

    elapsed = end - start

    if not timestamps:
        raise RuntimeError("No tokens generated")

    total_tokens = sum(token_counts)

    expected_tokens = (
        len(prompts) * params.max_new_tokens
    )

    assert total_tokens == expected_tokens, (
        f"Expected {expected_tokens} tokens, "
        f"got {total_tokens}"
    )

    ttft = timestamps[0] - start

    itls = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
    ]

    tpot = (
        statistics.mean(itls)
        if itls else 0.0
    )

    peak_memory = None
    extra_memory = None

    if device.type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(device)

        peak_memory = peak_bytes / 1024**2

        extra_memory = (
            peak_bytes - baseline_memory
        ) / 1024**2

    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": tpot * 1000,
        "itl_p50_ms": percentile(itls, 0.50) * 1000,
        "itl_p95_ms": percentile(itls, 0.95) * 1000,
        "e2e_ms": elapsed * 1000,
        "throughput": total_tokens / elapsed,
        "output_tokens": total_tokens,
        "peak_memory_mb": peak_memory,
        "extra_memory_mb": extra_memory,
    }, outputs


def summarize(results):
    summary = {}

    for key in results[0]:
        values = [
            result[key]
            for result in results
            if result[key] is not None
        ]

        summary[key] = (
            statistics.median(values)
            if values else None
        )

    return summary


def benchmark(
    engine,
    prompts,
    params,
    enable_kv_cache,
    kv_cache_type,
    warmup,
    repeats,
):
    engine.config = replace(
        engine.config,
        enable_kv_cache=enable_kv_cache,
        kv_cache_type=kv_cache_type,
    )

    mode = (
        f"{kv_cache_type.capitalize()} KV Cache"
        if enable_kv_cache
        else "Without KV Cache"
    )

    print(f"\nBenchmarking: {mode}")

    # Warmup runs are not measured.
    for i in range(warmup):
        print(f"  Warmup {i + 1}/{warmup}")

        engine.generate_batch(prompts, params)

    results = []
    outputs = None

    for i in range(repeats):
        metrics, outputs = benchmark_once(
            engine,
            prompts,
            params,
        )

        results.append(metrics)

        print(
            f"  Run {i + 1}/{repeats}: "
            f"{metrics['throughput']:.2f} tokens/s"
        )

    return summarize(results), outputs


def print_comparison(results):
    
    metrics = [
        ("TTFT (ms)", "ttft_ms"),
        ("TPOT (ms)", "tpot_ms"),
        ("ITL P50 (ms)", "itl_p50_ms"),
        ("ITL P95 (ms)", "itl_p95_ms"),
        ("E2E (ms)", "e2e_ms"),
        ("Throughput (tok/s)", "throughput"),
        ("Peak Memory (MiB)", "peak_memory_mb"),
        ("Extra Memory (MiB)", "extra_memory_mb"),
    ]

    header = f"{'Metric':<24}"

    for name in results:
        header += f"{name:>18}"

    print("\n" + header)
    print("-" * len(header))

    for name, key in metrics:
        row = f"{name:<24}"

        for result in results.values():
            value = result[key]

            if value is None:
                row += f"{'N/A':>18}"
            else:
                row += f"{value:>18.2f}"

        print(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device", default="cpu"
    )

    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default=None,
    )

    parser.add_argument(
        "--batch-size", type=int, default=1
    )

    parser.add_argument(
        "--prompt-len", type=int, default=128
    )

    parser.add_argument(
        "--output-len", type=int, default=32
    )

    parser.add_argument(
        "--warmup", type=int, default=1
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    parser.add_argument(
        "--json", type=str, default=None
    )

    parser.add_argument(
        "--cache-types",
        nargs="+",
        choices=["none", "contiguous", "preallocated"],
        default=["none", "contiguous", "preallocated"],
    )

    args = parser.parse_args()

    if min(
        args.batch_size,
        args.prompt_len,
        args.output_len,
        args.repeats,
    ) <= 0 or args.warmup < 0:
        parser.error("Invalid benchmark arguments")

    config = EngineConfig(
        device=args.device,
        max_seq_len=args.prompt_len + args.output_len,
    )

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    if args.dtype is not None:
        config = replace(
            config,
            dtype=dtype_map[args.dtype],
        )

    # Load model weights only once.
    engine = Engine(config)

    if (
        config.max_seq_len
        > engine.model.config.max_position_embeddings
    ):
        raise ValueError("Sequence exceeds model limit")

    prompts = make_prompts(
        engine.tokenizer,
        args.batch_size,
        args.prompt_len,
    )

    params = SamplingParams(
        temperature=0,
        max_new_tokens=args.output_len,
        ignore_eos=True,
    )

    print(f"Model: {config.model_name}")
    print(f"Device: {config.device}")
    print(f"Dtype: {config.dtype}")
    print(f"Batch size: {args.batch_size}")
    print(f"Prompt length: {args.prompt_len}")
    print(f"Output length: {args.output_len}")

    results = {}
    all_outputs = {}

    for cache_type in args.cache_types:
        metrics, outputs = benchmark(
            engine,
            prompts,
            params,
            enable_kv_cache=(cache_type != "none"),
            kv_cache_type=(
                "contiguous"
                if cache_type == "none"
                else cache_type
            ),
            warmup=args.warmup,
            repeats=args.repeats,
        )

        results[cache_type] = metrics
        all_outputs[cache_type] = outputs

    print_comparison(results)

    reference = next(iter(all_outputs.values()))

    texts_match = all(
        outputs == reference
        for outputs in all_outputs.values()
    )

    print("\nGenerated texts match:", texts_match)
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)

        result = {
            "environment": {
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "gpu": (
                    torch.cuda.get_device_name(
                    torch.device(config.device)
                )
                if torch.device(config.device).type == "cuda"
                else None
                ),
            },
            "model": config.model_name,
            "device": str(config.device),
            "dtype": str(config.dtype),
            "workload": vars(args),
            "results": results,
            "generated_texts_match": (
                texts_match if len(all_outputs) > 1 else None
            ),
        }

        path.write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )

        print(f"\nResults saved to {path}")


if __name__ == "__main__":
    main()
