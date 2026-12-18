"""Reproducible serving benchmark for mini-infer (M3–M10)."""

import argparse
import hashlib
import json
import random
import statistics
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams

# Match the specific CUTLASS warnings seen during FlashInfer's import, even
# if its warning stacklevel attributes them to a different Python module.
# Both FlashInfer imports are lazy, so this runs before either import.
warnings.filterwarnings(
    "ignore",
    message=r"(?:cutlass\.utils\.|Arch from arch\.py).*is deprecated;.*",
    category=Warning,
)


@dataclass(frozen=True)
class Workload:
    prompt: str
    prompt_len: int
    output_len: int
    arrival_ms: float = 0
    kind: str = "default"


def make_workloads(args, tokenizer):
    """Keep legacy workload by default; explicit lengths enable scaling."""
    rng = random.Random(args.seed)
    legacy_prompts = [32, 128, 64, 256, 32, 64, 128, 256]
    legacy_outputs = [8, 32, 16, 64, 16, 32, 8, 48]
    workloads = []
    for i in range(args.num_requests):
        if args.prompt_len is None:
            p = legacy_prompts[i % len(legacy_prompts)] if args.variable_prompt else 128
        elif args.variable_prompt:
            p = rng.randint(max(1, args.prompt_len // 4), args.prompt_len)
        else:
            p = args.prompt_len

        if args.output_len is None:
            o = legacy_outputs[i % len(legacy_outputs)]
        elif args.variable_output:
            o = rng.randint(max(1, args.output_len // 4), args.output_len)
        else:
            o = args.output_len

        prompt = " hello" * p
        actual = len(tokenizer([prompt], padding=False).input_ids[0])
        if actual != p:
            raise ValueError(
                f"Synthetic prompt expected {p} tokens, tokenizer produced {actual}. "
                "Adjust the synthetic prompt generator for this tokenizer."
            )
        workloads.append(
            Workload(
                prompt=prompt,
                prompt_len=actual,
                output_len=o,
                arrival_ms=(i // args.arrival_burst_size) * args.arrival_interval_ms,
            )
        )
    return workloads


def make_mixed_prefill_decode_workloads(
    tokenizer,
) -> list[Workload]:

    workloads = []

    def make_prompt(length: int) -> str:

        prompt = " hello" * length

        actual_ids = tokenizer(prompt).input_ids

        assert len(actual_ids) == length

        return prompt

    # Short prompts with long outputs.
    for _ in range(4):
        workloads.append(
            Workload(
                prompt=make_prompt(128),
                prompt_len=128,
                output_len=128,
                arrival_ms=0,
                kind="short",
            )
        )

    # Long prompts arrive during decode.
    for i in range(8):
        workloads.append(
            Workload(
                prompt=make_prompt(1920),
                prompt_len=1920,
                output_len=1,
                arrival_ms=50 + (i // 2) * 100,
                kind="long",
            )
        )

    return workloads


def make_shared_prefix_workloads(
    tokenizer,
    num_requests: int,
    prompt_len: int,
    shared_prefix_len: int,
    output_len: int,
    arrival_interval_ms: float,
    arrival_burst_size: int,
):

    if not 0 <= shared_prefix_len < prompt_len:
        raise ValueError("Invalid shared prefix length")

    prefix_ids = tokenizer.encode(
        " hello",
        add_special_tokens=False,
    )

    suffix_ids = tokenizer.encode(
        " world",
        add_special_tokens=False,
    )

    if len(prefix_ids) != 1 or len(suffix_ids) != 1:
        raise ValueError("Expected single-token text fragments")

    prefix = prefix_ids * shared_prefix_len

    filler = suffix_ids * (prompt_len - shared_prefix_len - 1)

    workloads = []

    # Find distinct single-token suffix markers.
    for token_id in sorted(set(tokenizer.get_vocab().values())):
        if token_id in prefix_ids + suffix_ids:
            continue

        piece = tokenizer.decode(
            [token_id],
            clean_up_tokenization_spaces=False,
        )

        if not (piece.startswith(" ") and piece[1:].isascii() and piece[1:].isalpha()):
            continue

        token_ids = prefix + [token_id] + filler

        prompt = tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False,
        )

        # Verify tokenizer round-trip.
        actual_ids = tokenizer(prompt).input_ids

        if actual_ids != token_ids:
            continue

        i = len(workloads)

        workloads.append(
            Workload(
                prompt=prompt,
                prompt_len=len(actual_ids),
                output_len=output_len,
                arrival_ms=(i // arrival_burst_size) * arrival_interval_ms,
            )
        )

        if len(workloads) == num_requests:
            break

    if len(workloads) != num_requests:
        raise RuntimeError("Cannot construct exact token workloads")

    return workloads


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def is_cuda(device):
    return torch.device(device).type == "cuda"


def assert_idle(engine):
    assert not engine.has_pending_requests()

    if engine.config.kv_cache_type == "paged":
        manager = engine.kv_cache_manager

        assert engine.request_pool.mapping == {}

        assert manager.available_size + manager.cached_size == (
            engine.config.kv_cache_capacity
        )

        assert manager.evictable_size == manager.cached_size


def percentile(values, p):
    """Linear interpolation; works for small samples and single observations."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * p / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_stats(metrics, name, values):
    metrics[f"mean_{name}_ms"] = statistics.mean(values) if values else None
    for p in (50, 95, 99):
        metrics[f"{name}_p{p}_ms"] = percentile(values, p)
    metrics[f"max_{name}_ms"] = max(values) if values else None


def benchmark(engine, workloads, mode):
    """One drained run. Timing includes queuing, tokenization and scheduling."""
    reset_benchmark_state(engine)
    token_times: dict[int, list[float]] = {}
    pure_decode_step_times = []
    pure_decode_tokens = 0
    assert_idle(engine)
    runner = engine.model_runner
    graph_manager = engine.cuda_graph_manager

    graph_count_before = (
        len(graph_manager.captured_batch_sizes) if graph_manager is not None else 0
    )

    pending = deque(enumerate(workloads))
    requests = {}
    request_index = {}
    unseen_first = set()
    first_token_times = {}
    finish_times = {}
    device = engine.config.device
    cuda = is_cuda(device)

    synchronize(device)
    if cuda:
        baseline_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    while pending or engine.has_pending_requests():
        now_ms = (time.perf_counter() - start) * 1000
        # Wave waits for all requests in the current wave to complete.
        # Continuous submits all arrived requests to the scheduler.
        if mode == "continuous" or not engine.has_pending_requests():
            admitted = 0
            while pending:
                idx, workload = pending[0]
                if workload.arrival_ms > now_ms:
                    break
                if mode == "wave" and admitted >= engine.config.max_running_requests:
                    break
                pending.popleft()
                req = engine.add_request(
                    workload.prompt,
                    SamplingParams(
                        temperature=0,
                        max_new_tokens=workload.output_len,
                        ignore_eos=True,
                    ),
                )
                requests[idx] = req
                token_times[idx] = []
                request_index[id(req)] = idx
                unseen_first.add(idx)
                admitted += 1

        if not engine.has_pending_requests():
            if pending:
                remaining = pending[0][1].arrival_ms / 1000 - (
                    time.perf_counter() - start
                )
                if remaining > 0:
                    time.sleep(remaining)
            continue

        prefill_before = runner.prefill_forward_count
        decode_before = runner.decode_forward_count
        decode_requests_before = runner.decode_request_count

        step_start = time.perf_counter()

        finished = engine.step()

        # Include device completion in the pure-decode interval as well.
        synchronize(device)
        step_elapsed = time.perf_counter() - step_start

        prefill_delta = runner.prefill_forward_count - prefill_before

        decode_delta = runner.decode_forward_count - decode_before

        decode_requests_delta = runner.decode_request_count - decode_requests_before

        # Record scheduler steps containing decode only.
        if prefill_delta == 0 and decode_delta > 0:
            pure_decode_step_times.append(step_elapsed)

            pure_decode_tokens += decode_requests_delta
        # Observe tokens after GPU completion. This measures the current
        # synchronous step-based engine, not an overlapped production server.
        now = time.perf_counter() - start

        for idx, req in requests.items():
            timestamps = token_times[idx]

            new_tokens = len(req.output_ids) - len(timestamps)

            # One request produces at most one output token
            # per scheduler iteration.
            assert new_tokens in (0, 1)

            if new_tokens == 1:
                timestamps.append(now)

        for idx in tuple(unseen_first):
            if requests[idx].output_ids:
                first_token_times[idx] = now
                unseen_first.remove(idx)
        for req in finished:
            finish_times[request_index[id(req)]] = now

    synchronize(device)
    elapsed = time.perf_counter() - start
    memory = {}
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)
        mib = 1024**2
        memory = {
            "baseline_allocated_mib": baseline_bytes / mib,
            "peak_allocated_mib": peak / mib,
            "extra_peak_allocated_mib": (peak - baseline_bytes) / mib,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib,
        }

    assert len(requests) == len(workloads)
    ttfts, tpots, latencies = [], [], []
    total_tokens = 0
    per_request = []
    outputs = {}
    for idx, workload in enumerate(workloads):
        req = requests[idx]
        arrival = workload.arrival_ms / 1000
        first, end = first_token_times[idx], finish_times[idx]
        output_len = len(req.output_ids)
        assert output_len == workload.output_len, (
            f"Unexpected output length for request {idx}"
        )
        total_tokens += output_len
        ttft = (first - arrival) * 1000
        e2e = (end - arrival) * 1000
        tpot = (end - first) / (output_len - 1) * 1000 if output_len > 1 else None
        ttfts.append(ttft)
        latencies.append(e2e)
        if tpot is not None:
            tpots.append(tpot)
        per_request.append(
            {
                "request_index": idx,
                "prompt_len": workload.prompt_len,
                "output_len": output_len,
                "arrival_ms": workload.arrival_ms,
                "ttft_ms": ttft,
                "tpot_ms": tpot,
                "e2e_ms": e2e,
            }
        )
        outputs[idx] = list(req.output_ids)

    metrics = {
        "elapsed_s": elapsed,
        "output_throughput": total_tokens / elapsed,
        "request_throughput": len(requests) / elapsed,
        "input_tokens": sum(w.prompt_len for w in workloads),
        "output_tokens": total_tokens,
    }
    metrics["input_throughput"] = metrics["input_tokens"] / elapsed
    latency_stats(metrics, "ttft", ttfts)
    latency_stats(metrics, "tpot", tpots)
    latency_stats(metrics, "e2e", latencies)
    metrics.update(
        {
            "model_forward_count": runner.forward_count,
            "decode_forward_count": runner.decode_forward_count,
            "avg_decode_batch_size": runner.decode_request_count
            / max(1, runner.decode_forward_count),
            "decode_request_count": runner.decode_request_count,
            **memory,
        }
    )
    metrics.update(
        {
            "prefill_forward_count": runner.prefill_forward_count,
            "prefill_request_count": runner.prefill_request_count,
            "prefill_token_count": runner.prefill_token_count,
            "avg_prefill_batch_size": (
                runner.prefill_request_count / max(1, runner.prefill_forward_count)
            ),
        }
    )

    # for radixcache, prefix reuse and kv_cache manager
    input_tokens = metrics["input_tokens"]

    computed_tokens = engine.model_runner.prefill_token_count

    cached_tokens = input_tokens - computed_tokens

    assert 0 <= cached_tokens <= input_tokens

    metrics["cached_prefix_tokens"] = cached_tokens

    metrics["computed_prefill_tokens"] = computed_tokens

    metrics["prefix_cache_hit_rate_pct"] = cached_tokens / max(1, input_tokens) * 100

    manager = engine.kv_cache_manager

    if manager is not None:
        metrics["cached_tokens_end"] = manager.cached_size

        metrics["free_kv_slots_end"] = manager.available_size

    short_itls = []
    short_tpots = []
    long_ttfts = []

    for idx, req in requests.items():
        workload = workloads[idx]
        timestamps = token_times[idx]

        assert len(timestamps) == len(req.output_ids)

        if workload.kind == "short":
            itls = [
                (current - previous) * 1000
                for previous, current in zip(
                    timestamps,
                    timestamps[1:],
                )
            ]

            short_itls.extend(itls)

            if itls:
                short_tpots.append(statistics.mean(itls))

        elif workload.kind == "long":
            arrival = workload.arrival_ms / 1000

            ttft = (timestamps[0] - arrival) * 1000

            long_ttfts.append(ttft)

    if short_itls:
        metrics["short_itl_mean_ms"] = statistics.mean(short_itls)

        metrics["short_itl_p50_ms"] = percentile(short_itls, 50)

        metrics["short_itl_p95_ms"] = percentile(short_itls, 95)

        metrics["short_itl_p99_ms"] = percentile(short_itls, 99)

        metrics["short_itl_max_ms"] = max(short_itls)

        metrics["short_mean_tpot_ms"] = statistics.mean(short_tpots)

    if long_ttfts:
        metrics["long_mean_ttft_ms"] = statistics.mean(long_ttfts)

        metrics["long_ttft_p95_ms"] = percentile(long_ttfts, 95)

        metrics["long_ttft_max_ms"] = max(long_ttfts)

    metrics["avg_prefill_tokens_per_forward"] = runner.prefill_token_count / max(
        1, runner.prefill_forward_count
    )

    metrics["mixed_forward_count"] = runner.mixed_forward_count

    metrics["mixed_forward_pct"] = (
        runner.mixed_forward_count / max(1, runner.forward_count) * 100
    )

    metrics["pure_decode_forward_count"] = (
        runner.decode_forward_count - runner.mixed_forward_count
    )

    metrics["pure_prefill_forward_count"] = (
        runner.prefill_forward_count - runner.mixed_forward_count
    )

    assert runner.forward_count == (
        runner.decode_forward_count
        + runner.prefill_forward_count
        - runner.mixed_forward_count
    )

    # Metrics for CUDA Graph
    metrics["cuda_graph_forward_count"] = runner.cuda_graph_forward_count

    metrics["eager_batched_write_forward_count"] = (
        runner.eager_batched_write_forward_count
    )
    metrics["eager_forward_count"] = runner.eager_forward_count

    metrics["cuda_graph_hit_rate_pct"] = (
        100.0 * runner.cuda_graph_forward_count / max(1, runner.forward_count)
    )

    metrics["decode_graph_hit_rate_pct"] = (
        100.0 * runner.cuda_graph_forward_count / max(1, runner.decode_forward_count)
    )

    graph_count_after = (
        len(graph_manager.captured_batch_sizes) if graph_manager is not None else 0
    )

    metrics["captured_graph_count"] = graph_count_after

    metrics["new_graph_captures"] = graph_count_after - graph_count_before

    pure_decode_elapsed = sum(pure_decode_step_times)

    metrics["pure_decode_step_count"] = len(pure_decode_step_times)

    metrics["pure_decode_elapsed_s"] = pure_decode_elapsed

    metrics["pure_decode_throughput"] = (
        pure_decode_tokens / pure_decode_elapsed if pure_decode_elapsed > 0 else 0
    )

    metrics["mean_decode_step_ms"] = (
        statistics.mean(pure_decode_step_times) * 1000 if pure_decode_step_times else 0
    )
    assert_idle(engine)
    return {"metrics": metrics, "outputs": outputs, "requests": per_request}


def reset_benchmark_state(engine):
    assert_idle(engine)

    if engine.config.kv_cache_type == "paged":
        manager = engine.kv_cache_manager

        manager.ensure_capacity(engine.config.kv_cache_capacity)

        assert manager.cached_size == 0
        assert manager.available_size == (engine.config.kv_cache_capacity)

    engine.model_runner.reset_stats()


def compare_outputs(wave, continuous, tokenizer):
    """Report only the first differing token per request."""
    mismatches = []
    for idx in sorted(set(wave) | set(continuous)):
        a, b = wave.get(idx, []), continuous.get(idx, [])
        if a == b:
            continue
        pos = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        a_token = a[pos] if pos < len(a) else None
        b_token = b[pos] if pos < len(b) else None
        mismatches.append(
            {
                "request_index": idx,
                "first_different_token_index": pos,
                "wave_token_id": a_token,
                "continuous_token_id": b_token,
                "wave_token": tokenizer.decode([a_token])
                if a_token is not None
                else None,
                "continuous_token": tokenizer.decode([b_token])
                if b_token is not None
                else None,
                "wave_output_len": len(a),
                "continuous_output_len": len(b),
            }
        )
    return mismatches


@torch.inference_mode()
def diagnose_mismatches(engine, workloads, wave, mismatches):
    """Untimed single-request no-cache replay at the shared prefix.

    This measures the baseline logits in the current model dtype. It is a
    diagnostic, not a proof of correctness or a capture of both batch logits.
    """
    reports = []
    for mismatch in mismatches:
        idx = mismatch["request_index"]
        pos = mismatch["first_different_token_index"]
        ids = engine.tokenizer([workloads[idx].prompt], padding=False).input_ids[0]
        prefix = ids + wave[idx][:pos]
        input_ids = torch.tensor(
            [prefix], dtype=torch.long, device=engine.config.device
        )
        logits = engine.model(input_ids, last_token_only=True)[0, -1].float()
        top_values, top_ids = torch.topk(logits, k=min(5, logits.numel()))
        w, c = mismatch["wave_token_id"], mismatch["continuous_token_id"]
        wave_logit = logits[w].item() if w is not None else None
        continuous_logit = logits[c].item() if c is not None else None
        report = {
            **mismatch,
            "reference_top_tokens": [
                {"id": token, "text": engine.tokenizer.decode([token]), "logit": val}
                for token, val in zip(top_ids.tolist(), top_values.tolist())
            ],
            "reference_top1_top2_margin": (top_values[0] - top_values[1]).item()
            if top_values.numel() > 1
            else None,
            "reference_wave_token_logit": wave_logit,
            "reference_continuous_token_logit": continuous_logit,
            "reference_token_logit_gap": abs(wave_logit - continuous_logit)
            if wave_logit is not None and continuous_logit is not None
            else None,
        }
        reports.append(report)
        print(
            f"  No-cache replay request {idx}, token {pos}: "
            f"top1={report['reference_top_tokens'][0]['id']}, "
            f"top1/top2 margin={report['reference_top1_top2_margin']}, "
            f"two selected logits gap={report['reference_token_logit_gap']}"
        )
    synchronize(engine.config.device)
    return reports


def summarize(runs):
    out = {}
    for key in runs[0]["metrics"]:
        values = [r["metrics"][key] for r in runs if r["metrics"][key] is not None]
        out[key] = (
            {
                "median": statistics.median(values),
                "mean": statistics.mean(values),
                "min": min(values),
                "max": max(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
            if values
            else None
        )
    return out


def fmt(stats):
    if stats is None:
        return "N/A"
    return f"{stats['median']:.2f} [{stats['min']:.2f}, {stats['max']:.2f}]"


def print_comparison(summaries):
    modes = list(summaries)
    print("\nMetric (median [min, max] of measured runs)")
    print(f"{'Metric':<28}" + "".join(f"{m.title():>28}" for m in modes))
    print("-" * (28 * (len(modes) + 1)))
    for key in summaries[modes[0]]:
        print(f"{key:<28}" + "".join(f"{fmt(summaries[m][key]):>28}" for m in modes))
    if set(modes) == {"wave", "continuous"}:
        a = summaries["wave"]["output_throughput"]["median"]
        b = summaries["continuous"]["output_throughput"]["median"]
        print(f"\nContinuous/Wave throughput: {b / a:.2f}x")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--max-running-requests", type=int, default=4)
    p.add_argument("--variable-prompt", action="store_true")
    p.add_argument("--variable-output", action="store_true")
    p.add_argument(
        "--cache-type", choices=["contiguous", "preallocated", "paged"], default="paged"
    )
    p.add_argument("--decode-mode", choices=["grouped", "padded"], default="padded")
    p.add_argument("--kv-cache-capacity", type=int, default=4096)
    p.add_argument(
        "--attention-backend",
        choices=["naive", "paged_reference", "flashinfer"],
        default="naive",
    )
    p.add_argument("--num-requests", type=int, default=8)
    p.add_argument(
        "--prompt-len",
        type=int,
        help="Exact length, or upper bound with --variable-prompt",
    )
    p.add_argument(
        "--output-len",
        type=int,
        help="Exact length, or upper bound with --variable-output",
    )
    p.add_argument(
        "--arrival-interval-ms",
        type=float,
        default=20.0,
        help="0 for all requests arriving together",
    )
    p.add_argument("--arrival-burst-size", type=int, default=2)
    p.add_argument("--warmup", type=int, default=2, help="Untimed runs per mode")
    p.add_argument("--repeats", type=int, default=5, help="Measured runs per mode")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=["both", "wave", "continuous"], default="both")
    p.add_argument(
        "--json",
        type=Path,
        help="Save raw runs, per-request metrics, token IDs and summary",
    )
    p.add_argument(
        "--diagnose-mismatch",
        action="store_true",
        help="Untimed no-cache logit replay for first mismatching measured pair",
    )
    p.add_argument(
        "--strict-match",
        action="store_true",
        help="Exit nonzero if any wave/continuous pair differs",
    )
    p.add_argument(
        "--prefill-backend",
        choices=["grouped", "packed_reference", "flashinfer"],
        default="grouped",
    )
    p.add_argument("--enable-prefix-cache", action="store_true")
    p.add_argument("--shared-prefix-len", type=int, default=None)
    p.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
    )

    p.add_argument(
        "--mixed-prefill-decode",
        action="store_true",
    )
    p.add_argument(
        "--enable-mixed-batch",
        action="store_true",
        help="Execute prefill and decode in a single forward",
    )
    p.add_argument(
        "--enable-cuda-graph",
        action="store_true",
    )

    p.add_argument(
        "--cuda-graph-batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
    )
    p.add_argument(
        "--enable-batched-kv-write",
        action="store_true",
    )
    args = p.parse_args()
    for name in (
        "num_requests",
        "max_running_requests",
        "kv_cache_capacity",
        "arrival_burst_size",
        "repeats",
    ):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("prompt_len", "output_len"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.arrival_interval_ms < 0:
        p.error("Warmup and arrival interval must be non-negative")
    if args.attention_backend != "naive" and args.cache_type != "paged":
        p.error("Paged attention requires --cache-type paged")
    if args.attention_backend == "flashinfer" and (
        not is_cuda(args.device) or args.dtype != "bfloat16"
    ):
        p.error("This demo supports FlashInfer with CUDA and bfloat16")
    if args.mode != "both" and (args.strict_match or args.diagnose_mismatch):
        p.error("Mismatch diagnostics require --mode both")
    return args


def main():
    args = parse_args()
    print(
        "Mixed batching:",
        args.enable_mixed_batch,
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    engine = Engine(
        EngineConfig(
            device=args.device,
            dtype=dtype,
            max_running_requests=args.max_running_requests,
            enable_kv_cache=True,
            kv_cache_type=args.cache_type,
            kv_cache_capacity=args.kv_cache_capacity,
            enable_padded_decode=args.decode_mode == "padded",
            attention_backend=args.attention_backend,
            prefill_backend=args.prefill_backend,
            enable_prefix_cache=args.enable_prefix_cache,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_mixed_batch=args.enable_mixed_batch,
            enable_cuda_graph=args.enable_cuda_graph,
            cuda_graph_batch_sizes=tuple(args.cuda_graph_batch_sizes),
            enable_batched_kv_write=args.enable_batched_kv_write,
        )
    )

    if args.mixed_prefill_decode:
        workloads = make_mixed_prefill_decode_workloads(engine.tokenizer)
    elif args.shared_prefix_len is not None:
        workloads = make_shared_prefix_workloads(
            tokenizer=engine.tokenizer,
            num_requests=args.num_requests,
            prompt_len=args.prompt_len,
            shared_prefix_len=args.shared_prefix_len,
            output_len=args.output_len,
            arrival_interval_ms=args.arrival_interval_ms,
            arrival_burst_size=args.arrival_burst_size,
        )
    else:
        workloads = make_workloads(args, engine.tokenizer)
    lengths = [w.prompt_len + w.output_len for w in workloads]
    limit = min(engine.config.max_seq_len, engine.model.config.max_position_embeddings)
    if max(lengths) > limit:
        raise ValueError(f"Workload exceeds model/engine sequence limit ({limit})")
    if args.cache_type == "paged":
        if max(lengths) > args.kv_cache_capacity:
            raise ValueError("A single request exceeds KV cache capacity")
        worst = sum(sorted(lengths, reverse=True)[: args.max_running_requests])
        if worst > args.kv_cache_capacity:
            print(
                f"Capacity ({args.kv_cache_capacity}) may reduce concurrency; "
                f"worst-case reserved tokens for requested concurrency: {worst}"
            )
    workload_rows = [
        {
            "prompt_len": w.prompt_len,
            "output_len": w.output_len,
            "arrival_ms": w.arrival_ms,
            "prompt_sha256": hashlib.sha256(w.prompt.encode()).hexdigest(),
        }
        for w in workloads
    ]
    workload_id = hashlib.sha256(
        json.dumps(workload_rows, sort_keys=True).encode()
    ).hexdigest()[:16]
    p_lens, o_lens = (
        [w.prompt_len for w in workloads],
        [w.output_len for w in workloads],
    )
    environment = {
        "model": engine.config.model_name,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device)
        if is_cuda(args.device)
        else None,
    }
    print(
        f"Model: {environment['model']}"
        f" | Device: {args.device} | Dtype: {args.dtype} | GPU: {environment['gpu']}"
    )
    print(
        f"Backend: {args.attention_backend}"
        f" | Cache: {args.cache_type} | Decode: {args.decode_mode}"
    )
    print(
        f"Workload: {workload_id}"
        f" | Requests: {len(workloads)} | Max running: {args.max_running_requests}"
    )
    print(
        f"Prompt length: {min(p_lens)}..{max(p_lens)}"
        f" | Output length: {min(o_lens)}..{max(o_lens)}"
    )
    print(
        f"Warmup: {args.warmup}"
        f" | Repeats: {args.repeats} | Arrival interval: {args.arrival_interval_ms} ms"
    )
    print(
        f"CUDA Graph: {args.enable_cuda_graph} | "
        f"Batch sizes: {args.cuda_graph_batch_sizes}"
    )
    modes = ["wave", "continuous"] if args.mode == "both" else [args.mode]
    runs = {mode: [] for mode in modes}

    # Alternate order to reduce systematic warm-cache/temperature bias.
    def order(i):
        return modes if i % 2 == 0 else modes[::-1]

    for i in range(args.warmup):
        for mode in order(i):
            print(f"Warmup {i + 1}/{args.warmup}: {mode}")
            benchmark(engine, workloads, mode)

    for i in range(args.repeats):
        for mode in order(i):
            result = benchmark(engine, workloads, mode)
            runs[mode].append(result)
            print(
                f"Run {i + 1}/{args.repeats}: {mode}: "
                f"{result['metrics']['output_throughput']:.2f} tokens/s"
            )

    summaries = {mode: summarize(runs[mode]) for mode in modes}
    print_comparison(summaries)
    comparisons = []
    repeat_consistency = {
        mode: [r["outputs"] == runs[mode][0]["outputs"] for r in runs[mode]]
        for mode in modes
    }
    for mode, consistent in repeat_consistency.items():
        print(
            f"{mode} repeat output consistency vs run 1:"
            f" {sum(consistent)}/{len(consistent)}"
        )

    diagnostics = []
    diagnostic_pair = None
    if args.mode == "both":
        for i, (wave_run, continuous_run) in enumerate(
            zip(runs["wave"], runs["continuous"])
        ):
            mismatches = compare_outputs(
                wave_run["outputs"], continuous_run["outputs"], engine.tokenizer
            )
            comparisons.append(
                {"run": i + 1, "match": not mismatches, "mismatches": mismatches}
            )
            print(
                f"\nRun {i + 1}: Generated token IDs match: {not mismatches} "
                f"({len(mismatches)}/{len(workloads)} differing requests)"
            )
            for mismatch in mismatches:
                print(
                    f"  Request {mismatch['request_index']},"
                    f" first differing generated token "
                    f"{mismatch['first_different_token_index']}: "
                    f"wave={mismatch['wave_token_id']} {mismatch['wave_token']!r}, "
                    f"continuous={mismatch['continuous_token_id']}"
                    f" {mismatch['continuous_token']!r}"
                )
            if mismatches and diagnostic_pair is None:
                diagnostic_pair = (i, wave_run["outputs"], mismatches)
        if args.diagnose_mismatch and diagnostic_pair is not None:
            i, outputs, mismatches = diagnostic_pair
            print(f"\nUntimed no-cache logit diagnostics for run {i + 1} (same dtype):")
            diagnostics = diagnose_mismatches(engine, workloads, outputs, mismatches)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 2,
            "environment": environment,
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "workload_id": workload_id,
            "workloads": workload_rows,
            "measurement": (
                "arrival-to-step-completion wall clock; synchronized step timing"
            ),
            "runs": runs,
            "summary": summaries,
            "comparisons": comparisons,
            "repeat_consistency": repeat_consistency,
            "diagnostics": diagnostics,
        }
        if engine.cuda_graph_manager is not None:
            data["capture_setup_ms"] = engine.cuda_graph_manager.capture_setup_ms
        args.json.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Results saved to {args.json}")
    assert_idle(engine)
    if args.strict_match and any(not item["match"] for item in comparisons):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
