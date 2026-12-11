import argparse
import statistics
import time

from collections import deque
from dataclasses import dataclass

import torch

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


@dataclass
class Workload:
    prompt: str
    output_len: int
    arrival_ms: float = 0


def make_workloads(variable_prompt: bool):
    prompt_lens = (
        [32, 128, 64, 256, 32, 64, 128, 256]
        if variable_prompt
        else [128] * 8
    )

    output_lens = [
        8, 32, 16, 64,
        16, 32, 8, 48,
    ]

    return [
        Workload(
            prompt=" hello" * p,
            output_len=o,
            arrival_ms=(i // 2) * 20,
        )
        for i, (p, o) in enumerate(
            zip(prompt_lens, output_lens)
        )
    ]


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(engine, workloads, mode):

    pending = deque(enumerate(workloads))

    requests = {}
    first_token_times = {}
    finish_times = {}

    synchronize(engine.config.device)

    start = time.perf_counter()

    while pending or engine.has_pending_requests():

        now_ms = (
            time.perf_counter() - start
        ) * 1000

        # Continuous mode admits new requests
        # whenever they arrive.
        #
        # Wave mode waits for the current wave
        # to finish before admitting another.
        if (
            mode == "continuous"
            or not engine.has_pending_requests()
        ):
            admitted = 0

            while pending:
                idx, workload = pending[0]

                if workload.arrival_ms > now_ms:
                    break

                if (
                    mode == "wave"
                    and admitted
                    >= engine.config.max_running_requests
                ):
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
                admitted += 1

        if not engine.has_pending_requests():
            if pending:
                time.sleep(0.001)

            continue

        # Execute one scheduler iteration.
        finished = engine.step()

        now = time.perf_counter() - start

        # Observe first-token production.
        for idx, req in requests.items():
            if (
                idx not in first_token_times
                and req.output_ids
            ):
                first_token_times[idx] = now

        # Observe request completion.
        for req in finished:
            for idx, submitted in requests.items():
                if req is submitted:
                    finish_times[idx] = now
                    break

    synchronize(engine.config.device)

    elapsed = time.perf_counter() - start

    ttfts = []
    tpots = []
    latencies = []

    total_tokens = 0

    for idx, req in requests.items():

        arrival = workloads[idx].arrival_ms / 1000

        first = first_token_times[idx]
        end = finish_times[idx]

        output_len = len(req.output_ids)

        assert output_len == workloads[idx].output_len

        total_tokens += output_len

        ttfts.append((first - arrival) * 1000)

        latencies.append((end - arrival) * 1000)

        if output_len > 1:
            tpots.append(
                (end - first)
                / (output_len - 1)
                * 1000
            )

    metrics = {
        "elapsed_s": elapsed,
        "output_throughput": total_tokens / elapsed,
        "request_throughput": len(requests) / elapsed,
        "mean_ttft_ms": statistics.mean(ttfts),
        "mean_tpot_ms": statistics.mean(tpots),
        "mean_e2e_ms": statistics.mean(latencies),
        "max_e2e_ms": max(latencies),
    }

    outputs = {
        idx: req.output_ids.copy()
        for idx, req in requests.items()
    }

    return metrics, outputs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--dtype",
        choices=["float32", "bfloat16"],
        default="float32",
    )

    parser.add_argument(
        "--max-running-requests",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--variable-prompt",
        action="store_true",
    )

    args = parser.parse_args()

    dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    engine = Engine(
        EngineConfig(
            device=args.device,
            dtype=dtype,
            enable_kv_cache=True,
            kv_cache_type="preallocated",
            max_running_requests=args.max_running_requests,
        )
    )

    workloads = make_workloads(
        args.variable_prompt
    )

    results = {}
    all_outputs = {}

    for mode in ["wave", "continuous"]:

        print(f"\nBenchmarking: {mode}")

        # Warmup
        benchmark(engine, workloads, mode)

        # Measurement
        metrics, outputs = benchmark(
            engine, workloads, mode
        )

        results[mode] = metrics
        all_outputs[mode] = outputs

    print()
    print(
        f"{'Metric':<25}"
        f"{'Wave':>15}"
        f"{'Continuous':>15}"
    )
    print("-" * 55)

    for key in results["wave"]:
        a = results["wave"][key]
        b = results["continuous"][key]

        print(
            f"{key:<25}"
            f"{a:>15.2f}"
            f"{b:>15.2f}"
        )

    print(
        "\nGenerated token IDs match:",
        all_outputs["wave"]
        == all_outputs["continuous"],
    )


if __name__ == "__main__":
    main()