"""Recompute evidence used in the two sample chapters from checked-in records."""

import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path("benchmarks/results")


def raw(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def first(left, right):
    for rid in sorted(left, key=int):
        for i, (a, b) in enumerate(zip(left[rid], right[rid], strict=True)):
            if a != b:
                return rid, i, a, b
    return None


def memory():
    for tag, mode in [("nocache-", "none"), ("", "contiguous")]:
        data = raw(f"m2/cuda-fp32-{tag}b1-p2048-o128")
        r = data["results"][mode]
        print(mode, *(round(r[k], 2) for k in ["ttft_ms", "tpot_ms", "throughput"]))
    print("BF16 bytes per position", 2 * 28 * 8 * 128 * 2)


def graphs():
    baseline = None
    workload = None
    for name in (
        "deterministic-eager",
        "deterministic-sparse",
        "deterministic-dense",
        "capture-cost",
    ):
        d = raw("m10/" + name)
        runs = d["runs"]["continuous"]
        if baseline is None:
            baseline = runs[0]["outputs"]
        for r in runs:
            pairs = [
                (q["prompt_len"], q["output_len"], q["arrival_ms"])
                for q in r["requests"]
            ]
            if workload is None:
                workload = pairs
                print(
                    "min/max per request",
                    [(min(v), max(v)) for v in zip(*pairs, strict=True)],
                )
            assert pairs == workload
            m = r["metrics"]
            assert m["new_graph_captures"] == 0
            assert m["output_tokens"] == 2428
            assert m["decode_forward_count"] == 340 and m["model_forward_count"] == 363
            assert math.isclose(
                m["output_tokens"] / m["elapsed_s"], m["output_throughput"]
            )
        print(
            name,
            "repeat matches",
            sum(r["outputs"] == runs[0]["outputs"] for r in runs),
            "vs eager",
            sum(r["outputs"] == baseline for r in runs),
            "first difference",
            first(baseline, runs[0]["outputs"]),
        )
        for k in (
            "cuda_graph_forward_count",
            "captured_graph_count",
            "pure_decode_step_count",
            "output_throughput",
            "pure_decode_throughput",
            "baseline_allocated_mib",
            "peak_allocated_mib",
            "peak_reserved_mib",
        ):
            values = [r["metrics"][k] for r in runs]
            print(" ", k, *(f"{fn(values):.2f}" for fn in [median, min, max]))
    times = re.findall(
        r"CUDA Graph setup: batch_size=(\d+), elapsed=([\d.]+) ms",
        (ROOT / "m10/capture-cost.txt").read_text(),
    )
    assert sorted(int(b) for b, _ in times) == list(range(1, 9))
    print("Sum of eight rounded setup times", round(sum(float(t) for _, t in times), 2))
    for name in ("dynamic-sparse", "dynamic-dense"):
        runs = raw("m10/" + name)["runs"]["continuous"]
        print(
            name,
            "repeat matches",
            sum(r["outputs"] == runs[0]["outputs"] for r in runs),
        )


def fixed():
    d = raw("validation/end-to-end")
    reference = d["runs"]["paged"][0]["ids"]
    for name, runs in d["runs"].items():
        for r in runs:
            assert r["ids"] == runs[0]["ids"]
            assert r["replays"] == (127 if name == "graph" else 0)
            assert r["batched_writes"] == (127 if name == "batched" else 0)
            if name in ("paged", "batched", "graph"):
                assert r["ids"] == reference
        rate = median(d["batch"] * d["output_length"] / r["seconds"] for r in runs)
        print(
            name,
            round(rate, 2),
            "first difference from paged",
            first(dict(enumerate(reference)), dict(enumerate(runs[0]["ids"]))),
        )


if __name__ == "__main__":
    memory()
    graphs()
    fixed()
