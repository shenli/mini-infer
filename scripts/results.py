"""Rebuild tables from saved runs and compare raw generated IDs across modes."""

import hashlib
import json
import re
from pathlib import Path
from statistics import median

from figures import BLUE, GRAY, SLATE, TEAL, Figure, save

ROOT = Path("benchmarks/results")
DOC = Path("docs/benchmarks")
output = []
emit = output.append


def raw(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def link(name, label):
    return f"[{label}](../../benchmarks/results/{name}.json)"


def table(header):
    emit("| " + header + " |")
    emit("|" + "---|" * (1 + header.count("|")))


def diff(a, b):
    """Return the first divergent token in request order."""
    assert a.keys() == b.keys()
    for req in sorted(a, key=int):
        assert len(a[req]) == len(b[req])
        for i, (x, y) in enumerate(zip(a[req], b[req], strict=True)):
            if x != y:
                return f"r{req} t{i} ({x} → {y})"
    return ""


def write_costs():
    name = "validation/write-costs"
    data = raw(name)
    original = raw("validation/end-to-end")
    for key in ("gpu", "model", "batch", "dtype", "prompt", "output_length"):
        assert data[key] == original[key]
    modes = {
        "static": "contiguous",
        "grouped": "contiguous",
        "paged": "paged",
        "batched": "batched",
    }
    assert len(data["runs"]) == len(modes) * data["repeats"]
    emit("\n## Decode write costs\n")
    emit(
        link(name, "Paired runs") + " · Two warmups and six measured batches per "
        "mode in alternating order. Medians below include a synchronized "
        "first-token boundary. ID checks use the corresponding archived "
        "contiguous or paged run from the five-path comparison.\n"
    )
    table("Path | First step ms | Remaining ms [range] | Output tok/s | ID matches")
    for mode, ref in modes.items():
        rows = [r for r in data["runs"] if r["mode"] == mode]
        assert len(rows) == data["repeats"]
        ids = original["runs"][ref][0]["ids"]
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        matches = sum(r["ids_sha256"] == digest for r in rows)
        for row in rows:
            assert row["batched_calls"] == (
                data["output_length"] - 1 if mode == "batched" else 0
            )
        first = median(r["first_ms"] for r in rows)
        tail = [r["remaining_ms"] for r in rows]
        count = data["batch"] * data["output_length"]
        rate = median(count * 1000 / (r["first_ms"] + r["remaining_ms"]) for r in rows)
        emit(
            f"| {mode} | {first:.2f} | {median(tail):.2f} "
            f"[{min(tail):.2f}–{max(tail):.2f}] | {rate:.2f} | "
            f"{matches}/{len(rows)} vs {ref} |"
        )


def generation_comparison():
    name = "validation/end-to-end"
    data = raw(name)
    batch, length = data["batch"], data["output_length"]
    assert (batch, length, data["warmup"], data["repeats"]) == (16, 128, 2, 5)
    assert data["prompt"] == " hello" * 128 and data["dtype"] == "bfloat16"
    runs = data["runs"]
    reference = dict(enumerate(runs["uncached"][0]["ids"]))
    emit("\n## End-to-end text generation\n")
    emit(
        link(name, "Raw timings and output IDs")
        + " · BF16 · 16 simultaneous requests · 128 input and 128 output tokens each. "
        "Two warmups and five measured runs per path. Match counts compare each "
        "entire batch with the first run of each indicated baseline. The first "
        "difference is relative to uncached generation. Indices start at zero.\n"
    )
    table(
        "Path | Output tok/s [range] | vs uncached | Batch ms | Peak MiB | "
        "Match uncached | Match paged | First difference"
    )
    labels = {
        "uncached": "No cache",
        "contiguous": "Contiguous KV",
        "paged": "Paged KV + FlashInfer",
        "batched": "Batched KV writes",
        "graph": "CUDA Graph replay",
    }
    bars = []
    for mode, label in labels.items():
        rows = runs[mode]
        assert len(rows) == data["repeats"]
        differences = []
        for row in rows:
            assert len(row["ids"]) == batch and all(
                len(x) == length for x in row["ids"]
            )
            assert row["replays"] == (length - 1 if mode == "graph" else 0)
            assert row["batched_writes"] == (length - 1 if mode == "batched" else 0)
            if mismatch := diff(reference, dict(enumerate(row["ids"]))):
                differences.append(mismatch)
        rates = [batch * length / row["seconds"] for row in rows]
        rate = median(rates)
        bars.append((label, rate))
        matches = sum(r["ids"] == runs["paged"][0]["ids"] for r in rows)
        if mode == "uncached":
            baseline = rate
        emit(
            f"| {mode} | {rate:.2f} [{min(rates):.2f}–{max(rates):.2f}] "
            f"| {rate / baseline:.2f}× "
            f"| {1000 * median(r['seconds'] for r in rows):.2f} "
            f"| {median(r['peak_mib'] for r in rows):.2f} "
            f"| {len(rows) - len(differences)}/{len(rows)} "
            f"| {matches}/{len(rows)} "
            f"| {differences[0] if differences else '—'} |"
        )
    emit(
        "\n"
        + chart(
            "29-generation",
            "Qwen3-0.6B · Median output tokens per second",
            bars,
            "RTX 4070 Ti SUPER · BF16 · 16 requests · Last three paths agree on IDs.",
        )
    )


def series(title, names, columns, *, both=False):
    records = [raw(n) for n in names]
    first = records[0]
    args = first["args"]
    work = first["workloads"]
    digest = hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()[:16]
    prompt = [r["prompt_len"] for r in work]
    out = [r["output_len"] for r in work]
    emit(f"\n### {title}\n")
    emit(
        f"`{digest}` · {args['dtype']} · requests {len(work)} · "
        f"limit {args['max_running_requests']} · input {min(prompt)}–{max(prompt)} · "
        f"output {min(out)}–{max(out)} · warmups {args['warmup']} / "
        f"{args['repeats']} runs.\n"
    )
    table(
        "Raw run | Output tok/s [range] | "
        + " | ".join(columns.values())
        + " | Repeat | Δ vs first row"
    )
    bars = []
    base = None
    notes = []
    for name, data in zip(names, records, strict=True):
        assert data["environment"] == first["environment"]
        assert data["workload_id"] == digest and data["workloads"] == work
        for key in ("dtype", "max_running_requests", "warmup", "repeats", "seed"):
            assert data["args"][key] == args[key]
        for mode in ["wave", "continuous"] if both else ["continuous"]:
            runs = data["runs"][mode]
            assert len(runs) == args["repeats"]
            if base is None:
                base = runs
            label = name.split("/")[-1] + (" " + mode if both else "")
            rates = []
            changes = []
            repeat = 0
            for i, run in enumerate(runs):
                m = run["metrics"]
                assert sum(out) == m["output_tokens"]
                assert [len(run["outputs"][str(j)]) for j in range(len(out))] == out
                if "input_tokens" in m:
                    assert sum(prompt) == m["input_tokens"]
                if "free_kv_slots_end" in m:
                    assert (
                        m["free_kv_slots_end"] + m["cached_tokens_end"]
                        == data["args"]["kv_cache_capacity"]
                    )
                if "new_graph_captures" in m:
                    assert m["new_graph_captures"] == 0, name
                if name.startswith("validation/") and args["dtype"] == "bfloat16":
                    assert m["decode_forward_count"] == 127
                    assert m["eager_batched_write_forward_count"] == (
                        127 if data["args"]["enable_batched_kv_write"] else 0
                    )
                    assert m["cuda_graph_forward_count"] == (
                        127 if data["args"]["enable_cuda_graph"] else 0
                    )
                rates.append(m["output_throughput"])
                repeat += run["outputs"] == runs[0]["outputs"]
                delta = diff(base[i]["outputs"], run["outputs"])
                if delta:
                    changes.append((i + 1, delta))
            if changes:
                i, first_diff = changes[0]
                notes.append(f"{label}, run {i} · {first_diff}")
            value = median(rates)
            assert (
                abs(value - data["summary"][mode]["output_throughput"]["median"]) < 1e-6
            )
            bars.append((label, value))
            cells = [
                link(name, label),
                f"{value:.2f} [{min(rates):.2f}–{max(rates):.2f}]",
            ]
            for key in columns:
                v = median(r["metrics"][key] for r in runs)
                cells.append(f"{v:.2f}".removesuffix(".00"))
            cells += [f"{repeat}/{len(runs)}", f"{len(changes)}/{len(runs)}"]
            emit("| " + " | ".join(cells) + " |")
    if notes:
        emit(
            "\nFirst differences by request order, zero-based IDs and offsets. "
            + " · ".join(notes)
            + "."
        )
    return bars


def chart(name, title, bars, note):
    # The Archify walkthroughs explain the bars. Stale rates should fail
    # the build even when the compact chart itself was regenerated.
    spec = json.loads((Path("docs/diagrams/archify") / f"{name}.json").read_text())
    labels = {node["sublabel"] for node in spec["nodes"]}
    for _, rate in bars:
        assert f"{rate:.2f} tok/s" in labels, f"Stale Archify rate in {name}"
    heading = re.sub(r"^M[0-9]+ · ", "", title) if name.startswith("m") else title
    fig = Figure(name, heading, 130 + len(bars) * 54)
    scale = 512 / max(v for _, v in bars)
    labels = {
        "m7-prefill-p960-off": "Prefix reuse off",
        "m7-prefill-p960-on": "Prefix reuse on",
        "deterministic-eager": "Eager execution",
        "deterministic-sparse": "Sparse buckets",
        "deterministic-dense": "Dense buckets",
        "separate-budget-256": "Separate calls",
        "mixed-budget-256": "Mixed batch",
        "m8-mixed-budget-none": "Whole prompts",
        "none": "No cache",
    }
    for i, (label, value) in enumerate(bars):
        y = 80 + i * 54
        # Keep artifact names in the table and reserve chart space for the method.
        label = re.sub(r"^m6-prefill-only-b8-|^m5-long-", "", label)
        label = label.replace("packed_reference", "Packed reference")
        label = label.replace("paged_reference", "Paged reference")
        label = label.replace("flashinfer", "FlashInfer")
        label = labels.get(label, label)
        label = re.sub(r"^m8-mixed-budget-(\d+)$", r"Budget of \1", label)
        label = label[:1].upper() + label[1:]
        fig.text(28, y + 24, label, 18, bold=True)
        color = TEAL if i == len(bars) - 1 else SLATE if i == 0 else BLUE
        fig.rect(287, y + 3, 512, 26, GRAY)
        fig.rect(287, y + 3, round(value * scale, 2), 26, color)
        fig.text(930, y + 24, f"{value:,.2f}", 19, color, "end", True, True)
    fig.text(28, y + 72, note, 18, SLATE)
    fig.export()
    return f"[![{title}](../diagrams/{name}.svg)](../diagrams/archify/{name}.svg)"


def generation():
    emit("\n## M2 · Static generation\n")
    emit(
        "Prompt and concurrency sweeps, 128 outputs per row. "
        "Summary medians after two warmups and five runs. Check prompt length "
        "and B before comparing. No-cache measurements ran separately.\n"
    )
    table("Raw run | Type | B | Prompt | Cache | Tok/s | TTFT ms | TPOT ms | Extra MiB")
    bars = []
    records = [
        (p.relative_to(ROOT).with_suffix("").as_posix(), json.loads(p.read_text()))
        for p in (ROOT / "m2").glob("*.json")
    ]

    def order(row):
        name, d = row
        w = d["workload"]
        return (d["dtype"], w["batch_size"], w["prompt_len"], "nocache" not in name)

    for name, d in sorted(records, key=order):
        w = d["workload"]
        assert (w["output_len"], w["warmup"], w["repeats"]) == (128, 2, 5)
        for kind, m in d["results"].items():
            assert m["output_tokens"] == w["batch_size"] * 128
            emit(
                f"| {link(name, name[8:-5])} | {w['dtype']} | {w['batch_size']} "
                f"| {w['prompt_len']} | {kind} | {m['throughput']:.2f} "
                f"| {m['ttft_ms']:.2f} | {m['tpot_ms']:.2f} "
                f"| {m['extra_memory_mb']:.2f} |"
            )
            if order((name, d))[:3] == ("torch.float32", 1, 512):
                bars.append((kind, m["throughput"]))
    emit(
        "\n"
        + chart(
            "m2-static",
            "M2 · FP32 output tokens/s",
            bars,
            "B = 1 · 512 prompt tokens · zero baseline · each bar is a median.",
        )
    )


def older_runs():
    emit("\n### CPU generation · historical only\n")
    emit(
        "FP32, B=1, 32 output tokens. One warmup, three repeats. "
        "These files omit the exact CPU. Do not compare their rates with CUDA.\n"
    )
    table(
        "Raw prompt | No-cache tok/s | Cached tok/s | "
        "No-cache TPOT ms | Cached TPOT ms | Text equal"
    )
    for length in (32, 128, 512, 1024):
        name = f"m2-cpu-b1-p{length}-o32"
        d = raw(name)
        a, b = d["without_cache"], d["contiguous_cache"]
        emit(
            f"| {link(name, length)} | {a['throughput']:.2f} | {b['throughput']:.2f} "
            f"| {a['tpot_ms']:.2f} | {b['tpot_ms']:.2f} | "
            f"{d['generated_texts_match']} |"
        )

    emit("\n### M4 to M6 · Separate console evidence\n")
    emit(
        "These logs survive without corresponding raw token arrays for the exact "
        "runs below. M4 was CPU, M5 and M6 were CUDA. Early M4/M5 logs show "
        "one pair. Later M6 logs show medians. Matches count reported wave vs "
        "continuous pairs. No cross-file equality is implied.\n"
    )
    table("Source | Wave tok/s | Continuous tok/s | Matching pairs")
    logs = [
        *(ROOT / "m4").glob("cpu_*grouped.txt"),
        ROOT / "m4/cpu_paged_padded.txt",
        *(ROOT / "m5").glob("*.txt"),
        *(ROOT / "m6").glob("m6-cuda*.txt"),
        *(ROOT / "m6").glob("m6-fp32*.txt"),
    ]
    for path in sorted(logs):
        text = path.read_text()
        row = re.search(r"^output_throughput +(.+)", text, re.M)[1]
        a, b = re.sub(r"\[.*?\]", "", row).split()
        pairs = re.findall(r"Generated token IDs match: (True|False)", text)
        source = path.relative_to(ROOT)
        emit(
            f"| [{path.stem}](../../benchmarks/results/{source}) "
            f"| {a} | {b} | {pairs.count('True')}/{len(pairs)} |"
        )


def fixed_graphs():
    emit("\n### Standalone MLP · historical only\n")
    emit(
        "Hidden width 256. These are per-call times for the example network. "
        "They exclude scheduling and Qwen attention. No token rate follows.\n"
    )
    table("Batch and log | Eager ms | Graph ms | Reported ratio")
    for b in (1, 4, 8, 16, 32, 64):
        name = f"m10/microbench-b{b}.txt"
        text = (ROOT / name).read_text()
        values = [
            re.search("^" + key + r": +([0-9.]+)", text, re.M)[1]
            for key in ("Eager", "CUDA Graph", "Speedup")
        ]
        emit(f"| [{b}](../../benchmarks/results/{name}) | " + " | ".join(values) + " |")
    emit("\n### Fixed-length engine sweeps\n")
    emit(
        "Compare within each pair. Longer prompts include more work before replay. "
        "All use BF16 and 128 generated tokens per request.\n"
    )
    for b in (1, 4, 8, 16):
        for p in [128, 512, 1024] if b in (1, 8) else [128]:
            series(
                f"B={b}, prompt {p}",
                [f"m10/{x}-b{b}-p{p}-o128" for x in ("eager", "graph")],
                {
                    "mean_ttft_ms": "TTFT ms",
                    "mean_tpot_ms": "TPOT ms",
                    "cuda_graph_forward_count": "Replays",
                    "baseline_allocated_mib": "Base MiB",
                },
            )
    emit("\n### Historical write flags · branch unverified\n")
    emit(
        "The baseline did not forward the eager batched-write flag. "
        "These filenames describe requested settings only. Use fresh validation "
        "for actual branch comparisons.\n"
    )
    for b in (1, 4, 8, 16):
        series(
            f"Old labels at B={b}",
            [f"m10/ablation-{x}-b{b}" for x in ("eager", "batched-eager", "graph")],
            {"mean_tpot_ms": "TPOT ms", "cuda_graph_forward_count": "Replays"},
        )


def report():
    emit("# Measurements and token comparisons\n")
    emit(
        "Generated by [results.py](../../scripts/results.py). "
        "See [methods and interpretation](README.md) before comparing rows. "
        "All charts start at zero. Each table reports medians. Repeat counts "
        "exact output matches to that row’s run 1, including itself. Δ counts "
        "runs differing anywhere from the first row at the same repeat index. "
        "A single mismatch counts once even if many requests differ.\n"
    )
    generation()
    older_runs()
    emit("\n## M3 and M4 · Fresh FP32 validation")
    bars = series(
        "FIFO refill and padding",
        ["validation/grouped", "validation/padded"],
        {
            "mean_ttft_ms": "TTFT ms",
            "mean_e2e_ms": "E2E ms",
            "decode_forward_count": "Decode calls",
            "avg_decode_batch_size": "Mean B",
        },
        both=True,
    )
    emit(
        "\n"
        + chart(
            "m4-refill",
            "M3–M4 · Output tokens/s",
            bars,
            "Eight requests · FP32 · same input and arrival schedule in all four rows.",
        )
    )
    emit("\n## M5 · Paged decode")
    for tag in ("bf16", "long"):
        bars = series(
            tag,
            [f"m5/m5-{tag}-{x}" for x in ("naive", "paged_reference", "flashinfer")],
            {"mean_tpot_ms": "TPOT ms", "mean_ttft_ms": "TTFT ms"},
        )
    emit(
        "\n"
        + chart(
            "m5-native",
            "M5 · Longer prompts, output tokens/s",
            bars,
            "Continuous mode · 32 requests · BF16 · grouped prefill.",
        )
    )
    emit("\n## M6 · Packed prompts")
    bars = series(
        "One output per request",
        [
            f"m6/m6-prefill-only-b8-{x}"
            for x in ("grouped", "packed_reference", "flashinfer")
        ],
        {
            "prefill_forward_count": "Prefill calls",
            "input_throughput": "Input tok/s",
            "mean_ttft_ms": "TTFT ms",
        },
    )
    emit(
        "\n"
        + chart(
            "m6-packed",
            "M6 · Output tokens/s",
            bars,
            "One output per request. See table for input rate.",
        )
    )
    for family in ("prefill-only-b4", "prefill-only-b16", "long-context"):
        series(
            family,
            [
                f"m6/m6-{family}-{x}"
                for x in ("grouped", "packed_reference", "flashinfer")
            ],
            {
                "prefill_forward_count": "Prefill calls",
                "input_throughput": "Input tok/s",
                "mean_ttft_ms": "TTFT ms",
            },
        )
    emit("\n## M7 · Prefix sharing")
    for length in (0, 512, 960):
        bars = series(
            f"Shared prefix of {length}",
            [f"m7/m7-prefill-p{length}-{x}" for x in ("off", "on")],
            {
                "cached_prefix_tokens": "Reused",
                "computed_prefill_tokens": "Computed",
                "mean_ttft_ms": "TTFT ms",
            },
        )
    emit(
        "\n"
        + chart(
            "m7-prefix",
            "M7 · Output tokens/s with 960 shared tokens",
            bars,
            "One running request · 32 prompts · 1,024 input tokens per prompt.",
        )
    )
    series(
        "Pool capacity",
        ["m7/m7-serving-b4-on", "m7/m7-memory-pressure-b4-c4608"],
        {
            "cached_prefix_tokens": "Reused",
            "cached_tokens_end": "Retained",
            "free_kv_slots_end": "Free slots",
        },
    )
    for b in (4, 8):
        series(
            f"Serving at B={b}",
            [f"m7/m7-serving-b{b}-{x}" for x in ("off", "on")],
            {
                "cached_prefix_tokens": "Reused",
                "computed_prefill_tokens": "Computed",
                "mean_ttft_ms": "TTFT ms",
                "mean_tpot_ms": "TPOT ms",
            },
        )
    emit("\n## M8 · Decode interference")
    bars = series(
        "Chunk budget",
        [f"m8/m8-mixed-budget-{b}" for b in ("none", 1024, 512, 256)],
        {
            "short_itl_p95_ms": "Short p95 ITL ms",
            "short_itl_max_ms": "Worst ITL ms",
            "short_mean_tpot_ms": "Short TPOT ms",
            "long_mean_ttft_ms": "Long TTFT ms",
        },
    )
    emit(
        "\n"
        + chart(
            "m8-budget",
            "M8 · Output tokens/s by token budget",
            bars,
            "Four short prompts then eight long prompts. Check latency too.",
        )
    )
    emit("\n## M9 · Mixed execution")
    for b in ("none", 1024, 512, 256):
        bars = series(
            f"Budget {b}",
            [f"m9/{x}-budget-{b}" for x in ("separate", "mixed")],
            {
                "model_forward_count": "Forwards",
                "mixed_forward_pct": "Mixed %",
                "long_mean_ttft_ms": "Long TTFT ms",
            },
        )
    emit(
        "\n"
        + chart(
            "m9-mixed",
            "M9 · Output tokens/s at budget 256",
            bars,
            "BF16 · compare generated IDs before interpreting rates.",
        )
    )
    series(
        "FP32 reference",
        [f"m9/fp32-{x}-budget-512" for x in ("separate", "mixed")],
        {"model_forward_count": "Forwards", "mixed_forward_pct": "Mixed %"},
    )
    emit("\n## M10 · Decode replay")
    cols = {
        "baseline_allocated_mib": "Base MiB",
        "cuda_graph_forward_count": "Replays",
        "decode_graph_hit_rate_pct": "Decode %",
        "mean_tpot_ms": "TPOT ms",
    }
    for t in ("deterministic", "dynamic"):
        bars = series(t, [f"m10/{t}-{x}" for x in ("eager", "sparse", "dense")], cols)
        if t == "deterministic":
            emit(
                "\n"
                + chart(
                    "27-performance",
                    "M10 · End-to-end output tokens/s",
                    bars,
                    "RTX 4070 Ti SUPER · Qwen3-0.6B · BF16 · 32 arrivals at zero"
                    " · median of 5.",
                )
            )
    for b in (256, 512):
        series(
            f"Mixed workload at {b}",
            [
                f"m10/{x}-budget-{b}"
                for x in (
                    "separate-eager",
                    "mixed-eager",
                    "separate-graph",
                    "mixed-graph",
                )
            ],
            cols,
        )
    series(
        "Setup experiment",
        ["m10/capture-cost"],
        {
            "pure_decode_throughput": "Decode step tok/s",
            "cuda_graph_hit_rate_pct": "All %",
            "peak_allocated_mib": "Peak MiB",
            "peak_reserved_mib": "Reserved MiB",
        },
    )
    log = ROOT / "m10/capture-cost.txt"
    times = re.findall(r"batch_size=(\d+), elapsed=([\d.]+) ms", log.read_text())
    assert len(times) == 8
    emit(
        "\n[Setup log](../../benchmarks/results/m10/capture-cost.txt) in ms by B. "
        + ", ".join(f"{b} → {ms}" for b, ms in times)
        + f". Rounded sum **{sum(float(t) for _, t in times):.2f} ms**."
    )
    fixed_graphs()
    emit("\n## Fresh M10 write validation")
    series(
        "Fixed batch of eight",
        ["validation/" + x for x in ("eager", "batched", "graph")],
        {
            "eager_batched_write_forward_count": "Batched eager calls",
            "cuda_graph_forward_count": "Replays",
            "baseline_allocated_mib": "Base MiB",
        },
    )
    for b in (1, 4, 16):
        series(
            f"Fixed batch of {b}",
            [f"validation/{x}-b{b}" for x in ("eager", "batched", "graph")],
            {
                "eager_batched_write_forward_count": "Batched eager calls",
                "cuda_graph_forward_count": "Replays",
                "baseline_allocated_mib": "Base MiB",
            },
        )
    emit("\n### What grows with batch size?\n")
    start = len(output)
    table(
        "B | Eager tok/s | Batched tok/s | Replay tok/s | Batched / eager "
        "| Replay / batched"
    )
    for b in (1, 4, 8, 16):
        suffix = "" if b == 8 else f"-b{b}"
        names = [f"validation/{mode}{suffix}" for mode in ("eager", "batched", "graph")]
        a, c, g = [
            median(
                run["metrics"]["output_throughput"]
                for run in raw(n)["runs"]["continuous"]
            )
            for n in names
        ]
        rates = [link(n, f"{x:.2f}") for n, x in zip(names, [a, c, g], strict=True)]
        emit(f"| {b} | " + " | ".join(rates) + f" | {c / a:.2f}× | {g / c:.2f}× |")
    chapter = Path("docs/tutorial/10-cuda-graph.md")
    before, rest = chapter.read_text().split("<!-- write-sweep -->")
    _, after = rest.split("<!-- end-write-sweep -->")
    save(
        chapter,
        before
        + "<!-- write-sweep -->\n\n"
        + "\n".join(output[start:])
        + "\n\n<!-- end-write-sweep -->"
        + after,
    )
    emit(
        "\n[M9 diagnostic](../../benchmarks/results/validation/m9-logits.json) "
        "records logits only. See the methods for how the common prefix was chosen."
    )
    generation_comparison()
    write_costs()
    paths = set(
        re.findall(r"\(../../(benchmarks/results/[^)]+\.json)\)", "\n".join(output))
    )
    archived = {str(p) for p in ROOT.rglob("*.json")}
    assert paths == archived, f"Missing or stale artifact links: {paths ^ archived}"
    save(DOC / "results.md", "\n".join(output) + "\n")


if __name__ == "__main__":
    report()
