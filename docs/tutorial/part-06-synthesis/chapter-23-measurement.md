# 23 · What would convince you an optimization worked?

A benchmark reports 311.07 output tokens/s in one mode and 237.98 in another. Each mode reproduces its own token IDs five times. Would you ship the change?

You have evidence for speed on one workload and repeatability within each mode. You still need evidence that the two modes did the intended work and preserved the relevant outputs. In the M9 example they produced different answers. This chapter builds two independent checks, one for numerical behavior and one for the clock.

## Draw the timing boundary first

A request arrives at 10 ms, enters service at 30 and emits three tokens at 65, 71 and 91. A second request arrives at zero and produces its only output at 100. Imagine a timer beginning at zero and ending at 100.

![Two request timelines sharing a wall clock with queue time, first output and later gaps](../../diagrams/course/f23.1.svg)

*F23.1 · Times are invented milliseconds. The first row waits twenty milliseconds before service. The second has no interval between tokens.*

| Quantity | Calculation | Meaning |
|---|---|---|
| Time to first token (TTFT) for A | 65 − 10 = 55 ms | Includes waiting |
| Inter-token latency (ITL) for A | 6 and 20 ms | Individual pauses |
| Time per later output (TPOT) for A | (91 − 65) / 2 = 13 ms | Mean gap in this request |
| End-to-end latency for A | 91 − 10 = 81 ms | Arrival to completion here |
| Aggregate output rate | 4 / 0.1 = 40 tokens/s | Both requests, whole interval |
| Request throughput | 2 / 0.1 = 20 requests/s | Completed requests per second |

B contributes to TTFT and throughput. Its TPOT is undefined. Giving it zero would halve the reported mean across requests. Input throughput counts prompt tokens over wall time. When reuse is enabled, distinguish submitted input tokens from positions actually computed. Report the denominator alongside any cache hit percentage.

Even a correctly computed mean can hide a poor experience. A request with gaps [1,1,37] has the same TPOT as one with gaps [13,13,13]. Pooling gaps gives more weight to long outputs. Averaging per-request TPOT gives each eligible request equal weight. State which population the question concerns.

The [serving benchmark](../../../benchmarks/benchmark_serving.py) uses linear interpolation between sorted observations. With four observations [1,2,3,100], p99 lands at index 2.97, yielding 97.09. One outlier almost entirely determines that number. Repeating a tiny workload five times and reporting the median of its p99 values does not create a large tail sample.

## Read one raw record yourself

Start with a fixed set of requests. [The dense M10 file](../../../benchmarks/results/m10/deterministic-dense.json) stores separate runs. Predict whether dividing medians gives the same answer as taking a median of rates. They happen to agree when output counts are constant and the sample count is odd. Compute each rate first so that a variable output count cannot invalidate the calculation.

```python
import json
import math
from pathlib import Path
from statistics import median

data = json.loads(Path("benchmarks/results/m10/deterministic-dense.json").read_text())
rates = []
for run in data["runs"]["continuous"]:
    m = run["metrics"]
    rate = m["output_tokens"] / m["elapsed_s"]
    assert math.isclose(rate, m["output_throughput"])
    rates.append(rate)
assert len(rates) == 5
print([round(x, 2) for x in (min(rates), median(rates), max(rates))])
```

The result is [968.45,968.67,970.08] output tokens/s. This is Qwen3-0.6B, BF16 FlashInfer on an RTX 4070 Ti SUPER, 32 simultaneous requests, limit eight, two warmups. The [measurement notes](../../rewrite/evidence.md) explain the separate three-run setup record, the explicit synchronization added to the current pure-decode clock and the difference from the 16-request fixed-size generation workload.

Run `uv run --frozen python -m scripts.lab 10`. The following code recovers a second independent quantity from the recorded counters.

## Lab 10 · Recover a graph hit rate from raw records

Start with the sparse run. There are four configured sizes, a maximum of eight requests and no padding. Would you expect 50% of calls to hit? That guess assumes all eight sizes occur equally often. Count actual forwards instead. This lab reads files and needs no CUDA.

```python
import json
from pathlib import Path

root = Path("benchmarks/results/m10")
for mode in ("eager", "sparse", "dense"):
    data = json.loads((root / f"deterministic-{mode}.json").read_text())
    runs = data["runs"]["continuous"]
    for run in runs:
        m = run["metrics"]
        assert m["new_graph_captures"] == 0
        assert m["output_tokens"] == 2428
    first = runs[0]["metrics"]
    hits = first["cuda_graph_forward_count"]
    calls = first["decode_forward_count"]
    print(mode, hits, calls - hits, round(hits / calls, 3))
```

The sparse case covers 272 of 340 calls, or 80%. Dense coverage buys another 68 calls. Its median baseline allocation rises by 550.25 MiB over sparse. That is the extra cost for four more captured sizes in this experiment. It includes backend workspaces and graph allocations. It is inappropriate to charge the whole increase to page indices.

Now include 23 prefill calls in the denominator. Dense replay covers 340/363 of all model calls. If mixed calls are present, count them once. The pure-decode timer has an additional restriction on the *step*. It cannot be reconstructed by merely multiplying total runtime by the graph hit fraction.

## Reproduce a mismatch before explaining it

In [M9 budget 512](../../benchmarks/results.md), request zero first diverged at zero-based output 28. The separate run picked 5109. The mixed run picked 11931. Both could then produce very different continuations without any additional bug. A comparison of their final logits would ask two different questions.

1. Join outputs by request ID. Compare lengths as well as the common span. Keep the first unequal ID or the point at which one sequence stops.
2. Reconstruct the exact tokenizer input and verify the stored prompt hash. Append the 28 agreed IDs to the 128 prompt IDs. Exclude both disputed IDs. Feed these same 156 tokens into each implementation. Supplying the next known input instead of feeding back each model’s choice is called teacher forcing.
3. Record the complete last logit row, winning index, runner-up and gap. Compare with an uncached FP32 reference and inspect the largest absolute errors. Check the attention mask, logical positions, slot contents, query and KV offsets, selected rows, batch neighbors and backend path before relaxing any tolerance.
4. Compare the same cases split into single requests and batched together. A change in shape can alter reductions. Incorrect indexing can also be shape-dependent. Isolate one change per run.

The [diagnostic](../../../scripts/diagnose_m9.py) and [stored scores](../../../benchmarks/results/validation/m9-logits.json) show that the uncached model ranked 11931 above 5109 by about 0.04264 in FP32 and 0.125 in BF16. Neither is the original batched margin. The original per-path logits and complete execution schedule were not saved. The cause remains unresolved. Dynamic M10 repeats also differ. Use `python3 scripts/sample_evidence.py` to count the matches. Numerical closeness, exact ID equality, within-path repeatability and correct memory ownership are separate tests.

## Write a protocol someone else can run

Specify the model revision, hardware, software versions, dtype, seed, tokenized lengths, arrival times and workload ID. Include running and context limits, capacity, budget, backend, write policy and graph sizes. Record whether tokenization, decoding to text, network delivery and queueing occur inside the clock. Keep a manifest of individual runs. A workload hash identifies the inputs it hashes. It cannot identify an unrecorded code revision or an accidentally inactive option.

For the current serving harness, inspect the idle check and the reset before repeating. Request mappings must be gone. Retained prefix slots must be evictable and are reclaimed before the next run. Runner counters restart. Already captured graphs can remain resident. Record cold construction separately from warm service. Rotate mode order when designing a paired test. Synchronize at the stated boundaries. Report median and range together with all mismatches, including a failure to observe the requested path.

For memory, distinguish live tensors at baseline, maximum allocated during the run and maximum reserved by the allocator. Capacity in token slots says nothing about a library workspace. Subtracting a baseline from a peak gives an increment, not an attribution to a particular tensor. The [benchmark guide](../../benchmarks/README.md) links the raw comparisons and controls.

## Smoke-test the measurement path

This optional CPU check needs cached Qwen3-0.6B weights, unlike the offline arithmetic above. From the repository root run the following. It writes a new file under build. Change the destination if you need to keep a previous smoke run.

```sh
mkdir -p build
uv run --frozen python -m benchmarks.benchmark_serving --help
HF_HUB_OFFLINE=1 uv run --frozen python -m benchmarks.benchmark_serving --device cpu --dtype float32 \
  --num-requests 2 --max-running-requests 2 --prompt-len 8 --output-len 3 \
  --arrival-interval-ms 0 --mode both --warmup 0 --repeats 1 \
  --cache-type paged --kv-cache-capacity 32 --attention-backend paged_reference \
  --strict-match --json build/course-smoke.json
```

The two requests generated six tokens, with zero differing requests between wave and continuous. One run with no warmup checks plumbing only. It supplies no estimate of stable CPU performance.

## Audit a headline

Someone divides the fastest fixed-size graph throughput by the slowest historical M2 rate. Which controls are missing? What is a fairer estimate of incremental graph benefit?

<details>
<summary>Worked answer</summary>

The workloads, precision, execution APIs, batch sizes and timing boundaries differ. Compare the batched eager and warm graph rows of the same five-path generation run. Both serve sixteen identical requests, with matched IDs, and give 2,815.03 / 1,711.20 ≈ 1.65. Report the baseline memory and setup cost separately. A workload that rarely reuses an eligible size may behave differently.

</details>

The next question is which assumptions stop holding when a Python worker becomes a service.

[Contents](../README.md) · [← 22 · Five steps from a shared prompt to an empty pool](chapter-22-request-lifecycle.md) · [Next → 24 · What breaks when a worker becomes a service?](chapter-24-production.md)
