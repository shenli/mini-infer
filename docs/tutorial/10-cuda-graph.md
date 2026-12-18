# 10 · Replay a single decode forward

A decode with small B may spend a surprising fraction of its time launching operations. The CPU dispatches projections, rotations, cache updates and attention across 28 layers, then dispatches almost the same sequence again for the next token. What can be fixed while requests keep changing?

[![Per-kernel dispatch compared with capture and replay of the sequence](../diagrams/22-replay.svg)](../diagrams/archify/22-replay.svg)

*A replay launches a recorded sequence. The GPU still executes its kernels. Capture alone does not fuse them.*

## Decide what belongs inside

The capture boundary is [CUDAGraphRunner._forward](../../mini_infer/cuda_graph_runner.py). It calls the model with one input token for each real request, explicit positions, a static attention context and last-token logits. A single replay executes **one pure decode forward**. It neither chooses a batch nor runs generation to completion. Sampling, changing the waiting queue and updating Python cache lengths all happen outside.

During capture Python builds the GPU work. Reassigning a local Python variable or modifying a list later cannot change an already recorded kernel argument. Each runner keeps persistent device buffers for input IDs and positions of shape `[B,1]`, and physical write indices of shape `[B]`. Their contents can change at fixed addresses. The runner checks shape, device and dtype before updating those buffers in place.

[![Two calls copy different integer indices to the same buffer at illustrative address 0xF000](../diagrams/23-static.svg)](../diagrams/archify/23-static.svg)

*The address is invented for this diagram. In step 1, copy_ writes [128, 37, 256, 91]. In step 2, the same address holds [129, 38, 257, 92]. The model writes the corresponding pool rows.*

The pool and weights are shared across graph sizes. Each runner has its own [FlashInfer wrapper](../../mini_infer/attention/flashinfer_backend.py), 128 MiB workspace and persistent int32 page metadata. Offsets need B+1 cells. Page lengths need B. The index vector can contain up to `B × max_seq_len` entries at one token per page. For B=8 and a limit of 2,048 this is 16,384 indices or 64 KiB. It is an address list. Allocating a second full KV pool would cost orders of magnitude more.

## Make the write replayable

[![Per-request writes compared to batched indexed writes to slots 5 and 6](../diagrams/24-write.svg)](../diagrams/archify/24-write.svg)

*The batch has two physical destinations. All layers reuse the same pair of IDs.*

Scale that example to 16 requests and 28 layers. Each request needs a key and a value. How many indexed writes does one step issue? The loop makes 16 × 28 × 2 = 896 calls. A vector of 16 slots reduces that to 28 × 2 = 56. [Check the paired timings](../benchmarks/README.md#why-did-paged-kv-trail-contiguous-kv) before attributing a speedup to graph replay.

Batched model computation existed before graph capture. The original [PagedDecodeContext](../../mini_infer/attention/context.py) still loops over Python cache objects, calls each cache’s write and advances its layer length. That host loop cannot maintain evolving request metadata during replay.

[StaticPagedDecodeContext](../../mini_infer/attention/context.py) instead passes a device index vector into [write_decode](../../mini_infer/kv_cache/memory_pool.py). Transpose `[B,Hkv,1,D]` to `[B,1,Hkv,D]`, then use indexed writes to K and V for this layer. The same B slots receive data across L layers. Reserve B token slots once and commit a length increment of one per request after all layers. Batched writes can run eagerly too. That lets us measure data movement separately from dispatch savings.

## Prepare, capture, replay

[![Exact-size manager chooses first capture, warm replay or eager fallback](../diagrams/25-buckets.svg)](../diagrams/archify/25-buckets.svg)

*The manager lazily creates a runner on the first compatible call for a size. Three untimed model warmups run on a side stream.*

The runner first plans attention against the current mappings and copies its inputs. A side stream waits for the current stream, runs warmup, then the current stream waits for it. The capture records the model forward against persistent storage. Even on this first call the manager then invokes replay. Repeated warmup writes target the same reserved positions. CPU lengths advance only once.

On every replay, `_prepare` calls the backend’s plan outside the graph and updates values. A long KV reduction can be split across multiple blocks and partial results combined, often called Split-KV. The partitioning and workspace are backend concerns. This wrapper supplies graph-compatible buffers and dimensions to FlashInfer. It does not choose a custom split size or log a schedule. Do not infer a fixed number of splits from the batch size.

The replay returns a view of reusable output storage. Finish consuming logits before another replay of this runner, or clone them to retain a snapshot. [The runner test](../../tests/test_cuda_graph_runner.py) varies tokens, history lengths and write slots, checks both K and V against eager execution and verifies the logits address stays unchanged.

## Continuous batching still works

[![Three changing pairs use B=2, then one survivor uses B=1](../diagrams/26-members.svg)](../diagrams/archify/26-members.svg)

*These are the decode portions of four scheduler iterations. Assume separate prefill, with new arrivals prefilled alongside the preceding pair.*

In iteration 1, A and B decode, B finishes and C prefills. In iteration 2, A and C use the same B=2 graph, A finishes and D prefills. Iteration 3 replays B=2 for C and D. C finishes. Iteration 4 runs D at B=1. Without that bucket it would be eager. With only sizes 1, 2 and 4, a real batch of three also falls back. No dummy rows are inserted. A step containing a separate prompt forward can include a graph-backed decode call. A mixed forward itself cannot replay.

[![Historical eager, sparse and dense bucket output throughput for the same workload](../diagrams/27-performance.svg)](../diagrams/archify/27-performance.svg)

*Historical all-at-once arrivals. The [measurements](../benchmarks/results.md) distinguish this comparison from the separate three-repeat setup experiment.*

More buckets improved coverage while raising baseline allocation. A short session may never repay setup. Timing-sensitive BF16 experiments also show that equal outputs in one workload cannot establish equality in another.

## Account for the cost

Open the [three-run setup experiment](../../benchmarks/results/m10/capture-cost.json). Each measured run processed 2,428 output IDs. There were 340 pure decode forwards and 23 eager prompt forwards. All 340 decodes replayed. Dividing by **all** forwards gives 340 / 363, or 93.66%. The 318 steps containing only decode work form yet another denominator. A scheduler step with both a separate decode and a prefill contributes to the first count and drops out of the last one.

The eight setup times in the [text log](../../benchmarks/results/m10/capture-cost.txt) sum to 311.18 ms after rounding. The timer includes runner construction, planning, warmup, capture and synchronization. The measured runs created no new graphs. To estimate whether a bucket pays for itself, divide its setup time by the time saved per compatible forward **at that size**. An aggregate rate across many sizes cannot supply that denominator. If requests rarely reach a size, its workspace still occupies memory after first use.

One more experiment separates the optimized write from capture. At B=8 in [the fixed-size rerun](../benchmarks/results.md) the CPU loop, batched eager write and captured model all produced the same 1,024 output IDs. Read the branch counters before comparing speed. The original engine accepted an eager batched-write flag but failed to forward it to the runner. Those older ablation filenames alone cannot tell us which code ran.

## Check the boundary

On CPU run `uv run pytest -q tests/test_cuda_graph_runner.py -m "not cuda"` to test dispatch with mocked capture and timing barriers. On the GPU run `make CUDA=1 test-gpu`. [The full engine case](../../tests/test_cuda_graph_integration.py) starts at B=3 with buckets 1 and 2, then shrinks. Predict five decode calls, four replays and one fallback. Verify all slots return.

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

## Separate three experiments

**Launch overhead.** The [small B=8 MLP](../../benchmarks/results/m10/microbench-b8.txt) took 0.0749 ms eagerly and 0.0276 ms under graph replay. Its eight linear/SiLU blocks have no request scheduler or KV cache. This is a control for the mechanism.

**Context length.** In the fixed B=8 engine sweep, [128 prompt tokens](../../benchmarks/results/m10/graph-b8-p128-o128.json) gave 1,575.84 tok/s. [512](../../benchmarks/results/m10/graph-b8-p512-o128.json) gave 1,257.23 and [1,024](../../benchmarks/results/m10/graph-b8-p1024-o128.json) gave 977.32. Each case replayed 127 times. Longer prefill and more history to read remain real costs even with full replay coverage.

**Write strategy.** The fresh sweep below held prompt and output at 128 each. Each row uses two warmups and five timed runs per mode. The output unit is tokens/s. Each numeric link opens the raw run. At a given B all output arrays agreed across strategies. The counter confirms 127 batched eager forwards in the middle column or 127 replays in the last.

<!-- write-sweep -->

| B | Eager tok/s | Batched tok/s | Replay tok/s | Batched / eager | Replay / batched |
|---|---|---|---|---|---|
| 1 | [109.98](../../benchmarks/results/validation/eager-b1.json) | [115.16](../../benchmarks/results/validation/batched-b1.json) | [250.76](../../benchmarks/results/validation/graph-b1.json) | 1.05× | 2.18× |
| 4 | [358.73](../../benchmarks/results/validation/eager-b4.json) | [449.96](../../benchmarks/results/validation/batched-b4.json) | [850.16](../../benchmarks/results/validation/graph-b4.json) | 1.25× | 1.89× |
| 8 | [595.05](../../benchmarks/results/validation/eager.json) | [903.80](../../benchmarks/results/validation/batched.json) | [1595.00](../../benchmarks/results/validation/graph.json) | 1.52× | 1.76× |
| 16 | [876.87](../../benchmarks/results/validation/eager-b16.json) | [1727.44](../../benchmarks/results/validation/batched-b16.json) | [2811.11](../../benchmarks/results/validation/graph-b16.json) | 1.97× | 1.63× |

<!-- end-write-sweep -->

At B=1, replacing a loop over one request has little leverage. At B=16, the same rewrite nearly doubles throughput. Divide replay by **batched eager** to ask what is gained after removing that loop. At B=16 the incremental ratio is about 1.63×. Dividing replay by the original eager rate would credit two changes to one mechanism. Neither ratio is a direct measurement of kernel duration.

## What you should remember

The stable part is a model call at a supported shape. The scheduler, logical cache and selected physical destinations remain dynamic.

[Contents](README.md) · [Next → 11 integration and tradeoffs](11-integration-and-tradeoffs.md)
