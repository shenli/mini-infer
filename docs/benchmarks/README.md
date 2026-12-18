# How to read the measurements

[Tables, charts and raw files](results.md) · [Environment and provenance](environment.md) · [Correctness suite](../testing.md)

## What stood out

1. At B=1, FP32 and a 512-token prompt, caching raised M2 output throughput from roughly 25 to 104 tokens/s. Preallocation was slightly slower than concatenation at that size. At BF16 B=16 it pulled ahead but used more peak memory.
2. On the fresh FP32 workload, continuous admission alone barely changed grouped throughput. With padding, refill cut mean time to first token from 525 to 254 ms. Combining different histories into fewer calls mattered.
3. M5 FlashInfer more than doubled long-workload throughput relative to naive attention. Generated BF16 IDs differed. In M6, packing reduced prefill calls from 32 to four at eight running requests. The packed reference and FlashInfer had the same call count and different runtimes.
4. The M7 serial workload avoided 29,760 of 32,768 prompt positions with a 960-token shared prefix. Zero sharing avoided none. Under pressure the 4,608-slot run ended with only 19 slots free and 4,589 retained. Retention alone does not indicate a leak.
5. M8 budget 256 reduced the largest observed short-request gap but worsened p95 ITL and long-request TTFT. In M9 at budget 512, mixing saved 31 forwards. The BF16 outputs diverged. The two FP32 reference repeats agreed across modes.
6. Historical M10 exact buckets 1–8 covered all 340 decodes at a cost of about 1,099 MiB more baseline allocation than eager. With staggered arrivals the dense run matched its first output in just two of five repeats.
7. The corrected sweep found that the benefit of eager batched writes grew with batch size. At each size all three paths agreed on IDs across five repeats. The graph path was fastest on this fixed workload.

[![Output tokens per second for identical deterministic arrivals in three graph configurations](../diagrams/27-performance.svg)](../diagrams/archify/27-performance.svg)

*Historical workload `c351e38fe16432c4`. [Eager](../../benchmarks/results/m10/deterministic-eager.json), [sparse](../../benchmarks/results/m10/deterministic-sparse.json) and [dense](../../benchmarks/results/m10/deterministic-dense.json) differ in graph dispatch and associated storage. Each bar uses five measured runs.*

## Reproduce a row

Use the [Ubuntu setup](../quickstart.md). The [command printer](../../scripts/reproduce.py) translates the saved workload or args into current CLI flags, redirects JSON into build and prints a shell-quoted command for inspection. Use it with any linked timing JSON in the tables. Historical CPU entries are archived for study. Reserve new performance runs for Ubuntu CUDA. Historical results remain unchanged. Run from the root.

```sh
mkdir -p build
python3 scripts/reproduce.py benchmarks/results/m10/capture-cost.json
python3 scripts/reproduce.py benchmarks/results/m2/cuda-fp32-b1-p512-o128.json
sh scripts/validate_cuda.sh
uv run --frozen --extra cuda python -m scripts.diagnose_m9
```

The [validation script](../../scripts/validate_cuda.sh) runs two FP32 scheduler experiments and twelve BF16 write experiments at B=1, 4, 8 and 16, writing new files to `build/validation/`. It uses the synced environment’s Python. To reproduce the historical setup workload with today’s timing boundaries use this command.

```sh
make CUDA=1 bench-serving ARGS="--dtype bfloat16 --mode continuous \
  --num-requests 32 --max-running-requests 8 --variable-prompt \
  --prompt-len 1024 --variable-output --output-len 128 --seed 42 \
  --arrival-interval-ms 0 --arrival-burst-size 32 --warmup 2 --repeats 3 \
  --cache-type paged --kv-cache-capacity 32768 --decode-mode padded \
  --attention-backend flashinfer --prefill-backend flashinfer \
  --enable-cuda-graph --cuda-graph-batch-sizes 1 2 3 4 5 6 7 8 \
  --json build/capture-cost.json"
```

Compare the emitted workload ID, actual token counts, args and environment. Verify no new captures in timed runs before calling them warm. `make figures` regenerates the checked-in charts and tables without a GPU. [The generator](../../scripts/results.py) recomputes medians from serving runs, verifies workload digests, output lengths, available pool totals and capture deltas, and compares the actual token arrays. The [original M4 CPU logs](../../benchmarks/results/m4) remain available separately. They are excluded from the CUDA comparisons.

## From uncached generation to graph replay

Median batch time fell from 9.206 s to 0.728 s, a **12.65× throughput gain** at fixed output length. Peak allocation rose from 1,366 to 5,194 MiB, including a 32,768-slot pool on the graph path. The contiguous cache alone reached 1,557 tok/s. Switching to ordinary paged execution lowered that to 887 tok/s on this uniform batch. Batched writes reached 1,711 tok/s and graph replay reached 2,815 tok/s.

Every path reproduced its own IDs across five runs. In request 0 at zero-based position 50, uncached generation chose 220 while all cached paths chose 279. At position 58 the contiguous path chose 315 while the paged paths chose 304. The saved IDs locate the first disagreements but cannot establish the cause. **All three paged paths matched exactly**, giving a **3.17×** gain from ordinary paged execution through replay with unchanged outputs.

Run `uv run --frozen --extra cuda python -m scripts.compare_generation` on Ubuntu with CUDA. The [comparison script](../../scripts/compare_generation.py) writes `build/end-to-end.json`. The [archived measurements](../../benchmarks/results/validation/end-to-end.json) include elapsed seconds, peak PyTorch allocations, dispatch counts and every output ID. See the [computed rates and first differences](results.md#end-to-end-text-generation).

Each path generates text for 16 identical prompts arriving together. Each prompt contains 128 repetitions of ` hello` and each request produces 128 tokens. Qwen3-0.6B runs in BF16 with greedy sampling and EOS ignored. The experiment uses one process, a new engine per configuration and a fixed order. Each engine warms up twice before five timed batches. Synchronization brackets the whole batch, including tokenization, scheduling where applicable, sampling and conversion of IDs back to strings. Loading the weights, compiling kernels and capturing the graph happen outside the measured interval.

1. **Uncached** uses the static API and recomputes the growing sequence at each step.
2. **Contiguous** keeps that API and reuses the earlier keys and values.
3. **Paged** switches to the continuous API with 32,768 slots and FlashInfer for packed prefill and paged decode. Several things change together here, so the difference cannot isolate a kernel.
4. **Batched** updates KV slots across the batch in eager execution.
5. **Graph** replays the fixed-size decode with device-side writes. Each measured batch includes one prompt pass and 127 replays.

The numerator is 2,048 output tokens per batch. Divide it by the median elapsed seconds for each path, then divide the final rate by the uncached rate for the overall speedup. These are configurations of the current engine. Equal lengths leave no empty places to refill. Prefix sharing, chunking and mixed batching are disabled. Their benefits require different workloads. The serving sweep below uses different synchronization and detokenization boundaries.

## Why did paged KV trail contiguous KV?

The 887 versus 1,557 tokens/s comparison changes storage, attention backend, scheduling and how the engine writes new tokens. **The paged path spent enough time on per-request writes to reverse the ranking.** Switching only its decode write path raised the original rate from 887 to 1,711 tokens/s. The paged outputs matched exactly, and CUDA Graphs were off in both runs.

Consider a single decode step with 16 live requests and 28 layers.

| Path | Work done to append one token per request |
|---|---|
| [Static contiguous](../../mini_infer/kv_cache/contiguous.py) | Each layer concatenates the entire batch once for K and once for V. That is 56 calls to `torch.cat`. They copy old history, but all rows have equal lengths and only 128–254 past tokens in this experiment. |
| [Ordinary paged](../../mini_infer/attention/context.py) | Each layer loops over 16 requests. [Each write](../../mini_infer/kv_cache/paged.py) looks up a mapping, slices the current slots and updates the layer length. The [pool](../../mini_infer/kv_cache/memory_pool.py) constructs a device index tensor and calls `index_copy_` twice. That is **448 index tensors and 896 indexed writes** per step. |
| [Batched paged](../../mini_infer/model_runner.py) | The runner prepares one vector of 16 write destinations for the whole step. Every layer reuses it, giving **one write-index tensor and 56 indexed writes**. The runner commits the lengths after the forward. |

These are counts of calls in the implementation, not GPU kernel timings. FlashInfer reads paged history efficiently, but it does not eliminate the Python loop that writes the new K and V before attention.

![How the two paged paths update the same slots](../diagrams/archify/24-write.svg)

### Isolate the writes

The [follow-up experiment](results.md#decode-write-costs) reused a single paged engine and alternated the order of the paths. It held scheduling, prompts, BF16, pool capacity, FlashInfer prefill and decode, and greedy sampling fixed. The only switch within the paged pair was `runner.enable_batched_kv_write`.

The first step took about 49 ms either way. The remaining 127 steps and conversion back to text took **2,313 ms with individual writes and 1,169 ms with batched writes**, a 49% reduction. All six runs per path matched the archived paged token IDs by SHA-256. This measures the combined effect of batching, index preparation and length bookkeeping. Separating their individual costs would require profiling.

The dense baseline also benefited from the static API. On the same dense engine, switching to [grouped continuous execution](../../mini_infer/kv_cache/batched.py) increased the remaining time from 1,314 to 1,961 ms. That path manages separate request caches and concatenates rows back into a batch. The dense outputs matched each other, but differed from paged outputs. The two pairs answer different questions, so their time differences cannot be added.

Run `uv run --frozen --extra cuda python -m scripts.diagnose_writes` on the [Ubuntu setup](environment.md). The [script](../../scripts/diagnose_writes.py) writes `build/write-costs.json`. It synchronizes after the first step, runs two warmup rounds and six measured rounds in alternating order, and includes detokenization. This extra boundary and the two resident engines differ from the original five-path run. Expect slightly different rates.

Paging lets unequal requests grow independently and share prefixes. This workload has equal lengths, simultaneous arrivals and no prefix sharing. For cases that exercise those benefits see [allocation and reuse](../tutorial/part-04-memory-and-attention/chapter-11-paged-kv.md) and [the prefix experiment](../tutorial/part-04-memory-and-attention/chapter-15-radix-prefix.md).

## Timed boundaries

[Static generation](../../benchmarks/benchmark_generation.py) warms each selected cache mode before measuring it in command order. Timing brackets generation with synchronization. Per-step callbacks record token counts and times. ITL percentiles use nearest rank. The saved M2 rows contain summary medians and sometimes a decoded-text comparison. They cannot establish per-run ID equality.

[Serving](../../benchmarks/benchmark_serving.py) constructs prompts before timing and includes arrivals, queueing, tokenization in add_request, scheduling, sampling and step synchronization. Model loading is outside. Requests use greedy sampling with EOS ignored. The ordinary generator uses repeated single-token fragments, fixed lengths or seeded variation. Prefix workloads insert a distinct marker after the shared portion and check tokenizer round trips. The mixed workload overrides generic count and arrival settings. Four 128-input, 128-output requests arrive at zero. Eight 1,920-input, one-output requests arrive in pairs at 50, 150, 250 and 350 ms. Consult the saved workload rows.

Each run starts and ends drained. The harness checks request maps and free plus cached capacity, evicts reusable prefixes before the next run, resets runner counters, and keeps captured graphs warm. Wave and continuous order alternates within warmup and measurement loops when both run. Different CLI invocations use separate processes. Tail percentiles use linear interpolation at (n−1) × p/100. The table reports the median across runs of each run’s statistic and the observed throughput range. Single-GPU tails from a handful of requests are illustrative.

| Metric | Definition |
|---|---|
| TTFT / E2E | First visible token or completion time minus scheduled arrival. Both include queueing. |
| ITL / TPOT | One gap between emitted IDs, or (finish − first) / (outputs − 1). One-output requests have no TPOT. |
| Input / output tok/s | Total logical prompt or generated IDs divided by total elapsed seconds. Cached inputs still count toward input rate. |
| Requests/s | Completed requests divided by the same elapsed time. |
| Allocated / reserved | Live PyTorch allocation versus its caching allocator’s reserved memory. Extra peak subtracts the post-warmup baseline. Units are MiB, including M2 fields named mb that divide by 1,024². |
| Prefix hit rate | (Logical input − computed prompt tokens) / logical input. |
| Graph shares | Replays / all forwards or replays / decode-bearing forwards. The latter includes mixed calls in its denominator. |
| Pure decode tok/s | IDs in steps with decode and no prefill divided by time in just those steps. A separate prefill in the same scheduler iteration disqualifies it. |

In schema 1 the pure-decode timer stopped before the explicit post-step CUDA barrier. Host sampling can already synchronize. Schema 2 places that barrier inside the interval and records an eager batched-write counter and setup times when graphs are enabled. Keep those scopes separate.

## M10 evidence and caveats

The [three-repeat setup run](../../benchmarks/results/m10/capture-cost.json) used 20,397 prompt and 2,428 output IDs. It reached 968.64 output tok/s [968.54–968.72], TPOT 7.03 ms, and 1,247.88 tok/s in the pure-decode intervals. Its 340 replays and 23 eager prompt forwards give 100% decode coverage and 93.66% overall share. Eight graphs were captured during warmup and zero during measurement. All three repeats matched. Baseline allocation was 6,091.75 MiB, peak 6,255.07, extra 163.32 and peak reserved 6,540. The [setup log](../../benchmarks/results/m10/capture-cost.txt) gives 311.18 ms across eight buckets including initialization, planning, warmup and capture. It does not isolate JIT or cold startup.

The [original eager ablation](../../benchmarks/results/m10/ablation-batched-eager-b8.json) records a requested flag. [The baseline engine](https://github.com/shenli/mini-infer/blob/634a330/mini_infer/engine.py) omitted it from ModelRunner construction. Treat the old B=1, 4, 8 and 16 eager labels as unverified. The new [ordinary](../../benchmarks/results/validation/eager.json), [batched](../../benchmarks/results/validation/batched.json) and [graph](../../benchmarks/results/validation/graph.json) runs use workload `191de6c1c5b3e0ea` with eight 128-in/128-out requests. They show respectively zero eager batched calls, 127 eager batched calls and 127 graph replays per run. The fixed batch and variable workload answer different questions. All four original batch sizes were rerun. Batched eager throughput relative to ordinary eager increased from 1.05× at B=1 to 1.97× at B=16. Replay relative to batched eager ranged from 2.18× at B=1 to 1.63× at B=16. See the [write sweep](results.md#what-grows-with-batch-size).

## Where answers changed

Run-to-run consistency is weaker than cross-mode equality. [The generated comparisons](results.md) include disagreements in M5, M8, M9 and timing-sensitive or mixed M10. For M9 budget 512, request 0 first differs at zero-based output 28. Separate picked 5109 and mixed picked 11931. The [fresh no-cache replay](../../benchmarks/results/validation/m9-logits.json) used the verified prompt and identical preceding IDs. It ranked 11931 above 5109 by 0.04264 in FP32 and 0.125 in BF16. Neither value is the original batched margin. Rounding and changed batch composition remain hypotheses. Diagnosing the cause requires preserving both original logits and the exact schedule at the first disagreement. No tolerance or workload was changed to remove failures.

## What we did not measure

These experiments do not establish multi-GPU scaling, cold process latency, production service-level guarantees, performance on other models, or a comparison with mature serving engines. The synthetic prompts and short repeat series are deliberate teaching controls.
