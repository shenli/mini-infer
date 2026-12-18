# Measurement notes for the two samples

Run `python3 scripts/sample_evidence.py` from the repository root. It reads the [archived results](../../benchmarks/results) in place, checks workload identity, counts matching token arrays, recomputes serving rates from elapsed seconds and sums the rounded setup times. The [script](../../scripts/sample_evidence.py) uses only Python’s standard library. The samples quote recorded measurements, separate from the new correctness experiments.

## Chapter 07 · A cold prompt followed by 127 appends

[M2 without KV](../../benchmarks/results/m2/cuda-fp32-nocache-b1-p2048-o128.json) and [M2 with KV](../../benchmarks/results/m2/cuda-fp32-b1-p2048-o128.json) record Qwen/Qwen3-0.6B on one RTX 4070 Ti SUPER, PyTorch 2.15.0+cu132, FP32, batch one, 2,048 input and 128 output tokens, two warmups and five repeats. These are **summaries**. The experiment reads the stored medians. Individual samples, seed, exact code revision, model snapshot and cross-file token IDs are not recorded.

The [M2 benchmark at 99a28c5](https://github.com/shenli/mini-infer/blob/99a28c5a5eb91e7325f45f30505816b8d834ff0c/benchmarks/benchmark_generation.py) constructs a static batch, sets the sequence limit to prompt plus output (2,176 here) and uses the dense path. A fresh generation has no reusable prefix. The synchronized wall clock encloses generation and text conversion. First-token time ends at the first callback. Each run’s later-token statistic averages gaps between callbacks. This is a different endpoint from dividing full generation time by token count. There is no serving arrival process, page capacity, graph or step budget.

The new CPU exercise uses a seeded two-layer FP32 model with four query heads, two KV heads and head width four. The independent [existing test](../../tests/test_kv_cache.py) uses two sequences and head width eight. Its tolerances are unchanged. The [real config](../tensor-shapes.md) was verified against the local checkpoint config at revision `c1899de289a04d12100db370d81485cdf75e47ca`. This does not establish the snapshot that produced the historical M2 files.

## Chapter 20 · Capacity, time and correctness

[All-at-once eager](../../benchmarks/results/m10/deterministic-eager.json), [sparse](../../benchmarks/results/m10/deterministic-sparse.json), [dense](../../benchmarks/results/m10/deterministic-dense.json) and [setup](../../benchmarks/results/m10/capture-cost.json) use the same 32 request lengths, seed 42, arrival 0 ms, BF16 Qwen/Qwen3-0.6B, RTX 4070 Ti SUPER and Torch 2.15.0+cu132. Actual prompts range from 281 to 1,010 tokens and outputs from 32 to 126. The running limit is eight. FlashInfer handles both prefill and decode. The pool holds 32,768 one-token pages. Prefix reuse, chunk budgets and mixed calls are off. The historical code defaulted to 2,048 positions. Effective limit, exact producing SHA, model revision, driver and library build are not recorded in those JSON files.

The [M10 benchmark](https://github.com/shenli/mini-infer/blob/634a3307ddfcecf562d6dbe64642e183a135e807/benchmarks/benchmark_serving.py#L293-L386) starts the serving timer after synchronization and stops after completion and synchronization. The pure decode timer surrounds the step **before** its explicit synchronization. The [current timer](../../benchmarks/benchmark_serving.py) includes that synchronization. The historical pure metric uses the count of decoding requests served in decode-only steps divided by the summed time for those steps. The files expose this rate and time, but no independent per-step trace. Avoid attributing the whole difference between the columns to prefill kernels.

Two warmups precede five runs per configuration, or three in the separate setup record. All have 2,428 output tokens per run, 340 decode forwards, 23 prompt forwards, 318 decode-only steps and zero new measured captures. Output arrays match the first eager run for every repeat in these four files. This is a limited empirical check. A warm graph survives across repeats. The saved counters identify the resident graphs, not their construction cost. The [setup log](../../benchmarks/results/m10/capture-cost.txt) gives the eight individually rounded times only for the setup experiment.

| Run | Output tokens/s, median [min, max] | Pure decode tokens/s, same aggregation | Baseline / peak allocated / peak reserved, MiB |
|---|---|---|---|
| Eager | 478.16 [469.82, 481.16] | 534.55 [523.90, 538.12] | 4,993.02 / 5,156.34 / 5,260 |
| Sizes 1, 2, 4, 8 | 810.31 [809.56, 812.47] | 1,056.13 [1,055.20, 1,059.04] | 5,541.50 / 5,704.82 / 5,900 |
| Sizes 1–8 | 968.67 [968.45, 970.08] | 1,247.09 [1,246.57, 1,249.24] | 6,091.75 / 6,255.07 / 6,540 |
| Separate setup run, sizes 1–8 | 968.64 [968.54, 968.72] | 1,247.88 [1,247.28, 1,247.92] | 6,091.75 / 6,255.07 / 6,540 |

In the [dynamic sparse](../../benchmarks/results/m10/dynamic-sparse.json) and [dynamic dense](../../benchmarks/results/m10/dynamic-dense.json) files, pairs arrive 20 ms apart. Repeat matches are 3/5 and 2/5 including the first run. Different timing can change the batch composition. The records alone cannot identify why the IDs changed. The [M9 diagnostics](../benchmarks/README.md) are another unresolved case and cannot serve as proof about M10.

## Independent write control

The [five-path JSON](../../benchmarks/results/validation/end-to-end.json), [measurement code](../../scripts/compare_generation.py) and [validation environment](../benchmarks/environment.md) describe a separate experiment after the M10 wiring fix. Qwen/Qwen3-0.6B at the validation snapshot above, BF16, RTX 4070 Ti SUPER, Torch 2.15.0+cu132. Sixteen identical synthetic prompts of 128 tokens arrive together. Greedy sampling forces 128 outputs per row by ignoring EOS. No sampling seed is recorded. The static paths run the whole fixed batch. The paged paths use a running limit of 16, 32,768 slots, FlashInfer, no prefix or chunk budget, the 2,048 default sequence limit and a warmed size-16 graph when enabled. The exact working tree SHA for the recorded patch is unavailable.

The timer includes tokenization, ID collection and text conversion, with synchronization at each boundary. Two warmups, then five measurements per mode. Compute the median of 2,048 divided by elapsed seconds. Each mode repeats exactly. The three paged modes agree across modes, with 127 batched eager calls or replays where requested. Uncached and paged first differ at request 0, zero-based output 50. Contiguous and paged first differ at output 58. Keep [the full comparison](../benchmarks/README.md#why-did-paged-kv-trail-contiguous-kv) separate from the 32-request experiment.

[Chapter 07](../tutorial/part-02-basic-engine/chapter-07-kv-cache.md) · [Chapter 20](../tutorial/part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md)
