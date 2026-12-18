# Phase 0 · What can the course demonstrate?

Base [d0f6e7e](https://github.com/shenli/mini-infer/tree/d0f6e7e1062b7ef6359393c547a81857f0b7e1be) on 2026-12-17. The tracked tree was clean. The two untracked task briefs stay local. The superseded five-file preview was withdrawn before work on this branch. This inventory describes the [first edition](../tutorial/00-foundations.md) before the rewrite. For the finished course, see the [chapter index](../tutorial/README.md) and [final checks](course-review.md).

## Reader questions and evidence

The first column uses **course chapter numbers**. Lab numbers are the stable CLI IDs from the first edition. The source links point into this checkout. For a historical implementation, use the tag ledger below. An assertion or trace is evidence of behavior, not a timing result.

| Chapter and question | Implementation | Test | Evidence or exercise |
|---|---|---|---|
| 00 · How can prefill predict an output before decode starts? When does EOS stop the loop? | [engine](../../mini_infer/engine.py) · [sampling](../../mini_infer/sampling.py) | [engine](../../tests/test_engine.py) | Lab 01 · count inputs |
| 01 · Why does a slice share storage? How does a one-dimensional key mask broadcast? | [qwen3](../../mini_infer/models/qwen3.py) · [padded](../../mini_infer/kv_cache/padded.py) | [kv_cache](../../tests/test_kv_cache.py) | Lab 00 · strides and mask |
| 02 · Where do device copies and launches occur? Which transfers cross the host boundary? | [model_runner](../../mini_infer/model_runner.py) · [memory_pool](../../mini_infer/kv_cache/memory_pool.py) | [cuda_graph_runner](../../tests/test_cuda_graph_runner.py) | [microbench-b8](../../benchmarks/results/m10/microbench-b8.txt) |
| 03 · Which weights persist? Why do query and KV widths differ? | [qwen3](../../mini_infer/models/qwen3.py) · [layers](../../mini_infer/models/layers.py) | [m0](../../tests/test_m0.py) | Lab 01 · causality and logits |
| 04 · What loads once? Can rounding change greedy IDs? | [weights](../../mini_infer/models/weights.py) · [config](../../mini_infer/config.py) | [qwen3_reference](../../tests/test_qwen3_reference.py) | [m9-logits](../../benchmarks/results/validation/m9-logits.json) |
| 05 · How do sampling and termination select the next input? | [sampling](../../mini_infer/sampling.py) · [engine](../../mini_infer/engine.py) | [sampling](../../tests/test_sampling.py) · [engine](../../tests/test_engine.py) | Lab 01 · compare argmax |
| 06 · Why require equal prompt lengths in a fixed batch? | [engine](../../mini_infer/engine.py) | [engine](../../tests/test_engine.py) | [cuda-bf16-b16-p512-o128](../../benchmarks/results/m2/cuda-bf16-b16-p512-o128.json) |
| 07 · Which positions need fresh projections and which keys remain visible? | [qwen3](../../mini_infer/models/qwen3.py) · [naive_backend](../../mini_infer/attention/naive_backend.py) · [contiguous](../../mini_infer/kv_cache/contiguous.py) | [kv_cache](../../tests/test_kv_cache.py) · [engine](../../tests/test_engine.py) | Lab 02 · full versus cached |
| 08 · Why do B, T and KV heads determine storage? What does reservation cost? | [base](../../mini_infer/kv_cache/base.py) · [preallocated](../../mini_infer/kv_cache/preallocated.py) | [kv_cache](../../tests/test_kv_cache.py) | [cuda-bf16-b1-p512-o128](../../benchmarks/results/m2/cuda-bf16-b1-p512-o128.json) |
| 09 · Who can join the next step? Why does completion order vary? | [request](../../mini_infer/scheduler/request.py) · [scheduler](../../mini_infer/scheduler/scheduler.py) | [lifecycle](../../tests/test_lifecycle.py) | [padded](../../benchmarks/results/validation/padded.json) |
| 10 · Which state belongs to the decision, forward, context or request? | [schedule_batch](../../mini_infer/scheduler/schedule_batch.py) · [forward_batch](../../mini_infer/forward_batch.py) · [model_runner](../../mini_infer/model_runner.py) | [forward_batch](../../tests/test_forward_batch.py) · [mixed_engine](../../tests/test_mixed_engine.py) | Lab 03 · step versus call |
| 11 · Why does one slot span all layers? What does C count? | [allocator](../../mini_infer/kv_cache/allocator.py) · [request_pool](../../mini_infer/kv_cache/request_pool.py) · [memory_pool](../../mini_infer/kv_cache/memory_pool.py) | [paged_kv_cache](../../tests/test_paged_kv_cache.py) | Lab 04 · mapping and release |
| 12 · Why group equal lengths? Which padded columns can a request see? | [batched](../../mini_infer/kv_cache/batched.py) · [padded](../../mini_infer/kv_cache/padded.py) | [kv_cache](../../tests/test_kv_cache.py) | [cpu_paged_padded](../../benchmarks/results/m4/cpu_paged_padded.txt) |
| 13 · What do page offsets, indices and last lengths mean? Why insert a page axis? | [metadata](../../mini_infer/attention/metadata.py) · [paged_reference](../../mini_infer/attention/paged_reference.py) · [flashinfer_backend](../../mini_infer/attention/flashinfer_backend.py) | [attention_metadata](../../tests/test_attention_metadata.py) · [flashinfer_backend](../../tests/test_flashinfer_backend.py) | [m5-bf16-flashinfer](../../benchmarks/results/m5/m5-bf16-flashinfer.json) |
| 14 · Where do ragged prompt rows start, and which rows yield scores? | [packed_reference](../../mini_infer/attention/packed_reference.py) · [model_runner](../../mini_infer/model_runner.py) | [packed_prefill](../../tests/test_packed_prefill.py) | [m6-prefill-only-b4-packed_reference](../../benchmarks/results/m6/m6-prefill-only-b4-packed_reference.json) |
| 15 · Why split a radix edge? Why recompute the final prompt ID? | [radix_cache](../../mini_infer/kv_cache/radix_cache.py) · [manager](../../mini_infer/kv_cache/manager.py) | [radix_cache](../../tests/test_radix_cache.py) · [prefix_cache](../../tests/test_prefix_cache.py) | [m7-prefill-p960-on](../../benchmarks/results/m7/m7-prefill-p960-on.json) |
| 16 · Who owns a borrowed row? Can completed decode inputs survive eviction pressure? | [manager](../../mini_infer/kv_cache/manager.py) · [paged](../../mini_infer/kv_cache/paged.py) | [kv_cache_manager](../../tests/test_kv_cache_manager.py) · [prefix_cache](../../tests/test_prefix_cache.py) | [m7-memory-pressure-b4-c4608](../../benchmarks/results/m7/m7-memory-pressure-b4-c4608.json) |
| 17 · How do partial prefill and prefix matching share a cursor? When can B sample? | [prefill](../../mini_infer/scheduler/prefill.py) · [engine](../../mini_infer/engine.py) | [chunked_prefill](../../tests/test_chunked_prefill.py) | [m8-mixed-budget-256](../../benchmarks/results/m8/m8-mixed-budget-256.json) |
| 18 · How do tasks select logits and route predictions to the right requests? | [forward_batch](../../mini_infer/forward_batch.py) · [model_runner](../../mini_infer/model_runner.py) | [mixed_batch](../../tests/test_mixed_batch.py) · [mixed_engine](../../tests/test_mixed_engine.py) | [mixed-budget-256](../../benchmarks/results/m9/mixed-budget-256.json) |
| 19 · Who plans attention? Why might splitting a reduction help a small batch? | [flashinfer_backend](../../mini_infer/attention/flashinfer_backend.py) | [flashinfer_backend](../../tests/test_flashinfer_backend.py) | [microbench-b8](../../benchmarks/results/m10/microbench-b8.txt) |
| 20 · What repeats at fixed addresses? Why are 512 KiB of indices independent of BF16? | [cuda_graph_runner](../../mini_infer/cuda_graph_runner.py) · [model_runner](../../mini_infer/model_runner.py) · [context](../../mini_infer/attention/context.py) | [cuda_graph_runner](../../tests/test_cuda_graph_runner.py) · [cuda_graph_integration](../../tests/test_cuda_graph_integration.py) | [deterministic-dense](../../benchmarks/results/m10/deterministic-dense.json) |
| 21 · Why can ordinary paged writes lose to contiguous appends? | [context](../../mini_infer/attention/context.py) · [memory_pool](../../mini_infer/kv_cache/memory_pool.py) · [engine](../../mini_infer/engine.py) | [kv_cache](../../tests/test_kv_cache.py) · [mixed_engine](../../tests/test_mixed_engine.py) | [write-costs](../../benchmarks/results/validation/write-costs.json) |
| 22 · Can a request finish while its computed slots remain occupied? | [engine](../../mini_infer/engine.py) · [manager](../../mini_infer/kv_cache/manager.py) | [lifecycle](../../tests/test_lifecycle.py) | Lab 11 · 17 free + 15 retained |
| 23 · How do we isolate throughput gains and investigate divergent tokens? | [model_runner](../../mini_infer/model_runner.py) · [sampling](../../mini_infer/sampling.py) | [qwen3_reference](../../tests/test_qwen3_reference.py) | [end-to-end](../../benchmarks/results/validation/end-to-end.json) |
| 24 · Which assumptions fail in a production scheduler or server? | [config](../../mini_infer/config.py) · [engine](../../mini_infer/engine.py) | [engine](../../tests/test_engine.py) | Scope review · no multi-device result |

M3 has no archived M3 directory. Use Lab 03 for the API and the later wave/continuous validation for timing, labeled as such. M4 has text logs only. The small MLP experiment isolates submission overhead and says nothing about the actual choice of Split-KV. M5, M9 and M10 include mismatched outputs. Keep the [comparison tables](../benchmarks/results.md) and [method limits](../benchmarks/README.md) adjacent to claims. The 32-request graph sweep, fixed-size validation and five-path text-generation experiment have different denominators.

## Historical snapshots

Resolved with `git rev-parse refs/tags/<name>^{commit}` to avoid confusing tag objects or branches with commits. Each link below uses the full commit. Tags are read-only in this migration.

| Tag | Commit | Proposed chapters |
|---|---|---|
| `m00-model-foundation` | [f9be243](https://github.com/shenli/mini-infer/tree/f9be2431b8693a15b60533c196b31512fe72f75c) | 03–04 |
| `m01-naive-generation` | [d7f1be1](https://github.com/shenli/mini-infer/tree/d7f1be18fdcc29978720f4eb8c5e7e26114120d6) | 05–06 |
| `m02-contiguous-kv-cache` | [b097825](https://github.com/shenli/mini-infer/tree/b09782520189807547efad187e4688e363fb8330) | 07–08 |
| `m02-kv-cache-baseline` | [99a28c5](https://github.com/shenli/mini-infer/tree/99a28c5a5eb91e7325f45f30505816b8d834ff0c) | 07–08 |
| `m02-preallocated-kv-cache` | [5f59476](https://github.com/shenli/mini-infer/tree/5f594763d094789ff4a940887fd1172697c47926) | 07–08 |
| `m03-continuous-batching` | [b1d488e](https://github.com/shenli/mini-infer/tree/b1d488e16320cabe420f8e9ac2a69895e728f867) | 09–10 |
| `m04-paged-kv-cache` | [e27ca7b](https://github.com/shenli/mini-infer/tree/e27ca7b77d1f5779f79dfd242427bd6d3332cfae) | 11–12 |
| `m05-native-paged-attention` | [ddd7514](https://github.com/shenli/mini-infer/tree/ddd75149512bca2d86cc790859911abc4e2c2205) | 13 |
| `m06-packed-prefill` | [bfeaac6](https://github.com/shenli/mini-infer/tree/bfeaac6a53ceb4b0b6a6ae4c16c1e5d1462a3b6c) | 14 |
| `m07-radix-prefix-cache` | [313a41e](https://github.com/shenli/mini-infer/tree/313a41eb170783c85307e4d258ecce92e5a5e0e0) | 15–16 |
| `m08-chunked-prefill` | [bd78ddb](https://github.com/shenli/mini-infer/tree/bd78ddb62c33790cf86d1e622aea9e692c704157) | 17 |
| `m09-mixed-batching` | [6c24951](https://github.com/shenli/mini-infer/tree/6c249510d49fd34f7e24a5bb6bc37be58ebfe6fa) | 18 |
| `m10-cuda-graphs` | [634a330](https://github.com/shenli/mini-infer/tree/634a3307ddfcecf562d6dbe64642e183a135e807) | 19–21 |

At M2 compare [the historical implementation](https://github.com/shenli/mini-infer/tree/99a28c5a5eb91e7325f45f30505816b8d834ff0c/mini_infer/kv_cache) with the current dense cache contract. M3 already has a runner and forward batch. Later chunked and mixed paths need separate treatment. At M10, [Engine](https://github.com/shenli/mini-infer/blob/634a3307ddfcecf562d6dbe64642e183a135e807/mini_infer/engine.py) omitted the eager batched-write flag when constructing the runner. The [current constructor](../../mini_infer/engine.py) forwards it. Prefer measured branch counters in validation over filenames in the historical ablation.

## Migration ledger

Keep all existing URLs and heading fragments in place during review. [The frozen inventory](legacy.json) records every original documentation path, its Git blob ID and Markdown headings outside code fences, plus the exact internal fragment links already in use. Preserve the original target for each fragment during migration. For a split chapter retain a short landing page with its former anchors, cross-links and stable Lab command. Change the book manifest only after review. Include a topic once in a reading edition.

| Existing path | CLI Lab | Future destinations |
|---|---|---|
| [00-foundations](../../docs/tutorial/00-foundations.md) | 00 | 01–02 |
| [01-model-and-generation](../../docs/tutorial/01-model-and-generation.md) | 01 | 00, 03–06 |
| [02-kv-cache](../../docs/tutorial/02-kv-cache.md) | 02 | 07–08 |
| [03-continuous-batching](../../docs/tutorial/03-continuous-batching.md) | 03 | 09–10 |
| [04-paged-kv-cache](../../docs/tutorial/04-paged-kv-cache.md) | 04 | 11–12 |
| [05-native-paged-attention](../../docs/tutorial/05-native-paged-attention.md) | 05 | 13 |
| [06-packed-prefill](../../docs/tutorial/06-packed-prefill.md) | 06 | 14 |
| [07-radix-prefix-cache](../../docs/tutorial/07-radix-prefix-cache.md) | 07 | 15–16 |
| [08-chunked-prefill](../../docs/tutorial/08-chunked-prefill.md) | 08 | 17 |
| [09-mixed-batching](../../docs/tutorial/09-mixed-batching.md) | 09 | 18 |
| [10-cuda-graph](../../docs/tutorial/10-cuda-graph.md) | 10 | 19–21 |
| [11-integration-and-tradeoffs](../../docs/tutorial/11-integration-and-tradeoffs.md) | 11 | 22–24 |

The glossary, quickstart, architecture, shapes, benchmarks, testing, milestone and Chinese reference pages keep their URLs. Preserve [the five-step trace](../../examples/trace_request.py) with its existing IDs and 32-slot pool for chapter 22. The chapter 07 token puzzle and the chapter 20 two-row replay will be independent, labeled fixtures.

## Visual and tooling decisions

All 36 entries in the [existing visual inventory](../diagrams/index.md) have a compact SVG, an editable Archify source and a corresponding export. Preserve all three. Use the following disposition for the first review.

| Figure IDs | Treatment and rationale |
|---|---|
| 01–03 | Retain the engine, layer and head diagrams for background. Recheck the head dimensions against the checkpoint before using them. |
| 04–06 | Keep the three-output puzzle. Redraw the cost comparison on identical columns and use a new three-past, two-new mask. The old two-past mask answers a different question. |
| 07–08 | Keep the copy and capacity comparisons for chapter 08. Derive the byte count once in the sample. |
| 09–11, 12–16 | Keep scheduling, pool, padding and page-index figures for 09–13. Defer the combined pool example until those chapters. |
| 17–21 | Preserve packing, ownership and scheduling examples for 14–18. Their illustrative slots do not describe the graph example. |
| 22–23, 24–26 | Keep per-layer write counts for 21. Replace the separate address and membership stories in the new sample with one consistent B=2 trace. Show setup, dispatch and the boundary separately. |
| 27–29 | Keep old charts and lifecycle trace with the original workloads. Recompute the graph sweep and show errors alongside timing in 20. |
| M2, M4, M5, M6, M7, M8, M9 | Keep the seven benchmark comparisons attached to their own workloads. Never concatenate them into a cumulative performance series. |

- [Lab dispatch](../../scripts/lab.py) extracts the first Python block after each numbered lab heading and uses the trace example for 11. Keep these files at the tutorial root. New samples live in subdirectories with named experiments.
- [Figures](../../scripts/figures.py) and [results](../../scripts/results.py) support generation and byte checks. Use the same SVG primitives for precise, reproducible sample diagrams in a separate subdirectory. The [Archify builder](../../scripts/archify.py), [gallery](../../scripts/gallery.html) and [exporter](../../scripts/export_archify.py) remain optional for the existing interactive companions.
- [Book assembly](../../scripts/book.py) checks links across the documentation but expects exactly 00–11 for the reading edition. Add an opt-in sample selection, preserve its normal output and reuse the [stylesheet](../../scripts/book.css). Keep generated editions under build.
- [Reproduction](../../scripts/reproduce.py), [generation](../../scripts/compare_generation.py), [M9 diagnosis](../../scripts/diagnose_m9.py), [writes](../../scripts/diagnose_writes.py) and [CUDA validation](../../scripts/validate_cuda.sh) serve distinct experiments. Read archived JSON in place. Never regenerate it as a side effect of building the book.

The sequence of optimization questions draws on Eason Huang’s [engine article](https://easonhuang.dev/blog/llm_inference_engine) and [vllm-ladder](https://github.com/GuyOnWifi/vllm-ladder). The walkthrough of responsibilities draws on Aleksa Gordić’s [Inside vLLM](https://www.aleksagordic.com/blog/vllm), an analysis of vLLM V1 at commit 42172ad, also [published by vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm). Use these as teaching references for 10, 22 and 24. All timings and diagrams here originate in mini-infer.
