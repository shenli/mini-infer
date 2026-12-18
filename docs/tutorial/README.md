<a id="building-a-mini-llm-inference-engine"></a>

# Build an LLM Inference Engine from Scratch

*From the first token to CUDA Graphs — a hands-on guide to inference systems*

Why does a model read five tokens to produce a three-token answer? Why might a faster attention kernel leave the engine slower? Work from an integer sequence to a running, single-device Qwen3 engine. You will need Python, a dot product and the [CPU setup](../quickstart.md). The small experiments use local tensors and seeded weights. Real checkpoints and NVIDIA work are marked separately.

- **Five minutes** · Run the [first cache experiment](../../README.md#start-learning-on-cpu).
- **One sitting** · Follow [the illustrated story](../story.md) from a streaming pause to GPU replay.
- **Already know Transformers?** Start with [sampling](basic-engine/05-sampling.md), then 07, 09 and 11.
- **Interested in GPU execution?** Read 02, 08, 13 and 19–21 in that order.
- **Validating a change?** Reconstruct 22, apply 23 and check the [test report](../testing.md).

## Work through the labs

From the repository root, run `uv run --frozen python -m scripts.lab 5` to see a one-index change mix two requests. Omit the number for all twelve offline labs. **Lab IDs stay fixed across editions.** Lab 05 belongs with Chapter 13. Follow the [exercise index](exercises.md) for hints and answers, the [glossary](glossary.md) for terms and [errata](errata.md) for unresolved results.

To execute the standalone Python blocks from one chapter, run `uv run --frozen python -m scripts.course_labs 14`. Omit the number to run every complete block in a fresh Python process. Source excerpts are labeled and skipped. The named examples and hardware checks have their own commands.

## Chapters

Allow roughly 10–20 minutes per chapter, longer for the two worked studies in 07 and 20. Each part builds on the preceding one. Compare historical snapshots in the [milestone guide](../milestones.md). For implementation, test and evidence links by chapter, see the [source map](../rewrite/audit.md).

### I · Foundations

- [00 · How many times does a model read its own answer?](foundations/00-tokens.md)
- [01 · When two arrays have the same shape and different answers](foundations/01-tensors.md) · Lab 00
- [02 · Where do the bytes travel?](foundations/02-gpu.md)
- [03 · How does Qwen3 turn a token into scores?](foundations/03-qwen3.md) · Lab 01
- [04 · What loads once, and what can change by a single bit?](foundations/04-weights.md)

### II · A basic engine

- [05 · Write the loop that turns scores into text](basic-engine/05-sampling.md)
- [06 · When does a bigger batch help?](basic-engine/06-static-batching.md)
- [07 · Why a KV cache works](basic-engine/07-kv-cache.md) · Lab 02
- [08 · How much history can we afford?](basic-engine/08-kv-budgets.md)

### III · Serving and scheduling

- [09 · When can the next request start?](serving/09-continuous-batching.md) · Lab 03
- [10 · Why does an engine need two kinds of batch?](serving/10-model-runner.md)

### IV · Memory and attention

- [11 · A logical position needs a physical address](memory-and-attention/11-paged-kv.md) · Lab 04
- [12 · One new token each, three different histories](memory-and-attention/12-variable-length.md)
- [13 · Can attention read scattered keys directly?](memory-and-attention/13-native-attention.md) · Lab 05
- [14 · Pack work without joining conversations](memory-and-attention/14-packed-prefill.md) · Lab 06
- [15 · When can two requests share a prefix?](memory-and-attention/15-radix-prefix.md)
- [16 · Who can give a slot back?](memory-and-attention/16-ownership.md) · Lab 07

### V · Scheduling and GPU optimization

- [17 · How much prompt work fits between two words?](scheduling-and-gpu/17-chunked-prefill.md) · Lab 08
- [18 · Which rows in a mixed batch should produce tokens?](scheduling-and-gpu/18-mixed-batching.md) · Lab 09
- [19 · Is the GPU waiting for work or short of parallel work?](scheduling-and-gpu/19-launch-and-split-kv.md)
- [20 · What can a CUDA Graph replay when every request changes?](scheduling-and-gpu/20-cuda-graphs.md)
- [21 · Why did paged KV lose to a contiguous cache?](scheduling-and-gpu/21-batched-writes.md)

### VI · Putting it together

- [22 · Five steps from a shared prompt to an empty pool](synthesis/22-request-lifecycle.md) · Lab 11
- [23 · What would convince you an optimization worked?](synthesis/23-measurement.md) · Lab 10
- [24 · What breaks when a worker becomes a service?](synthesis/24-production.md)

## Read offline

Run `python3 scripts/book.py --markdown` for a single Markdown manuscript with repository-relative images, `make book` for self-contained HTML with Pandoc 3.9 or `make pdf` to print it with Chrome. The resulting files are under `build/mini-infer.*`. Set `CHROME` if the executable is outside the default location. Diagrams, measurement notes and solutions are available offline. External source and reference links need a connection.

The [first edition](00-foundations.md) and its numbered exercises remain at their original addresses. Use `python3 scripts/book.py --legacy` for that reading path or `python3 scripts/book.py --samples` for just Chapters 07 and 20.

[Visual index](../diagrams/index.md) · [Documentation index](../index.md) · [中文导读](../zh/README.md)
