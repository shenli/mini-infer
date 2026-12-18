# Building a Mini LLM Inference Engine

*From First Token to CUDA Graphs*

Start with a table lookup, then follow the same two questions through the engine. Which positions need work? Who owns the answers already in memory? Each chapter includes a worked example, source links and an experiment. Run commands from the repository root after [setup](../quickstart.md). For the CPU examples on Linux use `CUDA=0` with Make.

Select an illustration to open its Archify walkthrough. The [visual guide](../diagrams/index.md) pairs every diagram with its corresponding tensor layout, trace or chart.

## Work through the labs

After `make CUDA=0 sync`, try `uv run --frozen python -m scripts.lab 5`. It prints the exact Python from chapter 5 and runs it. Both batches have the same tensor shapes. Find the single offset that lets the wrong request read a token. Omit the number to run all twelve labs. The numbered labs need neither model downloads nor a GPU. Chapter 10 analyzes captured benchmark evidence on CPU. Chapter 11 runs [an instrumented tiny engine](../../examples/trace_request.py).

For a first reading, work through 00–02 on paper, then use 03–07 to follow two requests through the cache. At 08–11 keep the [benchmark tables](../benchmarks/results.md) open. Predict the metric that should change, check it against the paired runs and look at the token comparison before interpreting the timing. Read the lab source before running a modified checkout.

## Chapters

- [00 · Tensors, devices and memory](00-foundations.md)
- [01 · Model and generation](01-model-and-generation.md)
- [02 · KV cache and memory budgets](02-kv-cache.md)
- [03 · Continuous batching](03-continuous-batching.md)
- [04 · Paged KV storage](04-paged-kv-cache.md)
- [05 · Native paged attention](05-native-paged-attention.md)
- [06 · Packed prefill](06-packed-prefill.md)
- [07 · Radix prefix cache](07-radix-prefix-cache.md)
- [08 · Chunked prefill](08-chunked-prefill.md)
- [09 · Mixed batching](09-mixed-batching.md)
- [10 · CUDA Graph replay](10-cuda-graph.md)
- [11 · A complete request](11-integration-and-tradeoffs.md)
- [Glossary](glossary.md)

## Read offline

The chapter files and [editable figures](../../scripts/figures.py) are the sources. Run `python3 scripts/book.py --markdown` for a single Markdown file in `build/` with repository-relative links. Use Python 3.12 or 3.13 and Pandoc 3.9 for `make book` to also build `build/mini-infer.html` with embedded SVG, print styles and a linked contents page. Run `make pdf` to print that HTML to `build/mini-infer.pdf` with local Chrome or Chromium. Set `CHROME` to the browser executable if discovery fails.

Take the HTML or PDF alone for offline reading. Supplementary source links in those editions target the GitHub default branch and need a connection. During review use the working tree for files that have not been published. The Markdown build resolves against this checkout. Generated editions stay out of Git.

[Documentation index](../index.md) · [中文导读](../zh/README.md)
