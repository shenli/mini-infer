# Course review · December 18, 2026

This is an author review of the [25 chapters](../tutorial/README.md) and [standalone story](../story.md). The [source map](audit.md) records the starting point at d0f6e7e. The engine, tests, lockfile, historical tags and raw measurements remain unchanged. The [lab index](../tutorial/exercises.md#original-lab-numbers) links directly to each experiment. All labs run from the current course and their full output matched the original run byte for byte.

## Three ways to check the teaching

1. **Begin with the [README experiment](../../README.md#start-learning-on-cpu).** Lab 02 prints lengths 3, 4, 5. In [Chapter 07](../tutorial/part-02-basic-engine/chapter-07-kv-cache.md) ask which cached rows survive a change in the middle of the prompt. Then move the chunk boundary in the executable example and compare every score row.
2. **Reconstruct [the fifth step](../tutorial/part-06-synthesis/chapter-22-request-lifecycle.md).** Count the borrowed prefix once. The trace ends with 17 free and 15 retained slots. Eviction restores 32. The [exercise index](../tutorial/exercises.md) links each chapter to a hint and a worked answer.
3. **Test a plausible wrong implementation.** In [Chapter 20](../tutorial/part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md), replay with stale destinations. The arithmetic still looks right. Inspecting the pool reveals the wrong rows. [Chapter 21](../tutorial/part-05-scheduling-and-gpu/chapter-21-batched-writes.md) separates host commit, eager batched calls and graph replays.

## Executed checks

macOS 26.4.1, CPU, Python 3.12.13, Torch 2.15.0. Setup used the populated uv cache. Model checks used cached files. The chapter blocks ran in fresh Python processes with Hugging Face offline.

| Command | Observed result |
|---|---|
| `make CUDA=0 sync`, `make CUDA=0 lint` | Passed with the existing lockfile |
| `make CUDA=0 test` | 135 passed, 11 deselected |
| `make CUDA=0 test-all` | 136 passed, 10 CUDA tests skipped |
| `uv run --frozen python -m scripts.lab` and the same command with `2` | All 12 ran offline. The README output matched |
| `uv run --frozen python -m scripts.course_labs` | 37 complete Python blocks passed. Labeled source excerpts are excluded |
| `uv run --frozen python -m examples.trace_request` | Five steps reproduced |
| `uv run --frozen pytest -q tests/test_kv_cache.py -k static_paged` | 1 passed, 13 deselected |
| `python3 scripts/sample_evidence.py`, `make figures`, `make docs-check`, `git diff --check` | Passed |

A CPU smoke run matched generated IDs for both requests across wave and continuous execution. It required a cached checkpoint. One repeat provides no useful performance estimate.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m benchmarks.benchmark_serving \
  --device cpu --dtype float32 --num-requests 2 --max-running-requests 2 \
  --prompt-len 8 --output-len 3 --arrival-interval-ms 0 --mode both \
  --warmup 0 --repeats 1 --cache-type paged --kv-cache-capacity 32 \
  --attention-backend paged_reference --strict-match --json build/course-smoke.json
```

The [prototype validation log](review.md#nvidia-validation) records separate Ubuntu runs on an RTX 4070 Ti SUPER using the same engine revision. The full suite passed 146 tests with 17 warnings, including CUTLASS deprecations. The CUDA selection passed 10 tests. The explicit CUDA Qwen3-0.6B comparison against Transformers passed, as did both real capture exercises. These counts overlap. No dedicated FP16 or MPS run was performed.

## Reading and distribution

After the [diagram update](../diagrams/index.md#editing-figures), the full PDF spans 133 pages and the two sample chapters span 32. All 60 illustrations in the offline book loaded at widths of 360, 768 and 1,360 pixels. The 37 editable diagrams passed geometry and text checks.

### Original course build

- `python3 scripts/book.py --markdown`, `make book` and `make pdf` produced the combined manuscript, offline HTML and 130-page PDF in `build/`. The Markdown uses relative image paths. Share HTML or PDF for a standalone copy.
- `python3 scripts/book.py --samples --pdf` produced 31 pages and `python3 scripts/book.py --legacy --pdf` produced 44 using Git history at d0f6e7e. Only the legacy build needs that commit. The earlier [sample review](review.md) describes the shorter prototype build.
- The [illustration manifest](../diagrams/course.md) covers 60 placements. There are 33 new SVGs alongside 36 retained originals with Archify companions. Offline Chrome loaded every course image and resolved internal links at 360, 768 and 1360 pixels without page overflow. Checks included SVG text bounds, dark preference, grayscale and PDF page previews. Chrome emitted display-link diagnostics but finished all three exports. There was no physical print proof.
- Documentation checks cover navigation, image references, figure labels, [16 legacy paths and 14 fragment references](legacy.json). Online references still require network access.

## Evidence and decisions

The [measurement notes](evidence.md) and [errata](../tutorial/errata.md) distinguish missing IDs from observed differences. M5, M8, M9 and M10 disagreements remain open. On the fixed workload the three paged modes agree on IDs and span 3.17×. The five-path 12.65× spread includes different answers. No new GPU performance sweep or profiler attribution is claimed.

[Chapter 24](../tutorial/part-06-synthesis/chapter-24-production.md) links versioned vLLM and SGLang sources. [Teaching credits](audit.md#visual-and-tooling-decisions) cover Eason Huang and Aleksa Gordić. No independent learner evaluation has been performed. Before publication, the maintainer can use the three checks above to assess pacing and choose which editions to distribute.

## Local history

| Phase | Commit | Scope |
|---|---|---|
| 0 | `4a4dfb9` | Audit and migration inventory |
| 1 | `98964cc` | Chapters 07 and 20, experiments and evidence |
| 2 | `91ec411` | Foundations and basic generation |
| 3 | `5f9acad` | Scheduling, memory and attention |
| 4 | `005f9b3` | GPU work, measurement and synthesis |
| 5 | `86d9df6` | Story, navigation and reading paths |
| 6 | `347da47` | Figures, executable blocks and book builds |
| 7 | This report | Review and remaining limits |

Use `git log --oneline d0f6e7e..docs/tutorial-v2` for the complete sequence.
