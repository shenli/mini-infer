# Visual guide to mini-infer

The 37 figures in this gallery each have two views. Open the **walkthrough** to trace the operations in Archify’s exported diagram. Open the **figure** to inspect the exact tensors, time steps or measured values. The [offline gallery](#offline-gallery) adds zoom and interactive tracing.

## Engine architecture

Start with the [module map](00-modules.svg) to see who owns the requests, model batches and cache slots. Open the [dependency diagram](archify/00-modules.svg) for the relationships between modules or read the [architecture guide](../architecture.md). The [Archify source](archify/00-modules.json) cites the implementation at d0f6e7e.

## Course illustrations

The [course manifest](course.md) maps chapter questions to the illustrations, including 33 new diagrams. Open a vector file for a larger view. The exact tensor grids, slot maps and timelines use [course figures](../../scripts/course_figures.py) and [prototype figures](../../scripts/sample_figures.py). They require no interactive viewer.

## Model and generation

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| 01 | [One step of continuous batching](archify/01-engine.svg) | [View](01-engine.svg) | [sequence](archify/01-engine.json) |
| 02 | [How the two residual paths preserve hidden width](archify/02-layer.svg) | [View](02-layer.svg) | [sequence](archify/02-layer.json) |
| 03 | [Which query heads share storage?](archify/03-heads.svg) | [View](03-heads.svg) | [workflow](archify/03-heads.json) |
| 04 | [Why three predictions require only two decode steps](archify/04-generation.svg) | [View](04-generation.svg) | [sequence](archify/04-generation.json) |

## Caching and scheduling

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| 05 | [Which keys can each new query read?](archify/05-mask.svg) | [View](05-mask.svg) | [workflow](archify/05-mask.json) |
| 06 | [What does caching actually save?](archify/06-reuse.svg) | [View](06-reuse.svg) | [workflow](archify/06-reuse.json) |
| 07 | [What moves when a fourth token arrives?](archify/07-growth.svg) | [View](07-growth.svg) | [workflow](archify/07-growth.json) |
| 08 | [From a token slot to a GPU memory budget](archify/08-budget.svg) | [View](08-budget.svg) | [workflow](archify/08-budget.json) |
| 09 | [How early can request C start?](archify/09-wave.svg) | [View](09-wave.svg) | [workflow](archify/09-wave.json) |
| 10 | [What changes while a request is running?](archify/10-state.svg) | [View](10-state.svg) | [sequence](archify/10-state.json) |
| 11 | [Two ways to run a scheduled pair](archify/11-batches.svg) | [View](11-batches.svg) | [workflow](archify/11-batches.json) |

## Physical memory and attention

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| 12 | [One logical position across 28 layers](archify/12-pool.svg) | [View](12-pool.svg) | [sequence](archify/12-pool.json) |
| 13 | [How slot 5 moves from A to C](archify/13-slots.svg) | [View](13-slots.svg) | [sequence](archify/13-slots.json) |
| 14 | [How a four-column mask keeps two histories separate](archify/14-padding.svg) | [View](14-padding.svg) | [workflow](archify/14-padding.json) |
| 15 | [Three ways to read paged history](archify/15-paged.svg) | [View](15-paged.svg) | [workflow](archify/15-paged.json) |
| 16 | [How offsets turn five slot IDs into two histories](archify/16-indices.svg) | [View](16-indices.svg) | [workflow](archify/16-indices.json) |

## Packing and shared history

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| 17 | [Where attention resets inside one packed row](archify/17-packed.svg) | [View](17-packed.svg) | [workflow](archify/17-packed.json) |
| 18 | [Inserting a second suffix without moving KV](archify/18-radix.svg) | [View](18-radix.svg) | [workflow](archify/18-radix.json) |
| 19 | [Who owns slots 7, 3, 25 and 26?](archify/19-ownership.svg) | [View](19-ownership.svg) | [sequence](archify/19-ownership.json) |
| 20 | [Seven prompt tokens under a four-query budget](archify/20-chunks.svg) | [View](20-chunks.svg) | [sequence](archify/20-chunks.json) |
| 21 | [Which row should produce a token?](archify/21-mixed.svg) | [View](21-mixed.svg) | [workflow](archify/21-mixed.json) |

## GPU execution and request lifetime

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| 22 | [What changes between eager execution and graph replay?](archify/22-replay.svg) | [View](22-replay.svg) | [sequence](archify/22-replay.json) |
| 23 | [Why a captured address can write to a different slot](archify/23-static.svg) | [View](23-static.svg) | [sequence](archify/23-static.json) |
| 24 | [Why batching the writes helps at 16 requests](archify/24-write.svg) | [View](24-write.svg) | [workflow](archify/24-write.json) |
| 25 | [Decode dispatch with graph sizes 1, 2 and 4](archify/25-buckets.svg) | [View](25-buckets.svg) | [workflow](archify/25-buckets.json) |
| 26 | [Three different pairs reuse one captured graph](archify/26-members.svg) | [View](26-members.svg) | [sequence](archify/26-members.json) |
| 27 | [How many decode calls can a graph cover?](archify/27-performance.svg) | [View](27-performance.svg) | [workflow](archify/27-performance.json) |
| 28 | [Request B from admission to eviction](archify/28-lifecycle.svg) | [View](28-lifecycle.svg) | [sequence](archify/28-lifecycle.json) |
| 29 | [Why ordinary paged decode trails contiguous KV](archify/29-generation.svg) | [View](29-generation.svg) | [workflow](archify/29-generation.json) |

## Benchmark experiments

| ID | Walkthrough | Figure | Source |
|---|---|---|---|
| M2 | [What is the cost of recomputing a 512-token prompt?](archify/m2-static.svg) | [View](m2-static.svg) | [workflow](archify/m2-static.json) |
| M4 | [Does immediate admission always improve throughput?](archify/m4-refill.svg) | [View](m4-refill.svg) | [workflow](archify/m4-refill.json) |
| M5 | [What does native paged attention avoid?](archify/m5-native.svg) | [View](m5-native.svg) | [workflow](archify/m5-native.json) |
| M6 | [Where does packed prefill save calls?](archify/m6-packed.svg) | [View](m6-packed.svg) | [workflow](archify/m6-packed.json) |
| M7 | [How much can a shared prefix save?](archify/m7-prefix.svg) | [View](m7-prefix.svg) | [workflow](archify/m7-prefix.json) |
| M8 | [How much throughput buys a shorter decode pause?](archify/m8-budget.svg) | [View](m8-budget.svg) | [workflow](archify/m8-budget.json) |
| M9 | [How many calls does mixing save at budget 256?](archify/m9-mixed.svg) | [View](m9-mixed.svg) | [workflow](archify/m9-mixed.json) |

## Offline gallery

With Node and [Archify](https://github.com/tt-a1i/archify) installed, run `make viewers` and open `build/archify/index.html`. The index and the 37 interactive pages work offline. Select a component to trace its connections. Each viewer can be opened on its own.

The [builder](../../scripts/archify.py) uses Archify 2.17 from `~/.codex/skills/archify` by default. Set `ARCHIFY_HOME` to the directory containing `bin/archify.mjs` for another installation. To collect browser measurements and screenshots as well, run `python3 scripts/archify.py --visual` with Chrome or Chromium available.

## Editing figures

- Edit the linked JSON to change a walkthrough. After `make viewers`, run `python3 scripts/export_archify.py` to regenerate the GitHub SVGs via Archify’s Export menu. This optional authoring step requires Python Playwright and an installed Google Chrome. It uses a separate offline browser session.
- Edit [the print diagrams](../../scripts/figures.py) and [benchmark charts](../../scripts/results.py) at the source. Run `make figures` and `make docs-check` to reproduce and check the book figures without installing Archify.
- Keep measurements tied to the raw files. The docs check compares all nine benchmark walkthroughs with the computed chart rates. Run [the labs](../tutorial/README.md) when changing the examples.

[Documentation index](../index.md) · [Benchmark methods](../benchmarks/README.md)
