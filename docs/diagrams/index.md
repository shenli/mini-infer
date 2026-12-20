# Visual guide to mini-infer

The 37 figures in this gallery each have two views. Open the **figure** for the book illustration or the **walkthrough** for an alternate view of the operations in Archify. The [offline gallery](#offline-gallery) adds zoom and interactive tracing.

## Engine architecture

Start with the [module map](00-modules.svg) to see who owns the requests, model batches and cache slots. Open the [dependency diagram](archify/00-modules.svg) for the relationships between modules or read the [architecture guide](../architecture.md). The [editable module map](src/00-modules.drawio) opens in Draw.io. The [Archify source](archify/00-modules.json) cites the implementation at d0f6e7e.

## Course illustrations

The [course manifest](course.md) maps chapter questions to the illustrations, including 33 new diagrams. Open a vector file for a larger view. The exact tensor grids, slot maps and timelines use [course figures](../../scripts/course_figures.py) and [prototype figures](../../scripts/sample_figures.py). They require no interactive viewer.

## Model and generation

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| 01 | [One step of continuous batching](01-engine.svg) | [Trace](archify/01-engine.svg) | [Draw.io](src/01-engine.drawio) · [Archify](archify/01-engine.json) |
| 02 | [How the two residual paths preserve hidden width](02-layer.svg) | [Trace](archify/02-layer.svg) | [Draw.io](src/02-layer.drawio) · [Archify](archify/02-layer.json) |
| 03 | [Which query heads share storage?](03-heads.svg) | [Trace](archify/03-heads.svg) | [Archify](archify/03-heads.json) |
| 04 | [Why three predictions require only two decode steps](04-generation.svg) | [Trace](archify/04-generation.svg) | [Draw.io](src/04-generation.drawio) · [Archify](archify/04-generation.json) |

## Caching and scheduling

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| 05 | [Which keys can each new query read?](05-mask.svg) | [Trace](archify/05-mask.svg) | [Archify](archify/05-mask.json) |
| 06 | [What does caching actually save?](06-reuse.svg) | [Trace](archify/06-reuse.svg) | [Draw.io](src/06-reuse.drawio) · [Archify](archify/06-reuse.json) |
| 07 | [What moves when a fourth token arrives?](07-growth.svg) | [Trace](archify/07-growth.svg) | [Draw.io](src/07-growth.drawio) · [Archify](archify/07-growth.json) |
| 08 | [From a token slot to a GPU memory budget](08-budget.svg) | [Trace](archify/08-budget.svg) | [Archify](archify/08-budget.json) |
| 09 | [How early can request C start?](09-wave.svg) | [Trace](archify/09-wave.svg) | [Draw.io](src/09-wave.drawio) · [Archify](archify/09-wave.json) |
| 10 | [What changes while a request is running?](10-state.svg) | [Trace](archify/10-state.svg) | [Draw.io](src/10-state.drawio) · [Archify](archify/10-state.json) |
| 11 | [Two ways to run a scheduled pair](11-batches.svg) | [Trace](archify/11-batches.svg) | [Draw.io](src/11-batches.drawio) · [Archify](archify/11-batches.json) |

## Physical memory and attention

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| 12 | [One logical position across 28 layers](12-pool.svg) | [Trace](archify/12-pool.svg) | [Archify](archify/12-pool.json) |
| 13 | [How slot 5 moves from A to C](13-slots.svg) | [Trace](archify/13-slots.svg) | [Archify](archify/13-slots.json) |
| 14 | [How a four-column mask keeps two histories separate](14-padding.svg) | [Trace](archify/14-padding.svg) | [Archify](archify/14-padding.json) |
| 15 | [Three ways to read paged history](15-paged.svg) | [Trace](archify/15-paged.svg) | [Draw.io](src/15-paged.drawio) · [Archify](archify/15-paged.json) |
| 16 | [How offsets turn five slot IDs into two histories](16-indices.svg) | [Trace](archify/16-indices.svg) | [Archify](archify/16-indices.json) |

## Packing and shared history

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| 17 | [Where attention resets inside one packed row](17-packed.svg) | [Trace](archify/17-packed.svg) | [Archify](archify/17-packed.json) |
| 18 | [Inserting a second suffix without moving KV](18-radix.svg) | [Trace](archify/18-radix.svg) | [Draw.io](src/18-radix.drawio) · [Archify](archify/18-radix.json) |
| 19 | [Who owns slots 7, 3, 25 and 26?](19-ownership.svg) | [Trace](archify/19-ownership.svg) | [Draw.io](src/19-ownership.drawio) · [Archify](archify/19-ownership.json) |
| 20 | [Seven prompt tokens under a four-query budget](20-chunks.svg) | [Trace](archify/20-chunks.svg) | [Draw.io](src/20-chunks.drawio) · [Archify](archify/20-chunks.json) |
| 21 | [Which row should produce a token?](21-mixed.svg) | [Trace](archify/21-mixed.svg) | [Draw.io](src/21-mixed.drawio) · [Archify](archify/21-mixed.json) |

## GPU execution and request lifetime

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| 22 | [What changes between eager execution and graph replay?](22-replay.svg) | [Trace](archify/22-replay.svg) | [Draw.io](src/22-replay.drawio) · [Archify](archify/22-replay.json) |
| 23 | [Why a captured address can write to a different slot](23-static.svg) | [Trace](archify/23-static.svg) | [Draw.io](src/23-static.drawio) · [Archify](archify/23-static.json) |
| 24 | [Why batching the writes helps at 16 requests](24-write.svg) | [Trace](archify/24-write.svg) | [Draw.io](src/24-write.drawio) · [Archify](archify/24-write.json) |
| 25 | [Decode dispatch with graph sizes 1, 2 and 4](25-buckets.svg) | [Trace](archify/25-buckets.svg) | [Draw.io](src/25-buckets.drawio) · [Archify](archify/25-buckets.json) |
| 26 | [Three different pairs reuse one captured graph](26-members.svg) | [Trace](archify/26-members.svg) | [Draw.io](src/26-members.drawio) · [Archify](archify/26-members.json) |
| 27 | [How many decode calls can a graph cover?](27-performance.svg) | [Trace](archify/27-performance.svg) | [Archify](archify/27-performance.json) |
| 28 | [Request B from admission to eviction](28-lifecycle.svg) | [Trace](archify/28-lifecycle.svg) | [Draw.io](src/28-lifecycle.drawio) · [Archify](archify/28-lifecycle.json) |
| 29 | [Why ordinary paged decode trails contiguous KV](29-generation.svg) | [Trace](archify/29-generation.svg) | [Archify](archify/29-generation.json) |

## Benchmark experiments

| ID | Figure | Walkthrough | Sources |
|---|---|---|---|
| M2 | [What is the cost of recomputing a 512-token prompt?](m2-static.svg) | [Trace](archify/m2-static.svg) | [Archify](archify/m2-static.json) |
| M4 | [Does immediate admission always improve throughput?](m4-refill.svg) | [Trace](archify/m4-refill.svg) | [Archify](archify/m4-refill.json) |
| M5 | [What does native paged attention avoid?](m5-native.svg) | [Trace](archify/m5-native.svg) | [Archify](archify/m5-native.json) |
| M6 | [Where does packed prefill save calls?](m6-packed.svg) | [Trace](archify/m6-packed.svg) | [Archify](archify/m6-packed.json) |
| M7 | [How much can a shared prefix save?](m7-prefix.svg) | [Trace](archify/m7-prefix.svg) | [Archify](archify/m7-prefix.json) |
| M8 | [How much throughput buys a shorter decode pause?](m8-budget.svg) | [Trace](archify/m8-budget.svg) | [Archify](archify/m8-budget.json) |
| M9 | [How many calls does mixing save at budget 256?](m9-mixed.svg) | [Trace](archify/m9-mixed.svg) | [Archify](archify/m9-mixed.json) |

## Offline gallery

With Node and [Archify](https://github.com/tt-a1i/archify) installed, run `make viewers` and open `build/archify/index.html`. The index and the 37 interactive pages work offline. Select a component to trace its connections. Each viewer can be opened on its own.

The [builder](../../scripts/archify.py) uses Archify 2.17 from `~/.codex/skills/archify` by default. Set `ARCHIFY_HOME` to the directory containing `bin/archify.mjs` for another installation. To collect browser measurements and screenshots as well, run `python3 scripts/archify.py --visual` with Chrome or Chromium available.

## Editing figures

- Edit the linked JSON to change a walkthrough. After `make viewers`, run `python3 scripts/export_archify.py` to regenerate the GitHub SVGs via Archify’s Export menu. This optional authoring step requires Python Playwright and an installed Google Chrome. It uses a separate offline browser session.
- For a module map or process diagram, open the linked [Draw.io source](src) in Draw.io Desktop. Keep labels as plain text so the SVG works in GitHub and in print. Use rounded gray boxes for components, thin arrows for direction and short labels on the connectors for actions.
- Put the Draw.io Desktop command `drawio` on your PATH and run `make figures` after editing a drawing. The [exporter](../../scripts/drawio_figures.py) updates the affected SVGs. Commit both files. Run `make docs-check` to check the saved pairs offline. A clean checkout needs no Draw.io installation.
- For [tensor layouts](../../scripts/figures.py) and [benchmark charts](../../scripts/results.py), edit the Python source linked in the [course manifest](course.md) or above. Run `make figures` and inspect the SVGs before running `make docs-check`.
- Keep measurements tied to the raw files. The docs check compares all nine benchmark walkthroughs with the computed chart rates. Run [the labs](../tutorial/README.md) when changing the examples.

[Documentation index](../index.md) · [Benchmark methods](../benchmarks/README.md)
