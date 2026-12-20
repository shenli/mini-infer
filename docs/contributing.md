# Contributing

Use [the shared setup](quickstart.md) and read [AGENTS.md](../AGENTS.md). Keep CPU-only scheduling, allocation and cache tests independent of accelerators. Make a tiny deterministic case that fails before a correctness fix. For a new optimized path compare logits against [naive attention](../mini_infer/attention/naive_backend.py) and check release and repeated use. Keep optional GPU imports lazy and mark GPU cases with `cuda`, a CUDA availability skip and `integration` when appropriate.

Run `make CUDA=0 test`, `make lint`, `make docs-check` and `git diff --check`. Run Ruff format on touched code selectively to avoid unrelated reflow. `make format` rewrites the entire tree. For GPU changes use [the Ubuntu checks](testing.md) and include device, dtype, warnings, skips and exact commands. Report mismatches with the first differing ID. Never relax a tolerance to hide a failure.

Edit chapter Markdown and [figure sources](diagrams/index.md#editing-figures), then run `make figures` and inspect the changed SVG files. [Result tables](benchmarks/results.md) are generated from raw inputs. Put exploratory runs under ignored `build/`. Review any evidence for private paths before committing. Keep checkpoints, caches and built books out of Git. See the [license](../LICENSE).

For the [interactive diagrams](diagrams/index.md), update the corresponding Archify JSON and check both the standalone viewer and the print layout. The editable Draw.io files and Archify walkthroughs are independent. When the behavior changes, update both views. Keep the dispatch decision tree in sync with the graph manager.
