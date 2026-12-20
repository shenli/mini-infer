# Reading the two prototypes

[Chapter 07 · Why a KV cache works](../tutorial/part-02-basic-engine/chapter-07-kv-cache.md) · [Chapter 20 · What a CUDA Graph can replay](../tutorial/part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) · [Evidence and measurement boundaries](evidence.md) · [Phase 0 audit](audit.md)

These are author checks against d0f6e7e, December 17–18, 2026. No independent reader study has taken place. The prior draft was withdrawn. All 30 original page hashes matched at the end of Phase 1. The [current inventory](legacy.json) tracks the 16 pages still maintained. The phase commits are available with `git log --oneline docs/rewrite` on docs/tutorial-v2.

## Two ways to review

Try the questions before looking at the solutions. In 07, change the middle input while leaving the next token in place. Can you predict which layer first sees a different key for that next token? In 20, cover the slot table. If the second pair receives the right answers, which four memory locations must you still check? These are also useful places to mark any missing prerequisite.

| Review criterion | 07 | 20 |
|---|---|---|
| Starting knowledge | Project one row and compute a scalar softmax by hand | Track the submission and completion of three PyTorch operations |
| Correctness | Induct over layers, distinguish positions and tensor axes, count only consumed inputs | Follow exact-size dispatch, stable pointers, changing page offsets and host commit |
| Worked reasoning | Reconcile 12 vs 5 with 640 bytes and a two-by-five mask | Compute two physical offsets, 512 KiB of indices and a break-even count |
| Implementation and lab | [Recompute and edit a prefix](../../examples/kv_reuse.py), compare every logit row, reset positions deliberately | [Skip a slot update](../../examples/replay_slots.py), check addresses, aliases and pool contents on CPU and CUDA |
| Figures | Compare both paths at the same prediction, then read the visibility grid | Compare cold and warm paths and trace the same row across two different request pairs |
| Independent practice | Change the partition, count copies and construct indistinguishable answers | Change batch shapes, remove a clone and estimate setup amortization |

## Figure manifest

All ten are original schematics. Each row links an editable drawing or names a function in [the generator](../../scripts/sample_figures.py). The chapter is the first two digits. Timings in F20.1 are illustrative. Numerical benchmark tables are documented separately in the measurement notes.

| Output | Source and form | Question | Data |
|---|---|---|---|
| [F07.1](../diagrams/samples/f07.1.svg) | reuse · comparison | Which inputs run again? | Three-input puzzle |
| [F07.2](../diagrams/samples/f07.2.svg) | reuse · score matrix | Which scores survive an append? | Causal visibility |
| [F07.3](../diagrams/samples/f07.3.svg) | reuse · layer grid | Does 42 have KV? | Five consumed lab inputs |
| [F07.4](../diagrams/samples/f07.4.svg) | reuse · mask | Where does the diagonal start? | Three past, two incoming |
| [F20.1](../diagrams/samples/f20.1.svg) | timeline · CPU and GPU | When is the GPU idle? | Four 2 µs kernels, 5 µs spacing |
| [F20.2](../diagrams/samples/f20.2.svg) | [Draw.io](../diagrams/src/f20.2.drawio) · sequence | Which work happens once? | [Capture and replay](../../mini_infer/cuda_graph_runner.py) |
| [F20.3 and F20.4](../diagrams/samples/f20.3+4.svg) | addresses · three frames | How can a fixed pointer select slot 24 after slot 4? | Replay lab plus symbolic logits |
| [F20.5](../diagrams/samples/f20.5.svg) | [Draw.io](../diagrams/src/f20.5.drawio) · references | Does a second size duplicate weights? | [Backend](../../mini_infer/attention/flashinfer_backend.py) and runner |
| [F20.6](../diagrams/samples/f20.6.svg) | [Draw.io](../diagrams/src/f20.6.drawio) · decision table | Do two inputs always qualify? | [Model runner](../../mini_infer/model_runner.py), sizes 1, 2, 4 |
| [F20.7](../diagrams/samples/f20.7.svg) | [Draw.io](../diagrams/src/f20.7.drawio) · state transition | When do lengths agree? | First pair, [cache commit](../../mini_infer/kv_cache/paged.py) |

## Checks performed

<!-- validation:start -->

macOS 26.4.1, Python 3.12.13, Torch 2.15.0, CPU. Offline dependency sync used the populated uv cache after a fresh cache lacked a build dependency. No lock change.

| Command or group | Outcome |
|---|---|
| `make CUDA=0 sync`, `make CUDA=0 lint` | Passed |
| `make CUDA=0 test` | 135 passed, 11 deselected |
| `make CUDA=0 test-all` | 136 passed, 10 CUDA skips |
| `uv run --frozen python -m scripts.lab`, `uv run --frozen python -m examples.trace_request` | 12 offline labs. Five steps, 17 free + 15 retained, 32 free after eviction |
| `python -m pytest -q tests/test_kv_cache.py -k cached_decode` and `python -m pytest -q tests/test_cuda_graph_runner.py -m "not cuda"` | 5 passed and 1 passed respectively |
| `python -m examples.kv_reuse --split 1 4 1` | All partitions agreed within tolerance. Deliberate position restart gave about 0.82 error at row 3 |
| `python -m examples.replay_slots` with and without `--stale` | CPU storage assertions passed, including the deliberate miswrite |
| `python3 scripts/sample_evidence.py` | Reproduced the [tables](evidence.md) from existing records |
| `make figures`, `make docs-check`, `git diff --check` | Original 36 plus 10 sample SVGs checked |
| `python3 scripts/book.py --markdown`, `make book`, `make pdf` | Original edition built, 44 PDF pages |
| `python3 scripts/book.py --samples --pdf` | Pandoc 3.9 and Chrome produced Markdown, HTML and 29 PDF pages with sources under build/mini-infer-samples.* |

Verified the ten rendered SVGs, text bounds, caption placement and PDF page previews. Offline Chrome loaded all images, resolved internal links and kept the page within 360, 768 and 1360 pixels. Narrow figures scroll horizontally. Dark preference and a grayscale preview were checked on screen. No physical print proof. Headless Chrome logged display-link diagnostics but completed both PDFs.

### NVIDIA validation

The Ubuntu 22.04.5 checkout on li-dev was at 634a330. To avoid testing that older tree, an isolated export of d0f6e7e used the existing environment after comparing lockfiles and checking the imported module path. The new replay example was copied alongside it. Python 3.12.16, RTX 4070 Ti SUPER, Torch 2.15.0+cu132, FlashInfer 0.7.7. CUDA_HOME pointed to CUDA 13.2 for these processes. Cached Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, offline.

| Command | Outcome |
|---|---|
| `python -m pytest -q -rs -m cuda` | 10 passed, 136 deselected |
| `MINI_INFER_DEVICE=cuda python -m pytest -qs tests/test_qwen3_reference.py` | 1 passed, 1 warning |
| `python -m examples.paged_attention`, `python -m examples.cuda_graph` | Matching paged IDs and successful small-network replay |
| `python -m examples.replay_slots --cuda` with and without `--stale` | Real capture. Five stable addresses. Correct pool [24,59,20,36], deliberately stale pool [20,36,−1,−1] |
| `python -m pytest -q -rs` | 146 passed, 17 warnings including CUTLASS deprecations |

These suites overlap. No dedicated MPS or FP16 sweep, fresh performance sweep or demonstration of production readiness. M2 lacks cross-file IDs. M9 mixed vs separate BF16 and M10 dynamic repeat mismatches remain unresolved. The deterministic comparisons cannot resolve those discrepancies. See the [investigation](../benchmarks/README.md).

<!-- validation:end -->

Primary papers and API references are linked where used in both chapters. PyTorch 2.9 notes explain stream semantics, while the actual environment above used 2.15.0. The FlashInfer source link targets 0.7.7. The [audit](audit.md) credits the two teaching influences. The next editorial decision is whether readers can derive the invariants before seeing the implementation.
