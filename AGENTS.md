# Working on mini-infer

mini-infer is an educational, single-device PyTorch implementation of dense Qwen3 inference. Engineers use it to learn how a model generates tokens, how an engine serves concurrent requests, and how to tell whether an optimization helped. The readable reference implementations, intermediate milestones, tests and raw measurements are all part of the teaching material.

## How to help a learner

Start with the question the reader is trying to answer. Use the smallest example that makes the behavior visible, then show where it happens in the engine and how to check it. Adapt the depth to the reader. Define unfamiliar terms when they first matter.

- **Learning inference from scratch.** Start with the [README](README.md) and [illustrated tutorial](docs/tutorial/README.md). Use a short list of token IDs. Ask the reader to predict the next input or cache length, run the lab and account for each row. Explain the simple path before introducing the optimization.
- **Following a request.** Run [the five-step CPU trace](examples/trace_request.py) alongside [Chapter 22](docs/tutorial/part-06-synthesis/chapter-22-request-lifecycle.md). Pick one request and track its prompt cursor, generated IDs, computed KV length and physical slots. A diagram’s illustrative slot numbers can differ from the allocator’s choices.
- **Exploring the design history.** Use [verified milestones](docs/milestones.md) and compare the relevant files with `git diff`. Distinguish what an earlier milestone demonstrated from what the current checkout does. The learning sequence runs from M0 through M10. Chapter 11 integrates those ideas. It does not implement M11.
- **Investigating performance.** Start with a prediction about work saved or added. Find a matched pair in the [benchmark report](docs/benchmarks/README.md), inspect the raw records and explain which metric would reveal the effect. A reader without CUDA can still reproduce the analysis in lab 10.

For example, when asked why the last output has no cache entry, trace the three calls in [lab 2](docs/tutorial/part-02-basic-engine/chapter-07-kv-cache.md#lab-02--count-work-before-timing-it). Show the five consumed IDs and the final prediction. A layer writes keys and values when it consumes a token. Sampling alone writes no KV. Point to the [generation tests](tests/test_engine.py) for the inputs actually fed back.

## Where to look before changing code

Use the implementation and raw results as the source of truth. Check [configuration](mini_infer/config.py), [architecture](docs/architecture.md) and [supported combinations](docs/limitations.md) against the path in question.

| Question | Follow in the checkout | Preserve |
|---|---|---|
| Where does a token come from? | [Qwen3](mini_infer/models/qwen3.py) → [attention](mini_infer/attention/naive_backend.py) → [sampling](mini_infer/sampling.py) | Causal visibility, absolute positions and the correct row of logits. |
| Who runs next? | [Engine](mini_infer/engine.py) → [scheduler](mini_infer/scheduler/scheduler.py) → [runner](mini_infer/model_runner.py) | Static generation and continuous `add_request` / `step` have different contracts. One step can issue several forwards. Intermediate prompt chunks must not sample. |
| Which history can a request read? | [KV manager](mini_infer/kv_cache/manager.py) → [radix cache](mini_infer/kv_cache/radix_cache.py) → [attention metadata](mini_infer/attention/metadata.py) | Distinguish reserved slots from computed positions. Protect borrowed prefixes, release owned slots exactly once and check cleanup on finish and abort. |
| What can the GPU replay? | [Model runner](mini_infer/model_runner.py) and [CUDA Graph runner](mini_infer/cuda_graph_runner.py) | Stable buffer addresses, fresh contents and eager fallback for ineligible work. M10 uses exact decode batch sizes. |

Prefer small changes that leave the algorithm easy to follow. Keep naive PyTorch attention as the correctness reference and preserve the ability to compare implementations. Explain the reason for a mask, offset, ownership transfer or synchronization where it is applied. Avoid adding production infrastructure or new milestones while fixing a teaching example.

## Development and verification

Develop on macOS and run CUDA checks and performance benchmarks on Ubuntu with an NVIDIA RTX 4070-series GPU. Share [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) across environments. Use Python 3.12, uv and Make from the repository root. Linux defaults to CUDA in Make, so choose `CUDA=0` explicitly for CPU work.

- Keep the core engine device-independent. Never hardcode CUDA in shared modules. Support CPU correctness and Apple MPS where practical. Scheduling, allocation and radix cache logic must remain testable without a GPU.
- Keep FlashInfer optional, CUDA-only and lazily imported. Mark hardware-specific tests with pytest’s `cuda` marker and skip them when CUDA is unavailable. Follow the [test selection conventions](docs/testing.md) for integration cases.
- For a bug, reproduce it with a small deterministic test. Use tiny randomly initialized models for fast checks. Compare optimized outputs with the reference on the same inputs. Check logits within justified tolerances and greedy IDs separately. Validate real-model outputs against Hugging Face Transformers.

| Task | Commands |
|---|---|
| Install and run fast tests | `make CUDA=0 sync` then `make CUDA=0 test` |
| Run a lesson or all twelve | `uv run --frozen python -m scripts.lab 2` or omit `2` |
| Check text, figures and code | `make docs-check`, `make CUDA=0 lint`, `git diff --check` |
| Include the real checkpoint | `make CUDA=0 test-all` needs cached weights or a download |
| Exercise NVIDIA hardware | Follow [GPU setup](docs/quickstart.md), then `make CUDA=1 sync` and `make CUDA=1 test-gpu` |

Run the checks relevant to the change. Report the commands, environment, failures, skips and unrun work. Never report unexecuted GPU tests as passing. A mocked dispatch test cannot establish hardware correctness.

## Keep the lessons reproducible

- Edit the numbered part folders in [docs/tutorial](docs/tutorial/README.md). The twelve top-level numbered files preserve old bookmarks. [The lab runner](scripts/lab.py) executes the first Python block under each numbered lab heading for 00–10. Lab 11 runs the trace example. Run affected labs after editing and check the explanation against the output.
- Edit [figure definitions](scripts/figures.py) and [result generation](scripts/results.py) at the source. Run `make figures`, inspect affected SVGs and tables, then run `make docs-check`. Build reading editions with `make book` or `make pdf`. Keep generated books, model weights and caches out of Git.
- Preserve [raw benchmark evidence](benchmarks/results). Put exploratory outputs under `build/`. Record hardware, dtype, workload, warmups, repeats and timing boundaries. Separate first-token latency, subsequent-token latency, throughput and memory. Check output agreement and report the first divergence when available. Label hypotheses and missing evidence clearly.
- Keep the [README](README.md) focused on learning. Put setup details in the [quickstart](docs/quickstart.md) and maintenance procedures in [contributing](docs/contributing.md). Keep English docs canonical and the [Chinese guide](docs/zh/README.md) and glossary aligned when concepts change.
