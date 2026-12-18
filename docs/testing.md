# Correctness checks and validation record

Run from the repository root after [setup](quickstart.md). The default unit target excludes integration tests. The CUDA marker selects hardware cases, including the two GPU parameters of the chunked-logit test. Those cases also carry the integration marker. The graph manager’s mocked dispatch test remains in the CPU suite.

```sh
make CUDA=0 test
make CUDA=0 test-all
make CUDA=1 test-gpu
MINI_INFER_DEVICE=cuda uv run --frozen --extra cuda pytest -qs tests/test_qwen3_reference.py
```

Run the last two commands on Ubuntu with CUDA. For a fully cached offline run set `HF_HUB_OFFLINE=1` and `UV_OFFLINE=1`. The real-model test needs cached or downloadable weights, generation settings and tokenizer files. A successful run with skips is incomplete evidence for that platform.

## Baseline and final results

Recorded 2026-12-17 on [M10 merge 634a330](https://github.com/shenli/mini-infer/commit/634a330) and the working-tree changes on top. Mac was macOS 26.4.1 arm64, Python 3.12.13, uv 0.11.6, Torch 2.15.0, Transformers 5.27.0, pytest 9.2.0 and Ruff 0.17.6. Ubuntu used [this environment](benchmarks/environment.md) and uv 0.13.14. Tests used the cached Qwen3-0.6B snapshot. MPS was unavailable to the Mac test process.

| Revision and host | Command | Pass | Fail | Skip | Deselected |
|---|---|---:|---:|---:|---:|
| Base Mac | `python -m pytest -p no:cacheprovider -q -m "not integration" --disable-warnings` | 122 | 1 | 0 | 11 |
| Base Mac | `python -m pytest -q -rs --tb=short` | 123 | 1 | 10 | 0 |
| Base Ubuntu | `python -m pytest -p no:cacheprovider -q --tb=short -m integration` | 11 | 0 | 0 | 123 |
| Patched Mac | `python -m pytest -q -m "not integration"` | 135 | 0 | 0 | 11 |
| Patched Mac | `python -m pytest -q -rs --tb=short` | 136 | 0 | 10 | 0 |
| Patched Mac | `python -m pytest -q -m cuda -rs` | 0 | 0 | 10 | 136 |
| Patched Mac | `python -m pytest -qs tests/test_qwen3_reference.py` | 1 | 0 | 0 | 0 |
| Patched Ubuntu | `python -m pytest -q --tb=short` | 146 | 0 | 0 | 0 |
| Patched Ubuntu | `python -m pytest -q -m cuda --tb=short` and `make CUDA=1 test-gpu` separately | 10 | 0 | 0 | 136 |
| Patched Ubuntu | `MINI_INFER_DEVICE=cuda python -m pytest -qs tests/test_qwen3_reference.py --tb=short` | 1 | 0 | 0 | 0 |

Python denotes the project environment interpreter. The remote checkout was clean at the same merge. Tests used a temporary copy of the patched packages with that directory first on the import path, the existing environment and explicit CUDA 13.2 toolkit selection. The Make smoke check used `UV_NO_SYNC=1` after checking the installed environment against the frozen CUDA lock. The standard real-model test uses CPU even on Ubuntu unless MINI_INFER_DEVICE is set. Ubuntu’s full and CUDA selections each emitted 17 third-party warnings including CUTLASS deprecations. The standalone CUDA reference check emitted a Triton FP-fusion default warning.

The baseline Mac failure came from real CUDA synchronization inside a mocked graph-manager test. The unit test now mocks both timing barriers and verifies capture count. Actual CUDA calls are still exercised in the hardware suite. Other changes restore discovery of the slot reservation test, route preallocated cache cases through the right cache, verify invalid settings, and check real dispatch of eager batched writes with equal outputs and slot recovery.

## What is tested

| Boundary | Evidence |
|---|---|
| Causality, logits, sampling and EOS | [Tiny Qwen](../tests/test_m0.py), [sampling](../tests/test_sampling.py), [generation](../tests/test_engine.py) including zero output and ignore_eos |
| Full vs cached, padding and reuse | [Cache equivalence](../tests/test_kv_cache.py), [slot reservation and device writes](../tests/test_paged_kv_cache.py) |
| Offsets and isolated packed sequences | [Decode metadata](../tests/test_attention_metadata.py), [partial packed prompts](../tests/test_packed_prefill.py), [FlashInfer kernels](../tests/test_flashinfer_backend.py) |
| Prefix lifetime | [Tree splits, pins and eviction](../tests/test_radix_cache.py), [manager finish and abort](../tests/test_kv_cache_manager.py), [repeated prompt](../tests/test_prefix_cache.py) |
| Scheduling and sampling | [Chunk budgets](../tests/test_chunked_prefill.py), [mixed tasks](../tests/test_mixed_batch.py), [engine counters](../tests/test_mixed_engine.py), [five-step integration](../tests/test_lifecycle.py) |
| Capture, replay and fallback | [Changing inputs and output address reuse](../tests/test_cuda_graph_runner.py), [eager fallback and exact token checks](../tests/test_cuda_graph_integration.py) |

[The real checkpoint comparison](../tests/test_qwen3_reference.py) checks all logits for three prompts including Chinese against eager Hugging Face Transformers in FP32, with absolute and relative tolerance 0.001. The largest absolute difference observed on the fresh Mac comparison was 0.00004292. The [paged example](../examples/paged_attention.py) reported identical token IDs on the GPU. The [standalone graph demonstration](../examples/cuda_graph.py) passed its address and output checks. It measures a small MLP and supplies no evidence for full-engine throughput.

Existing FP32 cached-logit comparisons commonly use absolute 1e−5 and relative 1e−4. BF16 kernel and graph checks include 0.02 for both. The chunked GPU logit test uses 0.1 absolute and 0.05 relative. Lower precision and longer reduction chains motivate larger bounds. These are existing test thresholds, not universal error guarantees. Exact greedy ID checks remain separate. [Historical differences and a fresh diagnostic](benchmarks/README.md) show why both checks matter.

## Additional checks and limits

On Mac, `make CUDA=0 sync` refreshed the local editable package offline. The frozen lock check passed. `make CUDA=0 test` and `make CUDA=0 test-all` reproduced the final unit and full-suite counts above. The CPU generation example, continuous example, chapter 0 tensor exercise and chapter 3 request loop ran on Mac. The latter emitted output counts 1, 2, 3 and completion counts 0, 0, 1. All 12 numbered chapter labs also ran with `HF_HUB_OFFLINE=1 python -m scripts.lab`, including [the CPU trace](../examples/trace_request.py). The CPU suite does not validate GPU timing. The GPU reruns cover only the selected workloads described in [the experiment record](benchmarks/environment.md). MPS and FP16 execution, fresh downloads, new clean environments and historical performance sweeps outside the focused runs were not verified.

Run `make lint`, `make docs-check` and `git diff --check`. Ruff lint started at 128 violations. The remaining formatting drift is separate from lint. A full `ruff format --check .` originally flagged 57 files and still flags 54 pre-existing Python files. The new scripts, lifecycle test, serving benchmark and documentation pass targeted format checks. A repository-wide reflow was left out to keep algorithm changes reviewable.
