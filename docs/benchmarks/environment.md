# Environment and provenance

The baseline is [634a330](https://github.com/shenli/mini-infer/commit/634a330), the merge tagged `m10-cuda-graphs`. [Historical JSON and text](../../benchmarks/results) were in this tree before the documentation work. Their milestone directories identify experiment families. Exact producing commits, toolkit, driver, model revision and FlashInfer build are unknown wherever omitted. Directory names and current dependency pins cannot establish those facts.

| Component | Fresh validation on 2026-12-17 |
|---|---|
| Host | Ubuntu 22.04.5 LTS, NVIDIA GeForce RTX 4070 Ti SUPER |
| Software | Python 3.12.16, Torch 2.15.0+cu132, Transformers 5.27.0, FlashInfer 0.7.7 |
| CUDA | Driver 595.112.07, PyTorch CUDA 13.2, nvcc 13.2.86 selected explicitly |
| Model | Qwen/Qwen3-0.6B, local cached snapshot c1899de289a04d12100db370d81485cdf75e47ca |
| Code | M10 plus this working-tree patch, run in a separate copy using the checkout’s existing environment |
| Data | [Serving runs, logit diagnostic, five-path generation and controlled write comparison](../../benchmarks/results/validation), raw JSON with synthetic prompts |

Fresh scheduler runs used FP32, naive attention, grouped prefill, capacity 4,096, eight variable prompts, four running requests, all arrivals at zero, one warmup and three repeats per mode. Fresh write runs used BF16, FlashInfer prefill and decode, capacity 32,768, one, four, eight or sixteen running requests, all arrivals at zero, two warmups and five repeats. All used seed 42. See [exact commands](../../scripts/validate_cuda.sh). These measurements verify an existing environment. A clean-room install was not repeated.

The historical generation series contains CPU examples and [M2 CUDA summaries](../../benchmarks/results/m2). No standalone M3 result directory was found. [M4](../../benchmarks/results/m4) has text only. [M5](../../benchmarks/results/m5), [M6](../../benchmarks/results/m6), [M7](../../benchmarks/results/m7), [M8](../../benchmarks/results/m8), [M9](../../benchmarks/results/m9) and [M10](../../benchmarks/results/m10) include serving artifacts. The report indexes every archived JSON, checks for missing links on regeneration and compares matched workload rows within each family. [M2’s environment](../../benchmarks/results/m2/environment.txt) records a modified tree at 5f59476 and [M4’s environment](../../benchmarks/results/m4/cpu_environment.txt) a modified tree at 7b2dd51. The latter reports an Apple M5 with four PyTorch threads. [M9’s comparison log](../../benchmarks/results/m9/comparison.txt) provides a second check on the budget sweep. It does not chain speedups between milestones.

For future runs save JSON, environment versions, `git rev-parse HEAD`, any local patch, seed, command and model snapshot together. Inspect warnings and remove private machine paths before sharing logs. [Return to methods](README.md).
