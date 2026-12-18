# Compatibility and limits

| Option | Requires or excludes |
|---|---|
| Static generation | Equal tokenized prompt lengths. Paged storage requires the continuous API. |
| Continuous generation | KV enabled. A request’s prompt plus capped output must fit the paged capacity. |
| Decode | Naive grouped or padded on ordinary caches. `paged_reference` and `flashinfer` require paged storage and supersede the padding switch. |
| Prefill | `grouped` is the default. `packed_reference` and `flashinfer` require paged storage. |
| Prefix, mixed or chunked | Paged storage plus a packed prefill backend. Query budget must be at least the running limit. |
| Eager batched writes | Native paged decode context. Separate from graph execution. |
| CUDA Graph | CUDA, paged FlashInfer decode, FP16 or BF16. Exact eligible decode sizes only, by default 1, 2, 4, 8, 16, 32 subject to running and sequence limits. |
| Devices | FP32 CPU is the reference. Mac MPS is best effort and was unavailable in the test process. GPU validation covered BF16 FlashInfer and FP32 reference work. FP16 remained untested. |

Use torch dtype objects with the Python API. CLI strings are converted before construction. The serving CLI exposes FP32 and BF16. Its FlashInfer path requires BF16. The static generation CLI also accepts FP16. Numerical equivalence within tolerance does not ensure greedy-token equality. See [unresolved cases](benchmarks/README.md).

The loader handles a dense Qwen3 checkpoint with a single safetensors file, SiLU and ordinary RoPE. Sliding windows, scaled RoPE and sharded checkpoints are outside this implementation. Prompt reuse assumes the same loaded weights and position convention. There is no cross-engine persistence.

The loop is single-device and synchronous. Scheduling is FIFO without preemption or fairness guarantees. There is no service endpoint, automatic recovery from a failed mid-forward write, or multi-tenant isolation. The cache manager exposes abort, but arbitrary execution exceptions do not trigger a transaction-wide rollback in `Engine.step`. Recreate the engine after such a failure. Graph batch padding remains future work.

[Architecture](architecture.md) · [Testing](testing.md)
