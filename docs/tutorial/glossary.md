# Glossary

| Term | Meaning in this engine |
|---|---|
| [Admission](part-03-serving/chapter-09-continuous-batching.md) | Moving a waiting request into the running set after checking capacity. |
| [Activation](part-01-foundations/chapter-03-qwen3.md) | An intermediate vector or tensor computed by a layer. |
| [Attention](part-01-foundations/chapter-03-qwen3.md) | A weighted sum of values, with weights determined by a query, visible keys and a mask. |
| [Batch](part-02-basic-engine/chapter-06-static-batching.md) | A collection of work. A scheduler batch can require several model batches. |
| [BF16 / FP32](part-01-foundations/chapter-04-weights.md) | Two-byte and four-byte floating-point formats. Precision can change close decisions. |
| [Bucket](part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) | A real batch size supported by a captured runner. |
| [Capture / replay](part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) | Record device operations once and launch the recorded sequence again. |
| [Causal mask](part-01-foundations/chapter-03-qwen3.md) | The visibility rule that hides future keys. |
| [Chunk](part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md) | A half-open range of prompt positions processed together. |
| [Context](part-03-serving/chapter-10-model-runner.md) | In attention code, the object connecting a model call to prepared backend state and KV storage. |
| [Decode](part-01-foundations/chapter-00-tokens.md) | Consume one previously sampled ID per active decoder to predict the next token. |
| [Device](part-01-foundations/chapter-01-tensors.md) | Where a tensor lives and operations execute, such as CPU, Apple MPS or CUDA. |
| [Eager](part-01-foundations/chapter-02-gpu.md) | Python dispatches operations for this call as it runs. |
| [Embedding](part-01-foundations/chapter-03-qwen3.md) | Learned vector retrieved for an integer token ID. |
| [EOS](part-01-foundations/chapter-00-tokens.md) | An end-of-sequence token that can terminate a request. |
| [FFN](part-01-foundations/chapter-03-qwen3.md) | Feed-forward network applied independently at each position. |
| [FlashInfer](part-04-memory-and-attention/chapter-13-native-attention.md) | Optional CUDA library used here for indexed page attention. |
| [GQA](part-01-foundations/chapter-03-qwen3.md) | Grouped-query attention. Several query heads share one key and value head. |
| [Greedy](part-02-basic-engine/chapter-05-sampling.md) | Select a highest-scoring token by argmax. |
| [Head](part-01-foundations/chapter-03-qwen3.md) | One independently projected feature group within attention. |
| [Kernel](part-01-foundations/chapter-02-gpu.md) | A program launched to run on the GPU. |
| [KV cache](part-02-basic-engine/chapter-07-kv-cache.md) | Keys and values already computed for previous positions, indexed by layer. |
| [Logits](part-01-foundations/chapter-00-tokens.md) | Scores before conversion to probabilities. |
| [MPS](part-01-foundations/chapter-02-gpu.md) | PyTorch’s Metal backend on supported Apple devices. |
| [Offset / indptr](part-04-memory-and-attention/chapter-13-native-attention.md) | Boundary in a flat array. Adjacent offsets describe one request’s slice. |
| [Packed](part-04-memory-and-attention/chapter-14-packed-prefill.md) | Consecutive query spans from different requests with independent boundaries. |
| [Page / slot](part-04-memory-and-attention/chapter-11-paged-kv.md) | One physical token location across all layers in this implementation. |
| [Pin](part-04-memory-and-attention/chapter-16-ownership.md) | A reference protecting a matched prefix path against eviction. |
| [Prefill](part-01-foundations/chapter-00-tokens.md) | Process prompt tokens, producing a sample only at the end of the prompt. |
| [Radix tree](part-04-memory-and-attention/chapter-15-radix-prefix.md) | A prefix tree whose edges can hold runs of tokens. |
| [RMSNorm](part-01-foundations/chapter-03-qwen3.md) | Rescale features using their root mean square and a learned weight. |
| [RoPE](part-01-foundations/chapter-03-qwen3.md) | Position-dependent rotation of queries and keys. |
| [Stream](part-01-foundations/chapter-02-gpu.md) | An ordered queue of device work. Dependencies between streams require coordination. |
| [Tensor](part-01-foundations/chapter-01-tensors.md) | Typed multidimensional data with shape, strides and a device. |
| [Token](part-01-foundations/chapter-00-tokens.md) | A vocabulary item represented by an integer ID. |
| [TTFT / ITL / TPOT](part-06-synthesis/chapter-23-measurement.md) | Time to first token, gap between successive outputs and average time per subsequent token. |
| [Workspace](part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) | Temporary storage made available to a backend to perform a computation. |

## Further terms

| Term | Use |
|---|---|
| [Commit](part-04-memory-and-attention/chapter-11-paged-kv.md) | Advance logical progress after reserved device rows have been written. |
| [Split-KV](part-05-scheduling-and-gpu/chapter-19-launch-and-split-kv.md) | Compute partial attention over different key spans and merge their scaled sums. |
| [Stride](part-01-foundations/chapter-01-tensors.md) | Storage elements traversed by a unit increase on an axis. |
| [Teacher forcing](part-06-synthesis/chapter-23-measurement.md) | Feed identical known input histories when comparing predictions. |

[Contents](README.md) · [Return to the start](part-01-foundations/chapter-00-tokens.md)
