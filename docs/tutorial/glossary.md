# Glossary

| Term | Meaning in this engine |
|---|---|
| Admission | Moving a waiting request into the running set after checking capacity. |
| Activation | An intermediate vector or tensor computed by a layer. |
| Attention | A weighted sum of values, with weights determined by a query, visible keys and a mask. |
| Batch | A collection of work. A scheduler batch can require several model batches. |
| BF16 / FP32 | Two-byte and four-byte floating-point formats. Precision can change close decisions. |
| Bucket | A real batch size supported by a captured runner. |
| Capture / replay | Record device operations once and launch the recorded sequence again. |
| Causal mask | The visibility rule that hides future keys. |
| Chunk | A half-open range of prompt positions processed together. |
| Context | In attention code, the object connecting a model call to prepared backend state and KV storage. |
| Decode | Consume one previously sampled ID per active decoder to predict the next token. |
| Device | Where a tensor lives and operations execute, such as CPU, Apple MPS or CUDA. |
| Eager | Python dispatches operations for this call as it runs. |
| Embedding | Learned vector retrieved for an integer token ID. |
| EOS | An end-of-sequence token that can terminate a request. |
| FFN | Feed-forward network applied independently at each position. |
| FlashInfer | Optional CUDA library used here for indexed page attention. |
| GQA | Grouped-query attention. Several query heads share one key and value head. |
| Greedy | Select a highest-scoring token by argmax. |
| Head | One independently projected feature group within attention. |
| Kernel | A program launched to run on the GPU. |
| KV cache | Keys and values already computed for previous positions, indexed by layer. |
| Logits | Scores before conversion to probabilities. |
| MPS | PyTorch’s Metal backend on supported Apple devices. |
| Offset / indptr | Boundary in a flat array. Adjacent offsets describe one request’s slice. |
| Packed | Consecutive query spans from different requests with independent boundaries. |
| Page / slot | One physical token location across all layers in this implementation. |
| Pin | A reference protecting a matched prefix path against eviction. |
| Prefill | Process prompt tokens, producing a sample only at the end of the prompt. |
| Radix tree | A prefix tree whose edges can hold runs of tokens. |
| RMSNorm | Rescale features using their root mean square and a learned weight. |
| RoPE | Position-dependent rotation of queries and keys. |
| Stream | An ordered queue of device work. Dependencies between streams require coordination. |
| Tensor | Typed multidimensional data with shape, strides and a device. |
| Token | A vocabulary item represented by an integer ID. |
| TTFT / ITL / TPOT | Time to first token, gap between successive outputs and average time per subsequent token. |
| Workspace | Temporary storage made available to a backend to perform a computation. |

[Contents](README.md) · [Return to the start](00-foundations.md)
