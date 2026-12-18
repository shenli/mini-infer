# Inside the inference engine

[![Engine owns the scheduler, model runner and paged KV cache manager. The scheduler tracks requests, the runner executes model batches and the cache manager owns token storage.](diagrams/00-modules.svg)](diagrams/archify/00-modules.svg)

*The three branches group responsibilities within one process. This view shows continuous batching with paged storage. [Explore the module dependencies](diagrams/archify/00-modules.svg).*

[Engine](../mini_infer/engine.py) loads the tokenizer and Qwen3 weights once. The most useful distinction when reading the code is **which state each module owns**.

- [Scheduler](../mini_infer/scheduler/scheduler.py) keeps the waiting queue and running requests. It decides how much new work fits in a step. It can budget four tokens without knowing their physical addresses.
- [ModelRunner](../mini_infer/model_runner.py) builds the tensors for each model call, prepares the [attention context](../mini_infer/attention/context.py) and [samples](../mini_infer/sampling.py) the eligible output rows. It can use a [CUDA Graph](../mini_infer/cuda_graph_runner.py) for compatible decode batches.
- [PagedKVCacheManager](../mini_infer/kv_cache/manager.py) owns the [slot allocator](../mini_infer/kv_cache/allocator.py), the [request-to-slot map](../mini_infer/kv_cache/request_pool.py) and the [key and value tensors](../mini_infer/kv_cache/memory_pool.py). The optional [radix tree](../mini_infer/kv_cache/radix_cache.py) lets requests reuse computed prefixes.

The runner uses the storage that the cache manager owns. For example, the runner prepares a write to slot 5. The manager decides when another request may reuse it. The [default configuration](../mini_infer/config.py) uses contiguous caches and leaves out the paged manager.

[Step walkthrough](#what-a-step-does) · [Attention and memory](#how-attention-keeps-a-and-b-separate) · [Sampling](#why-only-a-gets-a-token) · [Cleanup](#where-the-memory-goes-when-a-request-finishes) · [GPU execution](#what-changes-on-a-gpu) · [Configuration](#finding-the-active-path)

## What a step does

Two requests share a model. **A** is streaming an answer. **B** arrives with a seven-token prompt. In the next call to `Engine.step()`, A gets another output token, B reaches the fifth token of its prompt, and the engine returns `[]`.

Two details explain the result. The engine reports **completions** separately from **progress**, and it charges the step’s budget only for **new work**. We can follow both decisions in a [runnable CPU trace](#why-b-covers-five-prompt-tokens-with-three-new-inputs).

mini-infer runs synchronously on one device. The caller chooses how to drive generation.

- **Fixed batch.** `generate()` and `generate_batch()` run a loop to completion and return the continuation text. The prompts must have equal token counts. The loop can recompute the full history or keep a local contiguous or preallocated cache.
- **Continuous batching.** `add_request()` returns a mutable [Request](../mini_infer/scheduler/request.py). The caller drives the loop with `step()` and can add work between steps. Read `request.output_ids` to stream predictions. **A step returns only the requests that finished during that step.** Both A and B are still running.

To follow a single request on a running engine, save its output length before each step. A step that only processes prompt tokens prints nothing.

```python
request = engine.add_request(prompt, params)
while not request.is_finished():
    before = request.output_len
    engine.step()
    for token_id in request.output_ids[before:]:
        print(token_id)
```

![Engine asks the scheduler for work. ModelRunner prepares the inputs, runs Qwen3 against the KV pool and updates the requests. Engine then removes finished requests.](diagrams/archify/01-engine.svg)

*On the CPU, the scheduler picks the requests. The runner turns that decision into tensors for the model and translates the resulting scores back into output IDs. The weights and cache stay on the selected device. This step takes one model call, also called a forward pass.*

Three objects connect the scheduler to the model. You can tell them apart by how long they live.

| Object | Lifetime | What it tells you |
|---|---|---|
| [Request](../mini_infer/scheduler/request.py) | Across steps | The prompt, its cursor during chunked prefill and the output IDs available so far |
| [ScheduleBatch](../mini_infer/scheduler/schedule_batch.py) | One step | Who just joined, who still needs prompt work and who can decode |
| [ForwardBatch](../mini_infer/forward_batch.py) | One model call | Which IDs and positions to read, where to write their keys and values, and which rows can produce output |

A step can produce several forwards. For instance, the runner can process A and B separately or pack both into the same call. The requests survive either choice.

## Why B covers five prompt tokens with three new inputs

Run the [CPU example](../examples/trace_request.py) after [setup](quickstart.md). It uses a tiny two-layer model and accepts numbers as token IDs. The scheduler can process four new input tokens per step. The example uses a paged cache, where each token occupies one numbered storage slot.

```sh
uv run --frozen python -m examples.trace_request
```

Before the first printed step, a previous request has left the keys and values (KV) for `10 11` in the cache. A has read its prompt `1 2` and predicted `2`. B arrives with `10 11 14 15 16 17 18`.

| Request | Already computed | New input this step | Still waiting |
|---|---|---|---|
| A · decode | `1 2` | `2` from the previous prediction | Next prediction |
| B · prefill | `10 11` borrowed from the earlier request | `14 15 16` | `17 18` |

**Admission.** The [scheduler](../mini_infer/scheduler/scheduler.py) takes waiting requests in arrival order. It checks the running request limit and, for paged storage, whether the prompts plus their maximum allowed outputs fit. A and B count for `(2 + 4) + (7 + 4) = 17` positions against a capacity of 32. This is a conservative admission check. The allocator has yet to assign any new slots to B.

**Reuse.** The [KV manager](../mini_infer/kv_cache/manager.py) finds B’s first two IDs in the [prefix tree](../mini_infer/kv_cache/radix_cache.py). It pins their slots against eviction and starts B’s prompt cursor at 2. Even a complete prompt match leaves the final ID to run through the model. The tree indexes slots containing keys and values. The model still has to compute scores for the first prediction.

**Work budget.** Reading a new prompt is *prefill*. Feeding a prediction back into the model is *decode*. The scheduler budgets one of the four new input positions for A’s decode. B can use the remaining three, so its cursor reaches **2 + 3 = 5**. The manager checks that four physical slots are available, evicting idle prefixes if necessary.

## How attention keeps A and B separate

With mixing enabled, [ModelRunner](../mini_infer/model_runner.py) places A’s decode input first and B’s prompt chunk immediately after it. The example prints the following just before Qwen3 runs.

```text
inputs [[2, 14, 15, 16]] positions [[2, 2, 3, 4]]
query offsets (0, 1, 4) KV offsets [0, 3, 8] head rows [0, 3]
mapped slots [[2, 3, 4], [0, 1, 5, 6, 7]]
computed before [2, 2]
```

A **position** tells the model where a token occurs in its own sequence. A **slot** tells the cache where to store that token on the device. Both requests start this call at position 2. They write to different slots.

| Input row | Request and ID | Position | Write slot | Slots this row can read |
|---:|---|---:|---:|---|
| 0 | A · `2` | 2 | 4 | `2 3 4` |
| 1 | B · `14` | 2 | 5 | `0 1 5` |
| 2 | B · `15` | 3 | 6 | `0 1 5 6` |
| 3 | B · `16` | 4 | 7 | `0 1 5 6 7` |

Read across row 1. Why can `14` read slot 5 but neither 4 nor 6?

- **Its own token is visible.** Each [Qwen3 attention layer](../mini_infer/models/qwen3.py) computes the new keys and values and calls `write()` before `attend()`. Slot 5 now contains that layer’s KV for `14`.
- **Another request is invisible.** The [offsets](../mini_infer/attention/metadata.py) split the four query rows into groups of one and three. They split the eight KV entries into histories of three and five. The [reference backend](../mini_infer/attention/packed_reference.py) pairs each group with its own history. Slot 4 belongs to A.
- **The future is invisible.** Slot 6 belongs to B, but holds the next token, `15`. The [causal mask](../mini_infer/attention/naive_backend.py) hides it from `14` even though the model processes both in one call.

The [request map](../mini_infer/kv_cache/request_pool.py) includes all four new destinations before the first layer runs. At that instant each request still has only two computed positions. One slot number selects storage across **all** layers in the [KV pool](../mini_infer/kv_cache/memory_pool.py). The two-layer example needs four new slots, just as a 28-layer model would. [See the physical layout](diagrams/archify/12-pool.svg) and [tensor shapes](tensor-shapes.md).

## Why only A gets a token

The model’s output layer converts selected rows into scores over the vocabulary, called *logits*. Here it scores rows 0 and 3, the last row of each group. The [sampling decision](../mini_infer/forward_batch.py) is separate.

- Row 0 finishes A’s decode. The runner [selects a token](../mini_infer/sampling.py) and appends it to A’s output.
- Row 3 ends B’s chunk. The runner advances B’s cursor to 5 and discards those scores. B still has two prompt tokens to read.

The final lines of the first step show the difference between streaming and finishing.

```text
  new outputs A +1 B +0 finished []
  B cursor 5 outputs [] free 24 retained 2
```

On the next step B consumes `17 18` and gets its first prediction. A finishes in step 3 and B in step 5.

![B borrows two positions, completes its prompt in two mixed calls and produces four outputs before its computed positions pass to the prefix cache.](diagrams/archify/28-lifecycle.svg)

*B has seven prompt IDs and four output IDs at completion. Only ten have passed through the model. The last prediction never became an input.*

## Where the memory goes when a request finishes

Once a request reaches its output limit or an applicable end-of-sequence token, the scheduler removes it. The [manager](../mini_infer/kv_cache/manager.py) inserts the computed history into the prefix tree when reuse is enabled. It keeps one copy of any matching prefix, releases duplicate slots, removes the request mapping and drops the pin. Without reuse, the slots go back to the allocator. An explicit abort discards the request’s private work.

At the end of the example, **17 free + 5 retained from A + 10 retained from B = 32 slots**. B’s ten already include the two borrowed positions. No request is active. Asking for all 32 slots evicts the unpinned history and recovers the entire pool. The [lifecycle test](../tests/test_lifecycle.py) checks this accounting and compares B’s predictions against recomputing its history from scratch.

## What changes on a GPU

Steps 1 and 2 mix prompt and decode work. Step 3 is the first pure decode batch, with A and B each feeding back one prediction. On CUDA, this is the first opportunity to replay a captured model call if the engine has a graph for two requests.

| Change | Where it happens | What to check |
|---|---|---|
| [FlashInfer](../mini_infer/attention/flashinfer_backend.py) reads the paged pool directly | The backend prepares an attention plan from the slot lists and offsets. | Each request sees only its own causal history. |
| [Batched writes](../mini_infer/attention/context.py) update a whole decode batch at once | The runner prepares one vector of destinations for all layers, then commits the new lengths after the forward. | Each decoding request still needs one new slot. You can enable batched writes independently of graph replay. |
| [CUDA Graphs](../mini_infer/cuda_graph_runner.py) replay a recorded forward | For eligible pure decode, the runner copies fresh IDs, positions and slot indices into fixed buffers. | Scheduling, slot allocation, length updates and sampling happen outside replay. Mixed calls run eagerly. |

These choices explain a surprising [benchmark result](benchmarks/README.md#why-did-paged-kv-trail-contiguous-kv). FlashInfer could read a batch of 16 histories while the engine still wrote them one request at a time. Batching the writes raised paged throughput from **887 to 1,711 output tokens/s** before enabling graphs. The fixed contiguous batch reached **1,557**. Both paged runs produced identical token IDs. The contiguous run diverged. See [the write operations side by side](diagrams/archify/24-write.svg).

## Finding the active path

The [default configuration](../mini_infer/config.py) uses contiguous storage, grouped prefill and padded decode with PyTorch attention. To trace a different configuration, start at `Engine.step()` and check these decisions in order.

1. **How much work fits?** `kv_cache_capacity` bounds physical paged slots. `max_num_batched_tokens` bounds new input positions per step. The older `max_cache_tokens`, `max_batch_tokens` and `page_size` fields on `EngineConfig` do not control these decisions.
2. **Can the work share one call?** With `enable_mixed_batch` and both task types present, the runner packs them together. Otherwise it processes decode first, then prefill. Packed prefill can combine different prompt lengths. Grouped execution separates incompatible lengths.
3. **How does pure decode run?** A paged attention backend takes priority over padding. Otherwise the runner pads histories or groups equal lengths. For paged CUDA decode it checks [graph eligibility](diagrams/archify/25-buckets.svg) before reserving slots. An unsupported batch size runs eagerly.

[Supported combinations and failure handling](limitations.md) · [Five-step trace](tutorial/part-06-synthesis/chapter-22-request-lifecycle.md) · [Diagram index](diagrams/index.md)
