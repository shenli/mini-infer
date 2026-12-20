# 20 · What can a CUDA Graph replay when every request changes?

You record a GPU program for two requests in the middle of decoding. A moment later the scheduler picks two other requests, both already past prefill. The first has a longer history, the second a shorter one. Both have different token IDs and different slots in GPU memory. Can we run the old graph?

**Yes, if the new pair fits the recorded computation and we refresh everything that computation will read.** mini-infer records a forward pass that consumes one token per decoding request. A replay performs that computation again. The engine still decides who runs, where their data lives and what to do with the predictions.

We will build a two-row program that gets both output numbers right while corrupting memory. Finding the error will tell us which parts of the inference engine we can safely record.

A *forward* runs the model to produce scores for possible next tokens. In *decode*, the new input is the preceding prediction. Each earlier input already has keys and values stored at every layer. Read [why that works](../part-02-basic-engine/chapter-07-kv-cache.md) if the distinction between a prediction and an input is new.

## Start with a gap on a timeline

Suppose the weights of a neural network already reside in GPU memory. Python reaches these three lines in a function. The tensors x and w are on the same GPU.

*Source excerpt*

```python
y = x @ w
z = torch.relu(y)
total = z.sum().item()
```

There are two sensible answers to “When did the first line finish?” Python can receive a tensor representing y while the GPU is still computing its elements.

In ordinary **eager execution**, PyTorch handles each operation as Python reaches it. The CPU selects an implementation and submits work. A GPU program executed by many threads is called a *kernel*. A *launch* supplies the program and its arguments, including the addresses of tensors. A matrix multiply may involve a library call and several kernels. A view that changes only shape and strides can require no kernel at all.

A CUDA **stream** orders operations on the device. On one stream, the activation can safely consume y because the multiplication precedes it. The CPU can submit the activation without first waiting for the multiplication to finish. This is asynchronous execution. The final `.item()` needs a Python number, so the host has to wait for the result. In the engine, moving sampled IDs into a Python list creates a similar dependency.

Now imagine four kernels, each taking 2 microseconds. Suppose the CPU gets a launch ready every 5 microseconds. Starting the clock when kernel 1 can begin, when does kernel 4 finish?

![Four eager submissions at 0, 5, 10 and 15 microseconds leave three idle gaps. A single idealized graph submission queues the four kernels back to back.](../../diagrams/samples/f20.1.svg)

*F20.1 · Read across the two GPU rows. K1 through K4 stand for kernels. The arrows mark submissions. This is a timing model with zero initial launch cost, drawn to explain a mechanism. It is independent of the measurements later in the chapter.*

Kernel 1 finishes at 2. Kernel 2 cannot start until 5. There are three such gaps, so the finish time is 4 × 2 + 3 × 3 = **17 microseconds**. If we make the whole sequence ready at time zero, it takes **8 microseconds** under these assumptions. All four kernels still execute.

Now give each kernel 8 microseconds of work. While kernel 1 runs, the CPU gets kernel 2 ready. Each subsequent launch arrives before its predecessor finishes. Both rows now end at 32 microseconds. What mattered in the first experiment was **idle time on the path to the answer**. Charging the full host dispatch time on top of device time would count overlapping work twice.

This also tells you how to measure. An ordinary host timer around asynchronous submissions can stop while work is still queued. Drain earlier work before starting a wall clock and synchronize after the timed region. Synchronizing after every operator forces a different execution order. For a device interval, record CUDA events on the appropriate stream and wait for completion before reading the elapsed time. [PyTorch’s CUDA notes](https://docs.pytorch.org/docs/2.9/notes/cuda.html) describe the ordering rules.

## Why try this during decode?

Consider one projection with an input width and output width of 1,024. Its BF16 weight matrix occupies 2 MiB. Multiplying a single row by that matrix takes about 2.1 million floating-point operations, counting a multiply-add as two. If the weights cross a memory boundary once, that is about one operation per byte of weights. Reusing the same read across 128 prompt rows would raise it to about 128. These estimates omit activations, caches and intermediate writes.

During prefill, the device often gets many rows at a time. During a two-request decode it gets two. The CPU still dispatches projections, normalization, positional rotations, attention and feed-forward work across 28 layers in Qwen3-0.6B. Some operations finish quickly enough to expose gaps. Others occupy the GPU reading weights or a long history. An operation limited by memory bandwidth can remain expensive after every launch gap disappears.

A **CUDA Graph** represents GPU operations and the dependencies that order them. A chain is one simple case of a directed acyclic graph. During *capture*, Python runs the functions that describe the work while CUDA records the operations. During *replay*, the host submits the recorded graph without running that Python model loop again. The device executes the kernels with the recorded arguments. It computes fresh results. Recording alone provides no guarantee of kernel fusion.

Could we capture the entire answer? Suppose the model just chose an end-of-sequence ID for the first row. The scheduler may give the vacated place to a waiting prompt. The next call could even mix prompt work with decode. This engine needs those decisions between predictions. The useful repeating unit here is **one pure decode forward**.

What does the first caller pay for? Before recording anything, mini-infer runs the model three times to let libraries initialize. These practice runs are called *warmups*. The engine sets aside space for each request’s next key and value. All three warmups write to the very same space.

![On a cold call the engine prepares, warms up three times and captures once. Both the first and later calls refresh the inputs and replay.](../../diagrams/samples/f20.2.svg)

*F20.2 · The first real prediction also uses replay. The engine advances the request once, after replay. Start at “Later call” to see which three operations the next eligible batch skips.*

## Build a graph small enough to inspect

We need a visible side effect. Give the GPU a pool of 48 integers, initially −1. Give each request three integers, a token ID, a logical position in its own sequence, and a destination slot in the pool. For this exercise the device adds the ID and position to make a marker and writes that marker to the slot. We use addition so we can predict every result before running the program. An actual model would compute new keys and values at each layer.

| Call | First row | Second row |
|---|---|---|
| 1 · A and B | ID 21 at position 3 goes to slot 4 | ID 52 at position 7 goes to slot 18 |
| 2 · C and D | ID 11 at position 9 goes to slot 24 | ID 31 at position 5 goes to slot 40 |

The first output must be [24, 59]. The second must be [20, 36]. Write down the contents of pool slots 4, 18, 24 and 40 after each call.

Here is the central part of the [runnable experiment](../../../examples/replay_slots.py), condensed to show the two operations we capture. The surrounding program allocates the tensors, warms up on a second stream and checks both calls.

*Source excerpt*

```python
def forward():
    markers = (ids + positions).flatten()
    pool.index_copy_(0, slots, markers)
    return markers

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = forward()

# Before each replay, keep the recorded allocations alive.
ids.copy_(next_ids)
positions.copy_(next_positions)
slots.copy_(next_slots)
graph.replay()
```

The ID and position tensors have shape [2,1]. Flattening their sum gives two markers. The first argument to `index_copy_` selects axis zero of the destination. Marker i lands in `pool[slots[i]]`. The underscore means the call mutates existing storage.

### The line you can delete without changing the output

Omit the slot copy for call 2. The addition reads fresh IDs and positions, so its output is still [20, 36]. But the scatter reads [4, 18] again. Two valid writes go to the wrong owners.

| State | Slot 4 | Slot 18 | Slot 24 | Slot 40 |
|---|---:|---:|---:|---:|
| After call 1 | 24 | 59 | −1 | −1 |
| Correct call 2 | 24 | 59 | 20 | 36 |
| Faulty call 2 starting from call 1 | 20 | 36 | −1 | −1 |

Try it from the repository root. After [CPU setup](../../quickstart.md), the first pair of commands illustrates aliasing and indexed writes using ordinary PyTorch calls. The second pair requires [NVIDIA Linux setup](../../quickstart.md#nvidia-and-flashinfer) and runs a real capture.

```sh
uv run --frozen python -m examples.replay_slots
uv run --frozen python -m examples.replay_slots --stale

uv run --frozen --extra cuda python -m examples.replay_slots --cuda
uv run --frozen --extra cuda python -m examples.replay_slots --cuda --stale
```

The successful GPU run prints `pool[4,18,24,40] [24, 59, 20, 36] stable addresses 5`. The faulty run detects [20, 36, −1, −1]. Both check that an old reference to the output now shows the second result, while a saved `clone()` still shows the first. The fault is confined to the experiment’s private tensor. The CPU mode tests the values and addresses without touching CUDA.

## How can a fixed address select a different row?

Suppose Python executes `slots = next_slots`. That changes the object a Python name refers to. A kernel recorded earlier still has the address it was given during capture. The assignment can even drop the last reference keeping that allocation alive. By contrast, `slots.copy_(next_slots)` writes fresh integers into the allocation the graph already knows.

![Capture fixes the ID, position, slot, pool and output addresses. Two replays change all request identities and write to slot pairs 4 and 18, then 24 and 40.](../../diagrams/samples/f20.3+4.svg)

*F20.3 and F20.4 · Read across the write-slots row, then down the dashed arrows. The @ labels are symbolic addresses. The request names above the columns belong to the CPU. The logits row describes the real model. The experiment substitutes a two-number output.*

There are two address calculations. First the GPU reads an integer from a fixed place in the index vector. Then it uses that integer to select a row of the layer’s pool. For the compact layout used here, one key row at one layer occupies Hkv × Dhead × s bytes. Hkv counts KV heads, Dhead counts coordinates per head and s is the size of one coordinate.

```text
slot = write_slots[i]
key address = layer key base + slot × bytes per row
```

At eight KV heads, 128 coordinates and two bytes each, a key row occupies 2,048 bytes. Row zero of our batch selects slot 4 on the first replay and slot 24 on the second. Its byte offset changes from 8,192 to 49,152. The index buffer and pool both stay put. Values have a separate array. The same two slot IDs select rows at every layer.

### Reading the right history is a second obligation

The two write destinations tell attention only where the newest rows go. Attention must also find all the earlier rows in sequence order. At positions 3 and 7, the histories after this append have lengths 4 and 8. At positions 9 and 5, those lengths become 10 and 6.

For the first call, imagine the [request maps](../../../mini_infer/kv_cache/request_pool.py) are [1, 6, 2, 4] and [0, 3, 5, 7, 8, 9, 10, 18]. The runner joins them into a single list called `kv_indices`. An offset vector `kv_indptr = [0, 4, 12]` marks the starts and the final end. Slice [0,4) belongs to A and [4,12) to B. The final element of each slice agrees with the write vector. The next pair needs new lists and offsets [0, 10, 16]. Keeping the old read metadata while fixing the writes would create a different bug.

In mini-infer one page holds one token. Both entries of `kv_last_page_len` are 1 because each last page contains one valid token. These are counts. Treating them as physical slot IDs would give the same bogus destination for both requests.

## Follow the first eligible call through mini-infer

Start at [Engine.step](../../../mini_infer/engine.py). The scheduler selects requests. A scheduling step may lead to several model calls. We follow just the pure decode call for A and B. The engine has already loaded the weights, initialized a shared paged pool and enabled CUDA Graphs with FlashInfer. To follow the [configuration checks](../../../mini_infer/config.py), set `enable_cuda_graph=True` with CUDA, FP16 or BF16, an enabled paged KV cache and `attention_backend="flashinfer"`. The prefill backend is a separate choice.

### Decide before reserving

[ModelRunner._prepare_paged_decode_batch](../../../mini_infer/model_runner.py) reads the past lengths and computes the longest history after appending one position. Here it is 8. [CUDAGraphManager.can_run](../../../mini_infer/cuda_graph_runner.py) checks the exact batch size and requires `0 < max_kv_len <= max_seq_len`. If a size is configured but has never been used, the first eligible call creates the runner lazily. The model runner routes an unsupported size to eager execution. Calling the graph manager’s `run` directly on that size would raise an error.

The runner reserves one new slot per request, collects the full slot lists including the reservations and builds [page metadata](../../../mini_infer/attention/metadata.py). A map can now contain four destinations for A even though only three positions have been computed. No other request may claim the fourth slot.

### Give the recorded work a home

In `CUDAGraphRunner.__init__`, look for `static_input_ids`, `static_positions` and `static_write_slots`. These tensors outlive the requests whose numbers they contain. The table includes the backend’s persistent storage and the output created during capture. B denotes the number of actual requests. V is vocabulary size.

| Device storage | Shape | Changes each call |
|---|---|---|
| IDs and positions, both int64 | Two [B,1] tensors | Newest input and absolute position |
| Write slots, int64 | [B] | One physical destination per row |
| Page offsets and last lengths, int32 | [B+1] and [B] | Boundaries and valid page lengths |
| Read indices, int32 | Capacity B × max_seq_len | Used prefix of the slot lists |
| Logits, model dtype | [B,1,V] | Next-token scores overwrite the previous scores |

![Two runners refer to the same model and physical KV pool. Each keeps private inputs, output, backend, workspace and graph.](../../diagrams/samples/f20.5.svg)

*F20.5 · Dashed lines indicate references to existing allocations. A second size adds another execution context and workspace. The weights and token pool stay shared.*

For B = 32 and a **configured** sequence limit of 4,096, there is room for 131,072 indices. At four bytes per int32, that is 524,288 bytes, exactly **512 KiB**. This counts the index vector alone. Changing the KV storage dtype leaves that arithmetic unchanged. Each graph’s [FlashInfer adapter](../../../mini_infer/attention/flashinfer_backend.py) separately allocates a 128 MiB workspace. The shared KV pool has its own capacity and dtype. For instance, 32,768 slots at 112 KiB per token occupy 3,584 MiB. That pool could not simultaneously accommodate 32 distinct full histories of length 4,096.

This makes the choice of sizes consequential. Imagine paying for runners of sizes 1, 2 and 4. When three requests are ready, will mini-infer add a dummy row to use the size-four graph? It looks up the exact size and falls back to an ordinary forward on a miss.

![Two eligible two-row calls capture then reuse a graph. Three decode rows without a matching size and two mixed rows both run eagerly.](../../diagrams/samples/f20.6.svg)

*F20.6 · The rows are dispatch examples. Compare the second and fourth. Both supply two inputs. Only the second supplies one decode input per request.*

### Warm up, capture, then replay

Read [CUDAGraphRunner.capture](../../../mini_infer/cuda_graph_runner.py) with a pencil on the two `wait_stream` calls. The side stream waits for earlier preparation on the current stream. It runs three warmup forwards so one-time initialization can happen outside capture. The current stream waits for that work before capture. Neither dependency means that the CPU must copy the weights again.

The recorded function itself is short. This is the model call in `_forward`.

*Source excerpt*

```python
return self.model(
    self.static_input_ids,
    positions=self.static_positions,
    paged_context=self.context,
    last_token_only=True,
)
```

The `StaticPagedDecodeContext` holds a reference to the write-slot tensor. At each layer [write_decode](../../../mini_infer/kv_cache/memory_pool.py) transposes new keys from [B,Hkv,1,Dhead] to [B,1,Hkv,Dhead]. It writes along the physical slot axis of the layer’s [capacity,1,Hkv,Dhead] view. Values follow the same path. Attention can now read the current position as well as its history.

The ordinary [paged context](../../../mini_infer/attention/context.py) loops over request objects, calling each cache’s `write` and updating Python lengths as it goes. That would be a serious problem inside capture. Python mutations made while recording the work would not happen again on replay. The static context issues batched tensor writes and leaves request bookkeeping to the runner.

### What has to happen again on every call?

Before replay, `_prepare` checks shape, dtype and device. It calls the attention backend’s `prepare`, then copies fresh IDs, positions and write slots into persistent inputs. The backend calls FlashInfer’s `plan` on the current read metadata. Its persistent wrapper supplies the kernel with those buffers during `run` at each layer. An unchanged batch size alone would be insufficient without this contract.

A backend may divide a long history into partitions and combine their partial attention results. This is *split-KV*. The partitions need a shared softmax normalization, so averaging partial answers would be incorrect. A different history can change the required work. [FlashInfer’s versioned adapter source](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/decode.py) and [planning documentation](https://docs.flashinfer.ai/api/attention.html) describe backend-specific constraints. mini-infer delegates the plan. The benchmark records cannot identify the split used for a particular call.

![Before graph execution the slot mappings have lengths four and eight while computation is at three and seven. After replay and commit the two sets of lengths agree.](../../diagrams/samples/f20.7.svg)

*F20.7 · The middle column is the capture boundary. The host reserves and prepares on the left. It commits, samples and changes request state on the right.*

After replay, [ModelRunner._execute_model](../../../mini_infer/model_runner.py) calls `commit_append(1)` on each participating cache. Then the runner samples and updates the requests. The commit records logical progress on the host. It is no substitute for stream ordering or synchronization when the CPU needs a device result. A failure in the middle of a forward has [no automatic transaction-wide rollback](../../limitations.md).

## Did the optimization pay for itself?

There are three costs to separate. Recording a new size takes time. Keeping it available consumes memory. Reusing it may save time on subsequent calls. A single throughput number hides the first two.

### What does one more captured size buy?

This archived M10 experiment submits 32 variable-length requests together, with at most eight active. Qwen3-0.6B uses BF16 and paged FlashInfer on an RTX 4070 Ti SUPER. The table shows medians over five runs after two warmups. The outputs match the eager IDs in all five repeats in each row. No measured run created a new graph.

| Configured sizes | Replays / decode calls | Output tokens/s | Pure decode tokens/s | Baseline allocated MiB |
|---|---:|---:|---:|---:|
| [Eager](../../../benchmarks/results/m10/deterministic-eager.json) | 0 / 340 | 478.16 | 534.55 | 4,993.02 |
| [1, 2, 4, 8](../../../benchmarks/results/m10/deterministic-sparse.json) | 272 / 340 | 810.31 | 1,056.13 | 5,541.50 |
| [1 through 8](../../../benchmarks/results/m10/deterministic-dense.json) | 340 / 340 | 968.67 | 1,247.09 | 6,091.75 |

*Output throughput covers the serving run. The pure decode column counts tokens and time only in steps with decode and no prefill. The historical timer stopped before the explicit step synchronization. The [current benchmark](../../../benchmarks/benchmark_serving.py) includes it. See [timing boundaries and ranges](../../rewrite/evidence.md) before comparing.*

Four sizes cover 80% of decode calls. Adding four more covers 68 more calls and raises baseline allocation by **550.25 MiB**. The four additional 128 MiB workspaces alone account for 512 MiB of nominal allocations. We would need allocation traces to attribute the remainder. For a service close to its memory limit, compare this increase with the cost of the histories that would otherwise fit.

There is a useful counterexample in the [dynamic sparse](../../../benchmarks/results/m10/dynamic-sparse.json) and [dynamic dense](../../../benchmarks/results/m10/dynamic-dense.json) runs. Only 3/5 and 2/5 output sets respectively matched their own first run, counting that first run. The cause remains unresolved. To investigate, hold the token prefix fixed at the first mismatch, compare the mapping and positions, then check the score gap between the best two tokens.

### How much did the first user pay?

The [separate setup log](../../../benchmarks/results/m10/capture-cost.txt) reports 37.16 ms for size two and **311.18 ms** summed across all eight rounded setup times. The manager synchronizes around construction, planning, warmup and capture. A single request need not encounter all eight sizes. In [three subsequent measured runs](../../../benchmarks/results/m10/capture-cost.json), all eight graphs already existed. Median output throughput was 968.64 tokens/s and pure decode throughput was 1,247.88 tokens/s.

In each run, all 340 decode forwards replayed. There were also 23 prompt forwards. So replay covered 340 / 363 = **93.66% of all forwards**. Only 318 scheduler steps contained decode alone. A step with a separate decode and prefill contributes a replay but fails the pure-step filter. All three counts describe the same engine.

### How much of the gain belongs to replay?

The historical eager path also changes how the engine writes KV. Compare the [fixed workload](../../../benchmarks/results/validation/end-to-end.json) separately. Sixteen identical 128-token prompts arrive together and each produces 128 outputs. With the same GPU, BF16 and paged FlashInfer, the median of five warmed text-generation runs rises from 887.46 tokens/s with per-request writes to 1,711.20 with batched eager writes and 2,815.03 with replay. All three paths produced identical IDs. These times include tokenization and text conversion.

Divide 2,815.03 by **1,711.20** to estimate the additional throughput factor from enabling replay on top of batched writes. It is about **1.65×**. Dividing by 887.46 gives 3.17× for two changes together. In this workload, part of the apparent graph benefit was available without recording anything.

## Check the model, then change the workload

```sh
python3 scripts/sample_evidence.py
uv run --frozen pytest -q tests/test_cuda_graph_runner.py -m "not cuda"
make CUDA=1 run ARGS="python -m examples.cuda_graph"
make CUDA=1 test-gpu
```

The first two commands run on CPU. They recompute archived statistics and exercise manager dispatch with mocks. The last two require NVIDIA hardware. The small network in [the example](../../../examples/cuda_graph.py) checks output equivalence and stable addresses. The [model test](../../../tests/test_cuda_graph_runner.py) compares logits **and the physical K and V pools** with eager execution under changing inputs. The [engine test](../../../tests/test_cuda_graph_integration.py) exercises fallback and checks recovery of all 512 slots. The real-model checks complement the two-row scatter, which never performs attention.

1. With sizes 1 and 2 enabled, five pure decode calls have sizes 3, 2, 2, 1 and 1. Starting cold, count captures, replays and fallbacks. What if the second call is mixed?
2. Replace `saved = output.clone()` with `saved = output` in a scratch copy of the experiment. Which assertion fails? Why does waiting for GPU completion fail to fix it?
3. Suppose size two saves 50 microseconds per compatible call after input preparation. At the measured setup cost, how many calls must the engine execute to come out ahead?

<details>
<summary>Worked answers</summary>

1. Two captures, four replays and one eager fallback. First use includes replay. With the mixed call there are still two captures, three replays, one unsupported decode and one eager mixed forward.
2. The saved first answer becomes [20, 36]. Both names point at the same output buffer. A synchronization waits until the overwrite finishes. Only an independent copy preserves the old numbers.
3. 37.16 ms / 0.05 ms = 743.2. The 744th compatible call crosses break-even under that hypothetical saving. Derive the saving from matched per-size measurements before making a deployment decision.

</details>

The next design problem is already visible in the eager result. If the model processes 16 rows together, why might a single layer still perform 16 separate cache updates? Follow [the two write paths](chapter-21-batched-writes.md).

**Further reading.** [NVIDIA’s CUDA Graphs guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) explains graph dependencies. [PyTorch’s capture walkthrough](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) shows the storage lifetime rules. For the original implementation compare [the M10 runner](https://github.com/shenli/mini-infer/blob/634a3307ddfcecf562d6dbe64642e183a135e807/mini_infer/cuda_graph_runner.py) with the [current engine wiring](../../../mini_infer/engine.py). The historical engine did not pass the eager batch-write switch through to the runner.

[Contents](../README.md) · [← 19 · Is the GPU waiting for work or short of parallel work?](chapter-19-launch-and-split-kv.md) · [Next → 21 · Why did paged KV lose to a contiguous cache?](chapter-21-batched-writes.md)
