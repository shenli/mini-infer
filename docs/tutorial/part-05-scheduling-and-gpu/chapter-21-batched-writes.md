# 21 · Why did paged KV lose to a contiguous cache?

On sixteen simultaneous requests, a contiguous cache delivered 1,556.99 output tokens/s. The ordinary paged path with a specialized attention backend reached **887.46**. The paged design had removed a large history copy. What new costs had we introduced?

It is tempting to blame scattered reads. That explanation makes a prediction. If we leave the physical layout and attention backend alone and change only how new keys and values are written, most of the deficit should remain. We can test that prediction with an intermediate implementation in this repository.

## Count calls and bytes separately

Take four requests in a pure decode batch with write destinations [4,18,24,40]. Each brings one input. The layer computes four keys and four values, each containing all its KV heads. At the next layer the same four slots receive four **different** keys and values. Two layers require eight request-level write operations. Can we express them as two batch-level operations without changing the payload?

![Four separate request updates per layer compared with one scatter per layer](../../diagrams/course/f21.1.svg)

*F21.1 · Each logical update includes K and V. The counts describe calls at the cache interface. A hardware trace would be needed to count actual kernel launches.*

For eight KV heads, width 128 and BF16, each input at one layer contributes 4,096 bytes across K and V. Four inputs and two layers make 32 KiB. Combining writes changes neither that byte count nor how much old history the query must read.

## Make the write replayable

![Per-request writes compared to batched indexed writes to slots 5 and 6](../../diagrams/24-write.svg)

*F21.2 · The batch has two physical destinations. All layers reuse the same pair of IDs.*

Scale that example to 16 requests and 28 layers. Each request needs a key and a value. How many indexed writes does one step issue? The loop makes 16 × 28 × 2 = 896 calls. A vector of 16 slots reduces that to 28 × 2 = 56. [Check the paired timings](../../benchmarks/README.md#why-did-paged-kv-trail-contiguous-kv) before attributing a speedup to graph replay.

Batched model computation existed before graph capture. The original [PagedDecodeContext](../../../mini_infer/attention/context.py) still loops over Python cache objects, calls each cache’s write and advances its layer length. That host loop cannot maintain evolving request metadata during replay.

[StaticPagedDecodeContext](../../../mini_infer/attention/context.py) instead passes a device index vector into [write_decode](../../../mini_infer/kv_cache/memory_pool.py). Transpose `[B,Hkv,1,D]` to `[B,1,Hkv,D]`, then use indexed writes to K and V for this layer. The same B slots receive data across L layers. Reserve B token slots once and commit a length increment of one per request after all layers. Batched writes can run eagerly too. That lets us measure data movement separately from dispatch savings.

## Follow two different meanings of slots

Inside [PagedKVCache.write](../../../mini_infer/kv_cache/paged.py), `slots` is one request’s complete logical mapping. Its slice beginning at this layer’s current length selects just the new destinations. With four requests, four separate calls can each create a one-element index tensor before sending K and V into the pool.

Inside [the static context](../../../mini_infer/attention/context.py), `write_slots` is a single tensor containing **only the new destination from each request**. A slot identifies one row at every layer. The model computes the layers sequentially, so we cannot collect all 28 layers in advance. At the point of each write, all requests in that layer are ready together.

The [pool implementation](../../../mini_infer/kv_cache/memory_pool.py) gets a view [C,1,Hkv,D] for one layer. Transposing the input axes changes [B,Hkv,1,D] to [B,1,Hkv,D]. Now `index_copy_(0, slot_ids, key)` pairs row i of the source with row slot_ids[i] in the destination. The singleton axis represents page width. Unique destinations for new, private rows are essential.

## Check the parts a logit comparison could miss

The following CPU experiment uses two heads so the transpose is visible. Negative ones stand for historical data. Try changing the order of slots without changing the input order.

```python
import torch
from mini_infer.kv_cache import TokenToKVPool

p = TokenToKVPool(2, 48, 2, 1, torch.float32, "cpu")
p.keys.fill_(-1)
p.values.fill_(-1)
slots = torch.tensor([4,18,24,40])
untouched = torch.ones(48, dtype=torch.bool)
untouched[slots] = False
for layer in range(2):
    k = torch.arange(8, dtype=torch.float32).reshape(4,2,1,1) + 100 * layer
    p.write_decode(layer, slots, k, k + 50)
    for i, slot in enumerate([4,18,24,40]):
        torch.testing.assert_close(p.keys[layer, slot], k[i,:,0])
        torch.testing.assert_close(p.values[layer, slot], k[i,:,0] + 50)
assert (p.keys[:, untouched] == -1).all()
assert (p.values[:, untouched] == -1).all()
print(p.keys[:, 24, :, 0])
```

Expect [4,5] in the first layer and [104,105] in the second. A wrong slot order preserves the multiset of values while assigning them to the wrong owners. Inspecting one sum over the pool would miss it.

The runner reserves one slot per request before the model call. This extends the mapping. The static context writes directly into device tensors without advancing Python sequence lengths. Only after the forward does [ModelRunner._execute_model](../../../mini_infer/model_runner.py) commit one position per request. Both eager batched writes and replay use this boundary. A failure before commit needs explicit cleanup. The [static-context test](../../../tests/test_kv_cache.py) checks the model path and release. Run `uv run --frozen pytest -q tests/test_kv_cache.py -k static_paged`.

![Mapping length reaches four before either Python layer length advances](../../diagrams/course/f21.3.svg)

*F21.3 · Track the third request in the four-row example. Give it three old tokens. Slot 24 holds its fourth position. The columns show data dependencies, even when the host can queue both writes before either finishes.*

## Which switch actually ran?

[Engine](../../../mini_infer/engine.py) passes `enable_batched_kv_write` to the runner. The [configuration](../../../mini_infer/config.py) requires paged storage with a paged decode backend for this option. The eager path can use it without graphs. In the [original M10 snapshot](https://github.com/shenli/mini-infer/blob/634a3307ddfcecf562d6dbe64642e183a135e807/mini_infer/engine.py) that argument was missing from runner construction. Treat old flag labels as unverified. Check actual counters. A requested option is weaker evidence than 127 observed batched calls.

![Five generation paths on one workload with distinct write and replay controls](../../diagrams/29-generation.svg)

*F21.4 · [Five-path data](../../../benchmarks/results/validation/end-to-end.json). Qwen3-0.6B, one RTX 4070 Ti SUPER, BF16, sixteen identical 128-token prompts, each generating 128 outputs, two warmups and five measured runs. The timers include text conversion.*

| Path | Median output tokens/s | What changed |
|---|---:|---|
| Recompute | 222.45 | No saved KV |
| Contiguous | 1,556.99 | Dense static generation with history |
| Ordinary paged | 887.46 | Serving loop, paged FlashInfer, per-request writes |
| Batched eager | 1,711.20 | Same paged path, batched writes |
| Graph | 2,815.03 | Replay compatible decode work |

The last three modes agree on generated IDs. Batched eager is 1.93× the ordinary paged rate. Replay adds about 1.65× on top. The contiguous and ordinary paged IDs first differ at output 58 of request zero. Comparing those two paths also changes the execution loop, metadata and kernels. The five-mode spread of 12.65× between endpoints is a workload observation with differing outputs. It cannot be presented as a verified identical-answer speedup.

![Eager batched calls and graph replays beside full batch latency](../../diagrams/course/f21.5.svg)

*F21.5 · [Same five-run experiment](../../../benchmarks/results/validation/end-to-end.json) on the RTX 4070 Ti SUPER. Bars cover the full batch, including prompt work. A zero in the eager counter on the graph row means captured writes ran inside replay. All three paths agreed on IDs.*

## Locate the lost time

A separate [paired diagnostic](../../../benchmarks/results/validation/write-costs.json) places a synchronization after the first token. Over six alternating measurements after two warmups, the median first step is 48.94 ms for ordinary paged and 48.88 ms for batched. The remaining time falls from 2,313.09 to 1,169.32 ms. The difference of 1,143.77 ms over 127 later calls is about 9 ms per call. These timings belong to this instrumented run. They need not sum to the first experiment’s totals.

This supports a substantial cost in the repeated update path. It leaves no basis for claiming scattered reads alone caused the slowdown. It also cannot assign exact shares to Python dispatch, index construction, copies, allocation or kernel launches. For that we would profile the paired paths, match their input histories and inspect the timeline.

## Change the batch size

At B = 1 how many indexed write calls per 28-layer forward can batching eliminate by reducing the request loop alone? Does that imply equal runtime?

<details>
<summary>Worked answer</summary>

Both expressions give 56 indexed calls. The loop-count saving is zero. Index reuse, preparation, synchronization and execution order can still differ. Check the [fixed batch sweeps](../../benchmarks/results.md) and separate branch counters from call-count predictions.

</details>

The individual mechanisms are now in place. Next we follow one live request from admission through its last reference to the pool.

[Contents](../README.md) · [← 20 · What can a CUDA Graph replay when every request changes?](chapter-20-cuda-graphs.md) · [Next → 22 · Five steps from a shared prompt to an empty pool](../part-06-synthesis/chapter-22-request-lifecycle.md)
