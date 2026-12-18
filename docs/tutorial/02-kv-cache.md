# 02 · Keep the history that attention needs

Take the three input widths 3, 4 and 5 from chapter 1. A full recomputation projects twelve token positions at each layer. With a cache we project five. Which old values are safe to reuse?

[![Earlier projections can be reused although the new query still reads every visible key](../diagrams/06-reuse.svg)](../diagrams/archify/06-reuse.svg)

*Look at the bottom row. A growing context increases decode memory traffic even after caching.*

## Why the old vectors survive

In a causal decoder, later tokens cannot affect earlier hidden states. For fixed weights and positions the K and V projected from those earlier states remain usable. Keep both at **every** layer. Layer 7 sees representations already transformed by layers 0 through 6, so its keys cannot substitute for layer 6’s. Old queries only produced answers for earlier positions and can be discarded.

Suppose two tokens are cached and two arrive together. The current query rows represent positions 2 and 3. The four columns represent keys at positions 0 through 3.

[![Absolute position two masks key three, position three reads all keys](../diagrams/05-mask.svg)](../diagrams/archify/05-mask.svg)

*For Q rows and K columns, the diagonal offset is K − Q. With no history this gives an ordinary lower triangle.*

```text
                  key 0   1   2   3
query position 2      1   1   1   0
query position 3      1   1   1   1
```

[scaled_dot_product_attention](../../mini_infer/attention/naive_backend.py) uses a Boolean lower triangle and fills hidden scores with negative infinity. A square lower triangle over just the new positions would drop history. Rotating the new keys at positions 0 and 1 would produce a second error even if the mask were right.

## What an append costs

[![Concatenation copies existing positions, reserved storage writes only the next slice](../diagrams/07-growth.svg)](../diagrams/archify/07-growth.svg)

*These are two implementations of the same logical append. The old concatenated tensor can coexist briefly with the new allocation.*

[ContiguousKVCache](../../mini_infer/kv_cache/contiguous.py) makes the history easy to inspect. Its concatenations repeatedly copy previous rows. [PreallocatedKVCache](../../mini_infer/kv_cache/preallocated.py) reserves space for the chosen maximum and writes `start:end` per layer. It exposes only the valid prefix. If length checks fail, returning spare rows would feed uninitialized memory into attention.

[![KV footprint grows linearly in physical slots and doubles for FP32](../diagrams/08-budget.svg)](../diagrams/archify/08-budget.svg)

*The two arrays count keys and values separately. The bars exclude model weights, attention intermediates and allocator overhead.*

For equal-length dense requests use `2 × L × B × T × H_kv × D_head × bytes_per_scalar`. For the shared pool replace B × T with physical capacity. The result is `2 × L × H_kv × D_head × bytes_per_scalar × total_slots`. The [verified dimensions](../tensor-shapes.md) give 114,688 bytes per BF16 token. Eight requests at length 512 need 448 MiB of live payload if they share nothing. A 32,768-slot pool already occupies 3,584 MiB even when seven eighths of its slots are free. Sharing reduces distinct live slots. Allocator-reserved memory can remain higher still.

## Check the boundary

Run `uv run pytest -q tests/test_kv_cache.py tests/test_engine.py`. [Chunked comparisons](../../tests/test_kv_cache.py) check a cached suffix against a full forward. Try partitioning the same four tokens as 1+3 and 2+2. Match the final logits and check every layer reaches length four.

The [M2 sweep](../benchmarks/results.md) shows why reducing copies alone does not guarantee a speedup. At FP32, B=1 and prompt length 512, both cache variants beat recomputation. Preallocation used more extra peak memory and was slightly slower than concatenation in that sample.

## Try a capacity calculation

Suppose a 1,024-slot pool already contains a shared 256-token prefix. Two requests each need that prefix plus a different 384-token suffix. Logical length sums to 1,280. With a single retained copy the live footprint is 256 + 384 + 384 = 1,024 slots. Would the current scheduler admit both at once? Its conservative admission budget counts each request’s full prompt and maximum output before prefix matching. The fact that an ideal physical layout fits does not guarantee admission. Chapter 7 explains why protecting a shared prefix also affects eviction.

## Lab 02 · Count work before timing it

Predict the number of query positions for a prompt of length P that produces O outputs. Forward zero consumes P positions and emits the first output. The remaining O−1 forwards consume either the growing prefix or the latest ID. Therefore a full recomputation processes `O × P + O × (O−1) / 2` positions, while a cache processes `P + O−1`. These counts describe the projection and feed-forward rows. Attention also depends on the number of visible keys per query.

```python
import torch
from examples.trace_request import tiny_engine
from mini_infer.kv_cache import ContiguousKVCache

model = tiny_engine().model
ids = torch.tensor([[5, 8, 3, 17, 21]])
cache = ContiguousKVCache(model.config.num_hidden_layers)
with torch.inference_mode():
    full = model(ids)
    for left, right in [(0, 3), (3, 4), (4, 5)]:
        chunk = model(ids[:, left:right], kv_cache=cache)
        torch.testing.assert_close(chunk, full[:, left:right], atol=1e-5, rtol=1e-4)
        print(left, right, cache.get_seq_length())
cache.release()
```

The printed lengths should be 3, 4, 5. The IDs 17 and 21 are forced inputs. This isolates numerical error from sampling. Try a single two-token extension instead. If only the second row matches, inspect the offset of the causal diagonal. If neither matches, check absolute positions and the layer’s cache length before computing RoPE.

## Read the sweep · When does a cache pay?

[![M2 FP32 median generation rates with one 512-token input](../diagrams/m2-static.svg)](../diagrams/archify/m2-static.svg)

*The middle point of the [CUDA sweep](../benchmarks/results.md) uses one request, FP32 and 128 outputs. Each variant processes the same prompt.*

At [32 tokens](../../benchmarks/results/m2/cuda-fp32-nocache-b1-p32-o128.json), recomputation reached 86.74 tok/s versus [106.43 with contiguous KV](../../benchmarks/results/m2/cuda-fp32-b1-p32-o128.json). At [2,048](../../benchmarks/results/m2/cuda-fp32-nocache-b1-p2048-o128.json), it fell to 3.98 versus [85.36 cached](../../benchmarks/results/m2/cuda-fp32-b1-p2048-o128.json). A puzzling detail is that first-token times at the long length were both about 230 ms. The first call has no previous history to reuse. The large difference appears after it, where average time per additional output drops from 251.38 to 10.01 ms.

Why does preallocation sometimes lose? Fixed storage avoids history concatenation but still reads the past, updates slices, and launches kernels. At [BF16 B=16](../../benchmarks/results/m2/cuda-bf16-b16-p512-o128.json), preallocation reached 902.43 tok/s versus 776.92 contiguous, using 1,890.57 versus 1,666.57 extra MiB. That point trades more live capacity for higher observed throughput. It does not tell us which operation dominated without a profiler.

## What you should remember

Separate positions already computed, storage reserved for future positions and memory held by the process. They answer different capacity questions.

[Contents](README.md) · [Next → 03 continuous batching](03-continuous-batching.md)
