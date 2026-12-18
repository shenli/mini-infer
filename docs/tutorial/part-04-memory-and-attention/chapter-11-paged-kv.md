# 11 · A logical position needs a physical address

A has three past tokens. B has two. B will finish first. You would like to lend its storage to C without moving any of A’s keys or values. Where should A’s next token go if B once occupied the very next row?

Drop the requirement that neighboring logical positions occupy neighboring addresses. Give the engine a finite pool of rows and a small ordered list per request. Appending now changes a list and writes a free row. The price will show up whenever attention needs the entire history.

## Design a nine-slot pool

Give A logical tokens [a0,a1,a2] and B [b0,b1]. Imagine an allocator with a history of earlier frees, so its next five slots in allocation order are 3,7,2,5,8. Write down the location of a1, then find a2 without scanning the physical pool.

![Two request maps reference slots 3,7,2 and 5,8 in two separate layer planes](../../diagrams/course/f11.1.svg)

*F11.1 · The lists at the top follow logical order. Read down column 7. Both layers use it for a1 but produce different data. Gray columns are available.*

A logical address combines a request and its position. The [request pool](../../../mini_infer/kv_cache/request_pool.py) maps that pair to a slot. The [memory pool](../../../mini_infer/kv_cache/memory_pool.py) combines layer and slot to find the actual vectors. The slot ID 7 is enough to locate both K and V for a1 at **every** layer. It cannot tell us that a1 is at position one, nor which request owns it.

K and V each have shape [L,C,Hkv,D]. L is depth and C is the number of physical token slots. If C = 9 and L = 2, five occupied slots leave four available, even though we have written ten layer rows in each of two tensors. A page here holds one token. Changing the legacy `page_size` configuration field alone does not implement multi-token pages.

## Try the allocator in isolation

The [allocator](../../../mini_infer/kv_cache/allocator.py) starts with a reversed list and pops from its end. This time start with a fresh capacity of five. Alternate requests so A can grow without taking any of B’s addresses.

```python
from mini_infer.kv_cache.allocator import KVCacheAllocator
from mini_infer.kv_cache.request_pool import ReqToTokenPool

free = KVCacheAllocator(5)
mapping = ReqToTokenPool()
for rid in (0, 1):
    mapping.register(rid)
for rid in (0, 1, 0, 1, 0):
    mapping.append(rid, free.allocate(1))
assert mapping.get(0) == [0, 2, 4] and mapping.get(1) == [1, 3]
old = mapping.get(1)
mapping.remove(1)
assert free.available_size == 0
free.free(old)
assert free.allocate(1) == [3]
assert mapping.get(0) == [0, 2, 4]
free.free([3])
free.free(mapping.get(0))
mapping.remove(0)
assert free.available_size == 5
```

Removing B’s mapping did not return a single slot. Calling free changed the allocator but did not erase any stored keys. Freeing a duplicate slot is an error. After an index is assigned again, an old mapping to it is even more dangerous than an out-of-range index, since the next read can succeed and return someone else’s data. The manager coordinates these operations for live requests. The exercise deliberately takes them apart.

## Why track two lengths?

Return to the nine-slot picture. Pick slot 4 for A’s next input. The [paged cache](../../../mini_infer/kv_cache/paged.py) can record the destination **before** the first layer runs. This lets the runner build a complete list of indices for the upcoming calculation.

| Moment | A’s map | Computed at layer 0 | Computed at layer 1 |
|---|---|---:|---:|
| Before reservation | [3,7,2] | 3 | 3 |
| Reserved | [3,7,2,4] | 3 | 3 |
| Ordinary layer 0 write | [3,7,2,4] | 4 | 3 |
| Ordinary layer 1 write | [3,7,2,4] | 4 | 4 |

The older dense-compatible `update` calls `write` and then `read`. When no rows were reserved ahead of time, the first layer that needs an extension can allocate them. Later layers use the existing mapping. The key for a single request comes in as [1,Hkv,T,D]. Removing its batch axis and transposing gives [T,Hkv,D]. Now `index_copy_` can assign one row per slot along the layer pool’s leading axis.

Another path, introduced for batched writes, separates device updates from host bookkeeping. In that path both CPU lengths stay at three throughout the forward. After **all** layers have written, `commit_append(1)` checks consistent prior lengths and the reserved end, then advances both to four. Calling that method after the ordinary per-layer writes would try to advance twice. Its checks cannot prove the device wrote the right bytes.

Run `uv run --frozen python -m scripts.lab 4` and `uv run --frozen pytest -q tests/test_paged_kv_cache.py -m "not cuda"`. In [the reservation test](../../../tests/test_paged_kv_cache.py) compare map length with the two layer lengths before the first write.

## Lab 04 · Catch a stale read

A physical slot does not know which request owns it. You can prove this in a pool with room for only one token. Predict what B would read between allocation and its first write.

```python
import torch
from mini_infer.kv_cache import KVCacheAllocator, TokenToKVPool

alloc = KVCacheAllocator(1)
pool = TokenToKVPool(2, 1, 1, 1, torch.float32, "cpu")
a = alloc.allocate(1)
for layer in range(2):
    row = torch.tensor([[[10.0 + layer]]])
    pool.write(layer, a, row, row)
alloc.free(a)
b = alloc.allocate(1)
assert b == a
print([pool.read(layer, b)[0].item() for layer in range(2)])
```

The intentional invalid read prints 10 and 11, both from A. Allocation owns indices and does not clear tensor memory. A production request must never expose those bytes. Now write only layer zero and inspect layer one. A correct implementation prevents partially updated history from being committed. This is why `reserve_append` checks every layer’s previous length.

## Test the invariant

Suppose A releases [3,7,2] in that order and C immediately asks for two slots. What does a stack give C? What has to happen before C can read either row?

<details>
<summary>Worked answer</summary>

The stack returns [2,7]. With prefix sharing disabled the slots now belong to C. Until the appropriate layer writes C’s own data, neither old row is valid input to C. Mapping length records destinations. It cannot establish validity by itself.

</details>

When A and C now ask for their next tokens together, both have one new query, but their histories have different widths. Can we still perform one forward?

[Contents](../README.md) · [← 10 · Why does an engine need two kinds of batch?](../part-03-serving/chapter-10-model-runner.md) · [Next → 12 · One new token each, three different histories](chapter-12-variable-length.md)
