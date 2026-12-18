# 04 · Give a token a physical address

A preallocated cache makes appends cheap but assigns each request its own maximum. A short answer leaves space idle while another request waits. Instead, reserve a shared array and give each processed token a slot number.

[![A column of the pool represents one token across all layers](../diagrams/12-pool.svg)](../diagrams/archify/12-pool.svg)

*Both K and V use the same slot index. Their contents differ by layer. A column identifies the token, and the layer coordinate selects its representation.*

## Two levels of lookup

[ReqToTokenPool](../../mini_infer/kv_cache/request_pool.py) is a CPU dictionary. Request A at logical position 1 might use physical slot 1, while B at the same logical position uses slot 0. [TokenToKVPool](../../mini_infer/kv_cache/memory_pool.py) stores two tensors of shape `[L,C,Hkv,D]`. To read A in order, index the chosen layer with A’s list. A slot is a page of one token. The legacy `EngineConfig.page_size` field says 16 but never sets this layout.

[![A, B and C occupy scattered physical slots, then C reuses the released slot 5](../diagrams/13-slots.svg)](../diagrams/archify/13-slots.svg)

*The diagram starts partway through allocation. Assume slot 5 is the next free slot. Prefix retention is off.*

A starts with mapping `[3,1]`, B with `[4,0]`. After reserving 5, A’s mapping is `[3,1,5]`. Every layer writes its own K and V at 5. A reads slots in logical order, never sorted order. When A finishes, removing its mapping and returning the three indices leaves B unchanged. [The allocator](../../mini_infer/kv_cache/allocator.py) extends a free stack and pops from the end, so C can reuse 5. Its contents are stale until C writes them. Double-free and duplicate indices are errors.

## One query per row, unequal key lengths

[![Two histories padded to width four and masked at their actual lengths](../diagrams/14-padding.svg)](../diagrams/archify/14-padding.svg)

*This is a separate example. Past lengths are 1 and 3. The current token is already included in each row’s visible keys.*

```text
key index              0  1  2  3
A query position 1     1  1  0  0
B query position 3     1  1  1  1
```

[PaddedDecodeKVCache](../../mini_infer/kv_cache/padded.py) updates each cache, right-pads the gathered K and V and concatenates along the batch axis. The runner builds positions `[[1],[3]]` and a Boolean mask `[2,1,1,4]`. Compare each column index with that row’s valid length. Padding with zeros alone would add spurious terms to the softmax denominator. The dense calculation still processes padded columns.

## Check the boundary

Run `uv run pytest -q tests/test_paged_kv_cache.py -m "not cuda"`. [The reservation test](../../tests/test_paged_kv_cache.py) allocates three slots once and writes two layers. After reservation the map has length three and computed length is zero. After both writes, both lengths are three. After release, the map is empty. An adapter’s release should never free a cache owned by another object.

In the [FP32 comparison](../benchmarks/results.md), continuous padded decode took 79 calls versus 216 grouped. More parallel work compensated for padding on that input distribution. Try imagining one 2,000-token history beside seven length-two histories to see when this might fail.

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

## Read the experiment · Price the padding

Two post-append lengths of 2 and 4 require six useful key positions. Padding schedules eight positions, wasting 2/8 or 25%. Eight rows with lengths 2, 2, 2, 2, 2, 2, 2 and 2,000 need 2,014 positions versus a dense 16,000. Over 87% of columns are fill. The larger rectangular batch can still win if separate launches cost enough. The useful fraction alone cannot decide.

The [M4 CPU logs](../benchmarks/results.md) illustrate the tradeoff on a different machine. Continuous grouped preallocation recorded 22.53 tok/s, paged grouped 24.28 and paged padded 27.30. Treat these as individual observations. The [new CUDA FP32 run](../../benchmarks/results/validation/padded.json) includes three repeats. Its 224 outputs contain eight first samples, leaving 216 decode inputs. Divide 216 by 79 calls to recover mean decode batch size 2.73. This is an accounting identity you can check even if your hardware timing differs.

## What you should remember

Paged storage solves physical allocation. A dense attention implementation can still spend time gathering and padding the very same pages.

[Contents](README.md) · [Next → 05 native paged attention](05-native-paged-attention.md)
