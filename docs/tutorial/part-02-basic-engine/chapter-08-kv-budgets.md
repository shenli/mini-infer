# 08 · How much history can we afford?

A model fits comfortably in GPU memory at startup and fails halfway through a long conversation. What changed? The weights stayed resident. The number of past positions increased. We need to budget for **what is valid, what is reserved, and what overlaps during an update**.

Start from the cache in Chapter 07. For each computed token we store one key and one value in every layer. For each, count KV heads and coordinates per head. Let s be bytes per coordinate. Count the actual stored heads before a reference kernel repeats them.

```text
bytes per position = 2 × L × Hkv × D × s
dense batch        = bytes per position × B × T
independent rows   = bytes per position × sum(T_i)
fixed pool         = bytes per position × C
```

The second line assumes B rows with the same computed length T. The third assumes no sharing. If two logical prefixes refer to the same physical rows, count each physical row once when estimating live payload. The last line prices an allocation of C slots, even if every slot is still free.

![Capacity in slots mapped to storage at two element widths](../../diagrams/08-budget.svg)

*F08.1 · Read one column vertically to see the cost of doubling the element width. These are theoretical K plus V bytes.*

## Plan for a concrete checkpoint

For Qwen3-0.6B the BF16 unit is 2 × 28 × 8 × 128 × 2 = 114,688 bytes, exactly 112 KiB. FP32 doubles this to 224 KiB. A batch of sixteen at 640 computed positions needs 10,240 position units, or 1,120 MiB. A 32,768-slot BF16 pool costs 3,584 MiB. With eight equal histories that would allow 4,096 slots each if no other limits applied.

One subtlety changes a budget spreadsheet. Give each of sixteen requests 512 inputs and 128 outputs. The final output has never been processed. A full run ends at 639 computed positions per row. The static engine can ask for room for 640. The difference across sixteen rows is 1.75 MiB. Capacity planning and the logical cache length legitimately give different answers.

## Why copying one row can cost a whole history

![Concatenation allocates a replacement while an append to a reserved region writes a slice](../../diagrams/07-growth.svg)

*F08.2 · Track one old row across an append. Count its reads and writes even though its numerical value never changes.*

[ContiguousKVCache](../../../mini_infer/kv_cache/contiguous.py) grows by concatenating along the time axis. For an initial prompt of P and n single-position appends, each head copies P + (P+1) + … + (P+n−1) old rows. That is nP + n(n−1)/2. For P = 512 and n = 127, this is 73,025 old rows per head. Each replacement also writes its new row. Old and replacement allocations may coexist until other references disappear.

[PreallocatedKVCache](../../../mini_infer/kv_cache/preallocated.py) instead allocates two tensors shaped [L,B,Hkv,capacity,D]. Here is the core of its update, condensed to show the key side.

*Source excerpt*

```python
start = self.seq_lengths[layer_id]
end = start + key.size(2)
if end > self.max_seq_length:
    raise ValueError("KV cache capacity exceeded")
self.keys[layer_id, :, :, start:end, :] = key
self.seq_lengths[layer_id] = end
```

A decoder must read only the valid prefix `:end`. The remainder was allocated with `torch.empty` and need not contain meaningful values. The implementation writes V as well before advancing the cursor. Returning a slice can avoid moving the history but can leave a stride across heads that includes unused capacity. Attention still has to read earlier keys and values. Saving append copies cannot eliminate that cost.

## Price the reservation yourself

Use this standalone CPU calculation to change the model dimensions without allocating gigabytes. The second half uses a deliberately tiny instance to check the count against actual tensor storage.

```python
import torch
from mini_infer.kv_cache.preallocated import PreallocatedKVCache

def cost(positions, layers=28, heads=8, width=128, dtype=torch.bfloat16):
    return 2 * layers * heads * width * positions * torch.empty((), dtype=dtype).element_size()

assert cost(16 * 640) == 1120 * 2**20
assert cost(32768) == 3584 * 2**20
print(cost(4 + 7 + 9) / 1024, "KiB")
c = PreallocatedKVCache(2, 1, 2, 4, 8, torch.float32, "cpu")
x = torch.ones(1, 2, 3, 4)
k, v = c.update(0, x, x)
assert k.size(2) == 3 and c.get_seq_length(1) == 0
assert sum(t.numel() * t.element_size() for t in (c.keys, c.values)) == cost(8, 2, 2, 4, torch.float32)
print(k.numel() * k.element_size(), k.untyped_storage().nbytes())
c.release()
```

![Six FP32 head vectors in a two-layer allocation of 32 vectors](../../diagrams/course/f08.3.svg)

*F08.3 · Read the top two rows. Only six of the 32 cells belong to the view. What stride would move from one head to the next?*

The returned key slice describes 96 bytes. Its backing key storage spans 512 bytes across two layers. Keeping k alive can keep that storage alive after release. Run `uv run --frozen pytest -q tests/test_kv_cache.py` and inspect the capacity checks. Try appending six more positions to layer zero. The proposed end of nine should fail before either write.

## Did avoiding the copies help?

[M2 raw summaries](../../benchmarks/results.md) compare contiguous and preallocated caches at fixed BF16, 512 prompt tokens and 128 outputs per row on the RTX 4070 Ti SUPER. Each cell gives **contiguous → preallocated** medians after two warmups and five repeats.

| Batch | Output tokens/s | Extra peak allocation, MiB |
|---:|---:|---:|
| [1](../../../benchmarks/results/m2/cuda-bf16-b1-p512-o128.json) | 99.39 → 97.64 | 104.63 → 120.63 |
| [4](../../../benchmarks/results/m2/cuda-bf16-b4-p512-o128.json) | 384.13 → 378.92 | 417.02 → 473.02 |
| [8](../../../benchmarks/results/m2/cuda-bf16-b8-p512-o128.json) | 699.83 → 709.25 | 833.54 → 945.54 |
| [16](../../../benchmarks/results/m2/cuda-bf16-b16-p512-o128.json) | 776.92 → 902.43 | 1,666.57 → 1,890.57 |

Read [the generation benchmark](../../../benchmarks/benchmark_generation.py). Extra peak means maximum allocated bytes minus a baseline. Reserved allocator memory can also include reusable blocks with no live tensors. A fixed reservation may already exist while prompt activations reach their peak. That is one plausible explanation for higher extra peaks. These summaries cannot establish which allocations overlapped or whether every output ID matched.

At B = 16 the gain is about 16%. At B = 1 throughput is slightly lower. A copy has a cost, but removing it changes the layout and allocation pattern too. Without individual run spreads the small differences deserve caution.

## Set a limit

You have exactly 1 GiB for BF16 KV after all other reservations. How many complete 640-slot rows fit? Would admitting a fifteenth request with an unknown output length be safe?

<details>
<summary>Worked answer</summary>

One row costs 70 MiB, so fourteen fit and 44 MiB remain. The remainder can hold 402 individual positions. A guaranteed fifteenth full row would exceed capacity. Admitting a shorter request requires a policy for what happens when space runs out.

</details>

A single rectangular allocation now ties every row to the same lifetime. Next we will let one request leave and reuse its place while its neighbor keeps decoding.

[Contents](../README.md) · [← 07 · Why a KV cache works](chapter-07-kv-cache.md) · [Next → 09 · When can the next request start?](../part-03-serving/chapter-09-continuous-batching.md)
