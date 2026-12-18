# 05 · Read the pool from attention

Every decode adds one new token. Copying hundreds of historical tokens into temporary batches for every layer can dominate that small update. Can the attention kernel follow a list of indices directly?

[![Dense gather, per-request gather and direct indexed GPU attention](../diagrams/15-paged.svg)](../diagrams/archify/15-paged.svg)

*The reference path isolates each row for inspection. The optimized path consumes a pool view. Both must fetch historical values.*

## Replace a rectangle with offsets

Take A’s slots `[3,1,5]` and B’s `[4,0]` after appending their current keys. A compressed sparse row (CSR) representation stores all entries consecutively and uses a short offset array to delimit each row.

[![Five flat page indices with request spans bounded at zero, three and five](../diagrams/16-indices.svg)](../diagrams/archify/16-indices.svg)

*The flat index 3 points to physical slot 4. Confusing the two kinds of index would silently change B’s history.*

[Position metadata](../../mini_infer/attention/metadata.py) uses three device int32 tensors. `kv_indptr=[0,3,5]` gives half-open bounds. `kv_indices=[3,1,5,4,0]` supplies the addresses in logical order. `kv_last_page_len=[1,1]` counts valid tokens on each last page. For row i, slice indices between offsets i and i+1. Offsets start at zero and end at the flat vector length. Every row includes the newly reserved slot.

At one layer the pool’s `[C,Hkv,D]` becomes `[C,1,Hkv,D]` by inserting a page axis. FlashInfer calls this layout NHD within each page, with token, head and feature axes. The query starts at `[B,Hq,1,D]`. Removing the one-token axis gives the decode kernel `[B,Hq,D]`. The output returns to model layout.

## Plan once, execute per layer

[ModelRunner](../../mini_infer/model_runner.py) reserves slots before forming the full mappings. The [context](../../mini_infer/attention/context.py) writes each layer’s new K and V before it asks the prepared backend to attend. Missing that ordering would expose a previous occupant’s values. Rotary embeddings have already been applied in the model, so the [FlashInfer wrapper](../../mini_infer/attention/flashinfer_backend.py) requests no additional position encoding.

[ReferencePagedAttentionBackend](../../mini_infer/attention/paged_reference.py) converts offsets to a list, gathers K/V for one row and repeats KV heads for GQA. Converting a device tensor to a Python list can synchronize the host. This makes it a useful numerical oracle but a poor model of kernel speed. Direct page traversal avoids building a dense batch of historical KV. Indirection still costs index reads and scattered pages may have less locality than consecutive memory.

## Check the boundary

Run `uv run pytest -q tests/test_attention_metadata.py tests/test_kv_cache.py`. Reorder only B’s slots and verify the A slice is unchanged. On CUDA, [kernel tests](../../tests/test_flashinfer_backend.py) compare outputs on a populated pool. [The end-to-end example](../../examples/paged_attention.py) compares generated IDs, which also involve projections, scheduling and sampling.

The [M5 long comparison](../benchmarks/results.md) shows a higher FlashInfer rate and BF16 token disagreements against naive attention. Passing a bounded numerical check on selected inputs cannot guarantee identical text on every workload.

## Lab 05 · Corrupt one offset without changing a shape

Use the zero-query trick from chapter 1. Equal scores mean the answer is the average of the visible values. Put the slot number itself in the value field, and you can read a bad address range directly from the output.

```python
import torch
from mini_infer.attention.metadata import PagedAttentionMetadata
from mini_infer.attention.paged_reference import ReferencePagedAttentionBackend
from mini_infer.kv_cache import TokenToKVPool

pool = TokenToKVPool(1, 6, 1, 1, torch.float32, "cpu")
pool.keys.zero_()
pool.values.flatten().copy_(torch.arange(6))
backend = ReferencePagedAttentionBackend()
q = torch.zeros(2, 1, 1, 1)
for rows in ([[3, 1, 5], [4, 0]], [[3, 1], [5, 4, 0]]):
    backend.prepare(PagedAttentionMetadata.from_slot_lists(rows, "cpu"))
    print(backend.forward(q, pool, 0).flatten().tolist())
```

Both calls use five page indices in exactly the same order. The first returns 3 and 2. The second moves the boundary from three to two and returns 2 and 3. B just read a position belonging to A. A shape check and an allocator free-count assertion would both pass. When two requests interfere, log the per-request lengths and reconstruct the slices before investigating floating-point rounding.

## Read the experiment · Count bytes as well as tokens

[![Longer M5 workload comparing naive, reference and FlashInfer](../diagrams/m5-native.svg)](../diagrams/archify/m5-native.svg)

*BF16 median output tok/s. Each backend repeats its own IDs. The two alternatives disagree with the naive row on this workload.*

For eight requests of length 1,024, a single layer’s dense gather would materialize 8 × 1,024 × 8 × 128 × 2 × 2 bytes, or 32 MiB. That is K plus V at BF16 before expanding heads. Across 28 layers the payload sums to 896 MiB of intermediate data per decode call. This is a layout calculation. Peak live memory need not hold all layers’ temporary tensors at once, and this is not a hardware counter for DRAM traffic.

In the [short and long comparisons](../benchmarks/results.md), FlashInfer reached 244.86 versus 160.51 tok/s for short prompts and 443.94 versus 205.47 for longer ones. Compare *within* a pair. The longer family also raises the running limit from four to eight and changes arrivals. Dividing one family’s raw rate by the other would not isolate context length.

## What you should remember

Separate the address list from the data it names. The same idea will let the engine batch prompts whose query lengths also differ.

[Contents](README.md) · [Next → 06 packed prefill](06-packed-prefill.md)
