# 13 · Can attention read scattered keys directly?

Chapter 12 paid for two operations before computing any scores. It gathered rows from the pool and padded them to a common length. Suppose we send the kernel the pool and a short set of directions instead. Which directions are sufficient? What data still has to move?

Start with A at [3,7,2] and B at [5,8] from Chapter 11. The GPU already has the layer’s keys and values. It needs the order of positions within each request and a boundary between requests. It never needs a Python request name to compute a dot product.

![Nine slots, two layers, offset spans and a kernel receiving both indices and device rows](../../diagrams/course/f11.1.svg)

*F13.2 · Revisit the same pool. Slice indices from offset 3 to 5. You should get [5,8]. These two numbers are GPU row addresses in units of slots.*

## Encode variable-length lists

Concatenate the lists to get [3,7,2,5,8]. Record a zero and a cumulative total after each append, [0,3,5]. The difference between consecutive offsets recovers each list’s length. This resembles compressed sparse row (CSR) indexing. Every position in the list is an index into a physical tensor. The offsets themselves index the list.

Now use **three different requests**. Try to find B’s second physical slot using just two additions and a lookup.

```python
import torch
from mini_infer.attention.metadata import PagedAttentionMetadata

rows = [[3,7,2,11,9], [5,8], [10,4,13,6]]
m = PagedAttentionMetadata.from_slot_lists(rows, "cpu")
assert m.kv_indptr.tolist() == [0,5,7,11]
assert m.kv_indices.tolist() == [3,7,2,11,9,5,8,10,4,13,6]
assert m.kv_last_page_len.tolist() == [1,1,1]
assert m.kv_indices.dtype == torch.int32
assert m.kv_indices[m.kv_indptr[1] + 1].item() == 8
for i, expected in enumerate(rows):
    left, right = m.kv_indptr[i:i+2].tolist()
    assert m.kv_indices[left:right].tolist() == expected
```

The [constructor](../../../mini_infer/attention/metadata.py) rejects an empty batch and an empty row. It builds three int32 tensors on the selected device. Their combined payload here is (4 + 11 + 3) × 4 = 72 bytes. The last-page field counts valid tokens on the final page. A hypothetical four-token page holding a six-token sequence across two pages would end with two valid tokens. In general, for positive length n and page width p, that final count is 1 + ((n−1) mod p). Our width is one, so even a sequence ending at slot 13 stores a final count of one.

## Follow one layer without gathering

![Three implementations with different intermediate storage on the way to attention](../../diagrams/15-paged.svg)

*F13.1 · Look for a new dense tensor of historical values. It exists in each gathered path. Direct indexed attention can load just the tiles it needs.*

[TokenToKVPool.get_paged_kv](../../../mini_infer/kv_cache/memory_pool.py) indexes layer l of [L,C,Hkv,D], giving [C,Hkv,D]. Inserting an axis of length one produces [C,1,Hkv,D]. The backend now sees C pages each containing one token in token, head, coordinate order. Indexing by an integer layer and adding an axis are view operations. At a fixed layer this transformation does not copy C rows.

![Three index tuples reach the same element in a nine-slot pool](../../diagrams/course/f13.3.svg)

*F13.3 · Use two layers, nine slots, two heads and width four. The layer view starts 72 elements into storage. Strides are in elements. The inserted axis has just one legal index, zero.*

A query comes in as [B,Hq,1,D]. Removing the single time axis gives [B,Hq,D]. For a given request and head, imagine a worker loading the two offset bounds. For each entry between them it reads a slot number, then reads the selected coordinates in the layer. Neighboring threads can read neighboring coordinates. The row order can jump across the pool. Revisit Chapter 02 to see where locality helps and why small integer metadata does not imply zero memory traffic.

## Plan once, execute per layer

[ModelRunner](../../../mini_infer/model_runner.py) reserves slots before forming the full mappings. The [context](../../../mini_infer/attention/context.py) writes each layer’s new K and V before it asks the prepared backend to attend. Missing that ordering would expose a previous occupant’s values. Rotary embeddings have already been applied in the model, so the [FlashInfer wrapper](../../../mini_infer/attention/flashinfer_backend.py) requests no additional position encoding.

[ReferencePagedAttentionBackend](../../../mini_infer/attention/paged_reference.py) converts offsets to a list, gathers K/V for one row and repeats KV heads for GQA. Converting a device tensor to a Python list can synchronize the host. This makes it a useful numerical oracle but a poor model of kernel speed. Direct page traversal avoids building a dense batch of historical KV. Indirection still costs index reads and scattered pages may have less locality than consecutive memory.

The context describes how this invocation uses caches and handles writes. The backend implements the numerical attention method. In the [FlashInfer adapter](../../../mini_infer/attention/flashinfer_backend.py), locate `wrapper.plan` and `wrapper.run`. For ordinary decode the plan uses the request boundaries and tensor dimensions for the batch. The same layout can serve all 28 layers. Each layer supplies different Q, K and V to run. See the [0.7.7 library implementation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/decode.py) for the version used in validation. A new set of lengths can require a new plan.

![One ordinary decode plan serves 28 layer-specific writes and attention calls](../../diagrams/course/f13.5.svg)

*F13.5 · Follow one column down, then move to the next layer. Only the plan is reused across columns. The model processes layers in sequence.*

## Two independent ideas often confused

Paging determines **where** keys and values are stored. Tiling determines **how much intermediate data** a kernel keeps while computing attention. A kernel could support either idea alone. [PagedAttention](https://arxiv.org/abs/2309.06180) addresses block-based management. [FlashAttention](https://arxiv.org/abs/2205.14135) describes an IO-aware attention algorithm. FlashInfer supplies inference kernels and planning interfaces. A name alone cannot tell you which kernel ran.

To see why a full score matrix is optional, give three values [2,8,4] unnormalized weights [1,2,1]. For the first tile retain just numerator 18 and denominator 3. The next contributes 4 and 1. The answer is 22/4. Averaging the first tile’s normalized answer 6 with the second’s 4 gives 5, which is wrong. For large scores we also keep a running maximum and rescale earlier sums to avoid overflow. Chapter 19 works that merge out numerically.

![Two tiles contribute different total weights to a single attention result](../../diagrams/course/f13.4.svg)

*F13.4 · Cover the result at the bottom. Multiply the values by their weights within each tile. Add the two numerators and the two denominators before dividing.*

Run `uv run --frozen python -m scripts.lab 5` for an independent pair of maps. Compare only the boundaries, then read [the metadata tests](../../../tests/test_attention_metadata.py).

## Lab 05 · Corrupt one offset without changing a shape

Use the zero-query trick from Chapter 03. Equal scores mean the answer is the average of the visible values. Put the slot number itself in the value field, and you can read a bad address range directly from the output.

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

![Longer M5 workload comparing naive, reference and FlashInfer](../../diagrams/m5-native.svg)

*F13.6 · BF16 median output tok/s. Each backend repeats its own IDs. The two alternatives disagree with the naive row on this workload.*

For eight requests of length 1,024, a single layer’s dense gather would materialize 8 × 1,024 × 8 × 128 × 2 × 2 bytes, or 32 MiB. That is K plus V at BF16 before expanding heads. Across 28 layers the payload sums to 896 MiB of intermediate data per decode call. This is a layout calculation. Peak live memory need not hold all layers’ temporary tensors at once, and this is not a hardware counter for DRAM traffic.

In the [short and long comparisons](../../benchmarks/results.md), FlashInfer reached 244.86 versus 160.51 tok/s for short prompts and 443.94 versus 205.47 for longer ones. Compare *within* a pair. The longer family also raises the running limit from four to eight and changes arrivals. Dividing one family’s raw rate by the other would not isolate context length.

On NVIDIA Linux, run `uv run --frozen --extra cuda pytest -q tests/test_flashinfer_backend.py` and `uv run --frozen --extra cuda python -m examples.paged_attention`. The [verification log](../../rewrite/review.md) covers selected inputs. In the archived longer M5 comparison all five FlashInfer repeats differ from the corresponding naive outputs. The observed times remain useful measurements of those runs. They cannot certify equivalent generation.

## Reverse a request without changing its length

Swap two complete K/V pairs **after** key rotation inside a single visible span for a one-query decode. Must the mathematical answer change?

<details>
<summary>Worked answer</summary>

With no extra position-dependent bias or masking inside the span, a simultaneous permutation merely reorders terms in a sum. Rounding may differ. This makes reversing a weak negative test. Moving a boundary, changing only keys or mixing owners is a stronger counterexample. Logical order still matters for constructing positions, selecting prefixes and applying causal masks to multiple queries.

</details>

What happens when each request also brings a different number of **new queries**?

[Contents](../README.md) · [← 12 · One new token each, three different histories](chapter-12-variable-length.md) · [Next → 14 · Pack work without joining conversations](chapter-14-packed-prefill.md)
