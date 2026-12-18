# 06 · Pack unequal prompts without mixing histories

Decode gives every request one query. Prefill could give one request three tokens and another two. Grouping by exact length makes two forwards. Padding to three evaluates a sixth position that nobody asked for.

[![Flat input tokens with position reset, separate KV slots and per-query visibility](../diagrams/17-packed.svg)](../diagrams/archify/17-packed.svg)

*The first query of B sees only B’s first key even though three tokens precede it in memory.*

## Two offset vectors

[pack_prefill_inputs](../../mini_infer/forward_batch.py) lays the token IDs out as `[[5,8,3,7,9]]` with positions `[[0,1,2,0,1]]`. The leading batch axis is one. The logical batch still has two requests. For empty histories, query offsets and KV offsets both equal `[0,3,5]`. The flat KV indices are `[3,1,5,4,0]`. Last query indices are the exclusive ends minus one, `[2,4]`. Both prompts finish, so both rows sample.

A single triangular mask over five tokens would let B see A. The intended visibility is block diagonal, with a separate lower triangle inside each block.

```text
        A0 A1 A2 B0 B1
A0       1  0  0  0  0
A1       1  1  0  0  0
A2       1  1  1  0  0
B0       0  0  0  1  0
B1       0  0  0  1  1
```

[The packed reference](../../mini_infer/attention/packed_reference.py) slices each query span, gathers its own history and uses ordinary causal attention. [FlashInfer](../../mini_infer/attention/flashinfer_backend.py) receives `[5,Hq,D]`, `qo_indptr` and paged KV metadata with causal attention enabled. Neither path has to construct the full matrix above. The model selects `[2,1,hidden]` before projecting vocabulary scores, so the work scales with tasks at the head.

## When offsets diverge

Now assume A’s first two tokens already have keys and values. Only `[3,7,9]` need projections. Their positions are `[2,0,1]`, query offsets `[0,1,3]` and last indices `[0,2]`. KV offsets remain `[0,3,5]`. A’s one query must still read all three A keys. Reusing query offsets as KV bounds would silently drop two.

[PackedPrefillMetadata](../../mini_infer/attention/metadata.py) keeps both a Python tuple of query offsets for host slicing and an int32 tensor for backend planning. A task needs at least one query and cannot have more queries than visible keys. [PackedPrefillContext](../../mini_infer/attention/context.py) splits the newly projected K/V by query spans, so a reused prefix is never overwritten.

## Check the boundary

Run `uv run pytest -q tests/test_packed_prefill.py`. [The partial-prefill comparisons](../../tests/test_packed_prefill.py) check last logits against independent full sequences. Change only A’s tokens in the example above. B’s logits must stay invariant. In the [M6 B=8 experiment](../benchmarks/results.md), grouping needed 32 prefill forwards and packing needed four. The reference packed version still gathers, illustrating that fewer forwards and faster attention are separate effects.

## Lab 06 · Verify isolation with a counterexample

It is tempting to concatenate two prompts, restart their positions and call ordinary causal attention. Why is that wrong? A position tells RoPE how far to rotate. It says nothing about which request owns a key.

```python
import torch
from mini_infer.attention.metadata import PackedPrefillMetadata
from mini_infer.attention.naive_backend import scaled_dot_product_attention
from mini_infer.forward_batch import pack_prefill_inputs

ids, pos = pack_prefill_inputs([[3], [7, 9]], "cpu", start_positions=[2, 0])
meta = PackedPrefillMetadata.from_slot_lists(
    [[3, 1, 5], [4, 0]], "cpu", query_lengths=[1, 2]
)
print(ids.tolist(), pos.tolist(), meta.last_token_indices.tolist())
q = torch.zeros(1, 1, 5, 1)
v = torch.tensor([10.0, 10.0, 10.0, 0.0, 0.0]).reshape_as(q)
wrong = scaled_dot_product_attention(q, q, v)
owner = torch.tensor([0, 0, 0, 1, 1])
same = owner[:, None] == owner[None, :]
right = scaled_dot_product_attention(q, q, v, same)
assert wrong.flatten()[-1].item() == 6
assert right.flatten()[-1].item() == 0
```

The three printed arrays describe the partial example above. The second calculation goes back to all five prompt positions. A’s values are tens and B’s are zeros. An unsegmented final query averages three tens and two zeros. B gets six even though its own values are all zero. The teaching mask uses 25 Boolean cells. The real packed backend can recover the same boundaries from offsets, avoiding a global square mask.

## Read the experiment · Should we always choose the biggest batch?

[![B=8 prompt processing across grouped and packed implementations](../diagrams/m6-packed.svg)](../diagrams/archify/m6-packed.svg)

*Each request asks for just one output. A high output rate here means many prompts completed, not a high steady-state decode rate.*

For workload `75053bc0bedb3076`, predict whether reducing calls from eight to two will improve input throughput. [Four running requests](../../benchmarks/results/m6/m6-prefill-only-b4-flashinfer.json) gave 43,566 input tok/s. [Eight](../../benchmarks/results/m6/m6-prefill-only-b8-flashinfer.json) gave 41,064 and [sixteen](../../benchmarks/results/m6/m6-prefill-only-b16-flashinfer.json) gave 36,925. Fewer calls did not win. These measurements do not isolate the kernel or memory effect responsible.

In the [long-context run](../../benchmarks/results/m6/m6-long-context-flashinfer.json), 32 requests took 26 packed prefill calls with a limit of eight. Why more than four? Arrivals were staggered and decode occupied running places. Waiting to collect a full batch could itself increase first-token latency.

## What you should remember

Query offsets describe work to do now. KV offsets describe everything that work may read. The next chapter explains how history can already exist on admission.

[Contents](README.md) · [Next → 07 radix prefix cache](07-radix-prefix-cache.md)
