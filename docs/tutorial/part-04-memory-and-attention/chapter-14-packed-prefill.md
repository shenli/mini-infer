# 14 · Pack work without joining conversations

You can combine three prompts of lengths two, three and four in three different ways. Use three length groups and pay for three model calls. Pad to four and project twelve rows. Or process nine rows together and carry enough information to keep the conversations separate. What must accompany those nine rows?

The last option is **packed prefill**. Different-length sequences are sometimes called ragged. A single flat array removes padding, but it also removes the implicit request boundary provided by the batch axis. We must put that boundary back explicitly.

## First pack two cold prompts

Take A = [5,8,3] and B = [7,9]. In this example the allocator gives A slots [3,1,5] and B slots [4,0]. There is no earlier history.

![Two packed query spans, their physical indices and the legal block-diagonal attention pattern](../../diagrams/17-packed.svg)

*F14.1 · Cover the request labels. Use the position restart and the two offset lists to recover which query is B’s first. Position alone cannot enforce isolation.*

## Two offset vectors

[pack_prefill_inputs](../../../mini_infer/forward_batch.py) lays the token IDs out as `[[5,8,3,7,9]]` with positions `[[0,1,2,0,1]]`. The leading batch axis is one. The logical batch still has two requests. For empty histories, query offsets and KV offsets both equal `[0,3,5]`. The flat KV indices are `[3,1,5,4,0]`. Last query indices are the exclusive ends minus one, `[2,4]`. Both prompts finish, so both rows sample.

A single triangular mask over five tokens would let B see A. The intended visibility is block diagonal, with a separate lower triangle inside each block.

```text
        A0 A1 A2 B0 B1
A0       1  0  0  0  0
A1       1  1  0  0  0
A2       1  1  1  0  0
B0       0  0  0  1  0
B1       0  0  0  1  1
```

[The packed reference](../../../mini_infer/attention/packed_reference.py) slices each query span, gathers its own history and uses ordinary causal attention. [FlashInfer](../../../mini_infer/attention/flashinfer_backend.py) receives `[5,Hq,D]`, `qo_indptr` and paged KV metadata with causal attention enabled. Neither path has to construct the full matrix above. The model selects `[2,1,hidden]` before projecting vocabulary scores, so the work scales with tasks at the head.

## When offsets diverge

Now assume A’s first two tokens already have keys and values. Only `[3,7,9]` need projections. Their positions are `[2,0,1]`, query offsets `[0,1,3]` and last indices `[0,2]`. KV offsets remain `[0,3,5]`. A’s one query must still read all three A keys. Reusing query offsets as KV bounds would silently drop two.

[PackedPrefillMetadata](../../../mini_infer/attention/metadata.py) keeps both a Python tuple of query offsets for host slicing and an int32 tensor for backend planning. A task needs at least one query and cannot have more queries than visible keys. [PackedPrefillContext](../../../mini_infer/attention/context.py) splits the newly projected K/V by query spans, so a reused prefix is never overwritten.

## Give three requests different amounts of past work

The next three requests have already computed four, three and zero positions. They bring two, three and four **new** tokens. The first two may be resuming a long prompt or borrowing a computed prefix. The packing function needs to know where each new span starts. It can ignore why the earlier rows exist.

![Nine input rows aligned with absolute positions, query ends and three differing key spans](../../diagrams/course/f14.2.svg)

*F14.2 · Read down packed index 2. It starts the second request at logical position 3. Its first three keys are in history.*

```python
from mini_infer.forward_batch import pack_prefill_inputs

chunks = [[10,11], [12,13,14], [15,16,17,18]]
starts = [4,3,0]
ids, pos = pack_prefill_inputs(chunks, "cpu", start_positions=starts)
assert ids.shape == (1,9)
assert pos.tolist() == [[4,5,3,4,5,0,1,2,3]]
qo, kv = [0], [0]
for past, new in zip(starts, chunks):
    qo.append(qo[-1] + len(new))
    kv.append(kv[-1] + past + len(new))
assert qo == [0,2,5,9] and kv == [0,6,12,16]
assert [end - 1 for end in qo[1:]] == [1,4,8]
print(ids, pos, qo, kv)
```

Take the middle request apart. Its queries lie in [2,5) of the flat input. Its key rows occupy [6,12) of the concatenated slot list. Query zero within this span has absolute position three, so it can see local keys 0 through 3. It must not read keys 4 and 5 yet. Its final query can attend to all six. If a kernel aligns its triangle to the top left, the first query sees only key zero. The error survives every shape assertion.

## Follow the two sets of bounds

[ModelRunner._prepare_packed_prefill_batch](../../../mini_infer/model_runner.py) prepares inputs and destinations. The [metadata object](../../../mini_infer/attention/metadata.py) describes both the flat queries and the full visible KV spans. New projected keys are sliced with query bounds. Historical key reads use KV bounds. Mixing these during a write could overwrite a shared prefix.

At the other end [Qwen3ForCausalLM](../../../mini_infer/models/qwen3.py) selects the final hidden rows at indices [1,4,8] before the vocabulary projection. Taking only the final row of the flat tensor would lose two requests. Selecting these rows also does not authorize sampling for every unfinished chunk. Later chapters add a separate decision about which results are ready to become outputs.

Run `uv run --frozen pytest -q tests/test_packed_prefill.py`. Compare the [partial-prefill reference](../../../tests/test_packed_prefill.py) with a single full forward per request. Hold the complete sequence fixed and vary the split. Then run `uv run --frozen python -m scripts.lab 6`.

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

## Start with a workload where the effect is small

The [grouped](../../../benchmarks/results/m6/m6-fp32-grouped.txt) and [packed reference](../../../benchmarks/results/m6/m6-fp32-packed_reference.txt) console records use Qwen3-0.6B on an RTX 4070 Ti SUPER with FP32, eight requests, four running places and arrivals 20 ms apart. Each processes 960 input and 224 output tokens. In continuous mode the medians after one warmup and three measurements are 157.03 and 158.07 output tokens/s.

Of 87 grouped model calls, 79 were decode. Packing reduced eight prefill calls to six and left 79 decode calls. Even a large fractional improvement in the few affected calls might yield a modest total change. Call counts alone cannot tell us their time share. The logs check wave against continuous within each run. They lack cross-file token arrays.

## Read the experiment · Should we always choose the biggest batch?

![B=8 prompt processing across grouped and packed implementations](../../diagrams/m6-packed.svg)

*F14.3 · Each request asks for just one output. A high output rate here means many prompts completed, not a high steady-state decode rate.*

For workload `75053bc0bedb3076`, predict whether reducing calls from eight to two will improve input throughput. [Four running requests](../../../benchmarks/results/m6/m6-prefill-only-b4-flashinfer.json) gave 43,566 input tok/s. [Eight](../../../benchmarks/results/m6/m6-prefill-only-b8-flashinfer.json) gave 41,064 and [sixteen](../../../benchmarks/results/m6/m6-prefill-only-b16-flashinfer.json) gave 36,925. Fewer calls did not win. These measurements do not isolate the kernel or memory effect responsible.

In the [long-context run](../../../benchmarks/results/m6/m6-long-context-flashinfer.json), 32 requests took 26 packed prefill calls with a limit of eight. Why more than four? Arrivals were staggered and decode occupied running places. Waiting to collect a full batch could itself increase first-token latency.

The [full M6 tables](../../benchmarks/results.md) report the BF16 one-output and long-context runs separately. When reproducing, first check that each prompt plus output fits the configured sequence limit, then that simultaneously admitted requests fit the physical pool. A cap that truncates outputs changes the experiment.

## Find the wrong unit

A colleague proposes `kv_indptr[1:] - 1` to select final hidden rows. Why could this pass every test with cold prompts?

<details>
<summary>Worked answer</summary>

With no past and one slot per token, each query span has the same length as its key span. For the partial case the proposed indices are [5,11,15]. The first selects another request and the others exceed the nine hidden rows. Select from query ends instead.

</details>

A packed kernel can consume earlier rows regardless of their origin. How can we prove that another request’s saved prefix is safe to borrow?

[Contents](../README.md) · [← 13 · Can attention read scattered keys directly?](chapter-13-native-attention.md) · [Next → 15 · When can two requests share a prefix?](chapter-15-radix-prefix.md)
