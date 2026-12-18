# 11 · Follow a request from arrival to eviction

A single throughput number hides how much work the engine avoids, how much it combines and how long other users wait. Trace a request through these decisions before choosing an optimization.

[![Admission, partial and final prompt work, decode and cleanup](../diagrams/28-lifecycle.svg)](../diagrams/archify/28-lifecycle.svg)

*Read the arrows from top to bottom. The KV manager retains computed history after the request finishes. Only the final eviction returns every slot to the allocator.*

## A case to replay by hand

Assume a pool of 32 slots, two running places, a query budget of four, packed prefill, prefix reuse and mixed execution. On the CUDA path suppose the only eligible graph size is two. A previous request left tokens `[10,11]` in slots `[7,3]`. One existing request A has room in its output budget. B arrives with prompt `[10,11,14,15,16,17,18]` and wants four outputs. For this trace ignore EOS and assume enough capacity for both worst-case reservations.

**Admission.** [Engine.add_request](../../mini_infer/engine.py) puts B in the waiting queue. The next schedule accounts for eleven logical tokens for B, including its full prompt. The manager matches two tokens, pins the path and attaches its slots. B’s prompt cursor starts at two. The [scheduler](../../mini_infer/scheduler/scheduler.py) reserves one query for A and allows three for B.

**First iteration.** B computes positions 2, 3 and 4. Its visible KV length becomes five. A and B share a mixed forward. Only A emits a token. Graph availability makes no difference here. B still lacks the last two prompt positions.

**Second iteration.** A decodes and B supplies positions 5 and 6. The final chunk yields B’s first sample. At this instant B has seven computed positions and eight known IDs. The final spare budget unit cannot compute B’s next token in the same forward because that input depends on the sample.

**Third iteration.** Both requests decode, so the model can use B=2. Each reserves one slot. B’s new query is at position 7. The graph manager captures on first use or reuses its existing runner. After replay B’s computed length is eight and it has two outputs. Suppose A finishes. A’s release cannot invalidate B’s borrowed prefix because the tree path remains pinned.

**Fourth and fifth iterations.** B runs alone. There is no size-one bucket in this example. Two eager calls produce the third and fourth outputs. Ten positions have computed KV. [The manager](../../mini_infer/kv_cache/manager.py) inserts the first ten IDs, including three generated ones. If no other matching suffix appeared, eight newly owned slots transfer to the tree. The final sample has no KV. The request mapping disappears, then the old pin is dropped. Subsequent eviction can recover unpinned leaves.

## Diagnose the next bottleneck

| Observation | Check before changing anything |
|---|---|
| Slots seem missing at idle | Add free and radix-owned slots. Confirm active mappings are empty and no pins remain. |
| A prefix hit did little | Compare avoided prompt rows with total output work and concurrency. Simultaneous cold arrivals cannot reuse unfinished siblings. |
| Fewer calls but worse gaps | Inspect short-request ITL alongside long-prompt TTFT and total query sizes. |
| Low graph coverage | Count pure decode sizes and mixed calls separately. Check sequence limits and workspace costs. |
| One greedy output differs | Locate the first unequal token, freeze its common prefix and compare logits before investigating later outputs. |

For an integrated experiment, run [the prefix test](../../tests/test_prefix_cache.py) and [the mixed engine test](../../tests/test_mixed_engine.py) individually. Then run the combined trace in [the lifecycle test](../../tests/test_lifecycle.py). It uses a tiny CPU model and compares with a cold reference. Hardware capture is exercised separately. The [benchmark report](../benchmarks/README.md) explains why a 100% decode hit rate can coexist with eager forwards.

## Lab 11 · Reconstruct the run from the inside

Run `uv run python -m examples.trace_request`. [This executable example](../../examples/trace_request.py) substitutes a two-layer model and a tokenizer that reads integer IDs. A forward hook displays the model inputs after reservation and before execution. It does no timing. With a fresh free stack the initial shared prefix lands in slots 0 and 1 instead of the illustrative 7 and 3. Only the logical order matters.

```text
step 1
  inputs [[2, 14, 15, 16]] positions [[2, 2, 3, 4]]
  query offsets (0, 1, 4) KV offsets [0, 3, 8] head rows [0, 3]
  mapped slots [[2, 3, 4], [0, 1, 5, 6, 7]]
  computed before [2, 2]
  new outputs A +1 B +0 finished []
  B cursor 5 outputs [] free 24 retained 2
```

**Pause at the hook.** Why do both positions begin at two? A already processed its two prompt tokens. B borrowed two. A’s next position comes from its own computed history, B’s from a different request’s retained prefix. Why is the KV offset vector’s last value eight? A will expose three keys and B five. Only four of these eight keys are newly projected. A’s first two and B’s first two were written earlier.

| After step | B cursor | B outputs | Free | Retained | Active owned |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 0 | 24 | 2 | 6 |
| 2 | 7 | 1 | 21 | 2 | 9 |
| 3 | 7 | 2 | 19 | 7 | 6 |
| 4 | 7 | 3 | 18 | 7 | 7 |
| 5 | 7 | 4 | 17 | 15 | 0 |

Add the last three columns. They must sum to 32. Including borrowed slots twice would make this sum too large. At step three A hands five computed positions to the tree, causing the retained count to jump. After step five the engine is idle but only 17 slots are free. A capacity request for all 32 forces the tree to release its leaves. The final line confirms full recovery.

## A final benchmark puzzle

A teammate wants to disable mixed batching because it reduces graph coverage. Look at [separate plus graph](../../benchmarks/results/m10/separate-graph-budget-512.json) and [mixed plus graph](../../benchmarks/results/m10/mixed-graph-budget-512.json) with budget 512. Coverage falls from 100% to about 76%, yet throughput rises from 445.80 to 467.76 tok/s. Mixing can remove an entire call that would otherwise have been graph-eligible. Maximizing a ratio of remaining calls is a different objective from completing useful work sooner.

Would you recommend that change? First ask whether identical output IDs are required. The BF16 rows differ. Next ask which latency matters. Then measure that statistic on a representative arrival trace with a fixed correctness criterion. There is no single best backend or budget independent of those decisions.

## What you should remember

Start with the slow or incorrect request. Trace its cursor, query range, KV slots, sample and cleanup. Verify equivalent outputs before interpreting the cost of each change. Padding a graph bucket with dummy requests remains future work. It would require explicit rules for writes, masking and accounting beyond the exact-size implementation covered here.

[Contents](README.md) · [Next → glossary](glossary.md)
