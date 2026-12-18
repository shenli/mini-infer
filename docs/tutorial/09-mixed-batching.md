# 09 · Combine decode and prefill in one call

After subtracting decode work from the budget, the engine knows exactly which queries must run. Why issue two forwards when a decode query is just one more position with a history?

[![One decode row and three prompt positions produce two selected rows but one sample](../diagrams/21-mixed.svg)](../diagrams/archify/21-mixed.svg)

*Only A has enough context to sample. B’s selected row is computed and then ignored.*

## Describe the tasks before building tensors

A has prompt `[5,8]`, history slots `[3,1]` and sampled ID 17. B has prompt `[7,8,9,10,11,12]` and no history yet. With budget four the scheduler selects A’s one input and B’s first three. [ForwardTask.from_decode](../../mini_infer/forward_batch.py) converts A into range [2,3). B’s chunk is [0,3). The different starting positions encode two independent clocks.

```text
task                 A            B
input IDs            17           7   8   9
positions             2           0   1   2
new slots             5           4   0   6
visible slot list     3  1  5     4   0   6
query offsets         [0, 1, 4]
KV offsets            [0, 3, 6]
last query rows       [0, 3]
sample                yes         no
```

[ModelRunner._prepare_mixed_batch](../../mini_infer/model_runner.py) puts decoders first, then prompt chunks. The shared packed builder rejects duplicate requests, mismatched pools and starts inconsistent with cache lengths. It reserves physical destinations before producing the KV index list. Input and position shapes are `[1,4]`, K/V writes cover four positions, and both tasks produce an output row at the language head.

The model applies the same layer weights to all four positions. The packed prefill backend uses the two query spans and two KV spans to keep attention local. A reads all three keys. B’s first query cannot read A or B’s future keys. B’s cursor advances to three. A samples and its output list grows by one. B has no output yet. A single model invocation thus does different amounts of useful generation for the two requests.

## When does this path run?

[Engine._execute_scheduled_batch](../../mini_infer/engine.py) requires mixed mode and nonempty lists of both kinds. With no token budget it can still mix a full remaining prompt with a decoder. With only decode it returns to the decode backend. With only prompt work it uses the prefill path. There is no movement of requests between machines.

A mixed call increments both prefill and decode forward counters. To count model calls, add them and subtract the mixed count once. To count useful tokens, count actual sampled IDs. Confusing those metrics makes an optimization appear larger than it is.

## Check the boundary

Run `uv run pytest -q tests/test_mixed_engine.py tests/test_mixed_batch.py -m "not cuda"`. [The engine comparison](../../tests/test_mixed_engine.py) starts a long request after a short one. It checks one versus two forwards, no early sample, matching FP32 IDs and complete pool recovery.

In the [M9 budget-512 records](../benchmarks/results.md), the forward count fell from 159 to 128. BF16 results diverged at output offset 28 for request zero even though each mode repeated consistently. [A no-cache diagnostic](../../benchmarks/results/validation/m9-logits.json) can rank the disputed tokens, but lacks the original batched logits. A faster run still needs this qualification.

## Lab 09 · A one-token task is ambiguous

Can you choose who samples by checking whether a query has length one? Make one token of intermediate prefill, one final prompt token and one decode token. The shapes agree but their roles differ.

```python
from mini_infer.forward_batch import ForwardTask
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request

r = Request(0, [5, 8], SamplingParams(), 4)
first = ForwardTask(r, 0, 1)
last = ForwardTask(r, 1, 2)
r.output_ids.append(17)
decode = ForwardTask.from_decode(r)
for task in (first, last, decode):
    print(task.input_ids, task.is_prefill, task.should_sample)
```

This inspects three moments of one request, never three simultaneous entries in one batch. Expect `[5] True False`, `[8] True True` and `[17] False True`. If you used query length to detect decode, the first task would incorrectly generate a token. If you skipped every prefill, the last task would never supply the ID needed to begin decoding.

## Read the experiment · How many launches can mixing save?

[![M9 separate and mixed rates at a 256-token budget](../diagrams/m9-mixed.svg)](../diagrams/archify/m9-mixed.svg)

*Both modes process the same requested lengths. Their generated BF16 sequences differ. Use the comparison to study execution and retain the numerical caveat.*

At [budget 512](../../benchmarks/results/m9/mixed-budget-512.json), 31 of 128 calls mix the two kinds of work. Each shared call replaces one prompt and one decode call if the schedule is unchanged. Add 31 to 128 to predict 159 separate calls. [The separate record](../../benchmarks/results/m9/separate-budget-512.json) agrees. Without chunking only four calls mixed, saving little. At 256 the [mixed record](../../benchmarks/results/m9/mixed-budget-256.json) shows 130 calls instead of the [separate 193](../../benchmarks/results/m9/separate-budget-256.json). The measured rate rose from 237.98 to 311.07 tok/s. Arrival times are wall-clock based, so a faster implementation can itself change which tasks meet.

To investigate the first different output, reconstruct the 128 prompt IDs and the 28 agreed outputs for request zero. Feed those 156 IDs to one uncached model call. [The diagnostic script](../../scripts/diagnose_m9.py) verifies the prompt hash before running. The two disputed tokens are the top two under the FP32 oracle. Its preference for the mixed-mode choice warrants checking the separate-mode score calculation too. Treating eager execution as automatically correct would miss this possibility.

## What you should remember

Packing determines which rows share a model call. Sampling eligibility belongs to the individual task. The next chapter optimizes a narrower case where every task has exactly one decode query.

[Contents](README.md) · [Next → 10 cuda graph](10-cuda-graph.md)
