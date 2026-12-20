# 18 · Which rows in a mixed batch should produce tokens?

A decoder has one new input. A prompt chunk has one or more. Both need projections, attention and the feed-forward network. Could we concatenate those new inputs for a single traversal of the model?

Yes, provided we preserve the history, position and sampling decision of **each task**. Deciding who runs and deciding who emits a token are different operations. This chapter builds a batch where those sets have different sizes.

![A decode query followed by three prompt rows and two selected hidden states](../../diagrams/21-mixed.svg)

*F18.1 · Follow each selected hidden row through the sampling decision. The prompt still has unread tokens.*

## Describe the tasks before building tensors

A has prompt `[5,8]`, history slots `[3,1]` and sampled ID 17. B has prompt `[7,8,9,10,11,12]` and no history yet. With budget four the scheduler selects A’s one input and B’s first three. [ForwardTask.from_decode](../../../mini_infer/forward_batch.py) converts A into range [2,3). B’s chunk is [0,3). The different starting positions encode two independent clocks.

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

[ModelRunner._prepare_mixed_batch](../../../mini_infer/model_runner.py) puts decoders first, then prompt chunks. The shared packed builder rejects duplicate requests, mismatched pools and starts inconsistent with cache lengths. It reserves physical destinations before producing the KV index list. Input and position shapes are `[1,4]`, K/V writes cover four positions, and both tasks produce an output row at the language head.

The model applies the same layer weights to all four positions. The packed prefill backend uses the two query spans and two KV spans to keep attention local. A reads all three keys. B’s first query cannot read A or B’s future keys. B’s cursor advances to three. A samples and its output list grows by one. B has no output yet. A single model invocation thus does different amounts of useful generation for the two requests.

## When does this path run?

[Engine._execute_scheduled_batch](../../../mini_infer/engine.py) requires mixed mode and nonempty lists of both kinds. With no token budget it can still mix a full remaining prompt with a decoder. With only decode it returns to the decode backend. With only prompt work it uses the prefill path. There is no movement of requests between machines.

A mixed call increments both prefill and decode forward counters. To count model calls, add them and subtract the mixed count once. To count useful tokens, count actual sampled IDs. Confusing those metrics makes an optimization appear larger than it is.

## Add a third task with the same width as decode

Open [test_mixed_batch.py](../../../tests/test_mixed_batch.py). Its three sequences make the distinction between shape and purpose particularly clear. Use the following history just before the call.

| Task | Already computed | Query IDs | Positions | Visible length | Sample? |
|---|---|---|---|---:|---|
| A decode | 1,2,3 | 4 | 3 | 4 | Yes |
| B middle prompt | 5,6 | 7,8 | 2,3 | 4 | No, 9 remains |
| C final prompt | 10 | 11 | 1 | 2 | Yes |

Lay down [4,7,8,11] and write [3,2,3,1] below it. The query offsets are [0,1,3,4]. The KV offsets are [0,4,8,10]. The last packed indices are [0,2,3]. The model selects those three rows, so the logits supplied to the sampler now have task indices **0, 1, 2**. The last index of three belonged to the input layout. Reusing it as a logit index would go out of bounds.

![Four packed query rows map to three logits and then two sampled destinations](../../diagrams/course/f18.2.svg)

*F18.2 · Follow the selected rows down each column. Task B advances even though the second emitted ID belongs to C.*

## A bug that returns the right number of tokens

Suppose the chosen IDs for A and C are 20 and 30. To update requests, could you just zip all requests with the list [20,30]? Python’s ordinary zip stops at the shorter list. C would receive nothing and B would acquire an answer in the middle of its question. A count of two generated tokens would still pass.

This is why [ModelRunner._forward](../../../mini_infer/model_runner.py) keeps a parallel list called `sampled_requests`. Here is a small standalone reproduction of the indexing problem.

```python
tasks = [("A", True), ("B", False), ("C", True)]
scores_picked = [20, 99, 30]
chosen = [(name, token) for (name, ready), token in
          zip(tasks, scores_picked, strict=True) if ready]
owners, ids = zip(*chosen)
wrong = dict(zip([name for name, _ in tasks], ids))
right = dict(zip(owners, ids, strict=True))
assert wrong == {"A": 20, "B": 30}
assert right == {"A": 20, "C": 30}
```

The actual runner advances a prefill cursor by its query length before skipping intermediate results. It samples with that particular request’s parameters. It then transfers the collected IDs to a host list and pairs them with the recorded owners. A batch containing only intermediate prompt work can validly produce no tokens.

Run `uv run --frozen python -m scripts.lab 9`. Then run `uv run --frozen pytest -q tests/test_mixed_engine.py tests/test_mixed_batch.py -m "not cuda"`. Check [the engine comparison](../../../tests/test_mixed_engine.py) for a switch from two calls to one, unchanged outputs on the tested FP32 workload and complete cleanup.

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

![M9 separate and mixed rates at a 256-token budget](../../diagrams/m9-mixed.svg)

*F18.3 · Both modes process the same requested lengths. Their generated BF16 sequences differ. Use the comparison to study execution and retain the numerical caveat.*

At [budget 512](../../../benchmarks/results/m9/mixed-budget-512.json), 31 of 128 calls mix the two kinds of work. Each shared call replaces one prompt and one decode call if the schedule is unchanged. Add 31 to 128 to predict 159 separate calls. [The separate record](../../../benchmarks/results/m9/separate-budget-512.json) agrees. Without chunking only four calls mixed, saving little. At 256 the [mixed record](../../../benchmarks/results/m9/mixed-budget-256.json) shows 130 calls instead of the [separate 193](../../../benchmarks/results/m9/separate-budget-256.json). The measured rate rose from 237.98 to 311.07 tok/s. Arrival times are wall-clock based, so a faster implementation can itself change which tasks meet.

For the budget-512 comparison, the first difference was request 0 at output index 28. To investigate it, reconstruct the 128 prompt IDs and the 28 agreed outputs for request zero. Feed those 156 IDs to one uncached model call. [The diagnostic script](../../../scripts/diagnose_m9.py) verifies the prompt hash before running. The two disputed tokens are the top two under the FP32 oracle. Its preference for the mixed-mode choice warrants checking the separate-mode score calculation too. Treating eager execution as automatically correct would miss this possibility.

The relevant [M9 records](../../benchmarks/results.md) use a twelve-request BF16 workload with eight running places, two warmups and five repeats. At 256 all five repetitions also differ across modes. These observations leave an unresolved correctness question. Sorting requests by their **current** row order instead of by identity would also invalidate a comparison, so match IDs before comparing scores.

## When would mixing do nothing?

All requests arrive together, each prefill finishes in one step and every request then decodes until the end. No other request arrives. How many forwards can mixing remove? What might change if one prompt needs a second chunk?

<details>
<summary>Worked answer</summary>

With no step containing both kinds of work, zero. A second chunk can meet decoders from the first group and allow one combined forward. The opportunity depends on the schedule. A mixed call can also forgo a specialized pure-decode execution path.

</details>

Even with a good batch, a small decode forward may leave GPU resources idle. The next question is where the idle time comes from.

[Contents](../README.md) · [← 17 · How much prompt work fits between two words?](chapter-17-chunked-prefill.md) · [Next → 19 · Is the GPU waiting for work or short of parallel work?](chapter-19-launch-and-split-kv.md)
