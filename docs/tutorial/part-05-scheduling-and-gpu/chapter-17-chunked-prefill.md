# 17 · How much prompt work fits between two words?

A is streaming one token at a time. B arrives with a 1,920-token prompt. The worker has enough memory for both requests. Why might A still stop visibly in the middle of a sentence?

Both requests need the same worker. If B uses a long uninterrupted forward, A has no opportunity to take another turn until it completes. We can break B’s **sequence of input positions** into smaller calls. Each call still traverses every layer. We keep the computed KV so that the next call can continue.

![A takes one query each step while B consumes a seven-token prompt in three pieces](../../diagrams/20-chunks.svg)

*F17.1 · The budget is four. B starts cold. Look for the first column in which its cursor equals the prompt length.*

## Count the right resource

The physical capacity check protects the KV pool across the whole lifetime. The step budget `max_num_batched_tokens` bounds new queries in this iteration. Attending to previous tokens still costs work. Two batches with equal query counts can have very different runtimes.

[Scheduler.schedule](../../../mini_infer/scheduler/scheduler.py) separates incomplete prompts from decode-ready requests when chunking is enabled. Newly admitted requests first acquire caches. [Engine.step](../../../mini_infer/engine.py) initializes the prompt cursor from any borrowed prefix. Only then does `plan_prefill` subtract one token per decoding request and hand the remainder to [plan_prefill_chunks](../../../mini_infer/scheduler/prefill.py). A chunk is a half-open prompt range. Requests are visited in running order, so a single large prompt can consume the entire remainder.

Why require a budget at least as large as the running limit? If every running request decodes, all can take a step. If one is still prefilling, at most limit minus one need decode tokens, leaving some prefill budget. This guarantees room for progress somewhere in the running set. It does not guarantee equal service to all waiting prompts.

## Trace the second chunk

Take B’s input IDs `[7,8,9,10,11,12,13]`. Its second chunk uses IDs `[10,11,12]` and absolute positions `[3,4,5]`. At the attention boundary there are three queries and six keys. The first query sees keys 0 through 3. The last sees all six. The previously committed length must equal the chunk start. The runner reserves three more slots and the model fills each layer before advancing the cursor.

There may be logits for the chunk’s last position. Sampling from these would predict an answer halfway through reading the question. [ForwardTask.should_sample](../../../mini_infer/forward_batch.py) suppresses the intermediate result. Only the chunk ending at seven completes the prompt. The next decode then takes that sampled token as input.

## Now start with two borrowed positions

Keep the budget at four. Use the actual B prompt [10,11,14,15,16,17,18] from [the trace](../../../examples/trace_request.py). The tree has already supplied the first two positions. A is decoding. Which three of B’s IDs go into the next forward?

| Round | Prior cursor | Decode charge | B’s new range | B’s IDs | Unspent | B samples? |
|---|---:|---:|---|---|---:|---|
| 1 | 2 | 1 | [2,5) | 14, 15, 16 | 0 | No |
| 2 | 5 | 1 | [5,7) | 17, 18 | 1 | Yes |

At the end of the first call, B has five computed positions and no output. The second call spends only three of the four available units. We cannot use the spare unit to consume B’s first prediction in the same ordinary forward. We do not yet know its ID.

This arithmetic also explains why the cursor belongs on [Request](../../../mini_infer/scheduler/request.py). The global scheduler can forget a particular plan when the step ends. The cursor must survive. Advancing before a successful call could leave a hole in the history. Advancing twice could skip the last chunk. The runner checks the start against computed KV before executing the task.

## Does dividing the prompt increase attention work?

Consider seven positions without a prefix. A single causal pass has 1 + 2 + … + 7 = 28 legal query/key pairs per head. With pieces of widths 3, 3 and 1 the legal counts are 6, then 4 + 5 + 6, then 7. Still 28. This equality assumes exact reuse and counts mathematical pairs. A dense masked implementation can evaluate excluded cells too. Three calls also pay separate invocation costs and can read earlier rows from device memory again. Equal legal work does not imply equal runtime.

Contrast this with repeatedly sending growing prefixes of lengths 3, 6 and 7 to an uncached model. That approach projects sixteen positions to process seven inputs. A chunk is a continuation. Its absolute positions and the saved state from earlier calls are part of the input contract.

Run `uv run --frozen python -m scripts.lab 8`. In the following exercise the planner receives **only the remaining** three units. The one decode charge was already subtracted. B has nine prompt positions here so that another waiting chunk can use the tail of its final turn.

## Lab 08 · Change one budget, predict two clocks

Use the planner directly. Pretend the remaining requests are decoders, each costing one token. B has already borrowed two positions. C has a short cold prompt and sits behind B.

```python
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request
from mini_infer.scheduler.prefill import plan_prefill_chunks

b = Request(0, list(range(9)), SamplingParams(), 1)
c = Request(1, [20, 21], SamplingParams(), 1)
b.advance_prefill(2)
for budget in (3, 3, 3):
    chunks = plan_prefill_chunks([b, c], token_budget=budget)
    print([(x.request.request_id, x.start, x.end) for x in chunks])
    for x in chunks:
        x.request.advance_prefill(x.num_tokens)
```

B receives [2,5), [5,8) and [8,9). C receives [0,2) only in round three. Calling the planner alone has no side effects. Remove the advancement and all three calls propose the same work. In the engine, advancement belongs after a successful model call. Shuffle the request order and C can finish in round one. That is a policy change, even though the total token count is unchanged.

## Read the experiment · Which gap matters?

![M8 token budget against output rate for the same arrival schedule](../../diagrams/m8-budget.svg)

*F17.2 · The first bar leaves prompts whole. Each subsequent bar limits total new queries per step.*

Consider a service that wants to avoid any visible pause above 40 ms. Using [the measured M8 rows](../../benchmarks/results.md), the median of each run’s largest short-request gap was 106.74, 41.92, 33.34 and 26.51 ms for unlimited, 1,024, 512 and 256 respectively. On this statistic 512 and 256 qualify. Between the two, 512 produced the lower mean long-prompt TTFT, 362 versus 671 ms. If 40 ms is a hard requirement, a median of maxima is insufficient. Examine every run before making that claim.

Now change the goal to p95 short-request gap. The unlimited case has a p95 of just 11.50 ms because the rare stalls occupy fewer than 5% of intervals. The 256 case reaches 24.41 ms. A policy can improve the worst pause while moving far more ordinary intervals into the slower part of the distribution. Always name the population, statistic and user experience you intend to improve.

The [M8 records](../../benchmarks/results.md) cover twelve BF16 requests on the RTX 4070 Ti SUPER, eight running places, two warmups and five measured runs. Unlimited and 256 achieved 285.14 and 232.61 output tokens/s. At 256 all five runs differ from unlimited in generated IDs. The first recorded difference in run one is request 3, output 28. Do not assume the latency comparison proves numerical equivalence. Compare the [chunk tests](../../../tests/test_chunked_prefill.py) on fixed histories with `uv run --frozen pytest -q tests/test_chunked_prefill.py -m "not cuda"`. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) explores this scheduling trade-off in a broader system.

## What if the budget shrinks?

Keep the two borrowed positions and one active decoder. Reduce the total budget to two. How many rounds until B’s first output? If A finishes after the second round, how does the answer change?

<details>
<summary>Worked answer</summary>

Five positions remain. At one per round B first emits in round five. If A leaves after round two, the next two rounds can process two and one positions, finishing in round four. No exact time in milliseconds follows from the budget.

</details>

The planner just returned one decoder and one prompt chunk. Do those two pieces of work require two passes through the weights?

[Contents](../README.md) · [← 16 · Who can give a slot back?](../part-04-memory-and-attention/chapter-16-ownership.md) · [Next → 18 · Which rows in a mixed batch should produce tokens?](chapter-18-mixed-batching.md)
