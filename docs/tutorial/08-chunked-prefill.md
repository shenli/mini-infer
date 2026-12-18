# 08 · Bound the interruption from a long prompt

A is streaming an answer. B arrives with a long prompt. Executing all of B at once can delay A’s next visible token. Instead, charge the work of both requests against a per-step query budget.

[![One decode token and three prompt tokens share a four-token budget](../diagrams/20-chunks.svg)](../diagrams/archify/20-chunks.svg)

*B’s prefill cursor advances 0 → 3 → 6 → 7. Only the last step may emit B’s first token.*

## Count the right resource

The physical capacity check protects the KV pool across the whole lifetime. The step budget `max_num_batched_tokens` bounds new queries in this iteration. Attending to previous tokens still costs work. Two batches with equal query counts can have very different runtimes.

[Scheduler.schedule](../../mini_infer/scheduler/scheduler.py) separates incomplete prompts from decode-ready requests when chunking is enabled. Newly admitted requests first acquire caches. [Engine.step](../../mini_infer/engine.py) initializes the prompt cursor from any borrowed prefix. Only then does `plan_prefill` subtract one token per decoding request and hand the remainder to [plan_prefill_chunks](../../mini_infer/scheduler/prefill.py). A chunk is a half-open prompt range. Requests are visited in running order, so a single large prompt can consume the entire remainder.

Why require a budget at least as large as the running limit? If every running request decodes, all can take a step. If one is still prefilling, at most limit minus one need decode tokens, leaving some prefill budget. This guarantees room for progress somewhere in the running set. It does not guarantee equal service to all waiting prompts.

## Trace the second chunk

Take B’s input IDs `[7,8,9,10,11,12,13]`. Its second chunk uses IDs `[10,11,12]` and absolute positions `[3,4,5]`. At the attention boundary there are three queries and six keys. The first query sees keys 0 through 3. The last sees all six. The previously committed length must equal the chunk start. The runner reserves three more slots and the model fills each layer before advancing the cursor.

There may be logits for the chunk’s last position. Sampling from these would predict an answer halfway through reading the question. [ForwardTask.should_sample](../../mini_infer/forward_batch.py) suppresses the intermediate result. Only the chunk ending at seven completes the prompt. The next decode then takes that sampled token as input.

## Check the boundary

Run `uv run pytest -q tests/test_chunked_prefill.py -m "not cuda"`. [The tests](../../tests/test_chunked_prefill.py) cover an empty budget, a cached prefix and numerical agreement with an unchunked pass. Try starting B with two borrowed positions. With one decoder and budget four, the remaining ranges are [2,5) and [5,7).

The [M8 sweep](../benchmarks/results.md) has a useful surprise. Budget 256 reduced the median worst short-request gap from 106.74 to 26.51 ms while increasing the p95 gap and delaying long requests. One large pause became many smaller pauses. Time to first token (TTFT), average time per output token (TPOT) and individual inter-token latency (ITL) tell different stories.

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

[![M8 token budget against output rate for the same arrival schedule](../diagrams/m8-budget.svg)](../diagrams/archify/m8-budget.svg)

*The first bar leaves prompts whole. Each subsequent bar limits total new queries per step.*

Consider a service that wants to avoid any visible pause above 40 ms. Using [the measured M8 rows](../benchmarks/results.md), the median of each run’s largest short-request gap was 106.74, 41.92, 33.34 and 26.51 ms for unlimited, 1,024, 512 and 256 respectively. On this statistic 512 and 256 qualify. Between the two, 512 produced the lower mean long-prompt TTFT, 362 versus 671 ms. If 40 ms is a hard requirement, a median of maxima is insufficient. Examine every run before making that claim.

Now change the goal to p95 short-request gap. The unlimited case has a p95 of just 11.50 ms because the rare stalls occupy fewer than 5% of intervals. The 256 case reaches 24.41 ms. A policy can improve the worst pause while moving far more ordinary intervals into the slower part of the distribution. Always name the population, statistic and user experience you intend to improve.

## What you should remember

Chunking chooses where to interrupt prompt work. Combining that chunk with decoding is a separate execution decision.

[Contents](README.md) · [Next → 09 mixed batching](09-mixed-batching.md)
