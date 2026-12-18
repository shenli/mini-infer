# 09 · When can the next request start?

A and B start together on a worker with two places. A needs four outputs, B one. C is waiting for two. B finishes immediately. How much earlier could C see an answer if we let it take B’s place?

On the idealized clock from Chapter 06, C could get its first output at step two instead of step five. The required change sounds small. It changes who owns the loop. A fixed batch runs until its slowest member finishes. A continuously batched engine returns to the scheduler **after each iteration**, where the next membership can be chosen.

![Two timelines with the same seven useful outputs](../../diagrams/09-wave.svg)

*F09.1 · Cover the bottom row. Move C into the first open place without moving any of A’s work. Compare with the revealed schedule.*

No extra thread or GPU is needed to make that decision. The example below runs in a single Python loop. Continuous describes the opportunities to refill the batch. A newly arrived prompt cannot interrupt a forward already executing.

## Keep the request alive across calls

M1 static generation binds rows together for a loop. M3 creates a [Request](../../../mini_infer/scheduler/request.py) with its own prompt IDs, output list, sampling settings and effective output limit. `Engine.add_request` tokenizes once and clamps the generation budget to the remaining sequence capacity. With zero remaining tokens the returned object is already finished and never enters the queue.

![The three states and the prefill and decode work within running](../../diagrams/10-state.svg)

*F09.2 · Prefill and decode are work phases. The enum has just WAITING, RUNNING and FINISHED.*

[Scheduler.schedule](../../../mini_infer/scheduler/scheduler.py) selects existing work, then inspects the head of a first-in, first-out queue. It stops at the running limit or when the next request cannot fit. With a paged pool the reservation is conservative. A three-token prompt requesting five outputs consumes eight budget units, even though a final output might never become an input. This bounds admission before physical allocation. It can also strand capacity behind one large waiting request.

## Separate three resource limits

A request can be eligible under one rule and blocked by another. Try the following configuration on paper.

| Decision | Resource | Example |
|---|---|---|
| May another request enter? | Running places | Two of three occupied |
| Can we accommodate its whole allowed history? | Admission budget | Ten of sixteen tokens promised |
| How much can we execute now? | Work budget | Four new input positions this step |

If the next request needs seven positions there is an open place but only six available promises. A smaller request needing three could fit. Read the `break` in [the FIFO loop](../../../mini_infer/scheduler/scheduler.py). The scheduler stops at the seven-position head instead of scanning ahead. This is head-of-line blocking. A request too large even for the empty pool is rejected when submitted. Waiting could never help it.

Admission accounting uses prompt length plus the effective maximum number of new tokens. A request can be reserving ten units in that calculation while only four positions have actual KV. A physical slot is assigned as computation approaches. The per-step budget limits work after admission. Conflating those limits leads to a tempting bug, admitting a new request because the allocator has free slots this instant even though existing requests have already been promised that space.

## Follow a single handle

The static API returns strings after the whole group finishes. The serving API returns a mutable request object at submission. Keep it. The engine can update that object over several steps and report several finished objects together. Output length counts generated tokens. The prompt cursor counts prompt positions processed in chunked execution. A request can be running with zero outputs.

Run `uv run --frozen python -m scripts.lab 3`. Look at the second list printed by each iteration. It contains completions from just that call.

## Lab 03 · Be the scheduler

Call the queue A, B, C in arrival order. Give them four, one and two outputs respectively. A scheduler that admits two requests at a time should have one empty place immediately after B finishes. Predict which request is decoding when C gets its first output.

```python
from examples.trace_request import tiny_engine
from mini_infer.sampling import SamplingParams

engine = tiny_engine()
requests = [
    engine.add_request(
        str(i), SamplingParams(temperature=0, max_new_tokens=n, ignore_eos=True)
    )
    for i, n in enumerate([4, 1, 2])
]
while engine.has_pending_requests():
    done = engine.step()
    print([r.output_len for r in requests], [r.request_id for r in done])
```

| Step | Selected work | Counts after the step | Just finished |
|---|---|---|---|
| 1 | A and B prefill | 1, 1, 0 | B |
| 2 | A decodes while C prefills | 2, 1, 1 | — |
| 3 | A and C decode | 3, 1, 2 | C |
| 4 | A decodes | 4, 1, 2 | A |

The example’s tiny engine already supports later optimizations. Each prompt here is one token, so chunking never interrupts it. To isolate the original M3 decision, focus on the membership columns. C cannot enter the same step in which B finishes. The scheduler has already selected that step’s work before the model returns.

**Try a change.** Give B four outputs too. Now C’s first chance is step five. When all requests in a wave take equal time there is no early vacancy to refill. That observation suggests a control experiment for continuous batching.

## Add a fourth request and build a clock

Let D need one token and wait behind C. The numbered example uses one-token prompts. The running limit is two. All four are submitted before the first tick. Run this standalone variation and use the first increase in each column as the first-token event.

```python
from examples.trace_request import tiny_engine
from mini_infer.sampling import SamplingParams

e = tiny_engine()
r = [e.add_request(str(i), SamplingParams(temperature=0, ignore_eos=True,
                   max_new_tokens=n)) for i, n in enumerate([4, 1, 2, 1])]
e.model_runner.reset_stats()
ticks = []
while e.has_pending_requests():
    e.step()
    ticks.append([x.output_len for x in r])
print(ticks)
m = e.model_runner
print(m.forward_count, m.decode_forward_count, m.mixed_forward_count,
      m.decode_request_count)
assert ticks == [[1,1,0,0], [2,1,1,0], [3,1,2,0], [4,1,2,1]]
```

A, B, C and D first emit at ticks 1, 1, 2 and 4. Decode batch sizes across the steps are 0, 1, 2 and 1. The two middle outputs of A arrive one tick apart. For B there is no later-token interval. Recording zero would lower the reported mean artificially. The actual counter values are 4, 3, 2 and 4. Save the puzzle of their overlap for the next chapter.

To replace ticks with milliseconds, timestamp submission, then timestamp output-length changes after each completed step. Subtract arrival from first observation for time to first token (TTFT). For a request with n > 1 outputs, divide last minus first by n−1 for average time per output token after the first (TPOT). Keep individual gaps when stalls matter. These observations share a step boundary. A real server might deliver later.

## Read the experiment · Where did the time go?

![Four measured combinations of admission policy and decode layout](../../diagrams/m4-refill.svg)

*F09.3 · Archived CUDA FP32 validation. Read the first two rows together and then the last two. Only compare one change at a time.*

On the [grouped workload](../../../benchmarks/results/validation/grouped.json), both policies issued 216 decode calls. The mean time to first token improved from 731 to 499 ms and output throughput barely moved. The same amount of work finished at almost the same time, but some requests got their first result earlier. With [padding](../../../benchmarks/results/validation/padded.json), refill cut decode calls from 110 to 79. That time the scheduler also enabled a different execution shape. Timing alone cannot tell these stories apart.

On the RTX 4070 Ti SUPER the two FP32 validation files use eight requests, four running places, a warmup and three measured repeats. See [the comparison and ID checks](../../benchmarks/results.md). The archived [CPU preallocated grouped run](../../../benchmarks/results/m4/cpu_preallocated_grouped.txt) even went from 25.21 tokens/s in waves to 22.53 with continuous submission. One pair of observations cannot establish a general slowdown. It does give us a reason to inspect the number and sizes of model calls in addition to occupancy. [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) describes iteration-level scheduling in a distributed system. Our experiment isolates the decision on one worker.

## Who waits if priorities change?

Keep A active for four steps. Now let the scheduler skip a large waiting request whenever any small request fits first. Can this improve average latency? Can it harm one request indefinitely?

<details>
<summary>Worked answer</summary>

Filling spare capacity can reduce waiting for many short jobs. With unending arrivals of small jobs, enough space for the large request might never accumulate. The FIFO rule trades some utilization for an opportunity for the head to enter as earlier work drains. Neither calculation proves a latency bound for an overloaded system.

</details>

How does a scheduler decision become the particular tensors that run on the device?

[Contents](../README.md) · [← 08 · How much history can we afford?](../part-02-basic-engine/chapter-08-kv-budgets.md) · [Next → 10 · Why does an engine need two kinds of batch?](chapter-10-model-runner.md)
