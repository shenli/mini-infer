# 03 · Refill the batch as requests finish

Suppose a worker can serve two sequences at once. A needs four steps, B needs one and C needs two. All three are ready now. Do we really need to wait for A before starting C?

[![Two lanes over six steps compare waiting for A with refilling B’s place](../diagrams/09-wave.svg)](../diagrams/archify/09-wave.svg)

*The work in the colored cells is identical. Starting C at step 2 removes two steps from this idealized schedule. Actual steps take unequal time.*

## Keep the request alive across calls

M1 static generation binds rows together for a loop. M3 creates a [Request](../../mini_infer/scheduler/request.py) with its own prompt IDs, output list, sampling settings and effective output limit. `Engine.add_request` tokenizes once and clamps the generation budget to the remaining sequence capacity. With zero remaining tokens the returned object is already finished and never enters the queue.

[![The three states and the prefill and decode work within running](../diagrams/10-state.svg)](../diagrams/archify/10-state.svg)

*Prefill and decode are work phases. The enum has just WAITING, RUNNING and FINISHED.*

[Scheduler.schedule](../../mini_infer/scheduler/scheduler.py) selects existing work, then inspects the head of a first-in, first-out queue. It stops at the running limit or when the next request cannot fit. With a paged pool the reservation is conservative. A three-token prompt requesting five outputs consumes eight budget units, even though a final output might never become an input. This bounds admission before physical allocation. It can also strand capacity behind one large waiting request.

## One step can contain several forwards

[![One logical decision can become two model calls or one mixed call](../diagrams/11-batches.svg)](../diagrams/archify/11-batches.svg)

*The mixed row previews chapter 9. First trace the separate calls.*

A [ScheduleBatch](../../mini_infer/scheduler/schedule_batch.py) contains lists of requests. A [ForwardBatch](../../mini_infer/forward_batch.py) holds device inputs, positions, a mask or attention context, and references back to the requests. The [runner](../../mini_infer/model_runner.py) bridges the two. In grouped mode it partitions by past length and query length. Three decoding histories of lengths 5, 8 and 9 become three tiny calls, each with input shape `[1,1]`. Each call launches the layer stack again. Even a full queue may give the GPU very little parallel work per launch.

When the model returns, sampling runs with each request’s parameters. The CPU receives sampled IDs and appends them. Length or EOS can mark the request finished. The engine removes finished entries, releases caches and returns just the newly finished objects. Keep the original request handles to reconstruct submission order.

## Check the boundary

In an initialized engine try this loop with [SamplingParams](../../mini_infer/sampling.py).

```python
r = engine.add_request(
    "Hello", SamplingParams(temperature=0, max_new_tokens=3, ignore_eos=True)
)
while engine.has_pending_requests():
    finished = engine.step()
    print(r.status.name, len(r.output_ids), len(finished))
```

With ordinary prefill and room for three outputs, expect output counts 1, 2, 3 and completion counts 0, 0, 1. [The engine tests](../../tests/test_engine.py) also cover early stop. The [fresh refill comparison](../benchmarks/results.md) uses the same scheduler in both modes. Wave submission withholds the next group until all active work drains. With grouped decode, refill alone barely changed throughput. Look at call counts to see why.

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

## Read the experiment · Where did the time go?

[![Four measured combinations of admission policy and decode layout](../diagrams/m4-refill.svg)](../diagrams/archify/m4-refill.svg)

*New CUDA FP32 runs. Read the first two rows together and then the last two. Only compare one change at a time.*

On the [grouped workload](../../benchmarks/results/validation/grouped.json), both policies issued 216 decode calls. The mean time to first token improved from 731 to 499 ms and output throughput barely moved. The same amount of work finished at almost the same time, but some requests got their first result earlier. With [padding](../../benchmarks/results/validation/padded.json), refill cut decode calls from 110 to 79. That time the scheduler also enabled a different execution shape. Timing alone cannot tell these stories apart.

## What you should remember

Concurrency in the scheduler helps only if the runner can combine the selected work efficiently. The next problem is storing unequal histories without forcing equal lengths.

[Contents](README.md) · [Next → 04 paged kv cache](04-paged-kv-cache.md)
