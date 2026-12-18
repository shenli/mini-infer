# 10 · Why does an engine need two kinds of batch?

The scheduler picked A for decode and C for prefill. A teammate proposes a direct call, `model([A, C])`. What should the model receive? A’s full prompt, its last output, or the physical location of its saved keys? What if C is halfway through a long prompt?

A scheduling decision names **work owed to requests**. An execution batch describes **one numerical invocation**. In between, the model runner chooses a legal combination and constructs its inputs. This separation lets us change the layout without teaching the scheduler how a particular attention kernel indexes memory.

## One step can contain several forwards

![One logical decision can become two model calls or one mixed call](../../diagrams/11-batches.svg)

*F10.1 · The mixed row previews Chapter 18. First trace the separate calls.*

A [ScheduleBatch](../../../mini_infer/scheduler/schedule_batch.py) contains lists of requests. A [ForwardBatch](../../../mini_infer/forward_batch.py) holds device inputs, positions, a mask or attention context, and references back to the requests. The [runner](../../../mini_infer/model_runner.py) bridges the two. In grouped mode it partitions by past length and query length. Three decoding histories of lengths 5, 8 and 9 become three tiny calls, each with input shape `[1,1]`. Each call launches the layer stack again. Even a full queue may give the GPU very little parallel work per launch.

When the model returns, sampling runs with each request’s parameters. The CPU receives sampled IDs and appends them. Length or EOS can mark the request finished. The engine removes finished entries, releases caches and returns just the newly finished objects. Keep the original request handles to reconstruct submission order.

## Read one decision from both ends

Suppose A’s prompt was [5,8,3] and it has emitted 17. C has just arrived with [9,6]. No prefixes are shared. First disable mixed execution in your mental model.

| Object | A | C |
|---|---|---|
| Long-lived request | Output [17], three computed positions | No output or computed positions |
| Scheduler decision | Decode | Newly admitted, prefill |
| New input IDs | [17] | [9,6] |
| Absolute positions | [3] | [0,1] |
| Rows needing predictions | The only row | The last row |

Why is A’s position three when its visible sequence has four IDs? The final ID is still waiting to be consumed. Position follows computed history. Using the request’s full length directly would put a one-position hole between the prompt and 17.

The [engine](../../../mini_infer/engine.py) owns this order of operations. First schedule. Attach a cache to each new request, which can reveal already computed positions. Plan any bounded pieces of prompts. Ensure capacity for the imminent writes. Execute the selected work. Finally remove and finish completed requests. If the engine planned prompt work before attaching a reusable prefix, it could charge and recompute rows it already had.

## Watch the conversion

Read [ModelRunner.run](../../../mini_infer/model_runner.py) as a dispatch table. This abridged excerpt follows the specialized decode branch.

*Source excerpt*

```python
if not requests:
    return
if mode == ForwardMode.DECODE and self.paged_backend is not None:
    batch = self._prepare_paged_decode_batch(requests)
    self._forward(batch)
    return
```

There are other choices below that return, including padded decode, packed prefill and ordinary grouping. A [ForwardBatch](../../../mini_infer/forward_batch.py) carries the mode, request references, input IDs and positions. Optional fields describe the selected execution path. A dense tensor cache can present a conventional history to the model. A paged attention context can instead supply methods for writing and attending over a pool. The [context](../../../mini_infer/attention/context.py) connects per-call layout to the backend implementation. The backend chooses how the attention calculation executes.

The [Qwen3 layer](../../../mini_infer/models/qwen3.py) knows how to compute queries and keys. It does not know who waited longest. On the return trip the runner has to preserve the correspondence between model rows and requests. If it groups by length and later assumes output order equals queue order, every tensor can have the expected shape while completions are sent to the wrong caller.

## Measure calls independently of counters

Use a PyTorch forward hook on the top-level model. Registering on every decoder layer would multiply the count by the number of layers. The following CPU program uses one shared trace and removes its hook when finished.

```python
from examples.trace_request import tiny_engine
from mini_infer.sampling import SamplingParams

e = tiny_engine()
calls = []
def observe(net, args, kwargs):
    calls.append((args[0].tolist(), kwargs["positions"].tolist()))

h = e.model.register_forward_pre_hook(observe, with_kwargs=True)
e.model_runner.reset_stats()
for i, n in enumerate([4, 1, 2, 1]):
    e.add_request(str(i), SamplingParams(temperature=0, ignore_eos=True,
                                         max_new_tokens=n))
while e.has_pending_requests():
    e.step()
h.remove()
m = e.model_runner
print(calls)
assert len(calls) == m.forward_count == 4
assert m.decode_forward_count + m.prefill_forward_count - m.mixed_forward_count == 4
assert m.decode_request_count == 4
```

Inspect the first pair of input IDs and positions. Both tokens are first tokens of different requests. They can be packed side by side with two zero positions. The two positions on the second call describe different amounts of history. A packed tensor’s leading dimension alone cannot tell you how many requests contributed.

Here prefill work appears on calls 1, 2 and 4. Decode appears on 2, 3 and 4. Subtract the intersection, calls 2 and 4, when counting distinct calls. Four decoding request participations divided by three calls containing decode give a mean of 1.33. That denominator is different from four engine steps. See `_record_forward_stats` and [the lifecycle test](../../../tests/test_lifecycle.py). Resetting counters before measurement clears earlier statistics. It does not release a cache or recreate a cold model.

## Design a boundary test

A run has three ordinary prefill forwards, five ordinary decode forwards and two mixed forwards. What values should the current counters store? Would a Python hook still measure calls inside CUDA Graph replay?

<details>
<summary>Worked answer</summary>

Ten total, five containing prefill, seven containing decode and two mixed. A hook observes Python execution. A recorded GPU graph can replay without re-entering the Python model, so use runner counters and device traces for that path.

</details>

For a longer trace run `uv run --frozen python -m examples.trace_request`. Notice that some lists of slot numbers grow before any computed length changes. The next chapter explains why the engine needs both.

[Contents](../README.md) · [← 09 · When can the next request start?](chapter-09-continuous-batching.md) · [Next → 11 · A logical position needs a physical address](../part-04-memory-and-attention/chapter-11-paged-kv.md)
