# 22 · Five steps from a shared prompt to an empty pool

Pause the program just before the first model call you observe. The two requests start at logical position two. One supplies a single input, the other supplies three. Neither owns the same physical rows as its neighbor. Can you reconstruct how the engine got here?

This time we will follow a **recorded CPU execution**. The numbers in this chapter come from [examples.trace_request](../../../examples/trace_request.py), including the slot order. The model has random weights and a 64-entry vocabulary. Its repeated predictions make poor prose but excellent test data. A generated ID of 18 and a prompt token of 18 are two separate occurrences.

## Set the breakpoint after reservation

![Request lifetime from admission through partial prompt execution, completion and eviction](../../diagrams/28-lifecycle.svg)

*F22.1 · Start at the upper left. Follow the arrows back across the second row as B finishes its prompt on the CPU. Graph eligibility is considered separately below.*

The [tiny engine](../../../examples/trace_request.py) uses two layers, a 32-slot pool, two active places and a step budget of four. The tokenizer splits strings of integers. The scheduler and model runner are the actual implementations. The packed and paged reference backends run on CPU. A forward pre-hook observes inputs **after reservation** and **before any layer writes them**.

Two setup steps happen before the hook is installed.

1. A seed request consumes [10,11], produces one answer and completes. Its first two IDs now occupy tree slots [0,1]. Its last prediction is absent from the tree.
2. A enters with [1,2], uses slots [2,3] and emits 2. That second occurrence of 2 has no KV yet. A has one of its four outputs.

B arrives with [10,11,14,15,16,17,18] and requests four outputs. [Admission](../../../mini_infer/scheduler/scheduler.py) accounts for eleven positions. [The manager](../../../mini_infer/kv_cache/manager.py) matches and pins the first two token IDs. The engine sets B’s prompt cursor to two. Step numbers below begin **after** those setup calls.

## Lab 11 · Reconstruct the run from the inside

Run `uv run --frozen python -m examples.trace_request`. [This executable example](../../../examples/trace_request.py) substitutes a two-layer model and a tokenizer that reads integer IDs. A forward hook displays the model inputs after reservation and before execution. It does no timing. With a fresh free stack the initial shared prefix lands in slots 0 and 1. Only the logical order matters.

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

## Reconstruct the next input

![The five measured CPU steps with per-request work and free versus retained capacity](../../diagrams/course/f22.2.svg)

*F22.2 · A has one output before step 1. The first two columns contain prompt work for B. Count emitted tokens separately from rows projected.*

After the first mixed call A’s new input 2 has been written at slot 4 and produces another 2. B advances its cursor to five. At this point B has used its borrowed rows twice in our reasoning, once as a protected prefix and again as visible history. They still occupy only two physical slots.

Write out the remaining calls before looking at the program’s output. Brackets in the last column name **newly reserved** destinations, in input order.

| Step | IDs sent | Positions | New slots | Completion |
|---|---|---|---|---|
| 1 | [2,14,15,16] | [2,2,3,4] | [4,5,6,7] | None |
| 2 | [2,17,18] | [3,5,6] | [8,9,10] | None |
| 3 | [2], [18] | [4], [7] | [11,12] | A |
| 4 | [18] | [8] | [13] | None |
| 5 | [18] | [9] | [14] | B |

At step two the packed query offsets are [0,1,3]. The KV offsets are [0,4,11]. The head selects [0,2]. Both tasks can sample because B’s new span reaches its prompt end. Its first output is 18. B’s full map is now [0,1,5,6,7,9,10]. The last input ID and the first predicted ID happen to be equal. Counting occurrences by distinct token ID would undercount the history.

At step three [the runner](../../../mini_infer/model_runner.py) switches from a single flat row to two rows with one input each. There is no prompt work left. The new B input is the 18 emitted at step two. It occupies slot 12, while the earlier 18 at the end of the prompt stays in slot 10. A completes its fourth output. Its two prompt positions plus three consumed outputs occupy five tree slots. This explains the jump from two retained to seven.

At steps four and five, append 13 and 14 to B’s slot list. B now has seven prompt positions and three consumed predictions, ten in all. Its last output was never an input. Eight private slots transfer to the tree. B’s two earlier borrowed slots are already included in its ten. Count 17 free + 5 for A + 10 for B = 32. A reference count can fall to zero while data stays cached.

## Where to inspect a wrong answer

Start at [Engine.step](../../../mini_infer/engine.py). It returns newly finished requests. Step one returns an empty list, yet A’s output changed. A caller that needs incremental text should inspect the request handles and their output lengths. The [forward task](../../../mini_infer/forward_batch.py) defines which range to consume. The [attention context](../../../mini_infer/attention/context.py) determines where each layer writes. The manager closes request mappings after the scheduler removes completed entries. The trace asks for 32 free positions only after both readers are gone.

If this were a CUDA setup with only size two configured and compatible FlashInfer decode, step three would be the sole graph candidate. The first two steps are mixed. The last two have size one. A Python pre-hook cannot establish actual graph replay. Use the counters in Chapter 20 and a GPU test for that. There were **zero CUDA replays** in this CPU run.

## Change one piece of the experiment

Run `uv run --frozen pytest -q tests/test_lifecycle.py`. [The test](../../../tests/test_lifecycle.py) adds an independent reference comparison. In a scratch copy of the trace, change the work budget to three. Which IDs would appear in the first observed call? Would B still sample on the second? Avoid assuming the original five-step loop will remain sufficient.

<details>
<summary>Worked answer</summary>

A charges one, leaving two for B. The first input becomes [2,14,15]. B moves from two to four, then to six. It still lacks position six after the second call, so its first prediction must wait. Let the loop run until no work remains, then check both final histories and the memory ledger again.

</details>

The hook copies tensors into Python to make their contents visible. Timing that version of the engine would also time the act of observing it. How do we turn a useful trace into a fair performance experiment?

[Contents](../README.md) · [← 21 · Why did paged KV lose to a contiguous cache?](../part-05-scheduling-and-gpu/chapter-21-batched-writes.md) · [Next → 23 · What would convince you an optimization worked?](chapter-23-measurement.md)
