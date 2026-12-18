# Exercises and worked answers

Run the examples from the repository root after [setup](../quickstart.md). Use the last column to jump to a problem. Try it on paper before opening the solution. The middle column gives a hint. Optional GPU checks are identified in the chapters.

| Chapter | Hint | Problem and solution |
|---|---|---|
| [00](part-01-foundations/chapter-00-tokens.md) | Count inputs separately from emitted IDs | [Try a different stopping rule](part-01-foundations/chapter-00-tokens.md#try-a-different-stopping-rule) |
| [01](part-01-foundations/chapter-01-tensors.md) | Compute the storage offset | [Can you detect a wrong transpose?](part-01-foundations/chapter-01-tensors.md#can-you-detect-a-wrong-transpose) |
| [02](part-01-foundations/chapter-02-gpu.md) | Match result locations | [Diagnose the copy](part-01-foundations/chapter-02-gpu.md#diagnose-the-copy) |
| [03](part-01-foundations/chapter-03-qwen3.md) | Multiply by head width | [Remove a head on paper](part-01-foundations/chapter-03-qwen3.md#remove-a-head-on-paper) |
| [04](part-01-foundations/chapter-04-weights.md) | Bound the runner-up too | [Check a real model](part-01-foundations/chapter-04-weights.md#check-a-real-model) |
| [05](part-02-basic-engine/chapter-05-sampling.md) | Check cumulative mass before the candidate | [Break the sampler on paper](part-02-basic-engine/chapter-05-sampling.md#break-the-sampler-on-paper) |
| [06](part-02-basic-engine/chapter-06-static-batching.md) | Count useful outputs | [What would you report?](part-02-basic-engine/chapter-06-static-batching.md#what-would-you-report) |
| [07](part-02-basic-engine/chapter-07-kv-cache.md) | Change only the chunk boundaries | [Take the design apart](part-02-basic-engine/chapter-07-kv-cache.md#take-the-design-apart) |
| [08](part-02-basic-engine/chapter-08-kv-budgets.md) | Price a single row in MiB | [Set a limit](part-02-basic-engine/chapter-08-kv-budgets.md#set-a-limit) |
| [09](part-03-serving/chapter-09-continuous-batching.md) | Imagine a steady supply of short jobs | [Who waits if priorities change?](part-03-serving/chapter-09-continuous-batching.md#who-waits-if-priorities-change) |
| [10](part-03-serving/chapter-10-model-runner.md) | Subtract the overlap once | [Design a boundary test](part-03-serving/chapter-10-model-runner.md#design-a-boundary-test) |
| [11](part-04-memory-and-attention/chapter-11-paged-kv.md) | Look at the stack order | [Test the invariant](part-04-memory-and-attention/chapter-11-paged-kv.md#test-the-invariant) |
| [12](part-04-memory-and-attention/chapter-12-variable-length.md) | Keep the mask shape fixed | [Reorder only one tensor](part-04-memory-and-attention/chapter-12-variable-length.md#reorder-only-one-tensor) |
| [13](part-04-memory-and-attention/chapter-13-native-attention.md) | Think about a simultaneous permutation | [Reverse a request without changing its length](part-04-memory-and-attention/chapter-13-native-attention.md#reverse-a-request-without-changing-its-length) |
| [14](part-04-memory-and-attention/chapter-14-packed-prefill.md) | Compare query and key ends | [Find the wrong unit](part-04-memory-and-attention/chapter-14-packed-prefill.md#find-the-wrong-unit) |
| [15](part-04-memory-and-attention/chapter-15-radix-prefix.md) | Include every earlier token | [Test a suspicious hit](part-04-memory-and-attention/chapter-15-radix-prefix.md#test-a-suspicious-hit) |
| [16](part-04-memory-and-attention/chapter-16-ownership.md) | Count physical rows once | [Reconcile a quiet engine](part-04-memory-and-attention/chapter-16-ownership.md#reconcile-a-quiet-engine) |
| [17](part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md) | Subtract decode work first | [What if the budget shrinks?](part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md#what-if-the-budget-shrinks) |
| [18](part-05-scheduling-and-gpu/chapter-18-mixed-batching.md) | Find a step with two kinds of work | [When would mixing do nothing?](part-05-scheduling-and-gpu/chapter-18-mixed-batching.md#when-would-mixing-do-nothing) |
| [19](part-05-scheduling-and-gpu/chapter-19-launch-and-split-kv.md) | Distinguish busy and idle time | [Which measurement would distinguish the hypotheses?](part-05-scheduling-and-gpu/chapter-19-launch-and-split-kv.md#which-measurement-would-distinguish-the-hypotheses) |
| [20](part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) | Separate setup from repeated savings | [Check the model, then change the workload](part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md#check-the-model-then-change-the-workload) |
| [21](part-05-scheduling-and-gpu/chapter-21-batched-writes.md) | Set B to one in both call counts | [Change the batch size](part-05-scheduling-and-gpu/chapter-21-batched-writes.md#change-the-batch-size) |
| [22](part-06-synthesis/chapter-22-request-lifecycle.md) | Start B at position two | [Change one piece of the experiment](part-06-synthesis/chapter-22-request-lifecycle.md#change-one-piece-of-the-experiment) |
| [23](part-06-synthesis/chapter-23-measurement.md) | Check the denominator and IDs | [Audit a headline](part-06-synthesis/chapter-23-measurement.md#audit-a-headline) |
| [24](part-06-synthesis/chapter-24-production.md) | Track rejected speculative rows | [Design the next experiment](part-06-synthesis/chapter-24-production.md#design-the-next-experiment) |

## Original lab numbers

- [Lab 00 · Find the copy](part-01-foundations/chapter-01-tensors.md#lab-00--find-the-copy) → [01 · When two arrays have the same shape and different answers](part-01-foundations/chapter-01-tensors.md)
- [Lab 01 · Compute attention with a pencil](part-01-foundations/chapter-03-qwen3.md#lab-01--compute-attention-with-a-pencil) → [03 · How does Qwen3 turn a token into scores?](part-01-foundations/chapter-03-qwen3.md)
- [Lab 02 · Count work before timing it](part-02-basic-engine/chapter-07-kv-cache.md#lab-02--count-work-before-timing-it) → [07 · Why a KV cache works](part-02-basic-engine/chapter-07-kv-cache.md)
- [Lab 03 · Be the scheduler](part-03-serving/chapter-09-continuous-batching.md#lab-03--be-the-scheduler) → [09 · When can the next request start?](part-03-serving/chapter-09-continuous-batching.md)
- [Lab 04 · Catch a stale read](part-04-memory-and-attention/chapter-11-paged-kv.md#lab-04--catch-a-stale-read) → [11 · A logical position needs a physical address](part-04-memory-and-attention/chapter-11-paged-kv.md)
- [Lab 05 · Corrupt one offset without changing a shape](part-04-memory-and-attention/chapter-13-native-attention.md#lab-05--corrupt-one-offset-without-changing-a-shape) → [13 · Can attention read scattered keys directly?](part-04-memory-and-attention/chapter-13-native-attention.md)
- [Lab 06 · Verify isolation with a counterexample](part-04-memory-and-attention/chapter-14-packed-prefill.md#lab-06--verify-isolation-with-a-counterexample) → [14 · Pack work without joining conversations](part-04-memory-and-attention/chapter-14-packed-prefill.md)
- [Lab 07 · Make a split while a reader is active](part-04-memory-and-attention/chapter-16-ownership.md#lab-07--make-a-split-while-a-reader-is-active) → [16 · Who can give a slot back?](part-04-memory-and-attention/chapter-16-ownership.md)
- [Lab 08 · Change one budget, predict two clocks](part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md#lab-08--change-one-budget-predict-two-clocks) → [17 · How much prompt work fits between two words?](part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md)
- [Lab 09 · A one-token task is ambiguous](part-05-scheduling-and-gpu/chapter-18-mixed-batching.md#lab-09--a-one-token-task-is-ambiguous) → [18 · Which rows in a mixed batch should produce tokens?](part-05-scheduling-and-gpu/chapter-18-mixed-batching.md)
- [Lab 10 · Recover a graph hit rate from raw records](part-06-synthesis/chapter-23-measurement.md#lab-10--recover-a-graph-hit-rate-from-raw-records) → [23 · What would convince you an optimization worked?](part-06-synthesis/chapter-23-measurement.md)
- [Lab 11 · Reconstruct the run from the inside](part-06-synthesis/chapter-22-request-lifecycle.md#lab-11--reconstruct-the-run-from-the-inside) → [22 · Five steps from a shared prompt to an empty pool](part-06-synthesis/chapter-22-request-lifecycle.md)

[Contents](README.md)
