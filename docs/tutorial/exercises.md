# Exercises and worked answers

Run the examples from the repository root after [setup](../quickstart.md). Use the last column to jump to a problem. Try it on paper before opening the solution. The middle column gives a hint. Optional GPU checks are identified in the chapters.

| Chapter | Hint | Problem and solution |
|---|---|---|
| [00](foundations/00-tokens.md) | Count inputs separately from emitted IDs | [Try a different stopping rule](foundations/00-tokens.md#try-a-different-stopping-rule) |
| [01](foundations/01-tensors.md) | Compute the storage offset | [Can you detect a wrong transpose?](foundations/01-tensors.md#can-you-detect-a-wrong-transpose) |
| [02](foundations/02-gpu.md) | Match result locations | [Diagnose the copy](foundations/02-gpu.md#diagnose-the-copy) |
| [03](foundations/03-qwen3.md) | Multiply by head width | [Remove a head on paper](foundations/03-qwen3.md#remove-a-head-on-paper) |
| [04](foundations/04-weights.md) | Bound the runner-up too | [Check a real model](foundations/04-weights.md#check-a-real-model) |
| [05](basic-engine/05-sampling.md) | Check cumulative mass before the candidate | [Break the sampler on paper](basic-engine/05-sampling.md#break-the-sampler-on-paper) |
| [06](basic-engine/06-static-batching.md) | Count useful outputs | [What would you report?](basic-engine/06-static-batching.md#what-would-you-report) |
| [07](basic-engine/07-kv-cache.md) | Change only the chunk boundaries | [Take the design apart](basic-engine/07-kv-cache.md#take-the-design-apart) |
| [08](basic-engine/08-kv-budgets.md) | Price a single row in MiB | [Set a limit](basic-engine/08-kv-budgets.md#set-a-limit) |
| [09](serving/09-continuous-batching.md) | Imagine a steady supply of short jobs | [Who waits if priorities change?](serving/09-continuous-batching.md#who-waits-if-priorities-change) |
| [10](serving/10-model-runner.md) | Subtract the overlap once | [Design a boundary test](serving/10-model-runner.md#design-a-boundary-test) |
| [11](memory-and-attention/11-paged-kv.md) | Look at the stack order | [Test the invariant](memory-and-attention/11-paged-kv.md#test-the-invariant) |
| [12](memory-and-attention/12-variable-length.md) | Keep the mask shape fixed | [Reorder only one tensor](memory-and-attention/12-variable-length.md#reorder-only-one-tensor) |
| [13](memory-and-attention/13-native-attention.md) | Think about a simultaneous permutation | [Reverse a request without changing its length](memory-and-attention/13-native-attention.md#reverse-a-request-without-changing-its-length) |
| [14](memory-and-attention/14-packed-prefill.md) | Compare query and key ends | [Find the wrong unit](memory-and-attention/14-packed-prefill.md#find-the-wrong-unit) |
| [15](memory-and-attention/15-radix-prefix.md) | Include every earlier token | [Test a suspicious hit](memory-and-attention/15-radix-prefix.md#test-a-suspicious-hit) |
| [16](memory-and-attention/16-ownership.md) | Count physical rows once | [Reconcile a quiet engine](memory-and-attention/16-ownership.md#reconcile-a-quiet-engine) |
| [17](scheduling-and-gpu/17-chunked-prefill.md) | Subtract decode work first | [What if the budget shrinks?](scheduling-and-gpu/17-chunked-prefill.md#what-if-the-budget-shrinks) |
| [18](scheduling-and-gpu/18-mixed-batching.md) | Find a step with two kinds of work | [When would mixing do nothing?](scheduling-and-gpu/18-mixed-batching.md#when-would-mixing-do-nothing) |
| [19](scheduling-and-gpu/19-launch-and-split-kv.md) | Distinguish busy and idle time | [Which measurement would distinguish the hypotheses?](scheduling-and-gpu/19-launch-and-split-kv.md#which-measurement-would-distinguish-the-hypotheses) |
| [20](scheduling-and-gpu/20-cuda-graphs.md) | Separate setup from repeated savings | [Check the model, then change the workload](scheduling-and-gpu/20-cuda-graphs.md#check-the-model-then-change-the-workload) |
| [21](scheduling-and-gpu/21-batched-writes.md) | Set B to one in both call counts | [Change the batch size](scheduling-and-gpu/21-batched-writes.md#change-the-batch-size) |
| [22](synthesis/22-request-lifecycle.md) | Start B at position two | [Change one piece of the experiment](synthesis/22-request-lifecycle.md#change-one-piece-of-the-experiment) |
| [23](synthesis/23-measurement.md) | Check the denominator and IDs | [Audit a headline](synthesis/23-measurement.md#audit-a-headline) |
| [24](synthesis/24-production.md) | Track rejected speculative rows | [Design the next experiment](synthesis/24-production.md#design-the-next-experiment) |

## Original lab numbers

- [Lab 00 · Find the copy](00-foundations.md#lab-00--find-the-copy) → [01 · When two arrays have the same shape and different answers](foundations/01-tensors.md)
- [Lab 01 · Compute attention with a pencil](01-model-and-generation.md#lab-01--compute-attention-with-a-pencil) → [03 · How does Qwen3 turn a token into scores?](foundations/03-qwen3.md)
- [Lab 02 · Count work before timing it](02-kv-cache.md#lab-02--count-work-before-timing-it) → [07 · Why a KV cache works](basic-engine/07-kv-cache.md)
- [Lab 03 · Be the scheduler](03-continuous-batching.md#lab-03--be-the-scheduler) → [09 · When can the next request start?](serving/09-continuous-batching.md)
- [Lab 04 · Catch a stale read](04-paged-kv-cache.md#lab-04--catch-a-stale-read) → [11 · A logical position needs a physical address](memory-and-attention/11-paged-kv.md)
- [Lab 05 · Corrupt one offset without changing a shape](05-native-paged-attention.md#lab-05--corrupt-one-offset-without-changing-a-shape) → [13 · Can attention read scattered keys directly?](memory-and-attention/13-native-attention.md)
- [Lab 06 · Verify isolation with a counterexample](06-packed-prefill.md#lab-06--verify-isolation-with-a-counterexample) → [14 · Pack work without joining conversations](memory-and-attention/14-packed-prefill.md)
- [Lab 07 · Make a split while a reader is active](07-radix-prefix-cache.md#lab-07--make-a-split-while-a-reader-is-active) → [16 · Who can give a slot back?](memory-and-attention/16-ownership.md)
- [Lab 08 · Change one budget, predict two clocks](08-chunked-prefill.md#lab-08--change-one-budget-predict-two-clocks) → [17 · How much prompt work fits between two words?](scheduling-and-gpu/17-chunked-prefill.md)
- [Lab 09 · A one-token task is ambiguous](09-mixed-batching.md#lab-09--a-one-token-task-is-ambiguous) → [18 · Which rows in a mixed batch should produce tokens?](scheduling-and-gpu/18-mixed-batching.md)
- [Lab 10 · Recover a graph hit rate from raw records](10-cuda-graph.md#lab-10--recover-a-graph-hit-rate-from-raw-records) → [23 · What would convince you an optimization worked?](synthesis/23-measurement.md)
- [Lab 11 · Reconstruct the run from the inside](11-integration-and-tradeoffs.md#lab-11--reconstruct-the-run-from-the-inside) → [22 · Five steps from a shared prompt to an empty pool](synthesis/22-request-lifecycle.md)

[Contents](README.md)
