# 24 · What breaks when a worker becomes a service?

One worker is busy generating an answer. A second worker is idle. The next request has a 4,096-token prefix already present on the busy worker. Which worker should receive it?

The fastest queue might require the most computation. The best cache hit might come with the longest wait. A third option is to move the saved rows. This final design problem ties together the units we have used throughout the book. Put **waiting time, compute time and transfer time** on the same clock before deciding.

## Price a remote hit

At 112 KiB per computed position in BF16, a 4,096-token history occupies 448 MiB. At an illustrative sustained payload bandwidth of 20 GiB/s the transfer alone takes at least 21.875 ms. The receiver needs space and a mapping for every layer. Additional copies, coordination and restoring layout can make it slower. If we retain one prompt position for scoring, a particular transfer could be slightly smaller. This capacity example assumes a context larger than the local default.

Suppose the busy worker can start the remaining work in 60 ms. The idle worker could recompute the prefix in 35 ms. Transfer adds 8 ms of preparation to that hypothetical bandwidth floor. Ignoring common suffix costs and contention, local reuse loses to recomputation, and transfer at the assumed rate could win by about 5 ms. Halve the bandwidth and the answer changes. These are **design estimates**, independent of our recorded GPU benchmarks.

![A client reaches a router and two workers with separate KV ownership and a possible transfer](../../diagrams/course/f24.1.svg)

*F24.1 · Each worker has its own pool. The router and the transfer along the dashed arrow are hypothetical. mini-infer implements one worker, and its slot numbers are local to that worker.*

Our [engine](../../../mini_infer/engine.py) is synchronous, single-device and designed around dense Qwen3. One process chooses work, prepares inputs and updates requests. The [compatibility table](../../limitations.md) lists the actual constraints. The designs below are reading directions and thought experiments. The linked source revisions were inspected on December 18, 2026. No cross-engine benchmark was run.

## Read four implementations with one question each

### What identifies a reusable prefix?

In vLLM at `b689245`, open [hash_block_tokens](https://github.com/vllm-project/vllm/blob/b689245e237033f4e6a6d0798e45b7533ec36996/vllm/v1/core/kv_cache_utils.py). Identify the parent hash, current block’s token IDs and extra keys. The parent encodes the history before this block. Identical block contents reached through different prefixes should not alias just because the most recent tokens match. Follow [the scheduler](https://github.com/vllm-project/vllm/blob/b689245e237033f4e6a6d0798e45b7533ec36996/vllm/v1/core/sched/scheduler.py) to its KV manager and find where it asks for slots for a request. Compare the [prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/) with Chapter 15.

In SGLang at `99092dd`, start with [the scheduler](https://github.com/sgl-project/sglang/blob/99092dd9cb88c3b6bb8dc288ea2e31ce6e0ee6d3/python/sglang/srt/managers/scheduler.py) and then read [the radix implementation](https://github.com/sgl-project/sglang/blob/99092dd9cb88c3b6bb8dc288ea2e31ce6e0ee6d3/python/sglang/srt/mem_cache/radix_cache.py). Locate the key type, prefix match and eviction interfaces. Draw two branches sharing a partial edge as in Chapter 15. The two projects have more cache variants than these particular entry points. A named implementation demonstrates a design without implying that every configuration selects it.

For a simple unshared history of 33 tokens, a page size of sixteen takes three blocks and leaves fifteen tail positions unused. A page size of one needs 33 indices and no tail slack. A policy reusing only full fixed-size blocks could reuse 32 positions of the 33. Page width affects metadata, allocation granularity, kernel interfaces and the usefulness of partial hits together. Changing one field on our engine would be insufficient.

### When the next token will not fit, who gives up memory?

Open Nano-vLLM’s [scheduler](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) at `bb823b3`. Follow `can_append` into the preemption branch. The selected sequence is marked waiting, its blocks are deallocated and it is put back for prefill. This can make room for useful work now while increasing later recomputation. Compare with mini-infer’s conservative FIFO admission. Evicting an unused prefix is different from suspending a live request whose future progress depended on its state.

In its [model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py), find the first captured size at least as large as the active batch. For three active rows and available sizes [1,2,4,8], it can use four. Inspect how the code fills the slot mapping with −1, clears context lengths, copies live rows and slices outputs back to the real batch. Those operations rely on downstream handling of inactive rows. In our implementation the same three requests miss the exact-size dispatch. Copying a sentinel into an ordinary PyTorch scatter is unsafe without an explicit validity rule.

### Where does an HTTP request become engine work?

In Mini-SGLang at `9a91cfa`, follow [the launcher](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/launch.py) from the API entry through scheduler processes, tokenizer workers and the detokenizer. Inspect the ZMQ addresses passed to the workers. Then open [the scheduler](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py) and find its engine, table manager, cache manager and `overlap_loop`. The scheduler calls the execution engine inside the worker. A diagram with a separate OS process for every Python class would misrepresent the program.

The overlap loop arranges current execution and processing of previous results so host work can occur while the device is busy. Read its stream dependency before assuming the work is independent. More generally, preparing the next batch during GPU execution requires a rule for a request whose last prediction could still be EOS. The scheduler must also protect buffers until outstanding consumers finish. Chapter 18’s mixed batch combines work *within* a forward. Overlap changes when host and device activities occur.

## Which dimension should we split?

| Choice | Unit placed on different devices | New obligation |
|---|---|---|
| Data parallelism | Replicas handling different requests | Route load and preserve useful affinity |
| Tensor parallelism | Pieces of one layer’s matrices | Communicate partial results at layer boundaries |
| Pipeline parallelism | Different groups of layers | Send activations and keep stages occupied |
| Expert parallelism | Experts in a mixture-of-experts network | Route tokens to experts and balance their load |
| Prefill/decode separation | Different phases of one request | Transfer compatible KV and ownership safely |

[DistServe](https://arxiv.org/abs/2401.09670) and [Splitwise](https://arxiv.org/abs/2311.18677) study the last option. Our opening calculation is the first sanity check for such a proposal. A service also needs queue limits, cancellation, retries, tracing and an agreed latency objective. Optimizing total tokens/s while many requests miss their deadline can make the service less useful.

## A small routing experiment

Run this standalone arithmetic model. Times are milliseconds. The first two choices include their respective waiting or recomputation cost. Every choice omits the same final suffix.

```python
def choose(rate):
    move = 8 + 1000 * (448 / 1024) / rate
    costs = {"wait": 60, "recompute": 35, "transfer": move}
    return min(costs, key=costs.get)

assert choose(20) == "transfer"
assert choose(10) == "recompute"
print((448 / 1024) / 0.027)
```

The crossover is about 16.2 GiB/s. Replace bandwidth with a distribution and let the source worker’s wait vary. A production policy would need fresh queue and cache information, a way to validate the matched prefix and a fallback if the rows disappear between routing and admission.

## Design the next experiment

Pick one idea outside the current implementation. Quantized KV reduces representation size but needs scales and error checks. Speculative decoding proposes several tokens and verifies them, so rejected positions require a rollback rule. Structured outputs restrict which IDs are legal at each step, introducing per-request grammar state. Compilation with `torch.compile` can change operator execution and shape specialization. For each, specify the baseline, state that must survive between turns, and a counterexample that would reveal a silent error.

<details>
<summary>One possible design for speculative execution</summary>

Hold the prefix and proposed IDs fixed. Have the target reject the second of three proposals. Compare the accepted prefix and next target logits against an ordinary sequential run. Verify that later queries cannot read rejected rows and that abandoned reservations return to the correct owner. Count accepted outputs separately from proposed or verified positions. Time proposal, verification and cleanup inside the same boundary.

</details>

For another guided source reading, try Aleksa Gordić’s [Inside vLLM](https://www.aleksagordic.com/blog/vllm), which follows an earlier implementation. Start a fresh diagram from that revision. Label one request, one scheduler decision, one model invocation and one physical KV allocation. If you can say when each is created, what changes after a token and who can destroy it, you have a way to read an unfamiliar engine without learning every class name first.

[Contents](../README.md) · [← 23 · What would convince you an optimization worked?](chapter-23-measurement.md) · [Exercises](../exercises.md)
