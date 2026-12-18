# 06 · When does a bigger batch help?

You have enough memory for four requests. If you wait until all four arrive, will everyone get an answer sooner? We need two clocks. One measures how fast the worker produces answers in aggregate. The other starts when a particular person submits a request.

We will build a fixed batch, work out exactly how many useful rows it produces, and then check what the recorded measurements support.

## What the rows share

Take one linear projection. For one position with four features, multiply a [1,4] row by a [4,3] matrix and get three features. Stack four requests and the same matrix now multiplies a [4,4] input. Each weight can contribute to four rows. The arithmetic still contains four times as many dot products. The chance to reuse weights and keep more execution units busy is why elapsed time can grow by less than four.

For prompts of length T, the layer sees [B,T,d]. A projection can treat the first two dimensions as B × T independent rows. Attention has a different job. A score for request A must never include a key from B. Its ordinary score layout is [B,H,T,T]. Accidentally flattening B and T into one long conversation would create cross-request connections.

```python
import torch
from examples.trace_request import tiny_engine

net = tiny_engine().model
ids = torch.tensor([[5, 8, 3], [6, 7, 9]])
with torch.inference_mode():
    before = net(ids)
    ids[1] = torch.tensor([3, 2, 1])
    after = net(ids)
    alone = net(ids[:1])
torch.testing.assert_close(before[0], after[0])
torch.testing.assert_close(before[:1], alone, rtol=1e-4, atol=1e-5)
assert not torch.allclose(before[1], after[1])
```

The first check perturbs the neighbor without changing batch shape. The second also changes the shape seen by the matrix multiply. They help distinguish leakage from small rounding differences associated with a different execution path.

## Build the rectangle

Read [Engine.generate_batch](../../../mini_infer/engine.py) from its input checks. It tokenizes with padding disabled. The set of tokenized lengths must contain one length for a nonempty batch. A four-token prompt and a seven-token prompt fail even if their text strings contain the same number of characters. Inventing three zero IDs changes the first prompt unless we also design a validity mask and position rules.

This method clamps a common output budget against the smaller of the engine and model context limits. It allocates one output list and one finished flag per row. At each iteration it samples a **whole vector**. The inner loop skips previously finished rows when recording outputs. A newly generated EOS still counts in that iteration. The outer loop stops when all flags are set or the budget is exhausted. The rectangular computation can therefore include positions that will never be returned.

![Four useful steps for A, one for B and two for C on two lanes](../../diagrams/09-wave.svg)

*F06.1 · In the upper schedule a row stays unavailable until the entire wave ends. The lower schedule will require a different engine interface. Each column here is an idealized step.*

## Count idle places before timing anything

Give A and B equal-length prompts, but let A produce four outputs and B one. C is already waiting for two outputs. Include prefill as the first step of each request. During the first wave the callback should see counts [2,1,1,1]. The next wave reports [1,1]. Seven useful outputs occupy twelve possible row-steps on a two-lane system.

```python
def counts(lengths):
    return [sum(n > tick for n in lengths) for tick in range(max(lengths))]

wave = counts([4, 1]) + counts([2])
assert wave == [2, 1, 1, 1, 1, 1]
print(sum(wave), 2 * len(wave))
assert sum(counts([4, 2]) + counts([1])) == sum(wave)
```

Try grouping A with C. The toy job now takes five ticks. We have changed who waits. In the original order B finished computing after the first tick, but a caller of the synchronous batch method still waits for A before the list returns. The callback exposes counts, not a streaming API. Mixing up those two boundaries produces optimistic latency reports.

## Read the baseline with both clocks

The [M2 static sweep](../../benchmarks/results.md) uses 512-token prompts, 128 generated tokens, contiguous KV, Qwen3-0.6B in BF16 on the RTX 4070 Ti SUPER. Medians follow two warmups and five runs. We use the same cache policy throughout. This is a later measurement of the static interface and does not measure the original uncached M1 implementation.

| Batch | Output tokens/s | First token in ms | Later interval in ms |
|---:|---:|---:|---:|
| [1](../../../benchmarks/results/m2/cuda-bf16-b1-p512-o128.json) | 99.39 | 17.13 | 10.01 |
| [4](../../../benchmarks/results/m2/cuda-bf16-b4-p512-o128.json) | 384.13 | 62.39 | 10.00 |
| [16](../../../benchmarks/results/m2/cuda-bf16-b16-p512-o128.json) | 776.92 | 297.30 | 18.41 |

At sixteen requests the worker produces about 7.8 times the aggregate output of one request. The first callback takes over seventeen times as long. Dividing 776.92 by sixteen gives about 48.6 tokens/s per row over the whole run. Taking the reciprocal of 18.41 ms gives about 54.3 later tokens/s per row. Prefill and other work are included only in the first calculation. These are different workloads with more total output at larger B. The historical summaries lack matching ID arrays.

## What would you report?

Run `uv run --frozen pytest -q tests/test_engine.py -k static`. If each toy wave tick costs 10 ms, what output rate should be reported? How would the answer change if you counted every sampled row?

<details>
<summary>Worked answer</summary>

Seven useful tokens over 60 ms give 116.7 tokens/s. Counting eight row samples from the first wave and two from the second gives 166.7 tokens/s and includes three discarded predictions. Counting twelve available places also credits empty capacity. Inspect `generated_count` in the source.

</details>

Before changing batch membership, let us ask how much repeated work we can remove from a single row.

[Contents](../README.md) · [← 05 · Write the loop that turns scores into text](chapter-05-sampling.md) · [Next → 07 · Why a KV cache works](chapter-07-kv-cache.md)
