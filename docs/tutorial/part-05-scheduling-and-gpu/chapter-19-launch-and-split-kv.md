# 19 · Is the GPU waiting for work or short of parallel work?

A timeline shows poor GPU utilization during decode. Should you capture a CUDA Graph, or split the attention history so more thread blocks can work on it? These are responses to different observations. One addresses gaps **between** operations. The other can expose more work **inside** an operation.

Keep the timing boundary from Chapter 02 and the three attention layouts from Chapter 13 in mind. We will design two small experiments. One makes a hypothesis about launches. The other checks the mathematics of splitting a history independently of any GPU.

## Start with a falsifiable diagnosis

Imagine running one decode step in eager PyTorch. Python reaches a normalization, a projection and a rotation. Each operation dispatches as the program reaches it. The host can submit a later kernel while an earlier kernel is running. When the earlier work finishes before the host submits the next operation, a gap can appear. If the device is busy throughout, attributing all Python time to additional latency would double-count overlap.

![A host issues kernels one by one or submits a recorded graph for execution](../../diagrams/22-replay.svg)

*F19.1 · The device still performs the calculations on the lower path. Ask when the next operation becomes ready.*

In a timeline trace, first look for idle intervals on the stream the answer depends on. Check for a corresponding host wait, data dependency or explicit synchronization. Repeated gaps between short kernels are a reason to test replay. Now suppose one long attention kernel fills the interval, but only a few blocks are available to occupy the device. Reducing host submission time may save very little. The next experiment asks whether that kernel has more independent work to offer.

A useful control is the [small network](../../../examples/cuda_graph.py). The [B=8 log](../../../benchmarks/results/m10/microbench-b8.txt) reports 0.0749 ms eager and 0.0276 ms replay, five repeats of 1,000 iterations with execution order alternated. This width-256 network has no request scheduler, no growing KV history and no attention planner. Its 2.71× ratio describes the recorded program only. Use `make CUDA=1 run ARGS="python -m examples.cuda_graph --batch-size 8 --iterations 1000 --repeats 5"` on NVIDIA Linux. Inspect the synchronizations outside the inner loop. Do not use CPU clock time around an unsynchronized GPU call.

## Divide a single query across its history

Suppose there is just one query per head, but it attends to 8,192 keys. A design assigning one work unit to the entire history has few independent units at small batch sizes. Splitting the key range into eight segments of 1,024 permits independent partial calculations for that query. We must then combine their answers. The difficult operation is softmax. A key’s weight depends on every other visible score.

Take three scores [0, ln 2, ln 4] and values [2,8,6]. Split after the second position. The first partition’s answer is (2 + 16)/3 = 6. The second is also 6. A naive mean appears to work. Now change the last value to 10. The unweighted mean becomes 8. The full answer is (2 + 16 + 40)/7 = **58/7**. A test with identical local answers would have concealed the bug.

![Two partitions use different local maxima before rescaling into a common denominator](../../diagrams/course/f19.2.svg)

*F19.2 · Read the local sums before the merge. The left partition uses a smaller maximum, so its sums must be halved before combining.*

## Derive a stable merge

For each partition j, retain three quantities. Let mⱼ be the largest score in the partition. Subtract it before exponentiation so the largest exponential is one. Let zⱼ be the sum of these shifted exponentials. Let uⱼ be the sum of shifted exponentials times their value vectors. Only the last quantity is a vector.

```text
m = max(m₁, m₂, …)
aⱼ = exp(mⱼ − m)
answer = sum(aⱼ × uⱼ) / sum(aⱼ × zⱼ)
```

Why does the factor work? Multiply exp(score − mⱼ) by exp(mⱼ − m). The exponents add to score − m. Every contribution is now on exactly the same scale. For the left partition z is 1.5 and u is 9. On the right they are 1 and 10. The common maximum is ln 4. Left contributions become 0.75 and 4.5, right contributions stay unchanged. Dividing 14.5 by 1.75 recovers 58/7.

```python
import torch

scores = torch.tensor([1., 2., 4.], dtype=torch.float64).log() + 1000
values = torch.tensor([2., 8., 10.], dtype=torch.float64)
def part(s, v):
    high = s.max()
    w = (s - high).exp()
    return high, w.sum(), w @ v

for cut in (1, 2):
    pieces = [part(scores[:cut], values[:cut]), part(scores[cut:], values[cut:])]
    high = max(m for m, z, u in pieces)
    scale = [(m - high).exp() for m, z, u in pieces]
    num = sum(w * p[2] for w, p in zip(scale, pieces))
    den = sum(w * p[1] for w, p in zip(scale, pieces))
    torch.testing.assert_close(num / den, scores.softmax(0) @ values)
    print(cut, (num / den).item())
```

Adding 1,000 makes a direct exponential overflow. It cancels out of every shifted score. Try changing the cut and value vector. The code assumes nonempty partitions with at least one finite score each. An all-masked tile needs explicit treatment because subtracting negative infinity from itself gives an invalid result.

## What the engine delegates

Split-KV adds partial outputs, temporary storage and a reduction. For a short history or a large number of independent queries that cost can outweigh the extra parallelism. Tiling can reduce intermediate traffic even without assigning separate partitions to parallel workers. Paging is an addressing choice. Tensor parallelism distributes model operations across devices. None of these follows automatically from using a CUDA Graph.

Read [FlashInferAttentionBackend.prepare](../../../mini_infer/attention/flashinfer_backend.py) beside the [0.7.7 decode wrapper](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/decode.py). The adapter passes offsets, indices, last-page lengths, head geometry, page size and dtypes to `plan`. With graph support enabled it checks exact batch size and metadata capacity first. Each layer later calls `run` with the query and the layer’s pool views. A new history changes the planning inputs. The library owns the work partition and launch decisions. The saved throughput records do not reveal the number of splits taken by an individual invocation.

## Which measurement would distinguish the hypotheses?

You double context length at fixed batch size. Step latency doubles and the replay benefit shrinks as a percentage. Does this prove that the kernel uses Split-KV?

<details>
<summary>Worked answer</summary>

No. A constant dispatch saving looks smaller when historical reads take longer. To identify the chosen implementation inspect the actual backend plan or a kernel trace. Compare a controlled partition policy only if the library version exposes one, and verify results against fixed queries and values.

</details>

There is still a puzzle. If every history can change the plan, what exactly can we record once and replay?

[Contents](../README.md) · [← 18 · Which rows in a mixed batch should produce tokens?](chapter-18-mixed-batching.md) · [Next → 20 · What can a CUDA Graph replay when every request changes?](chapter-20-cuda-graphs.md)
