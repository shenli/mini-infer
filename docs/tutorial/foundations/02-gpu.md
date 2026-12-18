# 02 · Where do the bytes travel?

A profile says “copy”. Is a model moving from disk to the GPU? Is the CPU reading the generated text? Could the bytes be staying entirely inside the GPU?

All three are plausible. To make a useful prediction, identify **where the source is, where the destination is, and which later operation has to wait**. We will use the layout rules from Chapter 01 to follow a single row.

## Four journeys through a discrete GPU

The host CPU runs the Python interpreter and keeps ordinary objects in system RAM. A discrete graphics card has its own device memory. For example, the [RTX 4070 Ti SUPER](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/) used for the archived results has 16 GB of GDDR6X. Some accelerators use high-bandwidth memory (HBM). The distinction matters when estimating available bandwidth. A diagram with an HBM label on every GPU would misdescribe this experiment.

![Host memory and device memory separated by PCIe with on-device gather and compute](../../diagrams/course/f02.1.svg)

*F02.1 · Trace the boundary crossings. Moving a row inside device memory consumes bandwidth even when no payload crosses PCIe.*

1. The [weight loader](../../../mini_infer/models/weights.py) reads a checkpoint on the CPU and moves the model onto the selected device. A typical host-to-card transfer crosses PCIe.
2. A matrix multiplication reads resident weights and inputs through the device memory hierarchy. Those reads repeat as the model runs. Disk access need not repeat.
3. A gather can read scattered rows and write a dense result **on the same GPU**. The CPU may initiate it by dispatching one operation.
4. A Python caller requesting a GPU scalar with `.item()` needs a host answer. Even four bytes can be expensive when all earlier work on that stream must complete first.

Follow [the model runner](../../../mini_infer/model_runner.py) from Python lists of positions to tensors, then follow sampled IDs back. A list stores CPU objects. A CUDA tensor has a host description, including shape and dtype, and device storage. Asking about its shape usually needs only that description. Printing its actual values requires access to the data.

## Who reads a scattered row?

A kernel is a program executed by many GPU threads. CUDA organizes threads into blocks, scheduled on streaming multiprocessors (SMs). On these NVIDIA GPUs, groups of 32 threads called warps issue instructions together. Threads can work on different elements under the same instruction, an execution model called SIMT. If lanes take different branches, some may sit idle for part of the work.

Each thread has registers for local values. Threads in a block can cooperate using shared memory on the SM. Hardware caches can satisfy repeated reads before they reach external device memory. Keeping a partial sum in registers can save a write and a later read. Trying to keep too much per thread can reduce the number of blocks that fit or cause spills. These are engineering choices behind kernels, even when the Python interface is one line.

Suppose each key row contains 128 BF16 coordinates, two bytes apiece. An index vector says to visit rows [3,7,2]. A thread group can load an index and have neighboring lanes read successive coordinates of that row. Row 7 begins 7 × 256 = 1,792 bytes from the base. Lane 0 can read at byte 1,792, lane 1 at 1,794 and so on. Nearby accesses can be combined into fewer memory transactions, called **coalescing**. The next row can be far away without destroying locality within this row. Having each lane jump to a different random row is a very different access pattern.

```python
import torch

keys = torch.arange(8 * 128).reshape(8, 128)
indices = torch.tensor([3, 7, 2])
selected = keys.index_select(0, indices)
assert selected[:, 0].tolist() == [384, 896, 256]
print(selected.numel() * selected.element_size())
```

This CPU exercise uses int64 values so offsets are easy to see. The printed 3,072 bytes count the gathered output, excluding reads and indices. Convert keys to BF16 and predict 768 bytes. A specialized attention kernel could instead follow the indices while computing and avoid writing the gathered intermediate. It would still have to read the source rows.

## Who is waiting?

When Python evaluates `x @ w`, PyTorch dispatches an implementation based on arguments such as device and dtype. On CUDA, the host can enqueue work and continue. A stream orders commands. Later operations on that stream see earlier writes. Independent streams need explicit dependencies when sharing results.

![Illustrative CPU submissions above GPU execution with three visible gaps](../../diagrams/samples/f20.1.svg)

*F02.2 · Reuse the timing model from Chapter 20. Read the upper pair first. By time 15 the host has submitted everything, but the final result arrives at 17.*

An ordinary host timer stopped immediately after dispatch may report only submission time. To measure completion, first warm up, synchronize before starting and after the last operation, then read the wall clock. To time a device interval, place two CUDA events on a stream and wait for the second event before reading their difference. Events measure elapsed time between markers, including idle gaps on that timeline. Synchronizing every single operation can remove overlap that would exist in the program you meant to measure.

The optional [CUDA example](../../../examples/cuda_graph.py) runs a small network. Read the timing loop before running `make CUDA=1 run ARGS="python -m examples.cuda_graph"` on NVIDIA Linux. Count the host submissions you expect to disappear with replay. The example measures a different program from the language model.

## Estimate a limit before naming a bottleneck

Imagine a machine sustaining 100 trillion operations/s and a trillion bytes/s across a particular memory boundary. At one operation per byte the bandwidth ceiling allows only one trillion operations/s. At 200 operations per byte the compute ceiling wins. This simple *roofline* estimate takes the smaller of peak compute and bandwidth multiplied by operations per byte. It assumes efficient use of both resources and ignores launch latency.

For a matrix of 1,024 by 1,024 BF16 weights, one input row needs roughly two million operations and two MiB of weights. If 128 rows can reuse one transfer of those weights, the ratio rises by about 128× before counting other traffic. Prompt processing often offers many rows. One decode request offers one. Long attention histories, batch size, cache residency and kernel efficiency can move the limit. Tiny operations can leave the GPU waiting for launches even below both ceilings.

## Diagnose the copy

A program gathers eight rows on CUDA, then reads the sum as a Python number. A second version computes directly from indexed rows and returns a CUDA tensor. Why is an unsynchronized wall-clock comparison misleading?

<details>
<summary>Worked answer</summary>

The first version must finish the reduction and return data to the host. The second can return before the reduction finishes. Match the result location and synchronization boundaries first. Then count the extra gathered writes and reads. Use a device timeline to test the hypothesis about traffic. See [NVIDIA’s Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) on timing and coalescing.

</details>

We have priced a matrix multiply without saying what its rows mean. Next we follow one token through the actual network.

[Contents](../README.md) · [← 01 · When two arrays have the same shape and different answers](01-tensors.md) · [Next → 03 · How does Qwen3 turn a token into scores?](03-qwen3.md)
