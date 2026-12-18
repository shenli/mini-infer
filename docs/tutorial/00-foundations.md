# 00 · What moves when a model runs?

Type “The capital of France is” into the [CPU example](../../examples/generate.py). It prints a continuation. Between those two strings the engine operates on numbers. To understand why an inference server runs out of memory, first separate the numbers it keeps for all requests from the ones it keeps for just one sentence.

[![A batch of token IDs becomes hidden vectors, projected heads and vocabulary scores](../diagrams/02-layer.svg)](../diagrams/archify/02-layer.svg)

*Read the outer path first. A token enters as a lookup index and leaves as a row of candidate scores. Chapter 1 opens the middle two rows.*

## How to use this book

Each numbered lab is executable. From the repository root after installing dependencies, run `uv run --frozen python -m scripts.lab 0` for this chapter. Change the number for later chapters. Omit it to run them all. The runner reads the chapter’s Python block and prints your local result. No GPU or model download is needed for these labs. Real checkpoint examples and performance reproductions have separate requirements.

On the first pass, cover the explanation below a lab, predict its output and then compare. On the second pass change one input. The most useful mistakes in this book still produce tensors of the expected shape.

## A row in a table

A tokenizer splits text into pieces and maps each to a vocabulary ID. A piece might include a preceding space. A word may take several pieces. Neither the length in characters nor the distance between two IDs tells you how close their meanings are. The embedding table has one learned row per ID. Lookup turns a list of integers into a sequence of vectors that the network can transform.

A tensor is a rectangular collection of numbers with a shape, element type (dtype), storage location (device) and a rule for locating elements (strides). Try this inside `uv run python`. The four invented vocabulary entries make every value inspectable.

```python
import torch

table = torch.arange(12, dtype=torch.float32).reshape(4, 3)
ids = torch.tensor([[2, 0], [1, 3]])  # two requests
x = table[ids]
assert x.shape == (2, 2, 3)
assert x[0].tolist() == [[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]]
assert x[:, -1].shape == (2, 3)
assert x[:, -1:].shape == (2, 1, 3)
assert x.unsqueeze(1).shape == (2, 1, 2, 3)
assert x.transpose(1, 2).shape == (2, 3, 2)
```

The final two assertions illustrate why seemingly cosmetic dimensions matter. A length-one axis lets a mask broadcast over heads. A transpose changes the order of axes, often by changing strides alone. A later reshape can require a copy if the new rows no longer occupy consecutive storage. In [the attention layer](../../mini_infer/models/qwen3.py), follow the split into heads and the transpose back to token order. Swapping equal-sized axes can pass a shape test while changing every answer. Use unequal lengths and distinctive values when testing layouts.

## Three lifetimes

| Data | Example | Reuse boundary |
|---|---|---|
| Weights | Embedding rows, projection matrices | All requests in one loaded model |
| Activations | Hidden vector for a query | Usually one forward, sometimes persistent graph buffers |
| KV state | Per-layer keys and values for processed tokens | Later queries in the same history, sometimes a shared prefix |

A GPU kernel is a device program running many small operations in parallel. The CPU queues launches on a stream. A returned Python call may mean only that work has been submitted. Copying a sampled ID back to a Python list can make the CPU wait. To time completed CUDA work, synchronize at the relevant boundaries. The [serving benchmark](../../benchmarks/benchmark_serving.py) deliberately measures a synchronous loop. A CPU forward needs no CUDA runtime.

FP32 stores a scalar in four bytes. BF16 uses two, retains a wide exponent range and has fewer significant bits. Two nearly equal scores can round to the same value. Keep token IDs as integers. In [the reference softmax](../../mini_infer/attention/naive_backend.py) probabilities are computed in FP32 before converting back for the value product. That choice cannot recover information lost in earlier projections.

## Check the boundary

Run `uv run pytest -q tests/test_m0.py`. In [the local-weight test](../../tests/test_m0.py), inspect how a tiny checkpoint is loaded. Change the lookup example so both rows end with the same ID. Their last embeddings agree exactly. After attention, different histories can give that same final ID different hidden states.

## Lab 00 · Find the copy

Two tensors can have exactly the same shape and completely different meanings. Suppose two requests each have three tokens and each token has four features. You want one row per feature so a kernel can work along the token axis. Which expression actually gives the history of feature zero?

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
a = x.transpose(1, 2)
b = x.reshape(2, 4, 3)
print(a[0, 0].tolist(), b[0, 0].tolist())
print(x.stride(), a.stride(), a.is_contiguous())
c = a.contiguous()
assert c.data_ptr() != x.data_ptr()
assert a.data_ptr() == x.data_ptr()
assert torch.equal(a, c)
```

Read the first request as three rows of four numbers. The first column is 0, 4, 8. Transposing returns precisely that sequence. Reshaping alone gives 0, 1, 2, a slice of token zero. The original strides are (12, 4, 1). Moving forward one token skips four scalars, and one request skips twelve. Transposing swaps the last two strides to (12, 1, 4). A contiguous copy puts the feature histories next to one another in memory.

This is the difference between describing a different view and moving bytes. Look for `.transpose(0, 1).contiguous()` in [packed FlashInfer](../../mini_infer/attention/flashinfer_backend.py). It converts the query layout for the backend. A later optimization can remove a particular historical-KV copy while still paying this query conversion. If you profile the code, distinguish each tensor by its shape.

**Try a change.** Replace the sequence length three with one and adjust the number of elements. A transpose across a singleton axis can already be contiguous. In that case the assertion about different storage fails. The result tells you why estimating copies by counting calls to `contiguous()` is unreliable.

## What you should remember

Count elements, multiply by bytes per element, then ask how long each allocation stays live. That question will explain both the KV pool and graph memory later.

[Contents](README.md) · [Next → 01 model and generation](01-model-and-generation.md)
