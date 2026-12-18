# 01 · When two arrays have the same shape and different answers

A batch has two requests, each with three tokens. A teammate changes a matrix from [2,3] to [3,2]. Both versions of the code run. One secretly puts a token from the wrong request in a column. How would you tell which is correct?

Start by writing down what an **axis** means. An axis is a choice you can vary while holding the other indices fixed. In a batch of IDs, row b selects a request, column t selects a position. The shape [B,T] gives the number of choices. We will label every element by its offset so the layout is visible.

## A tensor is an address calculation

A tensor describes its storage, element type, device and indexing rule. For an ordinary strided matrix, the index of element [b,t] in storage is

```text
storage_offset + b × stride[0] + t × stride[1]
```

Strides count elements. Multiply by bytes per element for a byte offset. In a fresh contiguous [2,3] matrix the strides are [3,1]. Going down a row skips three numbers. Going across skips one. Element [1,2] is five elements from the start.

![Six numbered cells addressed as two rows or three columns by changing strides](../../diagrams/course/f01.1.svg)

*F01.1 · The numbers name storage offsets. Read the center column of the first matrix, then the middle row of its transpose.*

```python
import torch

x = torch.arange(6).reshape(2, 3)
y = x.transpose(0, 1)
z = y.reshape(-1)
for a in (x, y, x[:, 1:], z):
    print(a.shape, a.stride(), a.storage_offset(), a.is_contiguous(), a.data_ptr())
assert y.data_ptr() == x.data_ptr()
assert z.tolist() == [0, 3, 1, 4, 2, 5]
y[1, 0] = 90
assert x[0, 1] == 90 and z[2] == 1
```

A **view** gives an existing allocation another indexing rule. The transpose swaps strides. Its rows visit offsets 0,3 then 1,4 then 2,5. No single stride can traverse that sequence, so flattening it with `view(-1)` would fail. Here `reshape` makes a copy. On the original x, flattening can be a view. `contiguous()` returns a tensor with the requested dense layout and can reuse one that already has it.

Compare the slice with x. The first element of the slice is one element later, so its data pointer differs even though it shares storage. A pointer names an address in this process during the tensor’s lifetime. It is a poor identifier for a tensor across runs. Mutating a disposable example tells you more.

```python
import torch

x = torch.arange(6).reshape(2, 3)
view = x[:, 1]
gather = x[:, [1]]
view.copy_(torch.tensor([7, 8]))
assert x.tolist() == [[0, 7, 2], [3, 8, 5]]
assert gather.flatten().tolist() == [1, 4]
```

The basic slice shares the column. Advanced indexing gathers into separate storage. The underscore on `copy_` signals that the destination changes in place. `torch.cat` instead builds a combined result. These distinctions become visible as memory traffic when a history grows at every step.

## Turn two lengths into six decisions

A short request occupies two positions and a long one occupies three. The same rectangular storage can hold them if we explicitly mark which columns count. Test the predicate “column is less than this row’s length”.

![Position row and two lengths broadcast to produce a two by three visibility mask](../../diagrams/course/f01.2.svg)

*F01.2 · Scan each row until the strict inequality fails. At length two, column two is the first invalid position.*

```python
import torch

positions = torch.arange(3)
lengths = torch.tensor([2, 3])
mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
assert mask.tolist() == [[True, True, False], [True, True, True]]
print(mask[:, None, None, :].shape)
```

`unsqueeze(0)` inserts a leading axis, giving [1,T]. `unsqueeze(1)` turns [B] into [B,1]. Broadcasting matches axes from the right and permits equal sizes or a one. The comparison therefore produces [B,T] without requiring two explicit replicated input matrices. The last line gives [2,1,1,3]. The middle axes leave room for heads and queries. In [padded attention](../../../mini_infer/kv_cache/padded.py) each query should ignore the same unoccupied columns of its request. Causality adds a second restriction later.

A useful trap is B = T. Compare two equal-length vectors without inserting axes. You silently get one vector of pairwise decisions. With B = 2 and T = 3 the same mistake raises an error. Use asymmetric examples first.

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

The final two assertions illustrate why seemingly cosmetic dimensions matter. A length-one axis lets a mask broadcast over heads. A transpose changes the order of axes, often by changing strides alone. A later reshape can require a copy if the new rows no longer occupy consecutive storage. In [the attention layer](../../../mini_infer/models/qwen3.py), follow the split into heads and the transpose back to token order. Swapping equal-sized axes can pass a shape test while changing every answer. Use unequal lengths and distinctive values when testing layouts.

## Give a kernel a whole operation

Two [B,T,D] and [B,D,K] tensors can be multiplied with `@`. For each request take a length-D row and a length-D column, multiply corresponding entries and sum. This makes [B,T,K]. The B dimension survives, so row zero never combines with request one. A single tensor operation exposes that independent work to a library. A Python loop issuing one operation per element makes the interpreter participate in every step.

Read the [shape reference](../../tensor-shapes.md) with units. Token IDs here are usually int64. Device page metadata can be int32. Activations and model parameters carry real-valued quantities and use floating-point storage. Moving a tensor to another device changes where its data lives. Casting changes how the values are represented.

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

This is the difference between describing a different view and moving bytes. Look for `.transpose(0, 1).contiguous()` in [packed FlashInfer](../../../mini_infer/attention/flashinfer_backend.py). It converts the query layout for the backend. A later optimization can remove a particular historical-KV copy while still paying this query conversion. If you profile the code, distinguish each tensor by its shape.

**Try a change.** Replace the sequence length three with one and adjust the number of elements. A transpose across a singleton axis can already be contiguous. In that case the assertion about different storage fails. The result tells you why estimating copies by counting calls to `contiguous()` is unreliable.

## Can you detect a wrong transpose?

Run `uv run --frozen python -m scripts.lab 0`. Without running it again, give the original [request,token,feature] coordinates for the value at a[1,2,1]. Would replacing a with b preserve the result?

<details>
<summary>Worked answer</summary>

a reads x[1,1,2], offset 12 + 4 + 2 = 18. The reshaped b reads offset 12 + 2 × 3 + 1 = 19. Both have the same shape. See [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) for the indexing rules.

</details>

The transpose itself can be almost free. A later operation may demand a new layout. Who pays for moving those bytes?

[Contents](../README.md) · [← 00 · How many times does a model read its own answer?](chapter-00-tokens.md) · [Next → 02 · Where do the bytes travel?](chapter-02-gpu.md)
