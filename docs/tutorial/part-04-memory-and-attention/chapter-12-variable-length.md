# 12 · One new token each, three different histories

A, B and C need one new input row apiece. Their histories after that input will have lengths 6, 4 and 5. Stacking the new IDs is easy. How do you stack keys of three different lengths without changing anyone’s prediction?

Two reasonable designs are to run requests of equal length together, or to make the histories rectangular temporarily and carry explicit validity information. We will construct a version that returns the wrong answer even though every padded value is zero.

## Decide where to pay

The grouped path in [ModelRunner.run](../../../mini_infer/model_runner.py) puts compatible requests in the same call. With three distinct past lengths and a single new position, three groups each contain one row. The [batched adapter](../../../mini_infer/kv_cache/batched.py) makes a collection behave like a dense cache when the relevant lengths agree. No padding is necessary. Each extra group repeats the model invocation.

![Three unequal histories share a rectangle with three explicitly excluded cells](../../diagrams/course/f12.1.svg)

*F12.1 · The leftmost five, three and four positions are old. The new query appears in a different column for each row. Crossed columns have no physical slots.*

The rectangle contains 18 key positions, of which 15 are useful. The three synthetic positions live only in temporary tensors. They are never appended to the request maps. A packed pool and a padded computation can coexist. Those terms describe different things, respectively how data persists and how one operation consumes it.

## Build the mask before touching the model

A’s new logical position is five, B’s three and C’s four. The last legal key column for each request is exactly that position. The runner constructs [B,1] positions and [B,1,1,Tmax] validity. The singleton dimensions allow broadcasting over heads and the single query. Read the comparison in Chapter 01 again if that seems like a strange shape.

```python
import torch

lengths = torch.tensor([6, 4, 5])
positions = (lengths - 1)[:, None]
valid = torch.arange(6)[None, :] < lengths[:, None]
mask = valid[:, None, None, :]
print(positions.tolist(), valid.int().tolist())
assert mask.shape == (3, 1, 1, 6)
assert valid.sum().item() == 15
values = torch.tensor([2., 4., 6., 8., 0., 0.])
scores = torch.zeros(6)
wrong = scores.softmax(-1) @ values
right = scores.masked_fill(~valid[1], -torch.inf).softmax(-1) @ values
torch.testing.assert_close(right, torch.tensor(5.))
torch.testing.assert_close(wrong, torch.tensor(20. / 6))
```

The first four values in B sum to twenty. Zero-valued padded rows still have zero scores, so each contributes exp(0) = 1 to the denominator. Dividing by six instead of four is a significant change. The correct implementation excludes those scores before softmax. A single-query causal mask alone admits all six columns because it is aligned to the right edge of the rectangle. Validity must be applied as well.

## One query per row, unequal key lengths

![Two histories padded to width four and masked at their actual lengths](../../diagrams/14-padding.svg)

*F12.2 · This is a separate example. Past lengths are 1 and 3. The current token is already included in each row’s visible keys.*

```text
key index              0  1  2  3
A query position 1     1  1  0  0
B query position 3     1  1  1  1
```

[PaddedDecodeKVCache](../../../mini_infer/kv_cache/padded.py) updates each cache, right-pads the gathered K and V and concatenates along the batch axis. The runner builds positions `[[1],[3]]` and a Boolean mask `[2,1,1,4]`. Compare each column index with that row’s valid length. Padding with zeros alone would add spurious terms to the softmax denominator. The dense calculation still processes padded columns.

## What does the adapter own?

Read the loop over caches in [padded.py](../../../mini_infer/kv_cache/padded.py). The slice `key[i:i+1]` retains the batch dimension required by the underlying cache. The pad tuple starts from the **last** axis. In `(0,0,0,pad_len)` the first two zeroes leave head width unchanged. The next pair extends only the right edge of time. Concatenation along axis zero forms the new batch. The adapter reports the maximum length when asked for a scalar but can also return individual lengths. Never use the maximum for every row’s rotary position.

The adapter lives for one call. Its release must leave each request’s cache intact for the next step. The underlying caches are released by the owner of the requests. This is a useful test for any new batch representation. Destroy the temporary batch, regroup the same requests in another order and check their histories again.

Run `uv run --frozen pytest -q tests/test_kv_cache.py -k "variable_length or padded"`. The [variable-length test](../../../tests/test_kv_cache.py) builds a reference for each sequence independently. It then caches every position except the last, submits just the final input in a combined call and compares final logits. Follow its assertions for forward count, per-request lengths, allocator recovery and mapping cleanup. The separate adapter test checks the padded contents and verifies that releasing the adapter preserves the lengths.

## Read the experiment · Price the padding

Two post-append lengths of 2 and 4 require six useful key positions. Padding schedules eight positions, wasting 2/8 or 25%. Eight rows with lengths 2, 2, 2, 2, 2, 2, 2 and 2,000 need 2,014 positions versus a dense 16,000. Over 87% of columns are fill. The larger rectangular batch can still win if separate launches cost enough. The useful fraction alone cannot decide.

The [M4 CPU logs](../../benchmarks/results.md) illustrate the tradeoff on a different machine. Continuous grouped preallocation recorded 22.53 tok/s, paged grouped 24.28 and paged padded 27.30. Treat these as individual observations. The [archived CUDA FP32 run](../../../benchmarks/results/validation/padded.json) includes three repeats. Its 224 outputs contain eight first samples, leaving 216 decode inputs. Divide 216 by 79 calls to recover mean decode batch size 2.73. This is an accounting identity you can check even if your hardware timing differs.

The [controlled comparison](../../benchmarks/results.md) uses eight requests with at most four running, Qwen3-0.6B, CUDA FP32, one warmup and three repeats. Grouped continuous achieved 89.32 output tokens/s and padded continuous 163.56 with matching output IDs on that workload. The rate includes prefill. It cannot tell us the cost of copying one KV row.

## Reorder only one tensor

Swap B and C in the input IDs but leave the lengths and request references alone. Which check in the example would fail? What additional check is needed?

<details>
<summary>Worked answer</summary>

None of the shape or mask assertions depends on token identity. Distinct histories and a comparison of each output against its corresponding independent reference expose the swap. Also inspect the appended rows to catch a wrong destination before the next decode.

</details>

Making a rectangle has let us share a forward. The price includes copying all the old rows. Can an attention kernel follow the original slot lists instead?

[Contents](../README.md) · [← 11 · A logical position needs a physical address](chapter-11-paged-kv.md) · [Next → 13 · Can attention read scattered keys directly?](chapter-13-native-attention.md)
