# 07 · Why a KV cache works

You have just written a decoder that can finish a sentence. It has an odd habit. By the time it predicts the hundredth token, it has read the beginning of the prompt a hundred times.

You try an experiment. Give the decoder only the most recent token, with no memory of the earlier ones. Now “the capital of France is” and “the capital of Japan is” can give it exactly the same input. **What could you keep from the previous call that would let the model read just one new token and still use the whole conversation?**

In a causal Transformer, every layer can keep two vectors per earlier position and key/value head. One helps the new token decide how much attention to give that position. The other carries the information the new token can retrieve. We will derive that choice, build the cache one append at a time, and break it in two ways that pass a shape check.

For this chapter a *token* is an integer representing a piece of text. A *forward* is one call through the model. It produces scores for possible next tokens, called *logits*. Choosing an ID from those scores is a separate operation. A little Python and a dot product are enough to start. The [tensor primer](../part-01-foundations/chapter-01-tensors.md) covers views and shapes.

## The first prediction costs three rows. What does the second cost?

Feed the model the prompt `[5, 8, 3]`. Suppose it predicts 17. Feed 17 back and suppose it predicts 21. Finally it predicts 42. Stop there. These IDs make the arithmetic easy to check. We will supply them ourselves in the lab so that every implementation sees the same history.

Cover the bottom half of the diagram and count how often the model processes token 5. Now cover the top half. In the final column, where does the information from 5 come from?

![Three calls process 3, 4 and 5 input rows from scratch. With reuse they process 3, 1 and 1. The last prediction 42 remains outside both inputs.](../../diagrams/samples/f07.1.svg)

*F07.1 · Each column ends in the same prediction. Orange marks newly processed inputs on the cached path. Hatching marks saved keys and values. The arrows run from each new query back over the history it reads. Twelve and five count input positions, not FLOPs or elapsed time.*

The first call is **prefill**. It reads the prompt and already gives us the first prediction. Each subsequent **decode** call uses the preceding prediction as an input. The last number the model read was 21. To give 42 a place in the cache we would have to ask the model to continue.

For now, imagine we could reuse the first three positions. Why would their results still be right after 17 arrives? And which results will 17 actually need? These are separate questions. A value can remain perfectly correct and still be useless to us.

## Work backward from the next question

Take one layer and one attention head. A head is one set of comparisons between positions. Each input row x passes through three learned linear transformations. In row-vector notation, before normalization and position encoding,

```text
q = x W_Q         k = x W_K         v = x W_V
```

The matrices W are **weights**. Loading a checkpoint supplies them once. The lowercase vectors are **activations** computed for this particular input, at this particular layer. Two occurrences of the same token ID may arrive at a deeper layer with different vectors because they have different preceding text.

We will use the final query and key after position encoding. Let the new query be q, and let the visible keys be k₀ through k₃. For every visible position j, compute a score and turn the four scores into weights.

```text
score[j]  = dot(q, k[j]) / √Dhead
weight[j] = exp(score[j]) / sum(exp(score[t]) for visible t)
answer    = sum(weight[j] × v[j] for visible j)
```

Dhead counts coordinates in a head. The middle line is *softmax*. It makes the weights positive and gives them a sum of one. The last line takes a weighted average of vectors.

Try an attention head with one coordinate. We choose convenient values at the input to attention so we can do the whole calculation by hand. Token 17 has query 1.

| Position | Token ID | Key | exp(score) | Value | Contribution to the numerator |
|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 0 | 1 | 2 | 2 |
| 1 | 8 | ln 2 | 2 | 8 | 16 |
| 2 | 3 | 0 | 1 | 4 | 4 |
| 3 | 17 | ln 4 | 4 | 6 | 24 |

The answer is (2 + 16 + 4 + 24) / (1 + 2 + 1 + 4) = **5.75**. With just the newest token the answer would have been 6. The three earlier positions supplied half the total weight.

Now change only q to 0. Each score becomes zero, each exponential becomes one, and the answer becomes **5**. The stored keys and values answered both questions. A saved answer of 5.75 or the old softmax weights would have been wrong for the second query.

Look for an old query in the three equations. It never occurs. Old queries were useful for producing old hidden states. A later query needs the **keys** to score the old positions and the **values** to mix their contents. This is why we can drop old queries once their layer has used them. We could keep the original inputs instead and project them again. Avoiding that work is precisely what the cache buys.

## The part of the matrix that cannot change

There is a trap in the preceding argument. We quietly assumed that adding token 17 left the keys and values for 5, 8 and 3 unchanged. What if a later layer has already mixed information from 17 into the representation of 8?

![Before and after a fourth token arrives, the original lower triangle of visible scores is unchanged. The earlier queries cannot see the new key.](../../diagrams/samples/f07.2.svg)

*F07.2 · Rows are queries, columns are keys, and the numbers name token IDs. A cross excludes a pair from softmax. “Same” is a mathematical observation. We never have to save the score matrix.*

Follow the query for 8. Its visible keys are 5 and 8. When we append 17, the score against 17 is masked out **before** softmax. Its exponential contributes zero to the denominator. Both the values being averaged and their weights remain the same. A mask applied only after normalization would fail this argument because the new score would already have changed the denominator.

That proves a fact about one attention head. To carry it through the whole model, walk up the stack.

1. The first three IDs and their positions are unchanged. The embedding lookup returns the same rows.
2. Given those rows, each old query sees precisely its old prefix. Normalization, the residual addition and the feed-forward network in [this decoder layer](../../../mini_infer/models/qwen3.py) operate separately at each position. None introduces a path from 17 back to 8.
3. The first three outputs of the layer are therefore unchanged. Those outputs are the next layer’s inputs. Repeat the argument at every layer.

We have just proved a property of **appending**. Edit the middle token from 8 to 13 and only the preceding 5 is safe to keep without further analysis. The old representation of 3 may already contain information about 8. A cache indexed only by token ID would silently return stale data.

The proof assumes fixed weights, the same prefix and positions, causal visibility and deterministic inference semantics. A bidirectional attention layer breaks the visibility assumption. Different floating-point kernels can also round mathematically equal results differently. We will test a numerical tolerance on the same inputs.

## Design a cache for two layers

A natural first implementation puts a single list of keys and a single list of values on the request. Where should layer 1 look for the key of token 8? If it reads layer 0’s key, it gets a vector produced with the wrong weights from the wrong input representation. We need a separate history at every layer.

![Two layers each store a K and V row at positions zero through four. Both stop at the input 21. Neither contains a row for predicted ID 42.](../../diagrams/samples/f07.3.svg)

*F07.3 · Read down position 1. K0[1] and K1[1] describe the same occurrence of 8 at different depths. Each cell stands for all the KV heads of that layer. Only the orange cells were added on the final call.*

The two-layer CPU model in the lab has four query heads, two key/value heads and four coordinates per head. In **grouped-query attention** (GQA), query heads 0 and 1 share KV head 0, and query heads 2 and 3 share KV head 1. Saving a separate copy for each query head would waste half the storage.

For a dense batch of equal lengths, one layer’s key tensor is `[B, Hkv, T, Dhead]`. One value tensor has the same shape. Try reading `keys[1][0, 1, 3, 2]` aloud. Select layer 1, sequence 0, KV head 1, logical position 3 (the occurrence of 17), and coordinate 2. The example has B = 1, Hkv = 2, T = 5 and Dhead = 4. The number of layers L is 2.

One key tensor has 1 × 2 × 5 × 4 = 40 numbers. Two layers and two tensors per layer give 160 numbers. In FP32 each takes four bytes. The lab should find **640 bytes** of logical KV payload. This excludes weights and temporary allocations.

For a scalar size of s bytes, multiply those same dimensions.

```text
Dense KV bytes = 2 × L × B × Hkv × T × Dhead × s
```

Scale up to the [Qwen3-0.6B checkpoint](../../tensor-shapes.md). It has 28 layers, 16 query heads, eight KV heads and width 128 per head. The hidden width is 1,024. Its query projection produces 16 × 128 = 2,048 coordinates, so dividing hidden width by query heads would give the wrong head size. With BF16 the cache uses 2 × 28 × 8 × 128 × 2 = **114,688 bytes per token** across all layers. Sixteen sequences of 640 computed positions occupy 1,120 MiB at 2²⁰ bytes per MiB. FP32 doubles that. A pool that reserves C physical slots up front substitutes C for B × T, even before those slots are filled.

## Walk one new row through the source

At the start of decode, 17 has been predicted. The cache contains three positions at every layer. Follow the current checkout from [the generation loop](../../../mini_infer/engine.py) through [Qwen3](../../../mini_infer/models/qwen3.py) to [the cache](../../../mini_infer/kv_cache/contiguous.py). The original [M2 snapshot](https://github.com/shenli/mini-infer/tree/99a28c5a5eb91e7325f45f30505816b8d834ff0c/mini_infer) predates paged attention. We use the dense branch here.

**1. Decide what to send.** After sampling, `Engine.generate_batch` prepares the *next* call. This excerpt shows the decision with line breaks condensed.

*Source excerpt*

```python
if kv_cache is not None:
    input_ids = next_tokens.unsqueeze(-1)
else:
    input_ids = torch.cat(
        [input_ids, next_tokens.unsqueeze(-1)], dim=-1
    )
```

The sampler supplies one ID per sequence in a vector of shape [B]. `unsqueeze(-1)` inserts a length-one time axis, giving [B,1]. With a cache, the model receives `[[17]]`. Without one, concatenating on the final axis produces `[[5,8,3,17]]`. Sending the full prefix *and* a populated cache would duplicate the history.

**2. Recover the position.** A tensor with one input column tells us nothing about the token’s position in the conversation. When positions are omitted, `Qwen3Model.forward` calls `get_seq_length()` before entering the layer loop. Starting at three, it builds the range [3,4), adds a batch axis and expands over equal-length sequences. The result for 17 is `[[3]]`. Rotary position embedding (RoPE) rotates queries and keys by angles determined by logical position. The model stores the rotated key and the unrotated value. Reading a saved key requires no second rotation.

**3. Append, then attend.** The key projection initially combines all heads in its last dimension. For the tiny one-token call, `reshape` splits [1,1,8] into [1,1,2,4]. Transposing axes 1 and 2 gives [1,2,1,4]. The layer’s dense path now makes this call, shown in abridged form.

*Source excerpt*

```python
k, v = kv_cache.update(self.layer_id, k, v)
k = k.repeat_interleave(self.num_groups, dim=1)
v = v.repeat_interleave(self.num_groups, dim=1)
out = scaled_dot_product_attention(q, k, v, mask=mask)
```

In this call, the [cache contract](../../../mini_infer/kv_cache/base.py) accepts **one new row** and returns **four visible rows**, including 17 itself. Why return tensors instead of just acknowledging the write? Dense attention consumes the complete visible keys and values. Returning the pair lets the cache choose how to store them without making the layer assemble its own history. The contiguous implementation concatenates old and new tensors on axis 2. Only after storing them does the reference path repeat KV heads to match query heads. The query sees four keys per head and produces one new output row.

**4. Advance the right cursor.** Halfway through this call, layer 0 has length four and layer 1 still has three. The next layer appends at its own length. If both updated one common counter, the second layer would start at four and leave a hole. The lengths agree again when the forward finishes. The caller selects the final row for vocabulary projection. On exit from the generation loop a `finally` block calls `release()` on the local cache. A second generation starts with empty history.

## A bug that hides behind a correct shape

There is no reason to restrict an append to one input. Imagine we already know the suffix `[17,21]`. We can process both at once to score a fixed sequence, just as a long prompt can be ingested in chunks. During ordinary generation, 21 must first be predicted. Knowing the suffix in this experiment lets us test two new query rows together.

![A two by five visibility grid. The first new row sees columns zero to three, and the second sees all five.](../../diagrams/samples/f07.4.svg)

*F07.4 · The query row number restarts at zero in the chunk. Its position in the conversation starts at three. The two counts differ by the length of the cached prefix.*

Call the cached length Tpast, the number of new inputs Tquery and their combined length Tkv. Row r can see column j when j ≤ Tpast + r. Since Tpast = Tkv − Tquery, the [reference attention](../../../mini_infer/attention/naive_backend.py) moves the diagonal of its lower triangle by exactly that amount. The [2,5] Boolean mask broadcasts across the leading batch and head axes of the score tensor. Each head gets the same visibility rule without needing its own stored copy.

Give every key score zero and let the five values be 1, 2, 3, 4 and 5. The first row should return the average of the first four values, 2.5. The next should return 3. A plain `tril()` allows one and two values respectively, yielding 1 and 1.5. Both versions produce two numbers. Checking only the shape would miss the bug.

## Lab 02 · Count work before timing it

Run these commands from the repository root after [CPU setup](../../quickstart.md). The exercise uses tiny random weights with a fixed seed and needs no model download.

```sh
uv run --frozen python -m scripts.lab 2
uv run --frozen python -m examples.kv_reuse
uv run --frozen pytest -q tests/test_kv_cache.py -k cached_decode
```

Here is the program that `scripts.lab 2` runs. We supply the same continuation to both paths. This lets us compare the scores at every position even if a small numerical difference would change which token a sampler chose.

```python
import torch
from examples.trace_request import tiny_engine
from mini_infer.kv_cache import ContiguousKVCache

model = tiny_engine().model
ids = torch.tensor([[5, 8, 3, 17, 21]])
cache = ContiguousKVCache(model.config.num_hidden_layers)
with torch.inference_mode():
    full = model(ids)
    for left, right in [(0, 3), (3, 4), (4, 5)]:
        chunk = model(ids[:, left:right], kv_cache=cache)
        torch.testing.assert_close(chunk, full[:, left:right], atol=1e-5, rtol=1e-4)
        print(left, right, cache.get_seq_length())
cache.release()
```

The final column should read 3, 4, 5. Try replacing the last two intervals with `(3, 5)`. Now the first new query has to ignore a future key in the same call. A wrong diagonal can pass the single-token checks and fail this one.

### Change one token in the prefix

The first exercise stops at length five. The [new experiment](../../../examples/kv_reuse.py) first checks that the three saved rows agree with a fresh pass over all five inputs. That second pass matters. A broken cache could preserve its old bytes perfectly.

Now edit 8 to 13. Predict what happens to the key for **3**, still at position 2. The lab prints `True` for the comparison at layer 0 and `False` at layer 1. At layer 0 the projection still sees the embedding of 3 at the same position. By layer 1 the input has attended to the edited token. Only the prefix before the edit is safe to reuse across layers. Matching the current token and its position would let us silently read stale state.

What if we actually feed 42 back in? The lab fixes six input IDs, computes all six rows of reference logits in one **uncached** pass, and then starts a fresh cache for each partition. The check concatenates all returned rows. Every layer must reach the right length after every chunk. Each score must pass the existing FP32 test with absolute tolerance 0.00001 and relative tolerance 0.0001.

| Input widths | What this isolates | Largest absolute logit error in the Mac run |
|---|---|---:|
| 6 | Cache attached to an empty history | 0 |
| 4, 1, 1 | Two ordinary decode appends | 0.00000095 |
| 2, 2, 2 | Multiple rectangular masks | 0 |
| 3, 2, 1 | Both mask shapes in one sequence | 0.0000019 |
| 3, 2, 1 with positions restarted | Deliberate fault | 1.7 |

Find the *first* failing row in the last run. The error at row 2 was about 0.00000095. At row 3 it jumped to 0.82. The mask is still correct. Restarting positions makes the incoming key and query rotate as though 17 were the first token. The three historical keys retain their old angles. The error begins precisely at the join. Exact last digits can vary by platform. The lab asserts the failure at that boundary and separately checks the two masking averages.

## Does processing fewer positions save the same fraction of time?

Let P be the prompt length and O ≥ 1 the actual output count for one uninterrupted sequence. The first forward reads P inputs. The last reads P + O − 1 if we always start over. Summing the arithmetic progression gives O × P + O × (O − 1) / 2 rows. With reuse the total is P + O − 1. For P = O = 3 this recovers twelve and five.

Look again at the final column of F07.1. A cached decode performs projections and feed-forward work on only one row. That row still compares against all five positions. The contiguous implementation also copies older rows on append. The count predicts which work disappears. For wall-clock time we need a measurement.

| Historical M2 path | First output | Mean time per later output within a run | Output tokens/s |
|---|---:|---:|---:|
| [Recompute](../../../benchmarks/results/m2/cuda-fp32-nocache-b1-p2048-o128.json) | 230.85 ms | 251.38 ms | 3.98 |
| [Contiguous KV](../../../benchmarks/results/m2/cuda-fp32-b1-p2048-o128.json) | 228.93 ms | 10.01 ms | 85.36 |

*Qwen3-0.6B, RTX 4070 Ti SUPER, FP32, one 2,048-token input and 128 outputs. Reported medians after two warmups and five repeats. Separate summary files omit cross-run token IDs and exact producing revisions. The historical workload exceeds today’s default total context of 2,048. See the [measurement notes](../../rewrite/evidence.md).*

Cold prefill still has to read the whole prompt. The first-output times are close. The large change is in the 127 later calls. Their time per output fell by about 25× in this workload. The saved timings cannot establish identical generated text. That is why we first ran the fixed-input logits test.

## Take the design apart

1. A prompt has four positions. It produces six outputs. How many input rows pass through each layer with and without reuse? If every append uses concatenation, how many **old** rows does each key head copy during decode?
2. Run `uv run --frozen python -m examples.kv_reuse --split 1 4 1`. Before running, write the four mask rows for the middle call. Which bug would a single all-at-once call fail to reveal?
3. A teammate suggests saving only the last attention answer for a head. Construct two histories with the same answer to one query and different answers to another.

<details>
<summary>Worked answers</summary>

1. The widths 4 through 9 sum to 39. Reuse costs 4 + 5 = 9. The five appends copy 4 + 5 + 6 + 7 + 8 = 30 old rows per key head. The values incur the same copies.
2. The rows are 11000, 11100, 11110 and 11111. With no earlier chunk the correct diagonal is zero and positions start at zero, so both restart errors can hide.
3. Consider one head with keys [0, ln 3]. Swap the value pairs [0, 4] and [4, 0]. A zero query returns 2 for either pair. A query of 1 returns 3 and 1 respectively. The previous attention answer loses information a future query needs. A specialized alternative representation would need its own sufficiency argument.

</details>

Those 30 old rows copied to append five new ones suggest the next design question. Could we reserve enough space before the first call? What happens to that memory when the request stops early? Compare [the two storage strategies](chapter-08-kv-budgets.md).

**Further reading.** [Attention Is All You Need](https://arxiv.org/abs/1706.03762) defines scaled dot-product attention. [GQA](https://arxiv.org/abs/2305.13245) explains sharing KV heads. [RoFormer](https://arxiv.org/abs/2104.09864) develops rotary position encoding.

[Contents](../README.md) · [← 06 · When does a bigger batch help?](chapter-06-static-batching.md) · [Next → 08 · How much history can we afford?](chapter-08-kv-budgets.md)
