# 03 · How does Qwen3 turn a token into scores?

Suppose two prompts end with exactly the same token, “bank”. One describes a river and the other describes a loan. Looking up the final token returns the same vector. Where can the two answers first become different?

A layer has to mix information **across positions**. We will find the operation that can do this, then follow everything that happens to one row on either side. Start with the dot product and the row/column conventions from Chapter 01.

## Build a two-position model

A learned **embedding** is a row in a table. Choose the toy input vectors [1,0] and [0,1]. Suppose the key projection selects the first coordinate, the value projection maps those vectors to 2 and 8, and the query projection returns zero. These are three different matrix multiplies. The matrices are parameters. The results Q, K and V are activations computed for this input.

For one head, form a matrix with one score for each query/key pair. A query asks how useful each source position is. A key participates in that comparison. A value is what we retrieve. Scale by the square root of the head width to control growth of dot products, add a mask that excludes future positions, then normalize each row.

```text
scores = Q @ Kᵀ / √D + mask
weights[i,j] = exp(scores[i,j]) / sum(exp(scores[i,:]))
output = weights @ V
```

At position zero only the first value is visible. Position one sees both, and with all allowed scores zero each gets half the weight. The answers are 2 and 5. Change the first value from 2 to 10 and the second answer becomes 9 even though its input vector is unchanged. That is the missing communication path.

![An attention branch and a feed-forward branch each return to the residual stream](../../diagrams/02-layer.svg)

*F03.1 · Follow the top path first. Its sum h becomes the input to the lower path. Trace both skip connections to see why each addition preserves the width of 1,024.*

## Follow the residual

In [the M0 implementation](https://github.com/shenli/mini-infer/tree/f9be2431b8693a15b60533c196b31512fe72f75c) and the current dense path, a layer takes a width-d vector at each position and returns a vector of the same width. A residual connection adds the incoming row to a learned update. An update of zero leaves that row intact. A convenient shorthand for the two additions is

```text
h = x + Attention(RMSNorm₁(x))
y = h + FFN(RMSNorm₂(h))
```

Root mean square normalization scales each row by the reciprocal square root of its mean squared coordinate plus a small epsilon, then applies learned coordinate scales. For [3,4] with unit scales and negligible epsilon the divisor is √12.5. No other token enters this calculation. The two normalizations have separate weights.

## Open one decoder layer

[Engine](../../../mini_infer/engine.py) loads the checkpoint once at construction using [load_model](../../../mini_infer/models/weights.py). The loader reads safetensors, handles a tied embedding and output head, checks keys strictly, moves the model to the target device and selects evaluation mode. Its 28 decoder layers have different weights. Each receives a vector of width 1,024 at every position.

Imagine a query asking which earlier words help predict the next word. A key describes what one position offers. A value carries the information to blend. Linear projections compute these three representations from a normalized input. Splitting the projection width into heads lets the layer perform several lookups in parallel.

![Query heads 0 and 1 share KV head 0 while 14 and 15 share head 7](../../diagrams/03-heads.svg)

*F03.2 · The cached Qwen3-0.6B configuration explicitly sets head width to 128. Dividing 1,024 by 16 would incorrectly give 64.*

In [Qwen3Attention.forward](../../../mini_infer/models/qwen3.py), a query projection first makes width 2,048. Reshape to `[B,T,16,128]`, then transpose to `[B,16,T,128]`. K and V each have eight heads. Grouped-query attention (GQA) shares a KV head across two queries. The dense reference repeats KV along the head axis for the product. Persistent storage needs only the eight original heads.

Query and key vectors get their own RMS normalization. Rotary position embedding (RoPE) then rotates pairs of components by an angle determined by absolute position and frequency. At position zero cosine is one and sine zero. For later positions the relative rotation affects the query-key dot product. [apply_rope](../../../mini_infer/models/layers.py) pairs the two halves of each head. V is left unrotated.

For each head, multiply Q by transposed K, scale by the inverse square root of head width, mask future keys, apply softmax across keys and multiply by V. Combine heads and project back to width 1,024. Add this update to the original input. A second normalized branch multiplies a SiLU-activated gate by an up projection, then projects down and adds another residual. This feed-forward network (FFN) mixes features independently at each position. Attention is where positions exchange information.

The [SwiGLU implementation](../../../mini_infer/models/layers.py) expands the 1,024 features to 3,072 twice. One branch produces a signal, the other a learned gate. For a single gate value g, SiLU computes g times sigmoid(g). A zero gate shuts off the corresponding signal coordinate. Multiplying the two width-3,072 vectors elementwise leaves 3,072 coordinates. A down projection makes the 1,024 coordinates needed for addition. The network can thus change a row substantially even when there is only one visible token.

After the last layer, a final normalization and a linear **language-model head** turn the hidden row into one score per vocabulary entry. The checkpoint’s vocabulary dimension is 151,936. With tied embeddings, looking up input 5 and scoring candidate 5 use the same learned row in opposite ways. This does not force the model to repeat its input. The comparison uses the transformed hidden state.

## Inspect the real call with tiny weights

Run `uv run --frozen python -m scripts.lab 1` for the two-value calculation below. The [reference attention](../../../mini_infer/attention/naive_backend.py) builds the lower triangle, replaces excluded entries by negative infinity and performs softmax in FP32. The final product uses weights converted back to the query dtype.

## Lab 01 · Compute attention with a pencil

Give the first token value 2 and the second value 8. Each query and key is the scalar zero. Dot products are all zero. Before running anything, predict what each query returns. If the values are averaged, why don’t both rows return 5?

```python
import torch
from mini_infer.attention.naive_backend import scaled_dot_product_attention

q = torch.zeros(1, 1, 2, 1)
k = torch.zeros_like(q)
v = torch.tensor([[[[2.0], [8.0]]]])
out = scaled_dot_product_attention(q, k, v)
assert out.flatten().tolist() == [2.0, 5.0]
last = scaled_dot_product_attention(q[:, :, 1:], k, v)
assert torch.equal(last, out[:, :, 1:])
```

Write out the scores before and after the mask. The first row goes from `[0,0]` to `[0,−∞]`. Exponentiating gives `[1,0]`, already normalized. The weighted value is 2. The second row keeps both zeros, so the weights are ½ and ½. Its result is 5. In the final call only one query is present, yet two keys are visible. That equality is the smallest version of a cached decode correctness test.

**Try a change.** Make the last query 1 and the last key `log(3)`. The last score row is now `[0,log(3)]`. Its exponentials have ratio 1:3, so the answer moves to 6.5. Nothing changed about the values. The question changed which information to retrieve.

Now trace the actual projection widths. [The tiny engine](../../../examples/trace_request.py) builds two random layers on CPU. A forward hook observes each output before heads are separated. Change only the final token. Which logits must stay close?

```python
import torch
from examples.trace_request import tiny_engine

net = tiny_engine().model
attention = net.model.layers[0].self_attn
sizes = []
def record(module, inputs, out):
    sizes.append(tuple(out.shape))

hooks = [p.register_forward_hook(record) for p in
         (attention.q_proj, attention.k_proj, attention.v_proj)]
a = net(torch.tensor([[5, 8, 3]]))
for hook in hooks:
    hook.remove()
b = net(torch.tensor([[5, 8, 4]]))
assert sizes == [(1, 3, 16), (1, 3, 8), (1, 3, 8)]
torch.testing.assert_close(a[:, :2], b[:, :2])
assert not torch.allclose(a[:, 2], b[:, 2])
print(sizes, a.shape)
```

All three positions get 64 scores in the toy model. The first two rows cannot depend on the change at position two. Run `uv run --frozen pytest -q tests/test_m0.py` for independent checks. A shape-only test would miss an upside-down attention mask.

## Remove a head on paper

Suppose we reduce the checkpoint to four KV heads while keeping 16 query heads and width 128. How wide are the key projection and the concatenated attention result? Can we load the original weights directly?

<details>
<summary>Worked answer</summary>

The key projection now produces 512 features. Four query heads share each KV head. Every query head still produces 128 features, so their concatenation stays 2,048 wide. The original key and value matrices have a different shape. Changing the configuration alone cannot convert those weights.

</details>

Which parts of the model come from the checkpoint, and how close must two executions be to count as the same implementation?

[Contents](../README.md) · [← 02 · Where do the bytes travel?](chapter-02-gpu.md) · [Next → 04 · What loads once, and what can change by a single bit?](chapter-04-weights.md)
