# 01 · From a forward pass to a sentence

A forward pass gives a score for every possible next token. A sentence needs a decision, followed by another forward that consumes the decision. [M0](https://github.com/shenli/mini-infer/commit/f9be243) supplied the dense Qwen3 model. [M1](https://github.com/shenli/mini-infer/commit/d7f1be1) added generation, sampling and static batching.

[![Three forwards consume a prompt, then two sampled tokens](../diagrams/04-generation.svg)](../diagrams/archify/04-generation.svg)

*Follow the downward arrows. A prediction enters the cache on the next pass. Three emitted tokens require only two decode inputs.*

## Open one decoder layer

[Engine](../../mini_infer/engine.py) loads the checkpoint once at construction using [load_model](../../mini_infer/models/weights.py). The loader reads safetensors, handles a tied embedding and output head, checks keys strictly, moves the model to the target device and selects evaluation mode. Its 28 decoder layers have different weights. Each receives a vector of width 1,024 at every position.

Imagine a query asking which earlier words help predict the next word. A key describes what one position offers. A value carries the information to blend. Linear projections compute these three representations from a normalized input. Splitting the projection width into heads lets the layer perform several lookups in parallel.

[![Query heads 0 and 1 share KV head 0 while 14 and 15 share head 7](../diagrams/03-heads.svg)](../diagrams/archify/03-heads.svg)

*The cached Qwen3-0.6B configuration explicitly sets head width to 128. Dividing 1,024 by 16 would incorrectly give 64.*

In [Qwen3Attention.forward](../../mini_infer/models/qwen3.py), a query projection first makes width 2,048. Reshape to `[B,T,16,128]`, then transpose to `[B,16,T,128]`. K and V each have eight heads. Grouped-query attention (GQA) shares a KV head across two queries. The dense reference repeats KV along the head axis for the product. Persistent storage needs only the eight original heads.

Query and key vectors get their own RMS normalization. Rotary position embedding (RoPE) then rotates pairs of components by an angle determined by absolute position and frequency. At position zero cosine is one and sine zero. For later positions the relative rotation affects the query-key dot product. [apply_rope](../../mini_infer/models/layers.py) pairs the two halves of each head. V is left unrotated.

For each head, multiply Q by transposed K, scale by the inverse square root of head width, mask future keys, apply softmax across keys and multiply by V. Combine heads and project back to width 1,024. Add this update to the original input. A second normalized branch multiplies a SiLU-activated gate by an up projection, then projects down and adds another residual. This feed-forward network (FFN) mixes features independently at each position. Attention is where positions exchange information.

## Choose the next input

The final RMSNorm and language model head produce unnormalized scores called logits. For generation, projecting only the last hidden row reduces the score tensor from `[B,T,151936]` to `[B,1,151936]`. All prompt positions still pass through the decoder. Prefill processes the prompt and supplies the first answer. Each cached decode consumes one previously sampled token. Without caching, generation feeds back the whole growing sequence.

[Sampling](../../mini_infer/sampling.py) takes `[B,V]`. Temperature zero selects argmax. Positive temperature rescales scores. Top-k keeps at most k candidates. Top-p retains the shortest descending prefix reaching the specified probability mass. Multinomial sampling then draws an ID. Static batches require equal **tokenized** prompt lengths and retain their rows until the loop exits, even when one request encounters an end-of-sequence (EOS) ID early.

## Check the boundary

Run `uv run pytest -q tests/test_m0.py tests/test_sampling.py tests/test_engine.py`. [Causality and last-row tests](../../tests/test_m0.py) compare values. [Generation tests](../../tests/test_engine.py) record the exact IDs fed back. Predict the next input shapes for a length-three prompt and three outputs with caching off. They are widths 3, 4 and 5. That repeated history motivates M2.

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

## From a score to a decision

Take logits `[2,1,0]` for three tokens. At temperature one, exponentiation and normalization give about `[0.665,0.245,0.090]`. With top-p 0.8 the first candidate alone is insufficient. The first two together cross the threshold, so both survive. The implementation tests the cumulative mass **before** the candidate. Testing mass after inclusion would discard the token that first crosses the threshold.

At temperature zero the code takes a different branch and selects the largest logit. Two implementations returning scores `[1.001,1.000]` and `[1.000,1.001]` disagree on the ID even though no individual score moved by more than 0.001. Once sampled, the different ID changes the very next input. Save the first divergence when checking a benchmark.

## What you should remember

The sample is a decision about the next input. Its own key and value do not exist until the model consumes it.

[Contents](README.md) · [Next → 02 kv cache](02-kv-cache.md)
