# 05 · Write the loop that turns scores into text

Suppose the model is certain that one answer is plausible and almost as certain about another. Should the engine always give the same reply? That is a policy choice. We will implement two policies and leave the weights alone.

Start from the last row of Chapter 03. For B sequences, T positions and a vocabulary of size V, full logits have shape [B,T,V]. The prediction following the prompt comes from column T−1 of the **time** axis. Calling `argmax` over time instead would tell you where each candidate scored highest. We want one candidate per request.

## First remove work we do not need

Look near the end of [Qwen3ForCausalLM.forward](../../../mini_infer/models/qwen3.py). With `last_token_only=True` on the ordinary dense path the model selects a single hidden position before projecting to vocabulary scores. The head returns [B,1,V]. Selecting `[:, -1, :]` produces [B,V].

At B = 1 and T = 512, keeping every row of 151,936 BF16 scores would occupy 148.375 MiB. Keeping one costs about 297 KiB. Earlier positions still traverse the decoder. Their representations supply the keys and values that make the last row meaningful.

## Choose among five candidates

Use logits equal to the natural logarithms of [40,30,15,10,5]. At temperature one the exponentials recover those weights and dividing by their sum gives probabilities [0.40,0.30,0.15,0.10,0.05]. Greedy decoding returns index zero. One random draw may choose another index.

![The same five candidates after top-k and nucleus filtering](../../diagrams/course/f05.1.svg)

*F05.1 · K = 3 retains total weight 85. At p = 0.75 the first two retained weights already exceed the cutoff after normalization.*

For a positive temperature τ, divide logits by τ before softmax. The odds of the first two candidates become (40/30) raised to 1/τ. Halving τ squares the odds. At exactly zero [sample](../../../mini_infer/sampling.py) takes an explicit argmax branch to avoid division by zero.

The remaining operations have an order. Top-k keeps k largest scores by scattering them into a tensor initially filled with negative infinity. The excluded entries then have zero probability. With k = 3, normalization gives approximately [0.471,0.353,0.176,0,0]. Top-p, or nucleus sampling, keeps the shortest descending prefix whose mass reaches p. With p = 0.75, candidate one takes cumulative mass from 0.471 to 0.824 and must be included.

Read the line `(cumulative_probs - sorted_probs) < params.top_p`. The subtraction checks the mass *before* each candidate. Removing this subtraction would accidentally discard the crossing candidate. The remaining weights are scattered back into vocabulary order. `torch.multinomial` can draw from unnormalized nonnegative weights. The final odds are 4 to 3.

```python
import torch
from mini_infer.sampling import SamplingParams, sample

x = torch.tensor([[40., 30., 15., 10., 5.]]).log()
assert sample(x, SamplingParams(temperature=0)).tolist() == [0]
assert sample(x, SamplingParams(top_k=1)).tolist() == [0]
torch.manual_seed(7)
draws = sample(x.expand(256, -1), SamplingParams(top_k=3, top_p=0.75))
assert set(draws.tolist()) <= {0, 1}
print(draws.bincount(minlength=5))
```

The test checks support. It does not demand an exact histogram from 256 samples. With k disabled, the first two probabilities add up to 0.70, so the third candidate is now needed. Try that change. A fixed seed initializes a stream of random choices. Changing which requests are batched together can change which draw belongs to which request.

## Assemble a minimal decoder

This standalone version uses a real tiny network from the [trace example](../../../examples/trace_request.py). It intentionally recomputes the entire history. Before running, predict the three input widths. Use integer IDs to inspect the loop without downloading a tokenizer.

```python
import torch
from examples.trace_request import tiny_engine
from mini_infer.sampling import SamplingParams, sample

@torch.inference_mode()
def decode(net, prompt, cap, eos=None):
    ids = torch.tensor([prompt])
    result, widths = [], []
    policy = SamplingParams(temperature=0)
    for _ in range(cap):
        widths.append(ids.size(1))
        scores = net(ids, last_token_only=True)[:, -1, :]
        chosen = sample(scores, policy)
        result.append(chosen.item())
        if result[-1] == eos:
            break
        ids = torch.cat([ids, chosen.unsqueeze(-1)], dim=1)
    return result, widths

net = tiny_engine().model
out, widths = decode(net, [5, 8, 3], 3)
print(out, widths)
assert widths == [3, 4, 5]
assert decode(net, [5, 8, 3], 3, out[0]) == (out[:1], [3])
```

The sampler returns [B]. `unsqueeze(-1)` supplies the time dimension for concatenation. The full [engine](../../../mini_infer/engine.py) also checks the context limit, supports ignoring EOS, and decodes only the output list with special tokens removed. The input list can contain a prediction intended for the next iteration even when that iteration never happens. If a cache is present, the *next* model input can shrink to the newly chosen column.

## Break the sampler on paper

Run `uv run --frozen pytest -q tests/test_sampling.py tests/test_engine.py`. Compare with the [M1 snapshot](https://github.com/shenli/mini-infer/tree/d7f1be18fdcc29978720f4eb8c5e7e26114120d6). Suppose a nucleus filter keeps only entries whose mass **after** inclusion is below 0.2. What happens with our five weights? Does changing the seed help?

<details>
<summary>Worked answer</summary>

The first candidate already exceeds 0.2. That broken filter returns no positive weights. A seed cannot repair the invalid distribution. The actual test against prior mass keeps at least the first candidate.

</details>

The loop calls `.item()` because it has one row. If four people are waiting, we can share the forward. What do we do when only one person is finished?

[Contents](../README.md) · [← 04 · What loads once, and what can change by a single bit?](../part-01-foundations/chapter-04-weights.md) · [Next → 06 · When does a bigger batch help?](chapter-06-static-batching.md)
