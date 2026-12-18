# 04 · What loads once, and what can change by a single bit?

You have the same model name as a colleague. Their program finishes “The capital of …” differently. Before inspecting the sampler, ask what “same model” guarantees. Did you load the same revision? Did both programs use the same tokenizer and input IDs? Did the two devices store identical numerical values?

We will separate four decisions that a single convenience function can hide. Keep the vocabulary table from Chapter 03 in mind. A checkpoint must tell us how to build that table and what numbers to put in it.

## Open the directory

[load_model](../../../mini_infer/models/weights.py) accepts a local directory or a Hub ID. For a remote model it asks for `config.json` and `model.safetensors`. The configuration describes the architecture, including how many heads and layers to construct. Safetensors stores named arrays with shapes, dtypes and values. A model initialized from configuration alone has the right machinery and untrained numbers. It can pass a shape test while generating nonsense.

The [engine constructor](../../../mini_infer/engine.py) separately loads a tokenizer and a generation configuration. The latter supplies EOS IDs here. A tokenizer may handle spaces, multilingual input and special symbols in ways that cannot be reconstructed from the embedding matrix. Capture the actual input IDs when debugging. Two prompts that look alike on screen might exercise different rows.

![A checkpoint is loaded once and the device parameters supply multiple forwards](../../diagrams/course/f04.1.svg)

*F04.1 · The upper path runs when constructing the model. Only the lower path repeats for successive predictions.*

Read the end of the loader as a sequence of obligations. This excerpt omits the earlier tied-key checks.

*Source excerpt*

```python
model = Qwen3ForCausalLM(config).to(dtype=dtype)
model.load_state_dict(state, strict=True)
model = model.to(device=device)
if config.tie_word_embeddings:
    model.lm_head.weight = model.model.embed_tokens.weight
return model.eval()
```

The checkpoint is read on CPU. Casting the constructed module sets the parameter dtype into which values are loaded. Strict loading catches missing or unexpected names. For tied embeddings, the loader can provide one missing alias from the other and rejects conflicting stored values. The last assignment ensures both attributes share the same parameter after device transfer. Evaluation mode selects inference behavior in modules. Disabling gradient bookkeeping is a separate operation, handled for generation by `torch.inference_mode`.

A width-1,024 table with 151,936 rows contains 155,582,464 elements. At two bytes each that is 296.75 MiB. A second reference to those same bytes costs no second table. Temporary CPU checkpoint storage, device activations, attention workspace and allocator reservations make process peak memory a different quantity. This loader expects the supported Qwen3 layout and a single weight file. A sharded or quantized directory needs a loader that understands it.

## What is lost in a cast?

A floating-point number stores a sign, an exponent that sets the scale and fraction bits that discriminate nearby values at that scale. For normal numbers there is also an implicit leading bit. Just above one, adjacent representable values are separated by 2 raised to minus the number of fraction bits.

![A 32-bit field and two contrasting 16-bit layouts drawn at one scale](../../diagrams/course/f04.2.svg)

*F04.2 · Compare the exponent widths vertically. Compare the fraction widths of the two shorter formats horizontally.*

FP32 uses 1, 8 and 23 bits. BF16 uses 1, 8 and 7. FP16 uses 1, 5 and 10. BF16 retains a wide range of magnitudes. FP16 distinguishes more values near one but overflows sooner. The Python [configuration](../../../mini_infer/config.py) takes a `torch.dtype` such as `torch.bfloat16`. A command-line spelling must be parsed into that object.

Casting existing parameters changes their representation. Training changes parameters using an optimization rule. A quantized checkpoint can require separate scales, packing and special kernels. Asking this loader for a half-width floating dtype does not implement such a format.

## Make a disagreement you can explain

Predict the winning index in each row before running this standalone CPU example.

```python
import torch

x = torch.tensor([[1.0, 1.001]])
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    y = x.to(dtype).float()
    print(dtype, y.tolist(), y.argmax(-1).item())
    torch.testing.assert_close(y, x, atol=0.002, rtol=0)
assert x.argmax().item() == 1
assert x.bfloat16().argmax().item() == 0
```

The BF16 spacing here is 1/128. Both scores become one and argmax returns the first maximum. FP16 still distinguishes them. Returning to FP32 cannot recreate the missing distinction. This example offers a possible mechanism for disagreement. To diagnose a real incident we would have to observe the first differing scores on the **same history**.

A tensor’s storage type also leaves room for choices during arithmetic. The [naive attention implementation](../../../mini_infer/attention/naive_backend.py) requests FP32 softmax and casts the probabilities back for the value product. Changing the order of additions in a reduction can affect rounding. For a direct test in FP32, compute (100,000,000 + 1) − 100,000,000 and compare it with (100,000,000 − 100,000,000) + 1. The first addition can discard the unit.

## Check a real model

The [reference test](../../../tests/test_qwen3_reference.py) feeds identical IDs for three prompts, including Chinese text, through the local model and Transformers in FP32. The reference uses eager attention with caching disabled. It compares every logit using absolute and relative tolerances of 0.001. Run `uv run --frozen pytest -qs tests/test_qwen3_reference.py` with a cached checkpoint or permission to download. For an offline alternative run `uv run --frozen pytest -q tests/test_m0.py`. The [validation record](../../rewrite/review.md) distinguishes the hardware runs.

Is passing that floating-point comparison enough to guarantee the next hundred greedy IDs? If every candidate score differs from its reference by at most e, how large must the top-two gap be for one decision to be safe?

<details>
<summary>Worked answer</summary>

A gap strictly greater than 2e suffices. The winner can drop by e while the runner-up rises by e. A tolerance test alone provides no lower bound on the gap. Feed one different ID back and every subsequent comparison is on a different input. Use an absolute bound for this argument, including the relative contribution if the test uses one.

</details>

We now have scores. We still need to decide how to turn them into a reproducible sequence of inputs.

[Contents](../README.md) · [← 03 · How does Qwen3 turn a token into scores?](chapter-03-qwen3.md) · [Next → 05 · Write the loop that turns scores into text](../part-02-basic-engine/chapter-05-sampling.md)
