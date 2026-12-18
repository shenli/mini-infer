# 00 · How many times does a model read its own answer?

You send a question to a chat window. The first piece of the answer takes a moment to appear. More pieces follow at almost regular intervals. Suppose the answer has three pieces. How many times did the model have to read a piece of its **own** answer?

Two, in the simplest generation loop. The first prediction comes from reading the question. To see exactly what gets reused, we will implement a pencil-and-paper model and count its calls. You need Python lists. You can leave PyTorch closed for now.

## What crosses the model boundary?

Give a program the text “red fox”. Before the model sees anything, a **tokenizer** turns the string into a sequence of integers. A vocabulary gives each permitted piece a number. One possible toy vocabulary contains “red”, “ fox” and “es”. The leading space is part of the second piece. If those entries have IDs 5, 8 and 3, “red foxes” becomes [5, 8, 3]. A different tokenizer could split the same string differently. These numbers are invented. Never feed one tokenizer’s IDs into another model simply because both use integers.

What would count as a useful answer from a model? It could return a single integer. But then we could never ask it how close the runner-up was, or deliberately sample a less likely ending. A more flexible interface gives one **score per vocabulary entry**. These scores are called logits. They can be negative. They need neither sum to one nor lie between zero and one.

![Toy vocabulary, token IDs, three final candidate scores and one selected output](../../diagrams/course/f00.1.svg)

*F00.1 · Follow the types. Only the tokenizer deals with text here. The score 4.2 and the chosen ID 17 have different units.*

A **forward pass** is one evaluation of the model on its inputs. A **sampler** turns scores into an ID. One policy called greedy decoding always takes a largest score. Given candidates 17, 21 and 42 with scores 4.2, 3.9 and −1, and all others lower, it chooses 17. The 4.2 never becomes part of the prompt. The integer 17 does.

## Run a model that fits in a dictionary

After [setup](../../quickstart.md), paste complete Python blocks into `uv run --frozen python` from the repository root, or save a block as a file and run it. The blocks marked **excerpt** show code inside a larger function. Numbered labs use the original stable command IDs, which differ from chapter numbers.

A dictionary keyed by the entire history makes a terrible language model. It is ideal for catching a bad loop. If the caller loses a token, the key will be missing. Before running this example, predict the longest key it will look up.

```python
def generate(limit, eos=None):
    history = [5, 8, 3]
    answers = {(5, 8, 3): 17, (5, 8, 3, 17): 21, (5, 8, 3, 17, 21): 42}
    output, calls = [], []
    for _ in range(limit):
        calls.append(tuple(history))
        token = answers[tuple(history)]
        output.append(token)
        if token == eos:
            break
        history.append(token)
    return output, calls

out, calls = generate(3)
print(out, calls)
assert [len(c) for c in calls] == [3, 4, 5]
assert generate(1)[0] == [17]
assert generate(0) == ([], [])
assert generate(3, eos=21)[0] == [17, 21]
```

The model in this exercise includes the greedy decision. We pass the entire growing sequence on each call. The first pass over the prompt is **prefill**. Each call to produce a subsequent output is a **decode step**. Feeding the result back into the next input makes generation *autoregressive*. An end-of-sequence marker (EOS) is an ordinary ID with a special interpretation for the loop. Changing the stopping rule leaves the dictionary untouched.

![Three predictions and the inputs a decoder with memory would consume](../../diagrams/04-generation.svg)

*F00.2 · Imagine keeping the result of processing the old inputs. Read the diagram’s new inputs, then find each at the end of a dictionary key. The answer 42 appears on the output side only.*

There are three counts worth keeping on paper. We emitted three IDs. We evaluated the model three times. We processed two previous predictions as new inputs. If a client asks for one more output, we finally have to process 42. This toy table has no entry for that history, so it raises a KeyError. A trained model instead uses learned numerical parameters, called weights, to generalize to unseen histories. During ordinary inference, generating another word changes the history while the weights remain fixed.

## Who owns the loop?

Open [Engine.generate_batch](../../../mini_infer/engine.py). Find the tokenizer, the call to `self.model`, the [sample function](../../../mini_infer/sampling.py), and the final conversion back to text. The [model](../../../mini_infer/models/qwen3.py) never checks the client’s requested answer length. The engine checks the available context space and the output limit. It can stop before the first forward even after tokenization. With room for one output, prefill alone is sufficient.

A model computes scores. An inference engine also decides which requests to run together and what intermediate results to keep. An inference server would handle network clients and disconnects. A serving platform might route requests among several servers and replace a failed worker. In this course you run an engine inside a Python process. A stopwatch around that process cannot tell you what a remote client experienced in a queue.

If the first input has 2,000 tokens, prefill can be expensive. Subsequent calls may process just one new input when the engine remembers enough. Time to first token therefore deserves its own measurement. A single average can hide a long initial pause or a bad stall halfway through an answer.

## Try a different stopping rule

Run `uv run --frozen pytest -q tests/test_engine.py -k "zero or eos"`. Inspect the fake model’s call list in [the tests](../../../tests/test_engine.py). What should the first call consume if the maximum is one and 17 itself is EOS? Could a client see an empty string after a forward?

<details>
<summary>Worked answer</summary>

The call consumes [5,8,3]. The engine records 17 and stops. Decoding with special tokens removed can hide EOS, so a blank string alone cannot tell you whether the model ran. Compare the call list with a zero-output run.

</details>

The toy table stores one integer at each key. The real model produces thousands of scores for multiple positions and requests at once. How can one array keep those meanings apart?

[Contents](../README.md) · [Next → 01 · When two arrays have the same shape and different answers](chapter-01-tensors.md)
