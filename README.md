# mini-infer

**Learn how an LLM inference engine works, from the first token to GPU optimization.**

Why does a chatbot pause before the first word, then stream the rest? Why does a longer conversation need more memory? How can one GPU keep several conversations moving while it reads a new prompt?

mini-infer explores these questions by building a single-device inference engine for dense Qwen3 models in PyTorch. You can follow the code from a simple generation loop to techniques used in engines such as vLLM and SGLang. All 12 labs run on a CPU without model downloads.

[Read the illustrated tutorial](docs/tutorial/README.md) · [Try the first exercise](#start-learning-on-cpu) · [Documentation index](docs/index.md) · [Glossary](docs/tutorial/glossary.md) · [中文导读](docs/zh/README.md)

## How the engine works

The model predicts what could come next. The engine decides **which requests get to run, what they need to compute and what they can reuse**.

Imagine one person is halfway through an answer when another submits a long prompt. Each turn through the engine has three parts.

1. **Choose the work.** The [scheduler](mini_infer/scheduler/scheduler.py) decides how much of the new prompt can fit alongside the next token of the ongoing answer.
2. **Run the model.** The [runner](mini_infer/model_runner.py) groups the inputs. Attention reads each request’s history from memory and saves new results for later.
3. **Return predictions.** The engine selects a token for each request ready to produce one. It updates the requests, releases finished work and schedules another turn.

[![A scheduling decision becomes model inputs, attention reads and writes the cache, and sampling returns token IDs](docs/diagrams/01-engine.svg)](docs/diagrams/archify/01-engine.svg)

[Trace a request through the architecture](docs/architecture.md) · [Explore interactive diagrams](docs/diagrams/index.md) · [See the tensor shapes](docs/tensor-shapes.md)

## Key technologies, from first principles to GPU replay

A **token** is a piece of text represented by a number. Processing the prompt is **prefill**. Generating the rest of the answer one token at a time is **decode**. The [milestones](docs/milestones.md) show how the engine speeds up each part.

| Stage | Technology | What changes inside the engine |
|---|---|---|
| M0–M1 | [Qwen3 in PyTorch](docs/tutorial/01-model-and-generation.md) | Attention combines information from earlier tokens. Grouped-query attention lets several query heads share the same keys and values. Sampling turns the model’s scores into a token ID. |
| M2 | [KV caching](docs/tutorial/02-kv-cache.md) | Save keys and values at each layer so the next step can reuse earlier work. |
| M3 | [Continuous batching](docs/tutorial/03-continuous-batching.md) | Admit a new request as soon as a place opens in a running batch. |
| M4–M5 | [Paged KV storage](docs/tutorial/04-paged-kv-cache.md) and [FlashInfer](docs/tutorial/05-native-paged-attention.md) | Map each token to a free memory slot. FlashInfer’s GPU kernels read scattered slots directly through that map. |
| M6 | [Packed prefill](docs/tutorial/06-packed-prefill.md) | Place prompts of different lengths side by side. Offsets separate requests without padding every prompt to the longest one. |
| M7 | [Radix prefix caching](docs/tutorial/07-radix-prefix-cache.md) | Find matching token sequences in a tree so requests with the same opening instructions can reuse their computed history. |
| M8–M9 | [Chunked prefill](docs/tutorial/08-chunked-prefill.md) and [mixed batching](docs/tutorial/09-mixed-batching.md) | Divide a long prompt into smaller pieces and process them alongside ongoing decode steps. |
| M10 | [Batched KV writes and CUDA Graphs](docs/tutorial/10-cuda-graph.md) | Update many requests’ cache slots together. Replay a recorded sequence of GPU operations when the decode batch size matches. |

## What the benchmarks reveal

**12.65× the throughput on one fixed workload.** On an RTX 4070 Ti SUPER, Qwen3-0.6B went from **222 to 2,815 output tokens/s** between uncached generation and CUDA Graph replay. The same batch finished in **0.73 seconds instead of 9.21**. The two paths produced different text, so this measures speed at a fixed output length. It does not establish identical answers.

[![Throughput for five generation paths, from 222 tokens per second uncached to 2,815 with graph replay](docs/diagrams/29-generation.svg)](docs/diagrams/archify/29-generation.svg)

We sent 16 identical prompts together, each with 128 input and 128 output tokens. Each bar shows the median of five warmed BF16 runs, including tokenization and conversion back to text.

- **Where did the answers change?** The uncached and cached paths first chose different IDs at output token 51. The three paged paths agreed on every ID in all five runs. Within that group, batched writes and replay together delivered **3.17×** the throughput of ordinary paged execution.
- **Why did paged KV reach 887 tokens/s when contiguous KV reached 1,557?** All 16 requests grew together. The contiguous path appended the whole batch at once. Ordinary paged decode wrote each request separately at every layer. [Batching those writes](docs/benchmarks/README.md#why-did-paged-kv-trail-contiguous-kv) raised throughput to **1,711 tokens/s** with the same paged layout and FlashInfer, before graph replay.
- **What about waiting for the first token?** In a separate [eight-request experiment](benchmarks/results/validation/padded.json), refilling a padded batch as requests finished cut mean time to first token from **525 to 254 ms**. Four requests could run at once.

[See the timings and token comparisons](docs/benchmarks/results.md#end-to-end-text-generation) · [Reproduce the experiment](docs/benchmarks/README.md#from-uncached-generation-to-graph-replay) · [Explore all benchmarks](docs/benchmarks/README.md)

## Start learning on CPU

From the repository root on macOS or Linux, use Python 3.12, [uv](https://docs.astral.sh/uv/) and Make. Install dependencies once, then run the cache experiment offline.

```sh
make CUDA=0 sync
uv run --frozen python -m scripts.lab 2
```

The lab prints a short Python program and three rows of numbers. Before reading the last column, predict how many tokens the model has processed.

## Why do three output tokens take only two decode steps?

Imagine a prompt of three tokens, `[5, 8, 3]`. The model reads the whole prompt and predicts `17`. This first pass is called **prefill**. It already gave us the first output.

Each **decode** step feeds the last prediction back into the model. If the next predictions are `21` and `42`, which of those IDs has the model actually read when we stop?

[![Prefill reads 5, 8, 3 and predicts 17. Two decode steps read 17 and 21, ending with the prediction 42.](docs/diagrams/04-generation.svg)](docs/diagrams/archify/04-generation.svg)

The model has read five tokens. It never had to read `42`. At each layer, attention saves a **key** and a **value** for every position it has read. Together these form the **KV cache**. How long should that cache be after each pass?

### Check your prediction

Each row gives the start position, the exclusive end position and the cache length.

```text
0 3 3
3 4 4
4 5 5
```

Read the middle row as “process position 3 and keep four positions in memory.” The [lab](docs/tutorial/02-kv-cache.md) fixes the input IDs so both paths see the same history. It checks that the next-token scores, called **logits**, match a full pass within tolerance.

Without a cache, the model processes **3 + 4 + 5 = 12** positions across those passes. With a cache, it processes **3 + 1 + 1 = 5** new positions. Attention still reads older keys and values. The count alone cannot tell us the speedup.

**Try a change.** Save the printed Python block as `try_cache.py` in the repository root. Replace `[(0, 3), (3, 4), (4, 5)]` with `[(0, 3), (3, 5)]` and run `uv run --frozen python try_cache.py`. Both new positions should still pass the score check. Why can’t position 3 see position 4 even when they enter the model together? [Draw the attention mask](docs/tutorial/02-kv-cache.md).

## Explore further

Try finding a memory offset error with `uv run --frozen python -m scripts.lab 5`. Replace `5` with a lab number or omit it to run all twelve. [Read the book in order or offline](docs/tutorial/README.md).

<details>
<summary>Follow two requests through five scheduling steps</summary>

```sh
uv run --frozen python -m examples.trace_request
```

In this [five-step CPU trace](examples/trace_request.py), A is generating when B arrives with a seven-token prompt. Look for `B cursor 5 outputs []` in step 1. B reused two positions from an earlier request. Of the four positions the scheduler could process, A needed one, leaving three for B. That gets B to **2 + 3 = 5**. B must finish its prompt before it can emit anything.

Follow [the scheduler](mini_infer/scheduler/scheduler.py) into [the model runner](mini_infer/model_runner.py). At the end, only 17 of 32 slots are free. Did we leak 15 slots? Check the final line after eviction, then [walk through the ownership changes](docs/tutorial/11-integration-and-tradeoffs.md).

</details>

<details>
<summary>Generate text with a pretrained Qwen3 model</summary>

The [CPU example](examples/generate.py) asks Qwen3-0.6B to continue “The capital of France is”. It downloads the weights and tokenizer from Hugging Face on first use unless cached. Try changing the prompt or the output length.

```sh
make CUDA=0 run ARGS="python -m examples.generate"
```

</details>

<details>
<summary>Check correctness or try FlashInfer on an NVIDIA GPU</summary>

Run the small CPU tests with `make CUDA=0 test`. On NVIDIA Linux, check the [CUDA prerequisites](docs/quickstart.md) first, then compare the optional FlashInfer backend with the reference implementation.

```sh
make CUDA=1 sync
make CUDA=1 test-gpu
make CUDA=1 run ARGS="python -m examples.paged_attention"
```

[Testing report](docs/testing.md) · [Benchmark methods and output differences](docs/benchmarks/README.md) · [Supported configurations and limits](docs/limitations.md)

</details>

mini-infer draws on ideas from SGLang and vLLM. [Contributing](docs/contributing.md) · [Apache-2.0](LICENSE)
