# Inference engine milestones

Use the tags to compare two stages of the engine. The commit links open the original snapshots on GitHub. The chapters explain each idea using the current code.

| Stage | Idea | Tag | Commit | Chapter |
|---|---|---|---|---|
| M0 | Dense Qwen3 | `m00-model-foundation` | [f9be243](https://github.com/shenli/mini-infer/commit/f9be243) | [Model and generation](tutorial/01-model-and-generation.md) |
| M1 | Sampling and static batches | `m01-naive-generation` | [d7f1be1](https://github.com/shenli/mini-infer/commit/d7f1be1) | [Model and generation](tutorial/01-model-and-generation.md) |
| M2 | Incremental KV | `m02-kv-cache-baseline` | [99a28c5](https://github.com/shenli/mini-infer/commit/99a28c5) | [Incremental KV](tutorial/02-kv-cache.md) |
| M3 | Continuous admission | `m03-continuous-batching` | [b1d488e](https://github.com/shenli/mini-infer/commit/b1d488e) | [Continuous admission](tutorial/03-continuous-batching.md) |
| M4 | Paged storage | `m04-paged-kv-cache` | [e27ca7b](https://github.com/shenli/mini-infer/commit/e27ca7b) | [Paged storage](tutorial/04-paged-kv-cache.md) |
| M5 | Indexed attention | `m05-native-paged-attention` | [ddd7514](https://github.com/shenli/mini-infer/commit/ddd7514) | [Indexed attention](tutorial/05-native-paged-attention.md) |
| M6 | Packed prompts | `m06-packed-prefill` | [bfeaac6](https://github.com/shenli/mini-infer/commit/bfeaac6) | [Packed prompts](tutorial/06-packed-prefill.md) |
| M7 | Prefix sharing | `m07-radix-prefix-cache` | [313a41e](https://github.com/shenli/mini-infer/commit/313a41e) | [Prefix sharing](tutorial/07-radix-prefix-cache.md) |
| M8 | Chunk budgets | `m08-chunked-prefill` | [bd78ddb](https://github.com/shenli/mini-infer/commit/bd78ddb) | [Chunk budgets](tutorial/08-chunked-prefill.md) |
| M9 | Mixed execution | `m09-mixed-batching` | [6c24951](https://github.com/shenli/mini-infer/commit/6c24951) | [Mixed execution](tutorial/09-mixed-batching.md) |
| M10 | Decode replay | `m10-cuda-graphs` | [634a330](https://github.com/shenli/mini-infer/commit/634a330) | [Decode replay](tutorial/10-cuda-graph.md) |

M2 also has [contiguous KV](https://github.com/shenli/mini-infer/commit/b097825) at `m02-contiguous-kv-cache` and [preallocation](https://github.com/shenli/mini-infer/commit/5f59476) at `m02-preallocated-kv-cache`. The M3 tag points to the feature commit. Its merge is `7b2dd51`. M10’s implementation commit is `27c64a3` and its merge is the baseline for this documentation.

Inspect without switching branches.

```sh
git log --first-parent --oneline
git show m10-cuda-graphs:mini_infer/cuda_graph_runner.py
git diff --stat m08-chunked-prefill m10-cuda-graphs -- mini_infer
```

[Documentation index](index.md)
