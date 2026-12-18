# Inference engine milestones

Use the tags to compare two stages of the engine. The commit links open the original snapshots on GitHub. The chapters explain each idea using the current code.

| Stage | Idea | Tag | Commit | Chapter |
|---|---|---|---|---|
| M0 | Dense Qwen3 | `m00-model-foundation` | [f9be243](https://github.com/shenli/mini-infer/commit/f9be243) | [Model](tutorial/part-01-foundations/chapter-03-qwen3.md) |
| M1 | Sampling and static batches | `m01-naive-generation` | [d7f1be1](https://github.com/shenli/mini-infer/commit/d7f1be1) | [Generation](tutorial/part-02-basic-engine/chapter-05-sampling.md) |
| M2 | Incremental KV | `m02-kv-cache-baseline` | [99a28c5](https://github.com/shenli/mini-infer/commit/99a28c5) | [Incremental KV](tutorial/part-02-basic-engine/chapter-07-kv-cache.md) |
| M3 | Continuous admission | `m03-continuous-batching` | [b1d488e](https://github.com/shenli/mini-infer/commit/b1d488e) | [Continuous admission](tutorial/part-03-serving/chapter-09-continuous-batching.md) |
| M4 | Paged storage | `m04-paged-kv-cache` | [e27ca7b](https://github.com/shenli/mini-infer/commit/e27ca7b) | [Paged storage](tutorial/part-04-memory-and-attention/chapter-11-paged-kv.md) |
| M5 | Indexed attention | `m05-native-paged-attention` | [ddd7514](https://github.com/shenli/mini-infer/commit/ddd7514) | [Indexed attention](tutorial/part-04-memory-and-attention/chapter-13-native-attention.md) |
| M6 | Packed prompts | `m06-packed-prefill` | [bfeaac6](https://github.com/shenli/mini-infer/commit/bfeaac6) | [Packed prompts](tutorial/part-04-memory-and-attention/chapter-14-packed-prefill.md) |
| M7 | Prefix sharing | `m07-radix-prefix-cache` | [313a41e](https://github.com/shenli/mini-infer/commit/313a41e) | [Prefix sharing](tutorial/part-04-memory-and-attention/chapter-15-radix-prefix.md) |
| M8 | Chunk budgets | `m08-chunked-prefill` | [bd78ddb](https://github.com/shenli/mini-infer/commit/bd78ddb) | [Chunk budgets](tutorial/part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md) |
| M9 | Mixed execution | `m09-mixed-batching` | [6c24951](https://github.com/shenli/mini-infer/commit/6c24951) | [Mixed execution](tutorial/part-05-scheduling-and-gpu/chapter-18-mixed-batching.md) |
| M10 | Decode replay | `m10-cuda-graphs` | [634a330](https://github.com/shenli/mini-infer/commit/634a330) | [Decode replay](tutorial/part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md) |

M2 also has [contiguous KV](https://github.com/shenli/mini-infer/commit/b097825) at `m02-contiguous-kv-cache` and [preallocation](https://github.com/shenli/mini-infer/commit/5f59476) at `m02-preallocated-kv-cache`. The M3 tag points to the feature commit. Its merge is `7b2dd51`. M10’s implementation commit is `27c64a3` and its merge predates the eager write wiring correction. See [the controlled comparisons](tutorial/part-05-scheduling-and-gpu/chapter-21-batched-writes.md).

Inspect without switching branches.

```sh
git log --first-parent --oneline
git show m10-cuda-graphs:mini_infer/cuda_graph_runner.py
git diff --stat m08-chunked-prefill m10-cuda-graphs -- mini_infer
```

[Documentation index](index.md)
