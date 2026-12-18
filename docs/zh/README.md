# 用一个请求读懂 mini-infer

如果你熟悉数据库或存储系统，可以从一个问题入手。用户刚拿到一个新 token，为什么它还没有对应的 KV？采样只选出了下一个输入的编号。模型下次读入这个编号时，各层才会计算它的键和值。因此，一个包含 4 个输入、3 个输出的已完成请求，通常只留下 6 个位置的 KV。

## 先在 CPU 上运行

在仓库根目录使用 Python 3.12、uv 和 Make。第一次运行真实模型需要下载 Qwen/Qwen3-0.6B。单元测试使用微型模型，可在依赖安装后离线运行。

```sh
make CUDA=0 sync
make CUDA=0 test
uv run --frozen python -m scripts.lab 2
```

[![调度器选择工作，执行器准备张量，模型写入并读取 KV 后再采样](../diagrams/01-engine.svg)](../diagrams/archify/01-engine.svg)

*从上往下读。调度器选出本轮任务，执行器准备输入，模型读写 KV。虚线箭头表示返回的数据。一次调度可能触发多次模型前向计算。*

## 六部分学习地图

可以先读[图解长文](../story.md)，再按问题读[完整英文课程](../tutorial/README.md)。章节号表示学习顺序，Lab 沿用第一版的编号。例如第 13 章的偏移量实验是 Lab 05。

| 章节 | 建议先在纸上算什么 |
|---|---|
| [00–04 基础](../tutorial/part-01-foundations/chapter-00-tokens.md) | 一个 token 在哪一步成为输入？交换两个轴会改变哪些地址？ |
| [05–08 基本引擎](../tutorial/part-02-basic-engine/chapter-05-sampling.md) | 生成三个 token 时，最后一个为什么还没有对应的 KV？ |
| [09–10 调度](../tutorial/part-03-serving/chapter-09-continuous-batching.md) | 一轮调度会产生几次模型调用？ |
| [11–16 显存与注意力](../tutorial/part-04-memory-and-attention/chapter-11-paged-kv.md) | 借用前缀时，哪些槽位可以回收？ |
| [17–21 执行优化](../tutorial/part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md) | 写入地址为何能变？回放前要更新哪些数据？ |
| [22–24 综合实践](../tutorial/part-06-synthesis/chapter-22-request-lifecycle.md) | 如何定位第一个不一致的输出，再核对性能结论？ |

## 三条阅读路线

- **先理解模型。** 从[张量与设备](../tutorial/part-01-foundations/chapter-01-tensors.md)开始，再看[模型与生成](../tutorial/part-01-foundations/chapter-03-qwen3.md)。注意 Qwen3-0.6B 的每个头有 128 个维度，不能直接用隐藏层宽度除以查询头数。
- **从存储看推理。** 依次阅读 [KV 内存预算](../tutorial/part-02-basic-engine/chapter-07-kv-cache.md)、[分页缓存](../tutorial/part-04-memory-and-attention/chapter-11-paged-kv.md)和[前缀复用](../tutorial/part-04-memory-and-attention/chapter-15-radix-prefix.md)。请求表保存逻辑位置到物理槽位的映射。多个请求可以借用同一个前缀，但释放请求时不能把借来的槽位还给分配器。
- **从调度看延迟。** [连续批处理](../tutorial/part-03-serving/chapter-09-continuous-batching.md)决定哪些请求可以运行，[分块预填充](../tutorial/part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md)限制每轮的新查询数，[混合批处理](../tutorial/part-05-scheduling-and-gpu/chapter-18-mixed-batching.md)把不同任务放进一次前向计算。[CUDA Graph](../tutorial/part-05-scheduling-and-gpu/chapter-20-cuda-graphs.md)只回放一次纯解码前向计算。地址固定的缓冲区每轮可以写入不同的槽位编号。

## 动手跟踪

十二个编号实验均不需要 GPU 或预训练权重。试试 `uv run --frozen python -m scripts.lab 5`，先猜偏移量改变后哪一个请求会读到错误的数据，再看程序输出。省略编号即可运行全部十二个实验。用 `uv run --frozen python -m examples.trace_request` 观察每一轮的输入、逻辑位置、物理槽位和已计算长度。

运行 `uv run pytest -q tests/test_lifecycle.py`，对照[第 22 章](../tutorial/part-06-synthesis/chapter-22-request-lifecycle.md)。请求 B 命中两个前缀位置，每轮共有四个查询名额。请求 A 解码占一个，B 第一轮就能把进度从 2 推到 5。此时 B 还没有输出。第二轮完成剩余两个位置后才能采样。

阅读[性能表](../benchmarks/results.md)时，先核对工作负载、精度和输入输出长度。Repeat 表示同一模式与第一次运行完全一致的次数。Δ 表示与表中第一行逐轮比较时出现差异的次数。即使每次运行都能复现自己的结果，两种模式也可能生成不同的 token。BF16 差异的原因仍待确认。

例如，在 RTX 4070 Ti SUPER 上用 BF16 同时处理 16 个请求，每个请求输入和输出各 128 个 token。[端到端实验](../benchmarks/results.md#end-to-end-text-generation)中，无缓存和 CUDA Graph 两条路径的吞吐量分别为每秒 222 和 2,815 个输出 token，相差 12.65 倍。但两者从第 51 个输出 token 开始出现分歧。若只比较五轮输出都完全一致的三条分页路径，从普通分页执行到图回放，吞吐量提高到原来的 3.17 倍。

[中英术语表](glossary.md) · [英文教程目录与离线版](../tutorial/README.md) · [测试记录](../testing.md)
