# Shape reference

Read `[B,T,H,D]` from the outside in. B is the number of rows, T sequence length, H head count and D head width. Q is query length, K visible key length, C physical capacity, L layer count, N the sum of query lengths and V vocabulary size. In packed mode logical request count B differs from the leading tensor dimension.

![Each pair of Q heads shares one KV head](diagrams/03-heads.svg)

*The tested Qwen/Qwen3-0.6B snapshot `c1899de289a04d12100db370d81485cdf75e47ca` sets L=28, hidden width 1,024, FFN width 3,072, Hq=16, Hkv=8, D=128, V=151,936 and context limit 40,960. The engine imposes its own smaller limit.*

| Stage | Device shape | Type and meaning |
|---|---|---|
| IDs, positions | [B,T] or [1,N] | int64, logical positions restart per request and include any past length |
| Embedding, residual | [B,T,1024] | Model dtype, same width after each addition |
| Split Q | [B,16,Q,128] | Project to 2,048 first, then reshape and transpose |
| New K, V | [B,8,Q,128] each | K rotated, V unrotated |
| Rotary cos, sin | [B,1,Q,64] | Computed in FP32 then cast, broadcast across heads |
| Reference scores | [B,16,Q,K] | Scale by 1/√128, mask with true for visible keys |
| Padded decode mask | [B,1,1,Kmax] | Boolean, excludes trailing fill columns per request |
| K or V pool | [L,C,8,128] | Per-layer view [C,1,8,128] for NHD pages |
| Page offsets, indices, last lengths | [B+1], [sum K], [B] | int32 on device, one valid token per page |
| Query offsets, last rows | [B+1], [B] | int32 then int64 for row selection. Tuple offsets stay on CPU for slicing. |
| Graph inputs | [B,1] IDs, [B,1] positions, [B] slots | Persistent int64 buffers updated in place |
| Logits | [B,T,V] or selected [B,1,V] | The head projects selected hidden states. Sampling receives [B,V]. |

The dense payload in bytes is `2 × L × B × T × Hkv × D × element_bytes`. Replace B × T by C for the pool. At BF16 each position costs 112 KiB. [The cache chapter](tutorial/part-02-basic-engine/chapter-07-kv-cache.md) shows why used rows, capacity and high-water marks differ.

Trace [Qwen3](../mini_infer/models/qwen3.py), [layers](../mini_infer/models/layers.py), [the numerical oracle](../mini_infer/attention/naive_backend.py) and [the FlashInfer adapter](../mini_infer/attention/flashinfer_backend.py).
