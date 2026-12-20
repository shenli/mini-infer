# 15 · When can two requests share a prefix?

Two documents have the same final paragraph. Can the engine skip those tokens the second time? Now make the documents begin with the same instructions and end differently. Why is this version easier?

In Chapter 07 we changed a middle token and found that a later key could change, even when its own token and position stayed constant. Causal attention makes an **unchanged prefix** a special case. With the same model parameters, position rules and tokenization, the computation up to the first difference can be reused. Matching a common substring elsewhere carries no such guarantee.

## Choose a key for the cache

A dictionary keyed by whole prompts would miss [10,11,13] after processing [10,11,12]. Storing every possible prefix as a separate tuple gives a length-n history n keys containing a total of n(n+1)/2 IDs if copied literally. A trie shares each initial path. A radix tree goes further by compressing runs that do not branch into a single edge. Each edge here holds both a token sequence and a parallel slot sequence. The actual KV vectors stay in the memory pool.

Imagine the tree already holds [10,11,12] → [7,3,20]. Another request computed [10,11,13] independently in [21,22,23]. Which physical rows should a third request find?

![Before split, common compressed edge and two children with their canonical slots](../../diagrams/course/f15.1.svg)

*F15.1 · Read the token IDs above their slots. Both branches keep slots 7 and 3 for the shared prefix. Which of the three offered slots survives the split?*

## Make lookup change the tree

Read [RadixCache.match_prefix](../../../mini_infer/kv_cache/radix_cache.py). At each node use the first remaining ID to select a child. Compare its compressed edge against the remaining input with `_common_prefix_len`. If the whole edge matches, collect its slots and descend. If the match ends inside the edge, `_split_node` creates the common ancestor, shortens the old edge and repairs the parent links. This lets lookup return a node at exactly the matched boundary. Even a query can change the **shape** of the tree.

```python
from mini_infer.kv_cache.radix_cache import RadixCache

tree = RadixCache()
a = tree.insert([10,11,12], [7,3,20])
b = tree.insert([10,11,13], [21,22,23])
assert b.matched_len == 2
assert b.slot_ids == (7,3,23)
assert b.redundant_slots == (21,22)
for ids, slots in [
    ([10,11,12], (7,3,20)), ([10,11,13], (7,3,23)),
    ([10,11,99], (7,3)), ([10], (7,)), ([], ()), ([9,11,12], ())
]:
    hit = tree.match_prefix(ids)
    assert hit.slot_ids == slots
    print(ids, hit.matched_len, slots)
assert tree.cached_size == 4
```

The lookup for [10] splits the common edge once more. The cached count stays four. The loop visits the matched path and compares its component tokens. It never scans the hidden vectors at all layers. A full result includes the node needed for protection and the slots needed by attention.

Insertion first performs that match. Existing rows win for the matched span. Only the unmatched suffix becomes a new child. The returned canonical mapping is the concatenation of the old slots and the incoming suffix. An incoming slot already equal to the canonical slot is a reference to the same row. Treating every matched slot as a disposable duplicate could free shared storage. The tree reports differences. The owner decides what may be released.

## Why deliberately miss the final token?

Suppose [10,11,12] is entirely in the tree. The next client asks for an answer to exactly [10,11,12]. We have saved the layer keys and values. Where are the final vocabulary scores? We discarded them after sampling. Reusing all three positions would leave an empty query and no final hidden row to project.

[Admission](../../../mini_infer/kv_cache/manager.py) therefore looks up `prompt_ids[:-1]`. Reuse [7,3], assign a private destination for 12 and run one new query at absolute position two. The final query reads the saved prefix and its own new key. A one-token prompt has no eligible prefix under this policy. A system that saved additional state sufficient to reproduce the logits could choose a different trade-off.

Run `uv run --frozen pytest -q tests/test_radix_cache.py tests/test_prefix_cache.py`. Distinguish a raw tree match from the engine’s shorter lookup in [the reuse test](../../../tests/test_prefix_cache.py). Read [SGLang’s RadixAttention paper](https://arxiv.org/abs/2312.07104) for a broader design. Our index assumes a single compatible model. Sharing across different weights or adapters would require additional identity checks.

## Read the experiment · Why didn’t all 32 requests hit?

![Serial prefill with a 960-token shared prefix, cache disabled versus enabled](../../diagrams/m7-prefix.svg)

*F15.2 · All requests use 1,024 prompt tokens. A unique marker after the common prefix prevents longer accidental matches.*

Write down the expected saved rows before opening the [serial experiment](../../../benchmarks/results/m7/m7-prefill-p960-on.json). There are 31 warm prompts, so 31 × 960 = 29,760 reused positions. That leaves 3,008 computed. Now start [four](../../../benchmarks/results/m7/m7-serving-b4-on.json) or [eight](../../../benchmarks/results/m7/m7-serving-b8-on.json) equal-length requests together. Each first group arrives before a completed request has inserted the common prefix. The corresponding counts are 28 × 960 = 26,880 and 24 × 960 = 23,040. This engine publishes on finish.

The multi-request runs ask for 128 output tokens, so their rates cannot be compared directly with the one-output experiment. Compare cache-on with cache-off at the same running limit. At eight, a 70.3% prompt hit rate moved output throughput from 508.73 to 552.99 tok/s. Reuse avoids prefill rows. All those later decode queries still need to read the long prefix.

In [the M7 tables](../../benchmarks/results.md) the serial workload uses BF16 on the validation GPU, two warmups and five runs. At zero shared tokens the rate moves from 41.37 to 41.27 output tokens/s. At 960 it moves from 41.37 to 85.41. Each request emits exactly one token. The 90.8% reduction in prompt rows leaves final queries, reads and scheduling work. A hit rate is a measure of reuse, not an estimate of elapsed time saved.

## Test a suspicious hit

Request X ends with [10,11,12] after a different leading token. The tree already contains [10,11,12] at the root. Can you start matching from the second token? What about a chat template that adds an invisible initial marker?

<details>
<summary>Worked answer</summary>

Both cases change the left context and potentially the positions. Start from the actual encoded sequence at the root. Token strings displayed to the user are insufficient evidence of equality.

</details>

If the tree can outlive its writer and serve several readers, who is allowed to return a slot to the allocator?

[Contents](../README.md) · [← 14 · Pack work without joining conversations](chapter-14-packed-prefill.md) · [Next → 16 · Who can give a slot back?](chapter-16-ownership.md)
