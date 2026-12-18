# 07 · Share a prefix without freeing it twice

Two requests begin with the same system message. Once the first finishes, the second could reuse those vectors. Reusing them safely requires a longer-lived owner than either request.

[![A compressed edge splits after token 11 into two suffixes](../diagrams/18-radix.svg)](../diagrams/archify/18-radix.svg)

*The branch starts at the first differing token. Splitting changes the CPU tree. No layer tensor moves.*

## Find the canonical mapping

Insert tokens `[10,11,12,13]` backed by slots `[7,3,20,9]`. A radix tree compresses an unbranched path into one edge. Now insert `[10,11,14,15]`. [RadixCache.match_prefix](../../mini_infer/kv_cache/radix_cache.py) looks up a child by its first token and compares the rest. Here the common length is two. Splitting creates a shared edge for 10 and 11, with the old final two tokens below it. Insertion attaches a second child for 14 and 15.

Suppose the second request ran concurrently before the first finished and allocated `[30,31,25,26]`. Its canonical mapping becomes `[7,3,25,26]`. Slots 30 and 31 duplicate existing entries. Only 25 and 26 transfer to tree ownership. Releasing all four would leave dangling references. Retaining all four would leak two.

A later arrival gets a different path through the code. [PagedKVCacheManager.admit](../../mini_infer/kv_cache/manager.py) matches `prompt_ids[:-1]`, pins the matched path and attaches borrowed slots to a new mapping. Even a complete prompt hit leaves the final token to compute its logits. For a one-token prompt the lookup prefix is empty. Prefix matching compares actual token IDs, so a different early token blocks reuse even if later words agree.

## Track who can release what

[![Borrowed slots stay pinned until finish and the new suffix becomes evictable](../diagrams/19-ownership.svg)](../diagrams/archify/19-ownership.svg)

*This time the second writer saw the prefix at admission. It never owned slots 7 and 3.*

A pin increments reference counts along the path. Splitting a pinned edge copies its count to the new ancestor. Without that step, a later eviction might reclaim the ancestor while an active request still reads it. At finish the manager first verifies equal computed lengths across layers. It inserts the computed portion of prompt plus generated IDs. With four prompt tokens and three outputs, normally six positions have KV. The seventh token was sampled but never consumed.

[Release](../../mini_infer/kv_cache/paged.py) skips the borrowed prefix, frees owned slots outside the retained suffix and removes the mapping. The manager unpins the old path. Abort skips insertion. When space runs short, an LRU heap selects unpinned leaves by last access. Removing one edge may free more slots than requested and expose its parent as the next candidate. Only after detaching an edge may its indices return to the allocator.

## Check the boundary

Run `uv run pytest -q tests/test_radix_cache.py tests/test_prefix_cache.py tests/test_kv_cache_manager.py`. In [the engine reuse test](../../tests/test_prefix_cache.py), the warm request computes one new prompt token. Compare capacity 8 with 32. After both runs the active mapping is empty even though six slots remain cached. Asking for the whole pool evicts them.

The [serial M7 sweep](../benchmarks/results.md) reused 29,760 tokens for 32 requests sharing 960 tokens each. The first request was cold. The zero-sharing control shows the overhead without useful hits.

## Lab 07 · Make a split while a reader is active

Pin the original path before inserting the second request. The new shared node needs the old pin too. Predict which slots can be reclaimed if a third request asks for the entire pool.

```python
from mini_infer.kv_cache.radix_cache import RadixCache

tree = RadixCache()
a = tree.insert([10, 11, 12, 13], [7, 3, 20, 9])
tree.pin(a.last_node)
b = tree.insert([10, 11, 14, 15], [30, 31, 25, 26])
assert b.redundant_slots == (30, 31)
assert b.slot_ids == (7, 3, 25, 26)
assert tree.protected_size == 4
assert tree.evict(100) == (25, 26)
tree.unpin(a.last_node)
assert tree.evict(100) == (20, 9, 7, 3)
```

Thirty and thirty-one never became canonical. They do not appear in either eviction. The manager must free those duplicates when it closes B. The first eviction can only remove B’s suffix, even with an arbitrarily large requested amount. The second first removes A’s suffix, then the now-childless ancestor. Whole-edge eviction explains why asking for one slot can sometimes return two.

## Read the experiment · Why didn’t all 32 requests hit?

[![Serial prefill with a 960-token shared prefix, cache disabled versus enabled](../diagrams/m7-prefix.svg)](../diagrams/archify/m7-prefix.svg)

*All requests use 1,024 prompt tokens. A unique marker after the common prefix prevents longer accidental matches.*

Write down the expected saved rows before opening the [serial experiment](../../benchmarks/results/m7/m7-prefill-p960-on.json). There are 31 warm prompts, so 31 × 960 = 29,760 reused positions. That leaves 3,008 computed. Now start [four](../../benchmarks/results/m7/m7-serving-b4-on.json) or [eight](../../benchmarks/results/m7/m7-serving-b8-on.json) equal-length requests together. Each first group arrives before a completed request has inserted the common prefix. The corresponding counts are 28 × 960 = 26,880 and 24 × 960 = 23,040. This engine publishes on finish.

The multi-request runs ask for 128 output tokens, so their rates cannot be compared directly with the one-output experiment. Compare cache-on with cache-off at the same running limit. At eight, a 70.3% prompt hit rate moved output throughput from 508.73 to 552.99 tok/s. Reuse avoids prefill rows. All those later decode queries still need to read the long prefix.

## What you should remember

Mappings describe who can read a slot. Ownership determines who can free it. A prefix can have many readers and exactly one retained copy.

[Contents](README.md) · [Next → 08 chunked prefill](08-chunked-prefill.md)
