# 16 · Who can give a slot back?

A pool has 32 slots. The queue is empty, every request has finished, yet the allocator reports only 17 free. Is the engine leaking 15 slots? Before looking for a leak, make a ledger of **unique physical rows** and identify who can relinquish each one.

An address list is a set of references in logical order. It proves neither ownership nor permission to free. This distinction is familiar in a database buffer pool. A reader may hold a page in use while the cache decides how long to retain it. Here a single logical slot protects rows in every layer.

## Count one owner for each physical row

Use three disjoint categories. A free slot belongs to the allocator. A private slot belongs to an active request, including a reservation that has not been written. A retained slot belongs to the prefix tree, even when one or more active requests borrow it. Thus

```text
capacity = free + private (including reservations) + retained
retained = protected + evictable
```

If two readers each reference the same four tree slots, their mappings contain eight entries, but only four physical slots are retained. A pin changes protection, not the total. Reclaimable capacity includes free and evictable rows. It excludes pinned rows and private work in progress.

![A request borrows a prefix, appends private work and returns the borrowed references](../../diagrams/19-ownership.svg)

*F16.1 · Follow the owner of slots 7 and 3 before and after the borrower closes. A pin prevents eviction but never gives the borrower permission to free those slots.*

## Follow the manager, including the error path

1. [PagedKVCacheManager.admit](../../../mini_infer/kv_cache/manager.py) creates an active cache. On a hit it pins the matched path and calls `attach_prefix`. The receiving mapping has to be empty. Its per-layer lengths start at the already computed prefix length.
2. `ensure_capacity` computes the shortage against the allocator’s available slots. If necessary it asks the tree for evictable slots, frees those returned, then checks again. It can fail. No active reader is forced out to satisfy the request.
3. On normal completion the [engine](../../../mini_infer/engine.py) supplies the prompt and generated IDs. The manager checks layer agreement, bounds the insert by the computed length and available IDs, and inserts only that prefix. Four input tokens plus three predictions usually give six computed positions. Two predictions were fed back. The final one was not.
4. The closing path retains the newly inserted suffix. [The private release helper](../../../mini_infer/kv_cache/paged.py) skips borrowed positions and returns private duplicates or unused slots. The manager removes the pin and active record. Another close on this cache is an error.
5. `abort` closes without publishing new work. It must return private reservations even if the layer writes never happened. This explicit operation does not mean every exception automatically restores the state of a full engine step. There is no transaction spanning all device writes, admission and sampling.

Notice what happens to two concurrent writers from Chapter 15. A second mapping [21,22,23] may contain *only private* allocations. If [7,3] has become canonical since admission, insertion matches two positions. The manager retains just [23] and releases 21 and 22. A later borrower [7,3,24] skips [7,3] during release. The matched length at finish and the borrowed length at admission need not agree.

## Force a capacity failure

This CPU exercise uses a four-slot pool and one layer. All three positions of a completed request are later borrowed by a longer prompt. Can eviction make two free places?

```python
import torch
from mini_infer.kv_cache.manager import PagedKVCacheManager

m = PagedKVCacheManager(num_layers=1, capacity=4, num_kv_heads=1,
    head_dim=1, dtype=torch.float32, device="cpu", enable_prefix_cache=True)
a = m.admit(0)
m.reserve(a, 3)
x = torch.ones(1, 1, 3, 1)
a.write(0, x, x)
m.finish(a, [10,11,12])
b = m.admit(1, prompt_ids=[10,11,12,13], reuse_prefix=True)
assert b.borrowed_prefix_len == 3 and m.reclaimable_size == 1
try:
    m.ensure_capacity(2)
except RuntimeError:
    print("The reader protects all three cached slots")
else:
    raise AssertionError("Pinned slots were reclaimed")
m.reserve(b, 1)
m.abort(b)
assert m.available_size == 1 and m.evictable_size == 3
assert not m.request_pool.mapping
m.ensure_capacity(4)
assert m.available_size == 4
```

A missing mapping after abort tells us the reader went away. A free count of one tells us only its private slot came back immediately. The next capacity request can now reclaim all three retained slots. Check [the manager tests](../../../tests/test_kv_cache_manager.py) for duplicate insertion and double release.

## Which edge can be evicted?

[RadixCache.evict](../../../mini_infer/kv_cache/radix_cache.py) considers unpinned leaves, using a heap ordered by recorded access time. It removes whole edges, which can free more than the requested shortage. An ancestor can become eligible when its last child disappears. This policy differs from ordering individual token rows by their last GPU read. An active descendant must keep its ancestors alive too. When an edge splits, the new shared ancestor inherits the old protection count.

Run `uv run --frozen python -m scripts.lab 7`. The four-token example below extends the split in Chapter 15 with one more position in each branch.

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

## Reconcile a quiet engine

Run `uv run --frozen python -m examples.trace_request`. At the end of step 3 there are 19 free and 7 retained slots. How many private slots does B own? At step 5 there are 17 free and 15 retained. Which observation would change a harmless cache into evidence of a cleanup bug?

<details>
<summary>Worked answer</summary>

At step 3 the difference is six. B’s eight-position mapping also refers to two retained slots. At step 5 zero private slots remain. With no active pins, requesting capacity 32 should evict the retained entries and restore all 32 free slots. The trace does so. A failed recovery or dangling active mapping would require investigation.

</details>

We know how much work a long prompt can retain. We have yet to decide how much of that work it should perform while another request waits for its next word.

[Contents](../README.md) · [← 15 · When can two requests share a prefix?](chapter-15-radix-prefix.md) · [Next → 17 · How much prompt work fits between two words?](../part-05-scheduling-and-gpu/chapter-17-chunked-prefill.md)
