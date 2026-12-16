import pytest

from mini_infer.kv_cache.radix_cache import RadixCache, _common_prefix_len

@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([], [], 0),
        ([1, 2], [], 0),
        ([1, 2], [3, 4], 0),
        ([1, 2], [1, 2], 2),
        ([1, 2, 3], [1, 2, 4], 2),
        ([1, 2], [1, 2, 3], 2),
    ],
)
def test_common_prefix_len(a, b, expected):

    assert _common_prefix_len(a, b) == expected


def test_empty_cache():

    cache = RadixCache()

    result = cache.match_prefix([10, 11])

    assert result.matched_len == 0
    assert result.slot_ids == ()
    assert result.last_node is cache.root

def test_insert_and_exact_match():

    cache = RadixCache()

    inserted = cache.insert(
        [10, 11, 12],
        [7, 3, 20],
    )

    assert inserted.matched_len == 0
    assert inserted.slot_ids == (7, 3, 20)
    assert inserted.redundant_slots == ()

    result = cache.match_prefix(
        [10, 11, 12]
    )

    assert result.matched_len == 3
    assert result.slot_ids == (7, 3, 20)
    assert result.last_node is inserted.last_node

def test_partial_match():

    cache = RadixCache()

    inserted = cache.insert(
        [10, 11, 12, 13],
        [7, 3, 20, 9],
    )

    original_node = inserted.last_node

    result = cache.match_prefix(
        [10, 11, 99]
    )

    assert result.matched_len == 2
    assert result.slot_ids == (7, 3)

    prefix = cache.root.children[10]

    assert prefix.token_ids == (10, 11)
    assert prefix.slot_ids == (7, 3)

    suffix = prefix.children[12]

    assert suffix.token_ids == (12, 13)
    assert suffix.slot_ids == (20, 9)

    assert suffix is original_node
    assert suffix.parent is prefix
    assert prefix.parent is cache.root

    # The original sequence is still accessible.
    assert cache.match_prefix(
        [10, 11, 12, 13]
    ).slot_ids == (7, 3, 20, 9)

def test_insert_branch():

    cache = RadixCache()

    cache.insert(
        [10, 11, 12, 13],
        [7, 3, 20, 9],
    )

    result = cache.insert(
        [10, 11, 14, 15],
        [7, 3, 25, 26],
    )

    assert result.matched_len == 2
    assert result.redundant_slots == ()

    prefix = cache.root.children[10]

    assert len(prefix.children) == 2
    assert set(prefix.children) == {12, 14}

    assert cache.match_prefix(
        [10, 11, 12, 13]
    ).slot_ids == (7, 3, 20, 9)

    assert cache.match_prefix(
        [10, 11, 14, 15]
    ).slot_ids == (7, 3, 25, 26)


def test_extend_prefix():

    cache = RadixCache()

    cache.insert(
        [1, 2, 3],
        [10, 11, 12],
    )

    result = cache.insert(
        [1, 2, 3, 4, 5],
        [10, 11, 12, 13, 14],
    )

    assert result.matched_len == 3
    assert result.slot_ids == (
        10, 11, 12, 13, 14
    )

    assert cache.match_prefix(
        [1, 2, 3, 4, 5, 6]
    ).matched_len == 5


def test_duplicate_slots():

    cache = RadixCache()

    cache.insert(
        [10, 11],
        [7, 3],
    )

    result = cache.insert(
        [10, 11, 12],
        [40, 41, 42],
    )

    assert result.matched_len == 2

    assert result.slot_ids == (
        7, 3, 42
    )

    assert result.redundant_slots == (
        40, 41
    )

    assert cache.match_prefix(
        [10, 11, 12]
    ).slot_ids == (7, 3, 42)


def test_duplicate_insert():

    cache = RadixCache()

    first = cache.insert(
        [1, 2, 3],
        [10, 11, 12],
    )

    second = cache.insert(
        [1, 2, 3],
        [20, 21, 22],
    )

    assert second.matched_len == 3
    assert second.slot_ids == (10, 11, 12)
    assert second.redundant_slots == (20, 21, 22)

    assert second.last_node is first.last_node

    assert len(cache.root.children) == 1

def test_disjoint_sequences():

    cache = RadixCache()

    cache.insert([1, 2], [10, 11])
    cache.insert([3, 4], [12, 13])

    assert len(cache.root.children) == 2

    assert cache.match_prefix(
        [1, 2, 3]
    ).slot_ids == (10, 11)

    assert cache.match_prefix(
        [3, 4, 5]
    ).slot_ids == (12, 13)

    assert cache.match_prefix(
        [99]
    ).matched_len == 0

def test_split_internal_node():

    cache = RadixCache()

    cache.insert(
        [1, 2, 3, 4],
        [10, 11, 12, 13],
    )

    cache.insert(
        [1, 2, 3, 5],
        [10, 11, 12, 14],
    )

    internal_node = cache.root.children[1]

    result = cache.match_prefix([1, 2])

    assert result.slot_ids == (10, 11)

    assert result.last_node.children[3] is internal_node

    assert internal_node.token_ids == (3,)
    assert set(internal_node.children) == {4, 5}

    assert cache.match_prefix(
        [1, 2, 3, 4]
    ).slot_ids == (10, 11, 12, 13)

    assert cache.match_prefix(
        [1, 2, 3, 5]
    ).slot_ids == (10, 11, 12, 14)

def test_invalid_insert():

    cache = RadixCache()

    with pytest.raises(ValueError):
        cache.insert(
            [1, 2, 3],
            [10, 11],
        )

    assert cache.root.children == {}


def test_pin_and_unpin():

    cache = RadixCache()

    result = cache.insert(
        [1, 2, 3],
        [10, 11, 12],
    )

    node = result.last_node

    assert node.ref_count == 0

    cache.pin(node)

    assert node.ref_count == 1
    assert cache.protected_size == 3
    assert cache.evictable_size == 0

    cache.unpin(node)

    assert node.ref_count == 0
    assert cache.protected_size == 0
    assert cache.evictable_size == 3

def test_shared_prefix_ref_count():

    cache = RadixCache()

    a = cache.insert(
        [10, 11, 12, 13],
        [7, 3, 20, 9],
    )

    b = cache.insert(
        [10, 11, 14, 15],
        [7, 3, 25, 26],
    )

    cache.pin(a.last_node)
    cache.pin(b.last_node)

    prefix = cache.root.children[10]

    assert prefix.ref_count == 2

    assert a.last_node.ref_count == 1
    assert b.last_node.ref_count == 1

    assert cache.cached_size == 6
    assert cache.protected_size == 6
    assert cache.evictable_size == 0

    cache.unpin(a.last_node)

    assert prefix.ref_count == 1
    assert a.last_node.ref_count == 0

    assert cache.protected_size == 4
    assert cache.evictable_size == 2

    cache.unpin(b.last_node)

    assert prefix.ref_count == 0
    assert cache.protected_size == 0
    assert cache.evictable_size == 6

def test_split_pinned_node():

    cache = RadixCache()

    result = cache.insert(
        [10, 11, 12, 13],
        [7, 3, 20, 9],
    )

    original = result.last_node

    cache.pin(original)

    assert original.ref_count == 1

    match = cache.match_prefix([10, 11])

    prefix = match.last_node

    assert prefix.ref_count == 1
    assert original.ref_count == 1

    assert original.parent is prefix

    cache.pin(prefix)

    assert prefix.ref_count == 2
    assert original.ref_count == 1

    cache.unpin(original)

    assert prefix.ref_count == 1
    assert original.ref_count == 0

    assert cache.protected_size == 2
    assert cache.evictable_size == 2

    cache.unpin(prefix)

    assert cache.protected_size == 0
    assert cache.evictable_size == 4

def test_unpin_without_pin():

    cache = RadixCache()

    result = cache.insert(
        [1, 2],
        [10, 11],
    )

    with pytest.raises(RuntimeError):
        cache.unpin(result.last_node)

    assert result.last_node.ref_count == 0


def test_multiple_pins():

    cache = RadixCache()

    result = cache.insert(
        [1, 2, 3],
        [10, 11, 12],
    )

    node = result.last_node

    cache.pin(node)
    cache.pin(node)

    assert node.ref_count == 2

    # Two references, but only three physical slots.
    assert cache.protected_size == 3

    cache.unpin(node)

    assert node.ref_count == 1
    assert cache.evictable_size == 0

    cache.unpin(node)

    assert cache.evictable_size == 3


def test_lru_eviction():

    cache = RadixCache()

    cache.insert([1, 2], [10, 11])
    cache.insert([3, 4], [20, 21])

    # Touch the first sequence.
    cache.match_prefix([1, 2])

    evicted = cache.evict(2)

    assert evicted == (20, 21)

    assert cache.match_prefix(
        [3, 4]
    ).matched_len == 0

    assert cache.match_prefix(
        [1, 2]
    ).slot_ids == (10, 11)

    assert cache.cached_size == 2

def test_evict_skips_pinned_node():

    cache = RadixCache()

    a = cache.insert(
        [1, 2],
        [10, 11],
    )

    cache.insert(
        [3, 4],
        [20, 21],
    )

    cache.pin(a.last_node)

    evicted = cache.evict(100)

    assert evicted == (20, 21)

    assert cache.cached_size == 2
    assert cache.protected_size == 2

    cache.unpin(a.last_node)

    assert cache.evict(2) == (10, 11)

    assert cache.cached_size == 0

def test_evict_shared_prefix():

    cache = RadixCache()

    a = cache.insert(
        [10, 11, 12, 13],
        [7, 3, 20, 9],
    )

    b = cache.insert(
        [10, 11, 14, 15],
        [7, 3, 25, 26],
    )

    cache.pin(a.last_node)

    evicted = cache.evict(100)

    assert evicted == (25, 26)

    assert cache.cached_size == 4

    assert cache.match_prefix(
        [10, 11, 12, 13]
    ).slot_ids == (7, 3, 20, 9)

    assert cache.match_prefix(
        [10, 11, 14, 15]
    ).slot_ids == (7, 3)

    cache.unpin(a.last_node)

def test_cascading_eviction():

    cache = RadixCache()

    cache.insert(
        [1, 2, 3],
        [10, 11, 12],
    )

    cache.insert(
        [1, 2, 4],
        [10, 11, 13],
    )

    evicted = cache.evict(4)

    assert set(evicted) == {
        10, 11, 12, 13
    }

    assert len(evicted) == 4

    assert cache.cached_size == 0
    assert cache.root.children == {}

def test_partial_match_access_time():

    cache = RadixCache()

    result = cache.insert(
        [1, 2, 3, 4],
        [10, 11, 12, 13],
    )

    original = result.last_node

    old_access = original.last_access

    matched = cache.match_prefix([1, 2])

    prefix = matched.last_node

    assert prefix.last_access > old_access

    assert original.last_access == old_access

    assert cache.evict(2) == (12, 13)

    assert cache.match_prefix(
        [1, 2]
    ).slot_ids == (10, 11)

def test_evict_empty_cache():

    cache = RadixCache()

    assert cache.evict(10) == ()
    assert cache.evict(0) == ()