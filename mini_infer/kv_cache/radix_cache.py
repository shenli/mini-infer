from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import count


@dataclass(eq=False)
class RadixNode:

    token_ids: tuple[int, ...] = ()

    slot_ids: tuple[int, ...] = ()

    children: dict[int, RadixNode] = field(
        default_factory=dict
    )

    parent: RadixNode | None = field(
        default=None,
        repr=False,
    )

    ref_count: int = 0

    last_access: int = 0

    @property
    def is_evictable(self) -> bool:

        return (
            self.parent is not None
            and self.ref_count == 0
            and not self.children
        )

@dataclass(frozen=True)
class MatchResult:

    slot_ids: tuple[int, ...]

    last_node: RadixNode

    @property
    def matched_len(self) -> int:
        return len(self.slot_ids)

@dataclass(frozen=True)
class InsertResult:

    slot_ids: tuple[int, ...]

    last_node: RadixNode

    matched_len: int

    redundant_slots: tuple[int, ...]


class RadixCache:
    """Compressed token edges map prefixes to canonical slots on the CPU.

    A pin covers the path to the root. Only unpinned leaves may be removed,
    returning indices to the caller for physical reclamation.
    """

    def __init__(self):
        self.root = RadixNode()
        self._clock = count(1)

    def match_prefix(
        self,
        token_ids: Sequence[int],
    ) -> MatchResult:

        node = self.root
        offset = 0

        slot_ids: list[int] = []

        access_time = next(self._clock)

        while offset < len(token_ids):

            child = node.children.get(
                token_ids[offset]
            )

            if child is None:
                break

            matched_len = _common_prefix_len(
                token_ids,
                child.token_ids,
                start=offset,
            )

            # A partial match inside this node.
            if matched_len < len(child.token_ids):

                node = self._split_node(
                    child,
                    matched_len,
                )
                node.last_access = access_time
                slot_ids.extend(node.slot_ids)

                break

            # The entire child node is matched.
            child.last_access = access_time
            slot_ids.extend(child.slot_ids)

            offset += matched_len

            node = child

        return MatchResult(
            slot_ids=tuple(slot_ids),
            last_node=node,
        )
        
    def insert(
        self,
        token_ids: Sequence[int],
        slot_ids: Sequence[int],
    ) -> InsertResult:

        if len(token_ids) != len(slot_ids):
            raise ValueError(
                "Token and slot lengths must match"
            )

        token_ids = tuple(token_ids)
        slot_ids = tuple(slot_ids)

        # Find the longest cached prefix.
        match = self.match_prefix(token_ids)

        matched_len = match.matched_len

        node = match.last_node

        # Determine duplicate physical slots.
        redundant_slots = tuple(
            incoming
            for existing, incoming in zip(
                match.slot_ids,
                slot_ids[:matched_len],
            )
            if existing != incoming
        )

        # Insert the unmatched suffix.
        if matched_len < len(token_ids):

            suffix = RadixNode(
                token_ids=token_ids[matched_len:],
                slot_ids=slot_ids[matched_len:],
                parent=node,
                last_access=next(self._clock),
            )

            node.children[
                suffix.token_ids[0]
            ] = suffix

            node = suffix

        # Return the canonical slot mapping.
        return InsertResult(
            slot_ids=(
                match.slot_ids
                + slot_ids[matched_len:]
            ),
            last_node=node,
            matched_len=matched_len,
            redundant_slots=redundant_slots,
        )



    def _split_node(
        self,
        node: RadixNode,
        prefix_len: int,
    ) -> RadixNode:
        if not 0 < prefix_len < len(node.token_ids):
            raise ValueError("Invalid split position")

        parent = node.parent

        if parent is None:
            raise ValueError("Cannot split root node")

        # Create a new node for the shared prefix.
        prefix = RadixNode(
            token_ids=node.token_ids[:prefix_len],
            slot_ids=node.slot_ids[:prefix_len],
            parent=parent,
            ref_count=node.ref_count,
            last_access=node.last_access,
        )

        # Replace the original edge in the parent.
        parent.children[prefix.token_ids[0]] = prefix

        # The original node becomes the suffix.
        node.token_ids = node.token_ids[prefix_len:]
        node.slot_ids = node.slot_ids[prefix_len:]
        node.parent = prefix

        # Attach the suffix to the new prefix.
        prefix.children[node.token_ids[0]] = node

        return prefix
        
    def _path_to_root(
        self,
        node: RadixNode,
    ) -> list[RadixNode]:

        path = []

        while node is not self.root:

            parent = node.parent

            if parent is None:
                raise ValueError(
                    "Node does not belong to this cache"
                )

            if parent.children.get(
                node.token_ids[0]
            ) is not node:
                raise ValueError("Detached cache node")

            path.append(node)
            node = parent

        return path


    def pin(
        self,
        node: RadixNode,
    ) -> None:

        for n in self._path_to_root(node):
            n.ref_count += 1


    def unpin(
        self,
        node: RadixNode,
    ) -> None:

        path = self._path_to_root(node)

        if any(n.ref_count <= 0 for n in path):
            raise RuntimeError(
                "Reference count underflow"
            )

        for n in path:
            n.ref_count -= 1


    def _iter_nodes(self):

        stack = list(self.root.children.values())

        while stack:

            node = stack.pop()

            yield node

            stack.extend(node.children.values())

    @property
    def cached_size(self) -> int:

        return sum(
            len(node.slot_ids)
            for node in self._iter_nodes()
        )


    @property
    def protected_size(self) -> int:

        return sum(
            len(node.slot_ids)
            for node in self._iter_nodes()
            if node.ref_count > 0
        )


    @property
    def evictable_size(self) -> int:

        return self.cached_size - self.protected_size        


    def evict(
        self,
        num_slots: int,
    ) -> tuple[int, ...]:

        if num_slots < 0:
            raise ValueError(
                "num_slots must be non-negative"
            )

        if num_slots == 0:
            return ()

        order = count()

        # Collect all evictable leaf nodes.
        heap = [
            (
                node.last_access,
                next(order),
                node,
            )
            for node in self._iter_nodes()
            if node.is_evictable
        ]

        heapq.heapify(heap)

        evicted_slots: list[int] = []

        while (
            heap
            and len(evicted_slots) < num_slots
        ):

            _, _, node = heapq.heappop(heap)

            parent = node.parent

            # Remove node from radix tree.
            del parent.children[
                node.token_ids[0]
            ]

            evicted_slots.extend(node.slot_ids)

            # Mark detached node.
            node.parent = None

            # The parent may become a new
            # evictable leaf.
            if parent.is_evictable:

                heapq.heappush(
                    heap,
                    (
                        parent.last_access,
                        next(order),
                        parent,
                    ),
                )

        return tuple(evicted_slots)

def _common_prefix_len(
    a: Sequence[int],
    b: Sequence[int],
    start: int = 0,
) -> int:

    length = 0

    limit = min(
        len(a) - start,
        len(b),
    )

    while length < limit:

        if a[start + length] != b[length]:
            break

        length += 1

    return length
