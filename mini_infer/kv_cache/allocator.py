class KVCacheAllocator:
    """CPU free stack. Each allocated index addresses all layers for one token.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Invalid capacity")

        self.capacity = capacity

        self.free_slots = list(
            reversed(range(capacity))
        )

        self.allocated_slots: set[int] = set()

    @property
    def available_size(self) -> int:
        return len(self.free_slots)

    def allocate(self, num_tokens: int) -> list[int]:
        if num_tokens < 0:
            raise ValueError("Invalid allocation size")

        if num_tokens > self.available_size:
            raise RuntimeError("Insufficient KV cache slots")

        slots = [
            self.free_slots.pop()
            for _ in range(num_tokens)
        ]

        self.allocated_slots.update(slots)

        return slots

    def free(self, slots: list[int]) -> None:
        if len(set(slots)) != len(slots):
            raise ValueError("Duplicate slots")

        if not set(slots).issubset(self.allocated_slots):
            raise ValueError("Freeing unallocated slots")

        self.allocated_slots.difference_update(slots)
        self.free_slots.extend(slots)
