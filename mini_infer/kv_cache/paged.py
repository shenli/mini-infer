import torch

from .base import KVCache
from .allocator import KVCacheAllocator
from .memory_pool import TokenToKVPool
from .request_pool import ReqToTokenPool


class PagedKVCache(KVCache):

    def __init__(
        self,
        request_id: int,
        num_layers: int,
        allocator: KVCacheAllocator,
        memory_pool: TokenToKVPool,
        request_pool: ReqToTokenPool,
    ):
        self.request_id = request_id
        self.allocator = allocator
        self.memory_pool = memory_pool
        self.request_pool = request_pool

        self.seq_lengths = [0] * num_layers

        self.request_pool.register(request_id)

    def get_seq_length(
        self,
        layer_id: int = 0,
    ) -> int:
        return self.seq_lengths[layer_id]

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        assert key.size(0) == 1
        assert key.shape == value.shape

        start = self.seq_lengths[layer_id]
        end = start + key.size(2)

        slots = self.request_pool.get(
            self.request_id
        )

        # Allocate physical slots only once.
        if end > len(slots):
            assert start == len(slots)

            new_slots = self.allocator.allocate(
                end - len(slots)
            )

            self.request_pool.append(
                self.request_id,
                new_slots,
            )

            slots.extend(new_slots)

        # [1, H, T, D] -> [T, H, D]
        k = key[0].transpose(0, 1)
        v = value[0].transpose(0, 1)

        self.memory_pool.write(
            layer_id,
            slots[start:end],
            k,
            v,
        )

        self.seq_lengths[layer_id] = end

        # Gather all historical KV.
        k, v = self.memory_pool.read(
            layer_id,
            slots[:end],
        )

        # [T, H, D] -> [1, H, T, D]
        return (
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )

    def release(self) -> None:
        slots = self.request_pool.remove(
            self.request_id
        )

        self.allocator.free(slots)