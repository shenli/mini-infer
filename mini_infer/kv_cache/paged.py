from collections.abc import Sequence

import torch

from .allocator import KVCacheAllocator
from .base import KVCache
from .memory_pool import TokenToKVPool
from .request_pool import ReqToTokenPool


class PagedKVCache(KVCache):
    """One mapping with a borrowed prefix and an owned suffix.

    Reservation extends the mapping. Each layer must write the same positions
    before the next reservation. Static writes commit all lengths together.
    """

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
        
        # [Borrowed Slots, Owned Slots]
        self.borrowed_prefix_len = 0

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
        """
        Dense callers need gathered history. Native backends call write directly.
        """
        self.write(layer_id, key, value)

        return self.read(layer_id)

    def release(self) -> None:
        self._release()


    def _release(
        self,
        *,
        retain_slots: Sequence[int] = (),
    ) -> None:

        slots = self.request_pool.get(
            self.request_id
        )

        owned_slots = slots[
            self.borrowed_prefix_len:
        ]

        retained = set(retain_slots)

        if not retained.issubset(owned_slots):
            raise ValueError(
                "Retained slots must be owned by the request"
            )

        slots_to_free = [
            slot
            for slot in owned_slots
            if slot not in retained
        ]

        self.request_pool.remove(
            self.request_id
        )

        if slots_to_free:
            self.allocator.free(slots_to_free)

        self.borrowed_prefix_len = 0

        self.seq_lengths = [
            0 for _ in self.seq_lengths
        ]
        
    """
    The following new APIs are for milestone 5, write/read/update.
    * write only save the new KVs, do not return the historical key/value.
    """
    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:

        assert key.size(0) == 1
        assert key.shape == value.shape

        start = self.seq_lengths[layer_id]
        end = start + key.size(2)

        slots = self.request_pool.get(
            self.request_id
        )

        # Compatible with the M4 allocation path.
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

   
    def read(
        self,
        layer_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        read return the historical key-value for the given layer
        """
        end = self.seq_lengths[layer_id]

        slots = self.request_pool.get(
            self.request_id
        )

        k, v = self.memory_pool.read(
            layer_id,
            slots[:end],
        )

        return (
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )

    def reserve_append(
        self,
        num_tokens: int,
    ) -> list[int]:
        """
        Append indices without advancing any layer’s computed length.
        """
        if num_tokens <= 0:
            raise ValueError("Invalid token count")

        current_len = self.get_seq_length()

        # All layers must have completed the previous forward.
        if any(
            length != current_len
            for length in self.seq_lengths
        ):
            raise RuntimeError("Incomplete KV cache update")

        mapping_len = self.request_pool.get_seq_length(
            self.request_id
        )

        if mapping_len != current_len:
            raise RuntimeError(
                "Previous slots have not been fully written"
            )

        new_slots = self.allocator.allocate(
            num_tokens
        )

        self.request_pool.append(
            self.request_id,
            new_slots,
        )

        return new_slots
    
    
    def commit_append(
        self,
        num_tokens: int,
    ) -> None:
        """
        Commit reserved KV slots after all model
        layers have written their KV data.

        This method only updates CPU-side state.
        """

        if num_tokens <= 0:
            raise ValueError("Invalid token count")

        current_len = self.get_seq_length()

        if any(
            length != current_len
            for length in self.seq_lengths
        ):
            raise RuntimeError(
                "Incomplete KV cache update"
            )

        end = current_len + num_tokens

        mapping_len = (
            self.request_pool.get_seq_length(
                self.request_id
            )
        )

        if mapping_len != end:
            raise RuntimeError(
                "Reserved slots do not match commit length"
            )

        self.seq_lengths[:] = [
            end
            for _ in self.seq_lengths
        ]


    def attach_prefix(
        self,
        slot_ids: Sequence[int],
    ) -> None:
        """
        Attach an existing cached prefix.

        The prefix slots are borrowed, not owned
        by this request.

        The caller must keep the prefix pinned.
        """

        if any(self.seq_lengths):
            raise RuntimeError(
                "Prefix must be attached to an empty cache"
            )

        if self.request_pool.get_seq_length(
            self.request_id
        ) != 0:
            raise RuntimeError(
                "Request already has allocated slots"
            )

        slots = list(slot_ids)

        self.request_pool.append(
            self.request_id,
            slots,
        )

        self.borrowed_prefix_len = len(slots)

        self.seq_lengths = [
            len(slots)
            for _ in self.seq_lengths
        ]
