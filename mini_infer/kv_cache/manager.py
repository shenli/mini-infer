from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .allocator import KVCacheAllocator
from .memory_pool import TokenToKVPool
from .paged import PagedKVCache
from .radix_cache import RadixCache, RadixNode
from .request_pool import ReqToTokenPool


@dataclass
class ActiveCache:

    cache: PagedKVCache

    prefix_node: RadixNode | None = None

class PagedKVCacheManager:
    """Own the shared pool and reconcile active mappings with the radix tree.

    Pin before checking capacity. On finish transfer only novel computed slots,
    reclaim redundant suffixes and release the pin. Abort skips insertion.
    """

    def __init__(
        self,
        num_layers: int,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        enable_prefix_cache: bool = False,
    ):

        self.num_layers = num_layers
        self.capacity = capacity

        self.allocator = KVCacheAllocator(capacity)

        self.request_pool = ReqToTokenPool()

        self.memory_pool = TokenToKVPool(
            num_layers=num_layers,
            capacity=capacity,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

        self.radix_cache = (
            RadixCache()
            if enable_prefix_cache
            else None
        )

        self._active: dict[int, ActiveCache] = {}
    
    @property
    def available_size(self) -> int:
        return self.allocator.available_size

    @property
    def cached_size(self) -> int:
        if self.radix_cache is None:
            return 0

        return self.radix_cache.cached_size

    @property
    def evictable_size(self) -> int:
        if self.radix_cache is None:
            return 0

        return self.radix_cache.evictable_size

    @property
    def reclaimable_size(self) -> int:
        return (
            self.available_size
            + self.evictable_size
        )
    
    def admit(
        self,
        request_id: int,
        prompt_ids: Sequence[int] = (),
        *,
        reuse_prefix: bool = False,
    ) -> PagedKVCache:

        if request_id in self._active:
            raise ValueError(
                "Request already has an active cache"
            )

        cache = PagedKVCache(
            request_id=request_id,
            num_layers=self.num_layers,
            allocator=self.allocator,
            memory_pool=self.memory_pool,
            request_pool=self.request_pool,
        )

        prefix_node = None

        try:
            if (
                reuse_prefix
                and self.radix_cache is not None
            ):

                # Keep at least one token for logits.
                match = self.radix_cache.match_prefix(
                    prompt_ids[:-1]
                )

                if match.matched_len > 0:

                    self.radix_cache.pin(
                        match.last_node
                    )

                    prefix_node = match.last_node

                    cache.attach_prefix(
                        match.slot_ids
                    )

        except Exception:
            cache.release()

            if prefix_node is not None:
                self.radix_cache.unpin(prefix_node)

            raise

        self._active[request_id] = ActiveCache(
            cache=cache,
            prefix_node=prefix_node,
        )

        return cache
    
    def ensure_capacity(
        self,
        num_tokens: int,
    ) -> None:

        if num_tokens < 0:
            raise ValueError("Invalid token count")

        if num_tokens <= self.available_size:
            return

        if num_tokens > self.reclaimable_size:
            raise RuntimeError(
                "Insufficient reclaimable KV slots"
            )

        shortage = (
            num_tokens - self.available_size
        )

        if self.radix_cache is not None:

            evicted_slots = self.radix_cache.evict(
                shortage
            )

            if evicted_slots:
                self.allocator.free(
                    list(evicted_slots)
                )

        if self.available_size < num_tokens:
            raise RuntimeError(
                "Insufficient free KV slots"
            )
    
    def reserve(
        self,
        cache: PagedKVCache,
        num_tokens: int,
    ) -> list[int]:

        self._get_active(cache)

        if num_tokens <= 0:
            raise ValueError("Invalid token count")

        self.ensure_capacity(num_tokens)

        return cache.reserve_append(num_tokens)
    
    def _get_active(
        self,
        cache: PagedKVCache,
    ) -> ActiveCache:

        active = self._active.get(
            cache.request_id
        )

        if (
            active is None
            or active.cache is not cache
        ):
            raise RuntimeError(
                "Cache is not active"
            )

        return active
    
    def _close(
        self,
        active: ActiveCache,
        retain_slots: Sequence[int] = (),
    ) -> None:

        cache = active.cache

        cache._release(
            retain_slots=retain_slots
        )

        if active.prefix_node is not None:

            self.radix_cache.unpin(
                active.prefix_node
            )

        del self._active[cache.request_id]
    
    
    def finish(
        self,
        cache: PagedKVCache,
        token_ids: Sequence[int],
    ) -> None:

        active = self._get_active(cache)

        if self.radix_cache is None:
            self._close(active)
            return

        computed_len = cache.get_seq_length()

        if any(
            length != computed_len
            for length in cache.seq_lengths
        ):
            raise RuntimeError(
                "Incomplete KV cache update"
            )

        # The final sampled token may not
        # have been computed yet.
        cache_len = min(
            computed_len,
            len(token_ids),
        )

        if cache_len < cache.borrowed_prefix_len:
            raise RuntimeError(
                "Invalid cached prefix length"
            )

        slots = self.request_pool.get(
            cache.request_id
        )

        if cache_len > len(slots):
            raise RuntimeError(
                "Invalid KV mapping"
            )

        cached_tokens = token_ids[:cache_len]

        cached_slots = slots[:cache_len]

        result = self.radix_cache.insert(
            token_ids=cached_tokens,
            slot_ids=cached_slots,
        )

        assert (
            result.matched_len
            >= cache.borrowed_prefix_len
        )

        retained_slots = cached_slots[
            result.matched_len:
        ]

        self._close(
            active,
            retain_slots=retained_slots,
        )
    
    def abort(
        self,
        cache: PagedKVCache,
    ) -> None:

        active = self._get_active(cache)

        self._close(active)
