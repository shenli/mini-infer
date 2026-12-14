from dataclasses import dataclass

import torch

from mini_infer.attention.base import PagedAttentionBackend
from mini_infer.kv_cache.paged import PagedKVCache
from mini_infer.kv_cache.memory_pool import TokenToKVPool


@dataclass
class PagedDecodeContext:

    caches: list[PagedKVCache]

    memory_pool: TokenToKVPool

    backend: PagedAttentionBackend

    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:

        for i, cache in enumerate(self.caches):
            cache.write(
                layer_id,
                key[i:i + 1],
                value[i:i + 1],
            )

    def attend(
        self,
        layer_id: int,
        query: torch.Tensor,
    ) -> torch.Tensor:

        return self.backend.forward(
            query,
            self.memory_pool,
            layer_id,
        )