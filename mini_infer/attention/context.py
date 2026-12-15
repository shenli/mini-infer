from dataclasses import dataclass

import torch

from mini_infer.kv_cache.paged import PagedKVCache
from mini_infer.kv_cache.memory_pool import TokenToKVPool

from mini_infer.attention.base import (
    PagedAttentionBackend,
    PackedPrefillAttentionBackend,
)
from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
)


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

@dataclass
class PackedPrefillContext:

    caches: list[PagedKVCache]

    memory_pool: TokenToKVPool

    backend: PackedPrefillAttentionBackend

    metadata: PackedPrefillMetadata

    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:

        for i, cache in enumerate(self.caches):

            start = self.metadata.query_offsets[i]
            end = self.metadata.query_offsets[i + 1]

            cache.write(
                layer_id,
                key[:, :, start:end, :],
                value[:, :, start:end, :],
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