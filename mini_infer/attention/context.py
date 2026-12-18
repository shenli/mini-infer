from dataclasses import dataclass

import torch

from mini_infer.attention.base import (
    PackedPrefillAttentionBackend,
    PagedAttentionBackend,
)
from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
)
from mini_infer.kv_cache.memory_pool import TokenToKVPool
from mini_infer.kv_cache.paged import PagedKVCache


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
    """Split packed K/V on the token axis using CPU offsets shared by all layers."""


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


@dataclass
class StaticPagedDecodeContext:
    """
    CUDA Graph-compatible attention context for decode.

    Unlike PagedDecodeContext, this context does not
    access per-request Python objects or mutate
    CPU-side KV cache state during model execution.

    KV writes use a preallocated device tensor
    containing the physical destination slots.

    The contents of the static tensors may change
    between graph replays, but their memory addresses
    and shapes must remain stable.

    Slot allocation, attention metadata preparation,
    and request state updates are handled outside
    the captured computation.

    This context also supports eager execution.
    """

    memory_pool: TokenToKVPool

    backend: PagedAttentionBackend

    write_slots: torch.Tensor

    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:

        self.memory_pool.write_decode(
            layer_id,
            self.write_slots,
            key,
            value,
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
