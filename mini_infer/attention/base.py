from typing import Protocol

import torch

from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.kv_cache import (
    TokenToKVPool,
)

from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
)

class AttentionContext(Protocol):
    """
    Runtime execution context for a model forward pass.

    Provides a unified interface for KV cache writes
    and attention computation, decoupling the model
    from KV cache management and attention backends.

    The context coordinates access to:
        - KV memory pool
        - KV slot mappings
        - Attention backend
        - Batch-specific attention metadata

    The model does not need to know how KV cache
    is allocated, stored, or accessed, or whether
    attention is executed eagerly or through a
    CUDA Graph.

    The model runner prepares the context before
    executing the model forward pass.
    """

    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """
        Write newly computed keys and values for
        the given layer into the KV memory pool.

        This operation must complete before attend()
        reads the KV cache for the same layer.
        """
        ...

    def attend(
        self,
        layer_id: int,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute attention for the given query.

        The attention backend accesses the required
        historical and newly written KV data using
        the prepared attention metadata.

        Returns the attention output before the
        model's output projection.
        """
        ...

class PagedAttentionBackend(Protocol):

    def prepare(
        self,
        metadata: PagedAttentionMetadata,
    ) -> None:
        ...

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:
        ...

class PackedPrefillAttentionBackend(Protocol):

    def prepare(
        self,
        metadata: PackedPrefillMetadata,
    ) -> None:
        ...

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:
        ...