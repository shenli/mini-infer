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

    def write(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        ...

    def attend(
        self,
        layer_id: int,
        query: torch.Tensor,
    ) -> torch.Tensor:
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