from typing import Protocol

import torch

from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)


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