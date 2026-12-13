from typing import Protocol

import torch


class KVCache(Protocol):

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...

    def get_seq_length(
        self,
        layer_id: int = 0,
    ) -> int:
        ...
    
    def release(self) -> None:
        ...