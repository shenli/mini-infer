from dataclasses import dataclass
from enum import Enum, auto

import torch

from mini_infer.scheduler import Request
from mini_infer.kv_cache import KVCache
from mini_infer.attention.base import AttentionContext


class ForwardMode(Enum):
    PREFILL = auto()
    DECODE = auto()


@dataclass
class ForwardBatch:
    mode: ForwardMode

    requests: list[Request]

    input_ids: torch.Tensor

    kv_cache: KVCache

    # The positions of the current tokens
    positions: torch.Tensor | None = None
    # The KV matrixs are padded, so need this mask to ignore the padded data
    attention_mask: torch.Tensor | None = None

    paged_context: AttentionContext | None = None

    # for Packed Prefill
    last_token_indices: torch.Tensor | None = None 


def pack_prefill_inputs(
    prompts: list[list[int]],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:

    if not prompts or any(not ids for ids in prompts):
        raise ValueError("Empty prefill input")

    token_ids = []
    position_ids = []

    for ids in prompts:
        token_ids.extend(ids)

        position_ids.extend(
            range(len(ids))
        )

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )

    positions = torch.tensor(
        [position_ids],
        dtype=torch.long,
        device=device,
    )

    return input_ids, positions