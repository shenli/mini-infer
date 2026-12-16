from dataclasses import dataclass
from enum import Enum, auto
from collections.abc import Sequence

import torch

from mini_infer.scheduler import Request
from mini_infer.scheduler.prefill import PrefillChunk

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

    # for Chunked Prefill
    prefill_chunks: list[PrefillChunk] | None = None

def pack_prefill_inputs(
    token_chunks: Sequence[Sequence[int]],
    device: torch.device | str,
    *,
    start_positions: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    if start_positions is None:
        start_positions = [0] * len(token_chunks)

    if len(start_positions) != len(token_chunks):
        raise ValueError(
            "Token chunk and position counts must match"
        )

    packed_ids = []
    packed_positions = []

    for ids, start in zip(
        token_chunks,
        start_positions,
    ):

        if not ids or start < 0:
            raise ValueError("Invalid prefill input")

        packed_ids.extend(ids)

        packed_positions.extend(
            range(start, start + len(ids))
        )

    input_ids = torch.tensor(
        [packed_ids],
        dtype=torch.long,
        device=device,
    )

    positions = torch.tensor(
        [packed_positions],
        dtype=torch.long,
        device=device,
    )

    return input_ids, positions