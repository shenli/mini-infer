from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto

import torch

from mini_infer.attention.base import AttentionContext
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.kv_cache import KVCache
from mini_infer.scheduler import Request
from mini_infer.scheduler.prefill import PrefillChunk


class ForwardMode(Enum):
    PREFILL = auto()
    DECODE = auto()
    # Mixed tasks have independent query lengths and sampling rules.
    MIXED = auto()


@dataclass(frozen=True)
class ForwardTask:

    request: Request

    start: int

    end: int

    def __post_init__(self):
        if not 0 <= self.start < self.end:
            raise ValueError("Invalid token range")

        if self.is_prefill:
            if self.end > self.request.prompt_len:
                raise ValueError("Invalid prefill range")
        else:
            total_len = (
                self.request.prompt_len
                + len(self.request.output_ids)
            )

            if (
                self.query_len != 1
                or self.end != total_len
            ):
                raise ValueError("Invalid decode range")

    @property
    def query_len(self) -> int:
        return self.end - self.start

    @property
    def is_prefill(self) -> bool:
        return self.start < self.request.prompt_len

    @property
    def is_decode(self) -> bool:
        return not self.is_prefill

    @property
    def should_sample(self) -> bool:
        """
            Decode: Yes
            Chunked Prefill - last chunk: Yes
            Chunked Prefill - in the middle: No
        """
        return (
            self.is_decode
            or self.end == self.request.prompt_len
        )

    @property
    def input_ids(self) -> list[int]:

        if self.is_prefill:
            return self.request.prompt_ids[
                self.start:self.end
            ]

        prompt_len = self.request.prompt_len

        return self.request.output_ids[
            self.start - prompt_len:
            self.end - prompt_len
        ]

    @classmethod
    def from_decode(
        cls,
        request: Request,
    ) -> ForwardTask:
        
        if not request.output_ids:
            raise ValueError(
                "Decode requires a generated token"
            )
        # [prompt_ids..., output_ids...]
        # The last sampled token still needs its own KV entry.
        end = (
            request.prompt_len
            + len(request.output_ids)
        )

        return cls(
            request=request,
            start=end - 1,
            end=end,
        )

@dataclass
class ForwardBatch:
    """One forward with device tensors and CPU request references.

    Packed inputs are [1,sum(query_lengths)]. Decode inputs are [B,1].
    The scheduler may require several of these batches in a single step."""

    mode: ForwardMode

    requests: list[Request]

    input_ids: torch.Tensor

    kv_cache: KVCache | None

    # The positions of the current tokens
    positions: torch.Tensor | None = None
    # The KV matrixs are padded, so need this mask to ignore the padded data
    attention_mask: torch.Tensor | None = None

    paged_context: AttentionContext | None = None

    # for Packed Prefill
    last_token_indices: torch.Tensor | None = None 

    # for Chunked Prefill
    prefill_chunks: list[PrefillChunk] | None = None

    # for mixed prefill/decode
    tasks: list[ForwardTask] | None = None

    cuda_graph_inputs: DecodeGraphInputs | None = None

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


@dataclass(frozen=True)
class DecodeGraphInputs:
    """
    Dynamic inputs for a captured decode graph.

    The model runner prepares these inputs for each
    scheduler iteration. The CUDA graph runner copies
    them into its persistent static buffers.
    """

    write_slots: torch.Tensor

    metadata: PagedAttentionMetadata

    max_kv_len: int
