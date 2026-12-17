from dataclasses import dataclass
from itertools import accumulate
from collections.abc import Sequence

import torch


@dataclass
class PagedAttentionMetadata:
    """
    This is metadata for FlashInfer, used in the decode stage
    """

    kv_indptr: torch.Tensor

    kv_indices: torch.Tensor

    kv_last_page_len: torch.Tensor

    @classmethod
    def from_slot_lists(
        cls,
        slot_lists: list[list[int]],
        device: torch.device | str,
    ) -> "PagedAttentionMetadata":

        if not slot_lists:
            raise ValueError("Empty batch")

        indptr = [0]
        indices = []

        for slots in slot_lists:

            if not slots:
                raise ValueError("Empty KV sequence")

            indices.extend(slots)

            indptr.append(
                indptr[-1] + len(slots)
            )

        return cls(
            kv_indptr=torch.tensor(
                indptr,
                dtype=torch.int32,
                device=device,
            ),
            kv_indices=torch.tensor(
                indices,
                dtype=torch.int32,
                device=device,
            ),
            kv_last_page_len=torch.ones(
                len(slot_lists),
                dtype=torch.int32,
                device=device,
            ),
        )


@dataclass(frozen=True)
class PackedPrefillMetadata:
    """
    This is metadata for FlashInfer, used in the prefill stage
    """
    qo_indptr: torch.Tensor # GPU Tensor, for FlashInfer Kernel
    query_offsets: tuple[int, ...]  # Python Tuple for CPU，Reference Backend can use slice from it directly
    last_token_indices: torch.Tensor # for LM Head
    kv_metadata: PagedAttentionMetadata

    @classmethod
    def from_slot_lists(
        cls,
        slot_lists: Sequence[Sequence[int]],
        device: torch.device | str,
        *,
        query_lengths: Sequence[int] | None = None,
    ) -> "PackedPrefillMetadata":

        kv_lengths = [
            len(slots)
            for slots in slot_lists
        ]

        # Backward compatibility with Milestone6.
        if query_lengths is None:
            query_lengths = kv_lengths

        if not slot_lists:
            raise ValueError("Empty prefill batch")

        if len(query_lengths) != len(kv_lengths):
            raise ValueError(
                "Query and KV batch sizes must match"
            )

        for q_len, kv_len in zip(
            query_lengths,
            kv_lengths,
        ):
            if not 0 < q_len <= kv_len:
                raise ValueError(
                    "Invalid query length"
                )

        query_offsets = [0]

        for length in query_lengths:

            query_offsets.append(
                query_offsets[-1] + length
            )

        qo_indptr = torch.tensor(
            query_offsets,
            dtype=torch.int32,
            device=device,
        )

        last_token_indices = torch.tensor(
            [
                offset - 1
                for offset in query_offsets[1:]
            ],
            dtype=torch.long,
            device=device,
        )

        kv_metadata = (
            PagedAttentionMetadata.from_slot_lists(
                slot_lists,
                device=device,
            )
        )

        return cls(
            qo_indptr=qo_indptr,
            query_offsets=tuple(query_offsets),
            last_token_indices=last_token_indices,
            kv_metadata=kv_metadata,
        )

    @property
    def batch_size(self) -> int:
        return len(self.query_offsets) - 1

    @property
    def num_tokens(self) -> int:
        return self.query_offsets[-1]