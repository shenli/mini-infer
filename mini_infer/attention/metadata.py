from dataclasses import dataclass
from itertools import accumulate
from collections.abc import Sequence

import torch


@dataclass
class PagedAttentionMetadata:
    """
    This is metadata for FlashInfer, used in the decode stage.
    The distribution of KV Cache of a batch. See: https://docs.flashinfer.ai/tutorials/kv_layout.html 
    kv_indptr:      the start and end index of the Request in the slot list.
    kv_indices:     flattened slices of the kv cache slots
    last_page_len:  how many tokens on the last page. 0 < last_page_len <= page_size. 
                    Now we use 1 page size, so it is always 1. If we use more than 1 in the future, this field will work. 
    Example:
        slot_lists = [
            [3, 7, 9, 12],  # Request A
            [4, 8],         # Request B
            [2, 5, 11],     # Request C
        ]
    packed into a slice: kv_indices = [3, 7, 9, 12, 4, 8, 2, 5, 11]
    kv_indptr = [0, 4, 6, 9]
    Then if GPU needs the kv data of request B:
        i = 1

        start = kv_indptr[i]      # 4
        end = kv_indptr[i + 1]    # 6

        slots = kv_indices[start:end]

        # [4, 8]
    """

    kv_indptr: torch.Tensor

    kv_indices: torch.Tensor

    kv_last_page_len: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.kv_indptr.numel() - 1


    @property
    def num_page_indices(self) -> int:
        return self.kv_indices.numel()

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