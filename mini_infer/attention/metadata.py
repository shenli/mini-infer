from dataclasses import dataclass

import torch


@dataclass
class PagedAttentionMetadata:
    """
    This is metadata for FlashInfer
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