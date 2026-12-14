import torch

from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
)
from mini_infer.attention.naive_backend import (
    scaled_dot_product_attention,
)
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)


class ReferencePagedAttentionBackend:
    """
    This is still the gather-execute model. 
    It has the same API with the FlashInfer navtive kernel but can run on macbook.
    """

    def __init__(self):
        self.slot_lists = None

    def prepare(
        self,
        metadata: PagedAttentionMetadata,
    ) -> None:

        indptr = metadata.kv_indptr.tolist()

        indices = metadata.kv_indices.to(
            dtype=torch.long
        )

        self.slot_lists = [
            indices[indptr[i]:indptr[i + 1]]
            for i in range(len(indptr) - 1)
        ]

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:

        if self.slot_lists is None:
            raise RuntimeError("Backend is not prepared")

        # q: [B, H_q, 1, D]
        if q.size(2) != 1:
            raise ValueError("Only supports decode")

        if q.size(0) != len(self.slot_lists):
            raise ValueError("Invalid batch size")

        # [C, 1, H_kv, D]
        k_pool, v_pool = memory_pool.get_paged_kv(
            layer_id
        )

        # [C, H_kv, D]
        k_pool = k_pool.squeeze(1)
        v_pool = v_pool.squeeze(1)

        outputs = []

        # gather KV and calcuate request by request
        for i, slots in enumerate(self.slot_lists):
            # [T, H_kv, D]
            k = k_pool.index_select(0, slots)
            v = v_pool.index_select(0, slots)

            # [1, H_kv, T, D]
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)

            # [1, H_q, 1, D]
            query = q[i:i + 1]

            # GQA head expansion.
            num_groups = (
                query.size(1) // k.size(1)
            )

            k = k.repeat_interleave(
                num_groups, dim=1
            )

            v = v.repeat_interleave(
                num_groups, dim=1
            )

            output = scaled_dot_product_attention(
                query, k, v
            )

            outputs.append(output)

        return torch.cat(outputs, dim=0)