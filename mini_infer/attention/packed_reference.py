import torch

from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
)
from mini_infer.attention.naive_backend import (
    scaled_dot_product_attention,
)
from mini_infer.kv_cache import TokenToKVPool


class ReferencePackedPrefillAttentionBackend:
    """Isolate each query span and gather only that request’s history for PyTorch."""


    def prepare(
        self,
        metadata: PackedPrefillMetadata,
    ) -> None:

        self.metadata = metadata

        # Convert only once per forward batch.
        self.kv_indices = (
            metadata.kv_metadata.kv_indices.long()
        )

        self.kv_offsets = (
            metadata.kv_metadata.kv_indptr.tolist()
        )

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:

        # q: [1, H_q, Total_Tokens, D_head]

        if q.size(0) != 1:
            raise ValueError(
                "Expected packed query"
            )

        if q.size(2) != self.metadata.num_tokens:
            raise ValueError(
                "Unexpected packed query length"
            )

        k_pool, v_pool = (
            memory_pool.get_paged_kv(layer_id)
        )

        # [C, 1, H_kv, D_head]

        outputs = []

        for i in range(self.metadata.batch_size):

            q_start = self.metadata.query_offsets[i]
            q_end = self.metadata.query_offsets[i + 1]

            kv_start = self.kv_offsets[i]
            kv_end = self.kv_offsets[i + 1]

            # Select queries belonging to this request.
            q_i = q[:, :, q_start:q_end, :]

            # Physical KV slot indices.
            slots = self.kv_indices[kv_start:kv_end]

            k_i = (
                k_pool.index_select(0, slots)
                .squeeze(1)
                .transpose(0, 1)
                .unsqueeze(0)
            )

            v_i = (
                v_pool.index_select(0, slots)
                .squeeze(1)
                .transpose(0, 1)
                .unsqueeze(0)
            )

            # Grouped Query Attention
            num_groups = q_i.size(1) // k_i.size(1)

            k_i = k_i.repeat_interleave(
                num_groups,
                dim=1,
            )

            v_i = v_i.repeat_interleave(
                num_groups,
                dim=1,
            )

            out_i = scaled_dot_product_attention(
                q_i,
                k_i,
                v_i,
            )

            outputs.append(out_i)

        # Reassemble packed attention output.
        return torch.cat(outputs, dim=2)
