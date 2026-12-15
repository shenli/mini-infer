import torch
import warnings

from mini_infer.config import ModelConfig
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
    PackedPrefillMetadata,
)
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)

class FlashInferAttentionBackend:

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device | str,
        dtype: torch.dtype,
    ):
        device = torch.device(device)

        if device.type != "cuda":
            raise ValueError(
                "FlashInfer requires CUDA"
            )

        if dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                "Expected FP16 or BF16"
            )

        # Lazy import.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*is deprecated;.*",
                module=r"flashinfer(\.|$)",
            )
            import flashinfer

        self.config = config
        self.dtype = dtype
        self.device = device

        self.workspace = torch.zeros(
            128 * 1024 * 1024,
            dtype=torch.uint8,
            device=device,
        )

        self.wrapper = (
            flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace,
                "NHD",
            )
        )

    def prepare(
        self,
        metadata: PagedAttentionMetadata,
    ) -> None:

        self.wrapper.plan(
            metadata.kv_indptr,
            metadata.kv_indices,
            metadata.kv_last_page_len,
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
            self.config.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:

        if q.size(2) != 1:
            raise ValueError("Only supports decode")

        k, v = memory_pool.get_paged_kv(
            layer_id
        )

        # [B, H_q, 1, D] -> [B, H_q, D]
        q = q.squeeze(2).contiguous()

        output = self.wrapper.run(
            q,
            (k, v),
        )

        # [B, H_q, D] -> [B, H_q, 1, D]
        return output.unsqueeze(2)


class FlashInferPackedPrefillBackend:

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device | str,
        dtype: torch.dtype,
    ):
        import flashinfer

        self.config = config
        self.dtype = dtype

        self.workspace_buffer = torch.empty(
            128 * 1024 * 1024,
            dtype=torch.uint8,
            device=device,
        )

        self.wrapper = (
            flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace_buffer,
                kv_layout="NHD",
            )
        )

    def prepare(
        self,
        metadata: PackedPrefillMetadata,
    ) -> None:

        kv = metadata.kv_metadata

        self.wrapper.plan(
            qo_indptr=metadata.qo_indptr,
            paged_kv_indptr=kv.kv_indptr,
            paged_kv_indices=kv.kv_indices,
            paged_kv_last_page_len=kv.kv_last_page_len,
            num_qo_heads=self.config.num_attention_heads,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim_qk=self.config.head_dim,
            page_size=1,
            causal=True,
            pos_encoding_mode="NONE",
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

    def forward(
        self,
        q: torch.Tensor,
        memory_pool: TokenToKVPool,
        layer_id: int,
    ) -> torch.Tensor:

        # [1, Hq, N, D] -> [N, Hq, D]
        q = (
            q.squeeze(0)
            .transpose(0, 1)
            .contiguous()
        )

        k, v = memory_pool.get_paged_kv(layer_id)

        # [N, Hq, D]
        output = self.wrapper.run(q, (k, v))

        # [N, Hq, D] -> [1, Hq, N, D]
        return output.transpose(0, 1).unsqueeze(0)