import torch
import warnings

from mini_infer.config import ModelConfig
from mini_infer.attention.metadata import (
    PagedAttentionMetadata,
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