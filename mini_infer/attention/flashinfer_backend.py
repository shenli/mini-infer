import warnings

import torch

from mini_infer.attention.metadata import (
    PackedPrefillMetadata,
    PagedAttentionMetadata,
)
from mini_infer.config import ModelConfig
from mini_infer.kv_cache.memory_pool import (
    TokenToKVPool,
)


class FlashInferAttentionBackend:
    """Plan page indices once per forward and run on NHD pool views per layer.

    A graph runner owns its own workspace and persistent index buffers.
    Planning is host work and must finish before capture or replay.
    """

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device | str,
        dtype: torch.dtype,
        *,
        use_cuda_graph: bool = False, # if enable Graph-compatible model
        batch_size: int | None = None, # fixed batch size
        max_seq_len: int | None = None, # for calculating Metadata Buffer size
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

        self.use_cuda_graph = use_cuda_graph
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len

        self.workspace = torch.zeros(
            128 * 1024 * 1024,
            dtype=torch.uint8,
            device=device,
        )

        if use_cuda_graph:

            if batch_size is None or batch_size <= 0:
                raise ValueError(
                    "CUDA Graph requires a positive batch_size"
                )

            if max_seq_len is None or max_seq_len <= 0:
                raise ValueError(
                    "CUDA Graph requires a positive max_seq_len"
                )

            self.max_num_page_indices = (
                batch_size * max_seq_len
            )

            # Static metadata buffers.
            self.kv_indptr_buffer = torch.zeros(
                batch_size + 1,
                dtype=torch.int32,
                device=device,
            )

            self.kv_indices_buffer = torch.zeros(
                self.max_num_page_indices,
                dtype=torch.int32,
                device=device,
            )

            self.kv_last_page_len_buffer = torch.ones(
                batch_size,
                dtype=torch.int32,
                device=device,
            )

            self.wrapper = (
                flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace,
                    kv_layout="NHD",
                    use_cuda_graph=True,
                    paged_kv_indptr_buffer=(
                        self.kv_indptr_buffer
                    ),
                    paged_kv_indices_buffer=(
                        self.kv_indices_buffer
                    ),
                    paged_kv_last_page_len_buffer=(
                        self.kv_last_page_len_buffer
                    ),
                )
            )

        else:

            self.wrapper = (
                flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace,
                    kv_layout="NHD",
                )
            )

    def prepare(
        self,
        metadata: PagedAttentionMetadata,
    ) -> None:

        if self.use_cuda_graph:

            if metadata.batch_size != self.batch_size:
                raise ValueError(
                    "CUDA Graph batch size mismatch"
                )

            if (
                metadata.num_page_indices
                > self.max_num_page_indices
            ):
                raise ValueError(
                    "CUDA Graph metadata capacity exceeded"
                )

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

        k, v = memory_pool.get_paged_kv(layer_id)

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
        if torch.device(device).type != "cuda":
            raise ValueError("FlashInfer requires CUDA")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Expected FP16 or BF16")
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
