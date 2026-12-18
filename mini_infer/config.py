import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import torch


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int

    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    max_position_embeddings: int

    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_bias: bool = False

    def __post_init__(self):
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "Query heads must be divisible by KV heads"
            )

        if self.head_dim % 2:
            raise ValueError(
                "RoPE requires an even head dimension"
            )

    @classmethod
    def from_json(cls, path: str | Path):
        data = json.loads(Path(path).read_text())

        if data.get("model_type", "qwen3") != "qwen3":
            raise ValueError("Only dense Qwen3 is supported")

        if data.get("use_sliding_window") or data.get("rope_scaling"):
            raise ValueError(
                "Sliding window and scaled RoPE are not supported"
            )

        if data.get("hidden_act", "silu") != "silu":
            raise ValueError("Only SiLU is supported")

        return cls(
            **{
                f.name: data[f.name]
                for f in fields(cls)
                if f.name in data
            }
        )


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


@dataclass
class EngineConfig:
    """Engine-wide policy. The scheduler and KV pool use separate budgets.

    kv_cache_capacity bounds physical paged slots. max_num_batched_tokens
    bounds query work in one step, including one token per decoding request.
    """
    model_name: str = "Qwen/Qwen3-0.6B"
    device: str = "auto"
    dtype: torch.dtype = torch.float32

    max_running_requests: int = 32
    max_seq_len: int = 2048
    max_batch_tokens: int = 512
    max_cache_tokens: int = 4096

    # Legacy field. The implementation always maps one token to one page.
    page_size: int = 16

    enable_kv_cache: bool = True
    kv_cache_type: Literal[
        "contiguous",
        "preallocated",
        "paged",
    ] = "contiguous"
    kv_cache_capacity: int = 1024
    
    # for radixcache
    enable_prefix_cache: bool = False

    enable_padded_decode: bool = True

    max_num_batched_tokens: int | None = None

    # M9: Mixed prefill and decode execution.
    enable_mixed_batch: bool = False

    # M10: cuda graph
    enable_cuda_graph: bool = False
    
    enable_batched_kv_write: bool = False

    attention_backend: Literal[
        "naive",
        "paged_reference",
        "flashinfer",
    ] = "naive"

    prefill_backend: Literal[
        "grouped",
        "packed_reference",
        "flashinfer",
    ] = "grouped"

    cuda_graph_batch_sizes: tuple[int, ...] = (
        1, 2, 4, 8, 16, 32
    )

    def __post_init__(self):
        if self.device == "auto":
            self.device = detect_device()

        if self.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Use torch.float32, torch.float16 or torch.bfloat16")
        if self.attention_backend not in ("naive", "paged_reference", "flashinfer"):
            raise ValueError("Unknown decode attention backend")
        if self.prefill_backend not in ("grouped", "packed_reference", "flashinfer"):
            raise ValueError("Unknown prefill backend")
        paged = self.enable_kv_cache and self.kv_cache_type == "paged"
        if self.enable_batched_kv_write and (
            not paged or self.attention_backend == "naive"
        ):
            raise ValueError("Batched KV write requires a paged decode backend")
        if "flashinfer" in (self.attention_backend, self.prefill_backend):
            if not paged or torch.device(self.device).type != "cuda":
                raise ValueError("FlashInfer requires CUDA and paged KV cache")
            if self.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("FlashInfer requires FP16 or BF16")
