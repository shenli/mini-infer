from dataclasses import dataclass
from enum import Enum, auto

import torch

from mini_infer.scheduler import Request
from mini_infer.kv_cache import KVCache
from mini_infer.attention.context import PagedDecodeContext


class ForwardMode(Enum):
    PREFILL = auto()
    DECODE = auto()


@dataclass
class ForwardBatch:
    mode: ForwardMode

    requests: list[Request]

    input_ids: torch.Tensor

    kv_cache: KVCache

    # The positions of the current tokens
    positions: torch.Tensor | None = None
    # The KV matrixs are padded, so need this mask to ignore the padded data
    attention_mask: torch.Tensor | None = None

    paged_context: PagedDecodeContext | None = None