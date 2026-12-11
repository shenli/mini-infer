from dataclasses import dataclass
from enum import Enum, auto

import torch

from mini_infer.scheduler import Request
from mini_infer.kv_cache import KVCache


class ForwardMode(Enum):
    PREFILL = auto()
    DECODE = auto()


@dataclass
class ForwardBatch:
    mode: ForwardMode
    requests: list[Request]
    input_ids: torch.Tensor
    kv_cache: KVCache