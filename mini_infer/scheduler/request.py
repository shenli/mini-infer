from dataclasses import dataclass, field
from enum import Enum, auto

from mini_infer.kv_cache import KVCache
from mini_infer.sampling import SamplingParams


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    sampling_params: SamplingParams
    max_new_tokens: int

    output_ids: list[int] = field(default_factory=list)

    status: RequestStatus = RequestStatus.WAITING
    kv_cache: KVCache | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def output_len(self) -> int:
        return len(self.output_ids)

    @property
    def seq_len(self) -> int:
        return self.prompt_len + self.output_len

    @property
    def required_cache_tokens(self) -> int:
        return self.prompt_len + self.max_new_tokens

    def is_finished(self) -> bool:
        return self.status == RequestStatus.FINISHED

    def append_token(
        self,
        token_id: int,
        eos_token_ids: set[int],
    ) -> None:

        if self.status != RequestStatus.RUNNING:
            raise RuntimeError("Request is not running")

        self.output_ids.append(token_id)

        if self.output_len >= self.max_new_tokens:
            self.status = RequestStatus.FINISHED

        elif (
            not self.sampling_params.ignore_eos
            and token_id in eos_token_ids
        ):
            self.status = RequestStatus.FINISHED