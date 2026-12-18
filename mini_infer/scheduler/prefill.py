from collections.abc import Sequence
from dataclasses import dataclass

from mini_infer.scheduler.request import Request


@dataclass(frozen=True)
class PrefillChunk:

    request: Request

    start: int

    end: int

    def __post_init__(self):
        if not 0 <= self.start < self.end <= self.request.prompt_len:
            raise ValueError("Invalid prefill chunk")

    @property
    def num_tokens(self) -> int:
        return self.end - self.start

    @property
    def token_ids(self) -> list[int]:
        return self.request.prompt_ids[
            self.start:self.end
        ]

    @property
    def is_last(self) -> bool:
        return self.end == self.request.prompt_len


def plan_prefill_chunks(
    requests: Sequence[Request],
    token_budget: int,
) -> list[PrefillChunk]:

    if token_budget < 0:
        raise ValueError("Token budget must be non-negative")

    chunks: list[PrefillChunk] = []

    for req in requests:

        if token_budget == 0:
            break

        if req.prefill_complete:
            continue

        num_tokens = min(
            req.remaining_prefill_tokens,
            token_budget,
        )

        start = req.prefill_cursor
        end = start + num_tokens

        chunks.append(
            PrefillChunk(
                request=req,
                start=start,
                end=end,
            )
        )

        token_budget -= num_tokens

    return chunks