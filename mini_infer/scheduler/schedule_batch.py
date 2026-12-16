from dataclasses import dataclass, field

from .request import Request


@dataclass
class ScheduleBatch:
    prefill_requests: list[Request] = field(
        default_factory=list
    )

    decode_requests: list[Request] = field(
        default_factory=list
    )

    admitted_requests: list[Request] = field(
        default_factory=list
    )

    @property
    def batch_size(self) -> int:
        return (
            len(self.prefill_requests)
            + len(self.decode_requests)
        )

    def is_empty(self) -> bool:
        return self.batch_size == 0