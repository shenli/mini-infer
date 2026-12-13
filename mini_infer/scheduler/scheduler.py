from collections import deque
from dataclasses import dataclass

from .request import Request, RequestStatus
from .schedule_batch import ScheduleBatch

class Scheduler:

    def __init__(
        self, 
        max_running_requests: int,
        max_cache_tokens: int | None = None
    ):
        if max_running_requests <= 0:
            raise ValueError("Invalid max_running_requests")

        self.max_running_requests = max_running_requests
        self.max_cache_tokens = max_cache_tokens

        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}

    def add_request(self, request: Request) -> None:
        # Validate the request
        if request.status != RequestStatus.WAITING:
            raise ValueError("Request must be waiting")

        if request.request_id in self.running:
            raise ValueError("Duplicate request ID")
        
        if any(
            req.request_id == request.request_id
            for req in self.waiting
        ):
            raise ValueError("Duplicate request ID")

        if request.max_new_tokens <= 0:
            raise ValueError("Invalid token budget")

        # check available resources for admission
        if (
            self.max_cache_tokens is not None
            and request.required_cache_tokens
                > self.max_cache_tokens
        ):
            raise ValueError(
                "Request exceeds KV cache capacity"
            )
        self.waiting.append(request)
    
    @property
    def reserved_tokens(self) -> int:
        return sum(
            req.required_cache_tokens
            for req in self.running.values()
        )

    def schedule(self) -> ScheduleBatch:

        # Existing requests need decode.
        decode_requests = list(self.running.values())
        prefill_requests = []

        reserved = self.reserved_tokens

        # Admit new requests in FIFO order.
        while (
            self.waiting
            and len(self.running) < self.max_running_requests
        ):
            
            # Inspect without removing from the queue.
            req = self.waiting[0]

            required = req.required_cache_tokens

            if self.max_cache_tokens is not None:
                if reserved + required > self.max_cache_tokens:
                    break
            
            # admit the request
            request = self.waiting.popleft()

            request.status = RequestStatus.RUNNING

            self.running[request.request_id] = request
            prefill_requests.append(request)

            reserved += required

        return ScheduleBatch(
            prefill_requests=prefill_requests,
            decode_requests=decode_requests,
        )

    def remove_finished(self) -> list[Request]:
        finished = [
            req
            for req in self.running.values()
            if req.is_finished()
        ]

        for req in finished:
            del self.running[req.request_id]

        return finished

    def has_pending_requests(self) -> bool:
        return bool(self.waiting or self.running)