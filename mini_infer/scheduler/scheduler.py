from collections import deque

from mini_infer.scheduler.prefill import (
    PrefillChunk,
    plan_prefill_chunks,
)

from .request import Request, RequestStatus
from .schedule_batch import ScheduleBatch


class Scheduler:
    """CPU FIFO admission reserves worst-case capacity, then budgets step work.

    A large queue head can block smaller requests. Decode takes priority
    over remaining prompt tokens, which are planned in running order.
    """

    def __init__(
        self, 
        max_running_requests: int,
        max_cache_tokens: int | None = None,
        max_num_batched_tokens: int | None = None
    ):
        if max_running_requests <= 0:
            raise ValueError("Invalid max_running_requests")

        if max_num_batched_tokens is not None:
            if max_num_batched_tokens < max_running_requests:
                raise ValueError(
                    "Token budget must be >= max_running_requests"
                )

        self.max_running_requests = max_running_requests
        self.max_cache_tokens = max_cache_tokens

        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}

        self.max_num_batched_tokens = max_num_batched_tokens
    
    @property
    def reserved_tokens(self) -> int:
        return sum(
            req.required_cache_tokens
            for req in self.running.values()
        )
    
    @property
    def enable_chunked_prefill(self) -> bool:
        return self.max_num_batched_tokens is not None
    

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

        admitted_requests = list(prefill_requests)

        if self.enable_chunked_prefill:

            # Previously running requests plus newly admitted requests.
            running_requests = (
                decode_requests + admitted_requests
            )

            prefill_requests = [
                req
                for req in running_requests
                if not req.prefill_complete
            ]

            decode_requests = [
                req
                for req in running_requests
                if req.prefill_complete
            ]

        return ScheduleBatch(
            prefill_requests=prefill_requests,
            decode_requests=decode_requests,
            admitted_requests=admitted_requests,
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
    
    def plan_prefill(
        self,
        batch: ScheduleBatch,
    ) -> list[PrefillChunk]:

        if self.max_num_batched_tokens is None:
            raise RuntimeError(
                "Chunked prefill is disabled"
            )

        decode_tokens = len(
            batch.decode_requests
        )

        prefill_budget = (
            self.max_num_batched_tokens
            - decode_tokens
        )

        if prefill_budget < 0:
            raise RuntimeError(
                "Decode exceeds token budget"
            )

        return plan_prefill_chunks(
            batch.prefill_requests,
            token_budget=prefill_budget,
        )
