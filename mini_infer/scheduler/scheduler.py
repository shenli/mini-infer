from collections import deque
from dataclasses import dataclass

from .request import Request, RequestStatus
from .schedule_batch import ScheduleBatch

class Scheduler:

    def __init__(self, max_running_requests: int):
        if max_running_requests <= 0:
            raise ValueError("Invalid max_running_requests")

        self.max_running_requests = max_running_requests

        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}

    def add_request(self, request: Request) -> None:
        self.waiting.append(request)

    def schedule(self) -> ScheduleBatch:

        # Existing requests need decode.
        decode_requests = list(self.running.values())

        prefill_requests = []

        # Admit new requests in FIFO order.
        while (
            self.waiting
            and len(self.running) < self.max_running_requests
        ):
            request = self.waiting.popleft()

            request.status = RequestStatus.RUNNING

            self.running[request.request_id] = request

            prefill_requests.append(request)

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