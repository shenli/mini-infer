class ReqToTokenPool:
    """
    From Logical Token Position to Physical slot index
    the mapping: dict[int, list[int]]:
        * key is infer request id
        * the values in the list are physical slot index, the list index is the position of logical token in the request.
    example:
        request_pool.register(100)

        request_pool.append(100, [0, 3, 6])

        request_pool.append(100, [9])

        request_pool.get(100) -> [0, 3, 6, 9]
    """
    def __init__(self):
        self.mapping: dict[int, list[int]] = {}

    def register(self, request_id: int) -> None:
        if request_id in self.mapping:
            raise ValueError("Request already registered")

        self.mapping[request_id] = []

    def append(
        self,
        request_id: int,
        slots: list[int],
    ) -> None:
        self.mapping[request_id].extend(slots)

    def get(self, request_id: int) -> list[int]:
        return self.mapping[request_id].copy()

    def get_seq_length(self, request_id: int) -> int:
        return len(self.mapping[request_id])

    def remove(self, request_id: int) -> list[int]:
        return self.mapping.pop(request_id)