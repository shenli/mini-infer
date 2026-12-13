import torch

from mini_infer.kv_cache.base import KVCache


class BatchedKVCache(KVCache):

    def __init__(self, caches: list[KVCache]):
        if not caches:
            raise ValueError("Empty cache batch")

        self.caches = caches

    def get_seq_length(self, layer_id: int = 0) -> int:
        lengths = [
            cache.get_seq_length(layer_id)
            for cache in self.caches
        ]

        if len(set(lengths)) != 1:
            raise ValueError("Different cache lengths")

        return lengths[0]

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if key.size(0) != len(self.caches):
            raise ValueError("Invalid batch size")

        keys = []
        values = []

        for i, cache in enumerate(self.caches):

            k, v = cache.update(
                layer_id,
                key[i:i + 1],
                value[i:i + 1],
            )

            keys.append(k)
            values.append(v)

        return (
            torch.cat(keys, dim=0),
            torch.cat(values, dim=0),
        )
    def release(self) -> None:
        self.caches = []