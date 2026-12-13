import torch
import torch.nn.functional as F

from .base import KVCache


class PaddedDecodeKVCache(KVCache):
    """
    This is an adapter which can pad the caches of the request to make them all the same shape. 
    Then they can run in the same model forward.
    """

    def __init__(self, caches: list[KVCache]):
        if not caches:
            raise ValueError("Empty cache batch")

        self.caches = list(caches)

    def get_seq_lengths(self, layer_id: int = 0) -> list[int]:
        return [
            cache.get_seq_length(layer_id)
            for cache in self.caches
        ]

    def get_seq_length(self, layer_id: int = 0) -> int:
        # Return the padded batch length,
        # not an individual request's logical length.
        return max(self.get_seq_lengths(layer_id))

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if key.size(0) != len(self.caches):
            raise ValueError("Invalid batch size")

        if key.size(2) != 1:
            raise ValueError("Only supports single-token decode")

        keys = []
        values = []

        # 1. Update each request's private logical cache.
        for i, cache in enumerate(self.caches):

            k, v = cache.update(
                layer_id,
                key[i:i + 1],
                value[i:i + 1],
            )

            keys.append(k)
            values.append(v)

        # 2. Find the maximum KV length.
        max_len = max(
            k.size(2) for k in keys
        )

        # 3. Pad and concatenate.
        padded_keys = [
            self._pad(k, max_len)
            for k in keys
        ]

        padded_values = [
            self._pad(v, max_len)
            for v in values
        ]

        return (
            torch.cat(padded_keys, dim=0),
            torch.cat(padded_values, dim=0),
        )

    @staticmethod
    def _pad(x: torch.Tensor, max_len: int) -> torch.Tensor:
        pad_len = max_len - x.size(2)

        if pad_len == 0:
            return x

        return F.pad(
            x,
            (0, 0, 0, pad_len),
            value=0,
        )

    def release(self) -> None:
        # This adapter does not own the underlying caches.
        self.caches.clear()