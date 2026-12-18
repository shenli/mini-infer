import torch

from mini_infer.kv_cache.base import KVCache


class PreallocatedKVCache(KVCache):
    """Reserve [L,B,Hkv,capacity,D] once per K/V and expose only written slices.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_length: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ):
        self.max_seq_length = max_seq_length

        self.keys = torch.empty(
            num_layers,
            batch_size,
            num_kv_heads,
            max_seq_length,
            head_dim,
            dtype=dtype,
            device=device,
        )

        self.values = torch.empty_like(self.keys)

        self.seq_lengths = [0] * num_layers

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        start = self.seq_lengths[layer_id]
        end = start + key.size(2)

        if end > self.max_seq_length:
            raise ValueError("KV cache capacity exceeded")

        # In-place write.
        self.keys[layer_id, :, :, start:end, :] = key
        self.values[layer_id, :, :, start:end, :] = value

        self.seq_lengths[layer_id] = end

        # Return valid KV data.
        return (
            self.keys[layer_id, :, :, :end, :],
            self.values[layer_id, :, :, :end, :],
        )

    def get_seq_length(
        self,
        layer_id: int = 0,
    ) -> int:

        return self.seq_lengths[layer_id]

    def release(self) -> None:
        self.keys = None
        self.values = None
        self.seq_lengths.clear()
