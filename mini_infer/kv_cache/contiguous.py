import torch

from mini_infer.kv_cache.base import KVCache


class ContiguousKVCache(KVCache):
    """Grow per-layer [B,Hkv,T,D] tensors by copying history on each append.
    """

    def __init__(self, num_layers: int):
        self.keys: list[torch.Tensor | None] = [
            None
        ] * num_layers

        self.values: list[torch.Tensor | None] = [
            None
        ] * num_layers

    def update(
        self,
        layer_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        old_key = self.keys[layer_id]
        old_value = self.values[layer_id]

        if old_key is not None:
            key = torch.cat([old_key, key], dim=2)

        if old_value is not None:
            value = torch.cat([old_value, value], dim=2)

        self.keys[layer_id] = key
        self.values[layer_id] = value

        return key, value

    def get_seq_length(
        self,
        layer_id: int = 0,
    ) -> int:

        key = self.keys[layer_id]

        return 0 if key is None else key.size(2)
    
    def release(self) -> None:
        self.keys.clear()
        self.values.clear()
