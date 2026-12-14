import torch


class TokenToKVPool:

    def __init__(
        self,
        num_layers: int,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ):
        self.capacity = capacity
        self.device = torch.device(device)

        self.keys = torch.empty(
            num_layers,
            capacity,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )

        self.values = torch.empty_like(self.keys)

    def write(
        self,
        layer_id: int,
        slots: list[int],
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:

        indices = torch.tensor(
            slots,
            dtype=torch.long,
            device=self.device,
        )

        self.keys[layer_id].index_copy_(
            0, indices, key
        )

        self.values[layer_id].index_copy_(
            0, indices, value
        )

    def read(
        self,
        layer_id: int,
        slots: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:

        indices = torch.tensor(
            slots,
            dtype=torch.long,
            device=self.device,
        )

        return (
            self.keys[layer_id].index_select(0, indices),
            self.values[layer_id].index_select(0, indices),
        )

    def get_paged_kv(
        self,
        layer_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return (
            self.keys[layer_id].unsqueeze(1),
            self.values[layer_id].unsqueeze(1),
        )