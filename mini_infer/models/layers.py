from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging



logger = logging.getLogger(__name__)

class RMSNorm(nn.Module):
    """
    This module implements root mean square layer normalization, as
    described in Eq. 4 of https://arxiv.org/abs/1910.07467

    Args:
        hidden_size: int
            Dimensionality of the input to normalize.
        eps: float, default is 1e-5
            A value added to the denominator for numerical stability.

    Returns:
        FloatTensor of same shape as input.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        device=None,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device))
        self.eps = eps

    def forward(self, x):
        """
        Args:
            x: FloatTensor of shape `(batch_size, *)`.
                The input to apply root mean square layer normalization on.

        Returns:
            FloatTensor of same shape as input
        """
        # NOTE: in practice, many implementations will
        # manually upcast the input to fp32 here to prevent overflow when you
        # square the input.
        # https://github.com/pytorch/pytorch/issues/66707
        dtype = x.dtype

        x = x.float()
        variance = x.square().mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)

        return self.weight * x.to(dtype)


    def extra_repr(self):
        return f"hidden_size={self.weight.shape[0]}, eps={self.eps}"

class SwiGLU(nn.Module):
    """
    This module implements the SwiGLU activation function
    Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modular_qwen3.py for more details.
    """
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )

        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )

        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        return self.down_proj(gate * up)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        theta: float = 1_000_000.0,
    ):
        super().__init__()

        assert dim % 2 == 0

        self.dim = dim
        self.theta = theta

    def forward(
        self,
        positions: torch.Tensor,
        dtype: torch.dtype,
    ):
        exponent = torch.arange(
            0,
            self.dim,
            2,
            device=positions.device,
            dtype=torch.float32,
        ) / self.dim

        inv_freq = self.theta ** (-exponent)

        angles = positions.float().unsqueeze(-1) * inv_freq

        cos = angles.cos().unsqueeze(1).to(dtype)
        sin = angles.sin().unsqueeze(1).to(dtype)

        return cos, sin

def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)

    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos

    return torch.cat((y1, y2), dim=-1)