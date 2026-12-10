import torch

def scaled_dot_product_attention(
    q, k, v, mask=None
):
    scale = q.size(-1) ** -0.5

    scores = (
        q @ k.transpose(-2, -1)
    ) * scale

    if mask is not None:
        scores = scores.masked_fill(
            ~mask, float("-inf")
        )

    weights = torch.softmax(
        scores,
        dim=-1,
        dtype=torch.float32,
    ).to(q.dtype)

    return weights @ v