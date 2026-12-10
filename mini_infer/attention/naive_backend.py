import torch

def scaled_dot_product_attention(
    q, k, v, mask=None
):

    q_len = q.size(-2)
    kv_len = k.size(-2)

    past_len = kv_len - q_len
    mask = torch.ones(
        q_len,
        kv_len,
        device=q.device,
        dtype=torch.bool,
    ).tril(diagonal=past_len)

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