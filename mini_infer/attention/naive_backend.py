import torch


def scaled_dot_product_attention(
    q, k, v, mask=None
):

    q_len = q.size(-2)
    kv_len = k.size(-2)

    past_len = kv_len - q_len

    causal_mask = torch.ones(
        q_len,
        kv_len,
        device=q.device,
        dtype=torch.bool,
    ).tril(diagonal=past_len)

    if mask is not None:
        causal_mask = causal_mask & mask

    scale = q.size(-1) ** -0.5

    scores = (
        q @ k.transpose(-2, -1)
    ) * scale

    scores = scores.masked_fill(
        ~causal_mask, float("-inf")
    )

    weights = torch.softmax(
        scores,
        dim=-1,
        dtype=torch.float32,
    ).to(q.dtype)

    return weights @ v