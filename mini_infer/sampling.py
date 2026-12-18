from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    ignore_eos: bool = False

    def __post_init__(self):
        if self.max_new_tokens < 0 or self.top_k < 0:
            raise ValueError("max_new_tokens and top_k must be non-negative")
        if not 0 <= self.temperature < float("inf"):
            raise ValueError("temperature must be finite and non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def sample(
    logits: torch.Tensor,
    params: SamplingParams,
) -> torch.Tensor:
    # logits: [B, V]
    # return: [B]

    # 1. Greedy sampling
    if params.temperature == 0:
        return logits.argmax(dim=-1)

    # Higher temperature flattens the distribution.
    logits = logits.float() / params.temperature

    # 3. Top-K filtering
    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))

        values, indices = torch.topk(logits, k, dim=-1)

        logits = torch.full_like(logits, float("-inf")).scatter_(-1, indices, values)

    # 4. Convert logits to probabilities
    probs = torch.softmax(logits, dim=-1)

    # 5. Top-P filtering
    if params.top_p < 1.0:
        # Keep the shortest descending prefix reaching top_p mass.
        sorted_probs, sorted_indices = torch.sort(
            probs,
            descending=True,
            dim=-1,
        )

        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = (cumulative_probs - sorted_probs) < params.top_p

        sorted_probs = sorted_probs * mask

        probs = torch.zeros_like(probs).scatter_(-1, sorted_indices, sorted_probs)

    # 6. Sample
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
