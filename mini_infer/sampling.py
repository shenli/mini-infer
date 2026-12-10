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
        # TODO: Validate parameters.
        ...


def sample(
    logits: torch.Tensor,
    params: SamplingParams,
) -> torch.Tensor:
    # logits: [B, V]
    # return: [B]

    # 1. Greedy sampling
    if params.temperature == 0:
        return logits.argmax(dim=-1)

    # 2. Temperature scaling
    """
    Temperature scaling is a technique used to scale the logits by a temperature parameter. Higher temperature flattens the probability distribution; lower temperature sharpens it. 
    The higher the temperature, the more random the sampling. This is used to control the randomness of the sampling. 
    """
    logits = logits.float() / params.temperature

    # 3. Top-K filtering
    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))

        values, indices = torch.topk(
            logits, k, dim=-1
        )

        logits = torch.full_like(
            logits, float("-inf")
        ).scatter_(-1, indices, values)

    # 4. Convert logits to probabilities
    probs = torch.softmax(logits, dim=-1)

    # 5. Top-P filtering
    if params.top_p < 1.0:
        """
        Top-P filtering is a technique used to filter out tokens with low probability. 
        The higher the top-p, the more tokens are filtered out. This is used to control the diversity of the sampling. 
        """
        sorted_probs, sorted_indices = torch.sort(
            probs,
            descending=True,
            dim=-1,
        )

        cumulative_probs = torch.cumsum(
            sorted_probs, dim=-1
        )
        mask = (
            cumulative_probs - sorted_probs
        ) < params.top_p

        sorted_probs = sorted_probs * mask

        probs = torch.zeros_like(probs).scatter_(
            -1, sorted_indices, sorted_probs
        )

    # 6. Sample
    return torch.multinomial(
        probs, num_samples=1
    ).squeeze(-1)