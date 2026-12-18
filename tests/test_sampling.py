import pytest
import torch

from mini_infer.sampling import SamplingParams, sample


def test_greedy():
    logits = torch.tensor([
        [1.0, 5.0, 3.0],
        [4.0, 2.0, 1.0],
    ])

    params = SamplingParams(temperature=0)

    result = sample(logits, params)

    assert result.shape == (2,)
    assert result.tolist() == [1, 0]


def test_top_k_one():
    logits = torch.tensor([
        [1.0, 2.0, 8.0, 3.0],
        [1.0, 6.0, 2.0, 3.0],
    ])

    params = SamplingParams(
        temperature=1.0,
        top_k=1,
    )

    result = sample(logits, params)

    assert result.tolist() == [2, 1]


def test_top_k_candidates():
    logits = torch.tensor([
        [1.0, 8.0, 3.0, 6.0, 2.0]
    ]).repeat(100, 1)

    params = SamplingParams(
        temperature=1.0,
        top_k=2,
    )

    result = sample(logits, params)

    assert result.shape == (100,)
    assert set(result.tolist()).issubset({1, 3})


def test_top_k_larger_than_vocab():
    logits = torch.randn(4, 10)

    params = SamplingParams(
        temperature=1.0,
        top_k=100,
    )

    result = sample(logits, params)

    assert result.shape == (4,)
    assert (result >= 0).all()
    assert (result < 10).all()


def test_top_p_small():
    logits = torch.tensor([
        [1.0, 2.0, 8.0, 3.0]
    ])

    params = SamplingParams(
        temperature=1.0,
        top_p=0.01,
    )

    result = sample(logits, params)

    assert result.item() == 2


def test_sampling_shape():
    logits = torch.randn(4, 100)

    params = SamplingParams(
        temperature=1.0,
        top_k=10,
        top_p=0.9,
    )

    result = sample(logits, params)

    assert result.shape == (4,)
    assert result.dtype == torch.long
    assert (result >= 0).all()
    assert (result < 100).all()


@pytest.mark.parametrize(
    "options",
    [
        {"max_new_tokens": -1},
        {"top_p": 0},
        {"top_p": 1.1},
        {"temperature": -1},
        {"temperature": float("nan")},
        {"top_k": -1},
    ],
)
def test_invalid_sampling(options):
    with pytest.raises(ValueError):
        SamplingParams(**options)
