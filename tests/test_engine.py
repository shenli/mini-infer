from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


class FakeModel(nn.Module):

    def __init__(self, tokens):
        super().__init__()

        self.tokens = tokens
        self.calls = []

        self.config = SimpleNamespace(
            max_position_embeddings=128
        )

    def forward(self, input_ids, **kwargs):
        step = len(self.calls)

        self.calls.append(input_ids.clone())

        tokens = self.tokens[step]

        b, t = input_ids.shape

        # Support both single-request and batch tests.
        if isinstance(tokens, int):
            tokens = [tokens] * b
        
        assert len(tokens) == b

        logits = torch.zeros(
            b, t, 32,
            device=input_ids.device,
        )

        for i in range(b):
            logits[i, -1, tokens[i]] = 100.0

        return logits


class FakeTokenizer:
    eos_token_id = 2

    def __call__(
        self,
        prompt,
        return_tensors=None,
        padding=False,
    ):
        if isinstance(prompt, str):
            ids = [[10, 11, 12]]
        else:
            ids = [
                [10, 11, 12]
                for _ in prompt
            ]

        if return_tensors == "pt":
            ids = torch.tensor(ids)

        return SimpleNamespace(input_ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        if skip_special_tokens:
            ids = [
                token for token in ids
                if token != self.eos_token_id
            ]

        return " ".join(str(token) for token in ids)


def make_engine(tokens):
    # Bypass __init__ to avoid downloading real weights.
    engine = Engine.__new__(Engine)

    engine.config = EngineConfig(device="cpu")
    engine.model = FakeModel(tokens).eval()
    engine.tokenizer = FakeTokenizer()
    engine.eos_token_ids = {2}

    return engine

def test_max_new_tokens():
    engine = make_engine([5, 6, 7, 8])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
    )

    result = engine.generate("hello", params)

    assert result == "5 6 7"
    assert len(engine.model.calls) == 3

def test_stop_on_eos():
    engine = make_engine([5, 6, 2, 8])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=10,
    )

    result = engine.generate("hello", params)

    assert result == "5 6"
    assert len(engine.model.calls) == 3

def test_ignore_eos():
    engine = make_engine([5, 2, 7, 8])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=4,
        ignore_eos=True,
    )

    engine.generate("hello", params)

    assert len(engine.model.calls) == 4

def test_autoregressive_generation():
    engine = make_engine([5, 6, 7])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
    )

    result = engine.generate("hello", params)

    calls = engine.model.calls

    assert calls[0].tolist() == [[10, 11, 12]]

    assert calls[1].tolist() == [[10, 11, 12, 5]]

    assert calls[2].tolist() == [[10, 11, 12, 5, 6]]

    assert result == "5 6 7"

def test_zero_max_new_tokens():
    engine = make_engine([])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=0,
    )

    result = engine.generate("hello", params)

    assert result == ""
    assert len(engine.model.calls) == 0

def test_static_batching():
    engine = make_engine([
        [5,  6,  7],
        [2,  8,  9],
        [10, 2, 11],
        [10, 10, 2],
    ])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=10,
    )

    results = engine.generate_batch(
        ["hello", "world", "test"],
        params,
    )

    assert results == [
        "5",
        "6 8",
        "7 9 11",
    ]

    assert len(engine.model.calls) == 4

    # Static batching keeps the batch size unchanged.
    for call in engine.model.calls:
        assert call.shape[0] == 3