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
            max_position_embeddings=128,
            num_hidden_layers=2,
            num_key_value_heads=1,
            head_dim=1,
        )
        self.cache_lengths = []
        self.caches = []

        self.dummy_param = nn.Parameter(
            torch.empty(1),
            requires_grad=False,
        )

    def forward(self, input_ids, kv_cache=None, last_token_only=False, **kwargs):
        step = len(self.calls)

        self.calls.append(input_ids.clone())

        tokens = self.tokens[step]

        b, t = input_ids.shape

        # Support both single-request and batch tests.
        if isinstance(tokens, int):
            tokens = [tokens] * b
        
        assert len(tokens) == b
        # Simulate KV Cache updates.
        if kv_cache is not None:
            self.caches.append(kv_cache)

            for layer_id in range(self.config.num_hidden_layers):
                k = torch.zeros(
                    b, 1, t, 1,
                    device=input_ids.device,
                )

                v = torch.zeros_like(k)

                kv_cache.update(layer_id, k, v)

            self.cache_lengths.append(
                kv_cache.get_seq_length()
            )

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


def make_engine(tokens, enable_kv_cache=True, kv_cache_type="contiguous"):
    # Bypass __init__ to avoid downloading real weights.
    engine = Engine.__new__(Engine)

    engine.config = EngineConfig(
        device="cpu",
        enable_kv_cache=enable_kv_cache,
        kv_cache_type=kv_cache_type,
    )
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

@pytest.mark.parametrize(
    "enable_kv_cache, kv_cache_type",
    [
        (False, "contiguous"),
        (True, "contiguous"),
        (True, "preallocated"),
    ],
)
def test_autoregressive_generation(enable_kv_cache, kv_cache_type):
    engine = make_engine(
        [5, 6, 7],
        enable_kv_cache=enable_kv_cache,
        kv_cache_type=kv_cache_type,
    )

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
    )

    result = engine.generate("hello", params)

    calls = engine.model.calls

    assert result == "5 6 7"
    assert len(calls) == 3

    # Prefill
    assert calls[0].tolist() == [[10, 11, 12]]

    if enable_kv_cache:
        # Decode only processes new tokens.
        assert calls[1].tolist() == [[5]]
        assert calls[2].tolist() == [[6]]

        assert engine.model.cache_lengths == [
            3, 4, 5,
        ]
    else:
        # Recompute the entire sequence.
        assert calls[1].tolist() == [[10, 11, 12, 5]]
        assert calls[2].tolist() == [[10, 11, 12, 5, 6]]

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


def test_static_batching_with_cache():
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

    calls = engine.model.calls

    assert len(calls) == 4

    # Prefill
    assert calls[0].shape == (3, 3)

    # Decode
    for call in calls[1:]:
        assert call.shape == (3, 1)

    assert engine.model.cache_lengths == [
        3, 4, 5, 6,
    ]

    # All forward calls must use the same cache.
    caches = engine.model.caches

    assert len(caches) == 4

    assert all(
        cache is caches[0]
        for cache in caches
    )

def test_cache_isolation_between_generations():
    engine = make_engine([
        5, 6, 7, 8,
    ])

    params = SamplingParams(
        temperature=0,
        max_new_tokens=2,
    )

    result1 = engine.generate("hello", params)
    result2 = engine.generate("world", params)

    assert result1 == "5 6"
    assert result2 == "7 8"

    caches = engine.model.caches

    assert len(caches) == 4

    # Same generation shares a cache.
    assert caches[0] is caches[1]
    assert caches[2] is caches[3]

    # Different generations use different caches.
    assert caches[0] is not caches[2]

    # Each generation starts with an empty cache.
    assert engine.model.cache_lengths == [
        3, 4,
        3, 4,
    ]

def test_max_sequence_length_with_cache():
    engine = make_engine([5, 6, 7, 8])

    engine.model.config.max_position_embeddings = 5

    params = SamplingParams(
        temperature=0,
        max_new_tokens=10,
    )

    result = engine.generate("hello", params)

    # Prompt length = 3
    # Maximum sequence length = 5
    # Allowed new tokens = 2

    assert result == "5 6"
    assert len(engine.model.calls) == 2

@pytest.mark.parametrize("field", ["attention_backend", "prefill_backend"])
def test_flashinfer_rejects_cpu_before_import(field):
    with pytest.raises(ValueError, match="FlashInfer requires CUDA"):
        EngineConfig(device="cpu", kv_cache_type="paged", **{field: "flashinfer"})


def test_invalid_batched_write_backend():
    with pytest.raises(ValueError, match="paged decode"):
        EngineConfig(device="cpu", enable_batched_kv_write=True)


def test_zero_output_never_queued():
    engine = make_engine([])
    engine.kv_cache_manager = engine.cuda_graph_manager = None
    engine._init_scheduler()
    request = engine.add_request("hello", SamplingParams(max_new_tokens=0))
    assert request.is_finished()
    assert not engine.has_pending_requests()
    assert engine.model.calls == []
