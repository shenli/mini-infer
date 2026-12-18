from types import SimpleNamespace

import pytest
import torch
from test_kv_cache import tiny_config

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams


class FakeTokenizer:

    def __call__(
        self,
        prompts,
        padding=False,
    ):

        return SimpleNamespace(
            input_ids=[
                [int(t) for t in prompt.split()]
                for prompt in prompts
            ]
        )

def make_prefix_engine(capacity, **options):

    torch.manual_seed(42)

    engine = Engine.__new__(Engine)

    engine.config = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        enable_kv_cache=True,
        kv_cache_type="paged",
        kv_cache_capacity=capacity,
        max_running_requests=2,
        enable_prefix_cache=True,
        prefill_backend="packed_reference",
        attention_backend="paged_reference",
        **options,
    )

    engine.model = Qwen3ForCausalLM(
        tiny_config()
    ).eval()

    engine.tokenizer = FakeTokenizer()

    engine.eos_token_ids = set()

    engine.kv_cache_manager = None
    engine.radix_cache = None
    engine.cuda_graph_manager = None

    engine._init_kv_pool()
    engine._init_scheduler()

    return engine


@pytest.mark.parametrize(
    "capacity",
    [8, 32],
)
def test_engine_prefix_reuse(capacity):

    engine = make_prefix_engine(capacity)

    manager = engine.kv_cache_manager

    params = SamplingParams(
        temperature=0,
        max_new_tokens=3,
        ignore_eos=True,
    )

    # 1. Cold request.
    req_a = engine.add_request(
        "1 2 3 4",
        params,
    )

    while engine.has_pending_requests():
        engine.step()

    assert len(req_a.output_ids) == 3

    assert manager.cached_size == 6

    assert manager.available_size == capacity - 6

    assert manager.request_pool.mapping == {}

    runner = engine.model_runner

    assert runner.prefill_token_count == 4

    # 2. Warm request with the same prompt.
    req_b = engine.add_request(
        "1 2 3 4",
        params,
    )

    # Execute prefill.
    engine.step()

    assert (
        req_b.kv_cache.borrowed_prefix_len == 3
    )

    # Only the final prompt token is computed.
    assert runner.prefill_token_count == 5

    # 3. Finish decode.
    while engine.has_pending_requests():
        engine.step()

    # Outputs must match.
    assert req_a.output_ids == req_b.output_ids

    # Duplicated KV slots must be released.
    assert manager.cached_size == 6

    assert manager.available_size == capacity - 6

    assert manager.evictable_size == 6

    assert manager.request_pool.mapping == {}

    # 4. Verify complete memory recovery.
    manager.ensure_capacity(capacity)

    assert manager.available_size == capacity
    assert manager.cached_size == 0