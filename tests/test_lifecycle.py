"""Chapter 11 with real CPU tensors and deterministic, tiny weights."""

import torch
from test_prefix_cache import make_prefix_engine

from mini_infer.sampling import SamplingParams


def params(count):
    return SamplingParams(max_new_tokens=count, temperature=0, ignore_eos=True)


@torch.inference_mode()
def test_mixed_prefix_lifecycle():
    engine = make_prefix_engine(32, max_num_batched_tokens=4, enable_mixed_batch=True)
    pool = engine.kv_cache_manager
    seed = engine.add_request("10 11", params(1))
    assert engine.step() == [seed]
    assert pool.cached_size == 2
    a = engine.add_request("1 2", params(4))
    assert engine.step() == []
    b = engine.add_request("10 11 14 15 16 17 18", params(4))

    for step, length in enumerate([5, 7, 8, 9]):
        finished = engine.step()
        assert finished == ([a] if step == 2 else [])
        assert b.kv_cache.borrowed_prefix_len == 2
        assert b.kv_cache.get_seq_length() == length
        assert b.prefill_cursor == min(length, 7)
        assert b.output_len == step
        assert pool.radix_cache.protected_size == 2

    assert engine.step() == [b]
    assert engine.model_runner.mixed_forward_count == 2
    assert pool.request_pool.mapping == {}
    # A has 2+3 computed positions, B has 7+3 including its borrowed prefix.
    assert pool.cached_size == pool.evictable_size == 15
    pool.ensure_capacity(32)
    assert pool.available_size == 32

    # Cold, independent full forwards never touch the paged pool.
    ids = b.prompt_ids.copy()
    for token in b.output_ids:
        logits = engine.model(torch.tensor([ids]))[0, -1]
        assert logits.argmax().item() == token
        ids.append(token)
