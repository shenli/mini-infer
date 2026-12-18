from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_kv_cache import tiny_config

import mini_infer.engine as engine_module
from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.forward_batch import ForwardMode
from mini_infer.model_runner import ModelRunner
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams


class TestTokenizer:

    def __call__(self, prompts, **kwargs):

        prompt_ids = {
            "short": [1, 2],
            "long": [7, 8, 9, 10, 11, 12],
        }

        return SimpleNamespace(
            input_ids=[
                prompt_ids[prompt].copy()
                for prompt in prompts
            ]
        )

@pytest.mark.parametrize(
    "enable_mixed,has_decode,has_prefill,expected",
    [
        (False, True, True, "separate"),
        (True, True, True, "mixed"),
        (True, True, False, "decode"),
        (True, False, True, "prefill"),
        (True, False, False, "empty"),
    ],
)
def test_execution_dispatch(
    enable_mixed,
    has_decode,
    has_prefill,
    expected,
):

    # Construct only the engine state needed
    # for execution dispatch.
    engine = Engine.__new__(Engine)

    engine.config = SimpleNamespace(
        enable_mixed_batch=enable_mixed,
    )

    runner = Mock(spec=ModelRunner)

    engine.model_runner = runner

    decode_requests = (
        [object()]
        if has_decode
        else []
    )

    prefill_chunks = (
        [object()]
        if has_prefill
        else []
    )

    engine._execute_scheduled_batch(
        decode_requests,
        prefill_chunks,
    )

    if expected == "mixed":

        runner.run_mixed.assert_called_once_with(
            decode_requests=decode_requests,
            prefill_chunks=prefill_chunks,
        )

        runner.run.assert_not_called()
        runner.run_prefill_chunks.assert_not_called()

    else:

        runner.run_mixed.assert_not_called()

        if has_decode:

            runner.run.assert_called_once_with(
                decode_requests,
                ForwardMode.DECODE,
            )

        else:

            runner.run.assert_not_called()

        if has_prefill:

            runner.run_prefill_chunks.assert_called_once_with(
                prefill_chunks
            )

        else:

            runner.run_prefill_chunks.assert_not_called()


@torch.inference_mode()
def test_mixed_engine_matches_separate(
    monkeypatch,
):

    def run_engine(enable_mixed, batched=False):

        torch.manual_seed(42)

        model = Qwen3ForCausalLM(
            tiny_config()
        ).eval()

        # Avoid downloading a real model.
        monkeypatch.setattr(
            engine_module,
            "load_model",
            lambda *args, **kwargs: model,
        )

        monkeypatch.setattr(
            engine_module.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: TestTokenizer(),
        )

        monkeypatch.setattr(
            engine_module.GenerationConfig,
            "from_pretrained",
            lambda *args, **kwargs: SimpleNamespace(
                eos_token_id=None,
            ),
        )

        engine = Engine(
            EngineConfig(
                device="cpu",
                dtype=torch.float32,
                enable_kv_cache=True,
                kv_cache_type="paged",
                kv_cache_capacity=64,
                max_running_requests=2,
                max_seq_len=32,
                attention_backend="paged_reference",
                prefill_backend="packed_reference",
                max_num_batched_tokens=4,
                enable_mixed_batch=enable_mixed,
                enable_batched_kv_write=batched,
            )
        )

        params = SamplingParams(
            temperature=0,
            max_new_tokens=4,
            ignore_eos=True,
        )

        # Step 1: short request completes prefill.
        req_a = engine.add_request(
            "short",
            params,
        )

        engine.step()

        assert len(req_a.output_ids) == 1

        # Add another request while A is decoding.
        req_b = engine.add_request(
            "long",
            params,
        )

        runner = engine.model_runner

        before = runner.forward_count

        # Step 2: decode A and prefill B.
        engine.step()

        forward_delta = (
            runner.forward_count - before
        )

        assert forward_delta == (
            1 if enable_mixed else 2
        )

        # Decode request produces another token.
        assert len(req_a.output_ids) == 2

        # Decode consumes one token from budget.
        # The remaining three go to prefill.
        assert req_b.prefill_cursor == 3

        # Intermediate prefill produces no token.
        assert req_b.output_ids == []

        assert runner.mixed_forward_count == (
            1 if enable_mixed else 0
        )

        # Continue until all requests finish.
        for _ in range(16):

            if not engine.has_pending_requests():
                break

            engine.step()

        assert not engine.has_pending_requests()

        assert len(req_a.output_ids) == 4
        assert len(req_b.output_ids) == 4

        assert engine.request_pool.mapping == {}
        assert engine.allocator.available_size == 64
        expected = runner.decode_forward_count if batched else 0
        assert runner.eager_batched_write_forward_count == expected

        return (
            req_a.output_ids.copy(),
            req_b.output_ids.copy(),
            runner.forward_count,
            runner.mixed_forward_count,
        )

    separate = run_engine(False)

    assert run_engine(False, batched=True) == separate
    mixed = run_engine(True)

    # Both execution strategies must produce
    # the same tokens in FP32.
    assert separate[:2] == mixed[:2]

    # Mixed execution reduces model forwards.
    assert mixed[2] < separate[2]

    assert separate[3] == 0

    assert mixed[3] > 0
