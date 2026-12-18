"""Run the five-step tutorial workload on CPU, observing both sides of a forward."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from mini_infer.config import EngineConfig, ModelConfig
from mini_infer.engine import Engine
from mini_infer.models.qwen3 import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams


def tokenize(prompts, **kwargs):
    """The exercise uses space-separated integers so positions stay visible."""
    return SimpleNamespace(input_ids=[list(map(int, p.split())) for p in prompts])


def tiny_engine():
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(
        ModelConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=32,
        )
    ).eval()
    # Only substitute the checkpoint and tokenizer. The scheduler, runner,
    # attention, model and caches below are the normal CPU implementation.
    with (
        patch("mini_infer.engine.load_model", return_value=model),
        patch("mini_infer.engine.AutoTokenizer.from_pretrained", return_value=tokenize),
        patch(
            "mini_infer.engine.GenerationConfig.from_pretrained",
            return_value=SimpleNamespace(eos_token_id=None),
        ),
    ):
        return Engine(
            EngineConfig(
                device="cpu",
                kv_cache_type="paged",
                kv_cache_capacity=32,
                max_running_requests=2,
                attention_backend="paged_reference",
                prefill_backend="packed_reference",
                enable_prefix_cache=True,
                enable_mixed_batch=True,
                max_num_batched_tokens=4,
            )
        )


def inspect_inputs(model, args, kwargs):
    context = kwargs["paged_context"]
    print("  inputs", args[0].tolist(), "positions", kwargs["positions"].tolist())
    if hasattr(context, "metadata"):
        meta = context.metadata
        print(
            "  query offsets",
            meta.query_offsets,
            "KV offsets",
            meta.kv_metadata.kv_indptr.tolist(),
            "head rows",
            meta.last_token_indices.tolist(),
        )
    print("  mapped slots", [c.request_pool.get(c.request_id) for c in context.caches])
    print("  computed before", [c.get_seq_length() for c in context.caches])


@torch.inference_mode()
def main():
    engine = tiny_engine()
    manager = engine.kv_cache_manager
    params = SamplingParams(temperature=0, ignore_eos=True, max_new_tokens=4)
    engine.add_request("10 11", SamplingParams(temperature=0, max_new_tokens=1))
    engine.step()
    a = engine.add_request("1 2", params)
    engine.step()
    b = engine.add_request("10 11 14 15 16 17 18", params)
    hook = engine.model.register_forward_pre_hook(inspect_inputs, with_kwargs=True)
    names = {a.request_id: "A", b.request_id: "B"}
    for i in range(1, 6):
        print("step", i)
        before = a.output_len, b.output_len
        finished = engine.step()
        print(
            "  new outputs",
            f"A +{a.output_len - before[0]}",
            f"B +{b.output_len - before[1]}",
            "finished",
            [names[req.request_id] for req in finished],
        )
        print(
            "  B cursor",
            b.prefill_cursor,
            "outputs",
            b.output_ids,
            "free",
            manager.available_size,
            "retained",
            manager.cached_size,
        )
    hook.remove()
    assert a.is_finished() and b.is_finished()
    assert not manager.request_pool.mapping
    assert manager.cached_size == 15
    manager.ensure_capacity(32)
    print("after eviction", manager.available_size, "free slots")
    assert manager.available_size == 32


if __name__ == "__main__":
    main()
