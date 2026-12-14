import torch

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


def run(backend: str):

    engine = Engine(
        EngineConfig(
            model_name="Qwen/Qwen3-0.6B",
            device="cuda",
            dtype=torch.bfloat16,
            enable_kv_cache=True,
            kv_cache_type="paged",
            kv_cache_capacity=1024,
            max_running_requests=4,
            attention_backend=backend,
        )
    )

    prompts = [
        "The capital of France is",
        "The largest ocean on Earth is",
        "Python is a programming language that",
    ]

    params = SamplingParams(
        temperature=0,
        max_new_tokens=32,
        ignore_eos=True,
    )

    requests = [
        engine.add_request(prompt, params)
        for prompt in prompts
    ]

    while engine.has_pending_requests():
        engine.step()

    outputs = []

    print(f"\nBackend: {backend}")

    for req in requests:
        text = engine.tokenizer.decode(
            req.output_ids,
            skip_special_tokens=True,
        )

        print(f"Request {req.request_id}: {text}")

        assert len(req.output_ids) == 32

        outputs.append(list(req.output_ids))

    return outputs


if __name__ == "__main__":

    reference = run("paged_reference")

    actual = run("flashinfer")

    print(
        "\nGenerated token IDs match:",
        reference == actual,
    )