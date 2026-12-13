import torch

from mini_infer.config import EngineConfig
from mini_infer.engine import Engine
from mini_infer.sampling import SamplingParams


device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

engine = Engine(
    EngineConfig(
        device=device,
        enable_kv_cache=True,
        kv_cache_type="paged",
        max_running_requests=2,
        kv_cache_capacity=1024,
    )
)

params = SamplingParams(
    temperature=0,
    max_new_tokens=16,
    ignore_eos=True,
)

a = engine.add_request(
    "The capital of France is",
    params,
)

b = engine.add_request(
    "The largest ocean in the world is",
    params,
)

# First iteration.
engine.step()

# New request arrives while A and B are running.
c = engine.add_request(
    "Python is a programming language that",
    params,
)

while engine.has_pending_requests():

    for req in engine.step():

        text = engine.tokenizer.decode(
            req.output_ids,
            skip_special_tokens=True,
        )

        print(
            f"Request {req.request_id}: {text}"
        )

        print(
            "Available slots:",
            engine.allocator.available_size,
        )

        print(
            "Request mapping:",
            engine.request_pool.mapping,
        )
        
assert (
    engine.allocator.available_size
    == engine.config.kv_cache_capacity
)

assert engine.request_pool.mapping == {}