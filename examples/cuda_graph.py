import argparse
import statistics
import time

import torch
from torch import nn


def make_model(hidden_size: int) -> nn.Module:

    layers = []

    for _ in range(8):
        layers.extend([
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
        ])

    return nn.Sequential(*layers).cuda().eval()


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)

    args = parser.parse_args()

    torch.manual_seed(42)

    model = make_model(args.hidden_size)

    # Prepare multiple inputs on GPU.
    inputs = [
        torch.randn(
            args.batch_size,
            args.hidden_size,
            device="cuda",
        )
        for _ in range(8)
    ]

    # Static input buffer.
    static_input = inputs[0].clone()

    # 1. Warmup on a side stream.
    stream = torch.cuda.Stream()

    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        for _ in range(10):
            model(static_input)

    torch.cuda.current_stream().wait_stream(stream)

    # 2. Capture the graph.
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        static_output = model(static_input)

    # 3. Verify correctness with different inputs.
    input_ptr = static_input.data_ptr()
    output_ptr = static_output.data_ptr()

    for x in inputs:

        expected = model(x)

        static_input.copy_(x)

        graph.replay()

        torch.testing.assert_close(
            static_output,
            expected,
            atol=1e-5,
            rtol=1e-4,
        )

        assert static_input.data_ptr() == input_ptr
        assert static_output.data_ptr() == output_ptr

    print("CUDA Graph correctness test passed!")

    print(f"Input address:  {hex(input_ptr)}")
    print(f"Output address: {hex(output_ptr)}")

    # 4. Define execution modes.

    def eager_step(x):
        return model(x)

    def graph_step(x):
        static_input.copy_(x)
        graph.replay()
        return static_output

    # 5. Warmup both execution modes.
    for _ in range(20):
        eager_step(inputs[0])
        graph_step(inputs[0])

    torch.cuda.synchronize()

    # 6. Benchmark.
    def benchmark(step):

        torch.cuda.synchronize()

        start = time.perf_counter()

        for i in range(args.iterations):
            step(inputs[i % len(inputs)])

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        return elapsed * 1000 / args.iterations

    results = {
        "eager": [],
        "graph": [],
    }

    for i in range(args.repeats):

        modes = [
            ("eager", eager_step),
            ("graph", graph_step),
        ]

        # Alternate measurement order.
        if i % 2:
            modes.reverse()

        for name, step in modes:

            latency = benchmark(step)

            results[name].append(latency)

            print(
                f"Run {i + 1}: "
                f"{name}: {latency:.4f} ms"
            )

    eager_ms = statistics.median(results["eager"])
    graph_ms = statistics.median(results["graph"])

    print()
    print(f"Batch size:    {args.batch_size}")
    print(f"Hidden size:   {args.hidden_size}")
    print(f"Eager:         {eager_ms:.4f} ms")
    print(f"CUDA Graph:    {graph_ms:.4f} ms")
    print(f"Speedup:       {eager_ms / graph_ms:.2f}x")


if __name__ == "__main__":
    main()