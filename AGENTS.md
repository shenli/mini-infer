## Development Environment

Development takes place on macOS, with CUDA testing and performance benchmarks performed on an Ubuntu machine with an NVIDIA RTX 4070-series GPU.

- Keep the core engine independent of the execution device.
- Support CPU execution for correctness testing.
- Support Apple MPS where practical.
- Never hardcode CUDA devices in device-independent modules.
- Keep scheduling, allocation, and radix cache logic testable without a GPU.
- Use a naive PyTorch attention backend as the correctness reference.
- Implement FlashInfer as an optional CUDA-only backend.
- Lazily import CUDA-specific dependencies.
- Mark GPU-specific tests with pytest's `cuda` marker and skip them when CUDA is unavailable.
- Use small randomly initialized models for fast unit tests.
- Validate real-model outputs against Hugging Face Transformers.
- Use the same pyproject.toml and uv.lock across both environments.
- Run performance benchmarks on Ubuntu with CUDA.
- Never report unexecuted GPU tests as passing.