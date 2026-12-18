# Run from the repository root

Use Python 3.12, uv and Make. The [project settings](../pyproject.toml) and [lock file](../uv.lock) are shared across macOS and Linux. The installed Python package is `mini_infer`. Run the examples as modules so the project root is on the import path.

## CPU

```sh
uv --version
uv python install 3.12
make CUDA=0 sync
make CUDA=0 test
make CUDA=0 run ARGS="python -m examples.generate"
make CUDA=0 run ARGS="python -m examples.continuous_batching"
```

Already have Python 3.12? Skip the interpreter installation. Without Make the corresponding steps are `uv sync --frozen`, `uv run --frozen pytest -m "not integration"` and `uv run --frozen python -m examples.generate`. Linux defaults to CUDA=1 in the Makefile. Set CUDA=0 explicitly on CPU-only Linux. This omits the FlashInfer extra. The locked Linux PyTorch wheel may still install NVIDIA runtime packages. A CPU example explicitly selects CPU even if an accelerator is visible.

[Weights](../mini_infer/models/weights.py) come from the Hugging Face Hub unless the model name is a local directory. The first real run needs network access or a populated cache. Allow space for the weights and several GiB of RAM for loading. Hub downloads normally live under `~/.cache/huggingface/hub`. Set `HF_HOME` to choose a different root. After a full first run, `HF_HUB_OFFLINE=1` uses cached files. A local directory must also contain tokenizer and generation configuration files. The engine expects a single `model.safetensors`. Never add weights to Git.

## NVIDIA and FlashInfer

Use an NVIDIA-equipped Linux x86-64 system. Check [tested versions](benchmarks/environment.md) first. The driver runs GPU work, the toolkit supplies nvcc and headers for compilation, and `torch.version.cuda` identifies the runtime build targeted by PyTorch. These version strings can differ. The version shown by nvidia-smi does not select the compiler. FlashInfer is an additional library with kernels that may compile on first use.

```sh
nvidia-smi
nvcc --version
make CUDA=1 sync
make CUDA=1 run ARGS="python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())'"
make CUDA=1 test-gpu
make CUDA=1 run ARGS="python -m examples.paged_attention"
```

On the validation machine two toolkits were installed. We exported `CUDA_HOME=/usr/local/cuda-13.2` and prepended `$CUDA_HOME/bin` to PATH to use nvcc 13.2. Adapt the location to the installed toolkit. Missing FlashInfer may lead to skipped tests. Check the counts and the example’s token comparison. Use `uv run --frozen --extra cuda` for direct GPU commands so uv keeps the optional dependency.

## Make and arguments

[Makefile](../Makefile) targets use the frozen lock. `make help` lists commands. `run` takes a full command via ARGS. `bench` and `bench-serving` supply the Python module and device already. Provide only additional flags. For a cached offline run, set `UV_OFFLINE=1 HF_HUB_OFFLINE=1` once dependencies and weights are present. See [tests](testing.md), [benchmark recipes](benchmarks/README.md) and [limitations](limitations.md).
