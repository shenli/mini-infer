UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Linux)
    CUDA ?= 1
else
    CUDA ?= 0
endif

ifeq ($(CUDA),1)
    UV_EXTRA := --extra cuda
    DEVICE := cuda
else
    UV_EXTRA :=
    DEVICE := cpu
endif

UV_RUN := uv run $(UV_EXTRA)

.PHONY: sync test test-all test-gpu lint format run bench bench-serving

sync:
	uv sync $(UV_EXTRA)

test:
	$(UV_RUN) pytest -vx -m "not integration"

test-all:
	$(UV_RUN) pytest -vx

test-gpu:
	$(UV_RUN) pytest -vxs \
		tests/test_flashinfer_backend.py \
		tests/test_chunked_prefill.py \
		tests/test_mixed_batch.py \
		tests/test_cuda_graph_runner.py \
		tests/test_cuda_graph_integration.py \
		-m integration

lint:
	$(UV_RUN) ruff check .

format:
	$(UV_RUN) ruff format .

run:
	$(UV_RUN) $(ARGS)

bench:
	$(UV_RUN) python -m benchmarks.benchmark_generation \
		--device $(DEVICE) $(ARGS)

bench-serving:
	$(UV_RUN) python -m benchmarks.benchmark_serving \
		--device $(DEVICE) $(ARGS)