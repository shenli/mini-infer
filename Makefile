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

UV_RUN := uv run --frozen $(UV_EXTRA)

.PHONY: help docs-check figures viewers book pdf sync test test-all test-gpu lint format run bench bench-serving

sync:
	uv sync --frozen $(UV_EXTRA)

test:
	$(UV_RUN) pytest -vx -m "not integration"

test-all:
	$(UV_RUN) pytest -vx

test-gpu:
	$(UV_RUN) pytest -v -m cuda

help:
	@echo "sync | test (offline unit suite) | test-all | test-gpu | lint | format"
	@echo "run ARGS='python -m examples.generate' | bench | bench-serving"
	@echo "CUDA=0 for CPU, CUDA=1 for Linux NVIDIA. Pass extra flags via ARGS."
	@echo "figures | docs-check | book (Pandoc) | pdf (Pandoc and Chrome)"
	@echo "viewers (optional interactive diagrams with Archify and Node)"

viewers:
	python3 scripts/archify.py

figures:
	python3 scripts/drawio_figures.py
	python3 scripts/figures.py
	python3 scripts/sample_figures.py
	python3 scripts/course_figures.py
	python3 scripts/results.py

docs-check:
	python3 scripts/drawio_figures.py --check
	python3 scripts/figures.py --check
	python3 scripts/sample_figures.py --check
	python3 scripts/course_figures.py --check
	python3 scripts/results.py --check
	python3 scripts/book.py --check

book: docs-check
	python3 scripts/book.py

pdf: docs-check
	python3 scripts/book.py --pdf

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
