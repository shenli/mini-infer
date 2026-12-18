#!/bin/sh
# From the repository root, after uv sync --frozen --extra cuda.
set -eu
out=${1:-build/validation}
mkdir -p "$out"
run() {
    name=$1
    shift
    "${PYTHON:-.venv/bin/python}" -m benchmarks.benchmark_serving \
        --device cuda --arrival-interval-ms 0 --cache-type paged --seed 42 \
        "$@" --json "$out/$name.json"
}
if [ "$#" -lt 2 ]; then
    for mode in grouped padded; do
        run "$mode" --mode both --dtype float32 --variable-prompt \
            --num-requests 8 --max-running-requests 4 --decode-mode "$mode" \
            --warmup 1 --repeats 3 --diagnose-mismatch
    done
    set -- "$out" 8 1 4 16
fi
shift
for b do
    suffix="-b$b"
    if [ "$b" = 8 ]; then suffix=""; fi
    set -- --mode continuous --dtype bfloat16 --attention-backend flashinfer \
        --prefill-backend flashinfer --num-requests "$b" --max-running-requests "$b" \
        --prompt-len 128 --output-len 128 --arrival-burst-size "$b" \
        --kv-cache-capacity 32768 --warmup 2 --repeats 5
    run "eager$suffix" "$@"
    run "batched$suffix" "$@" --enable-batched-kv-write
    run "graph$suffix" "$@" --enable-cuda-graph
done
