#!/usr/bin/env bash
# Run after extracting the source overlay and team bank on the CUDA host.
set -euo pipefail
export NINJAX_BENCH_PACKED_EVENTS=1
export NINJAX_BENCH_EVENT_CAPACITY="${NINJAX_BENCH_EVENT_CAPACITY:-32}"
export JAX_ENABLE_COMPILATION_CACHE=false
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export XLA_FLAGS=''
exec python -u -m tools.event_rollout "$@"
