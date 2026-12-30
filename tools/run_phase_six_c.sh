#!/usr/bin/env bash
# Run four schema configurations with a shared cache and runner per schema.
set -euo pipefail
run=${1:?provide a fresh output directory}
shift
[[ ! -e "$run" ]] || { echo "Output already exists: $run" >&2; exit 1; }
mkdir -p "$run"
cache=${NINJAX_CACHE_DIR:-/workspace/cache/jax}
bank=${NINJAX_TEAM_BANK:-/workspace/bank}
reference=${NINJAX_REFERENCE:-/workspace/reference}
width=${NINJAX_WIDTH:-16384}
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR="$cache"
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=default
for case_name in control stat routing saved combined; do
  stat=0; route=0; saved=0
  case "$case_name" in
    stat) stat=1 ;;
    routing) route=1 ;;
    saved) saved=1 ;;
    combined) stat=1; route=1; saved=1 ;;
  esac
  export NINJAX_COMPACT_STAT_EFFECTS="$stat" NINJAX_COMPACT_ROUTING="$route" NINJAX_COMPACT_SAVED_MOVES="$saved"
  printf '%s\n' "Starting $case_name"
  python -u -m tools.phase_six_a --bank "$bank" --reference "$reference" --cache "$cache" \
    --output "$run/$case_name" --width "$width" --mode validate --both-windows \
    --compact 1024 --case A7 "$@" | tee "$run/$case_name.log"
done
