#!/usr/bin/env bash
# Capture real control states, then compare matching lanes under every schema.
set -euo pipefail
run=${1:?provide a fresh output directory}
shift
[[ ! -e "$run" ]] || { echo "Output already exists: $run" >&2; exit 1; }
mkdir -p "$run"
cache=${NINJAX_CACHE_DIR:-/workspace/cache/jax}
bank=${NINJAX_TEAM_BANK:-/workspace/bank}
reference=${NINJAX_REFERENCE:-/workspace/reference}
capture_width=${NINJAX_CAPTURE_WIDTH:-16384}
lanes=${NINJAX_PARITY_LANES:-128}
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR="$cache"
export JAX_PLATFORMS=cuda,cpu
if [[ ${XLA_FLAGS:-} != *xla_cpu_small_while_loop_byte_threshold* ]]; then
  export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536"
fi
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=default
export NINJAX_COMPACT_STAT_EFFECTS=0 NINJAX_COMPACT_SAVED_MOVES=0 NINJAX_COMPACT_ROUTING=0
python -u -m tools.phase_six_a --bank "$bank" --reference "$reference" --cache "$cache" \
  --output "$run/capture" --width "$capture_width" --mode screen --case A7 \
  --compact 1024 --samples 1 --parity-lanes "$lanes" "$@" | tee "$run/capture.log"
if [[ " $* " != *" --execute "* ]]; then
  echo "Dry run only. Pass --execute to capture and replay."
  exit 0
fi
for case_name in control stat routing saved combined; do
  stat=0
  route=0
  saved=0
  case "$case_name" in
    stat) stat=1 ;;
    routing) route=1 ;;
    saved) saved=1 ;;
    combined) stat=1; route=1; saved=1 ;;
  esac
  export NINJAX_COMPACT_STAT_EFFECTS="$stat" NINJAX_COMPACT_ROUTING="$route" NINJAX_COMPACT_SAVED_MOVES="$saved"
  reference_args=()
  if [[ "$case_name" != control ]]; then reference_args=(--reference "$run/control"); fi
  python -u -m tools.phase_six_c_replay --snapshots "$run/capture" \
    --output "$run/$case_name" "${reference_args[@]}" | tee "$run/$case_name.log"
done
