#!/usr/bin/env bash
# From the extracted source root. Omit --execute for a plan without GPU work.
set -euo pipefail
run=${1:?provide a fresh output directory}
mkdir -p "$run"
execute=()
if [[ ${2:-} == --execute ]]; then execute=(--execute); fi
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR=/workspace/cache/jax
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=default
# Leave additional space for replay outputs, diagnostics and profiler buffers.
screen_width=${NINJAX_SCREEN_WIDTH:-16384}
validation_width=${NINJAX_VALIDATION_WIDTH:-20480}
shared=(--bank /workspace/bank --reference /workspace/reference --cache "$JAX_COMPILATION_CACHE_DIR")
python -u -m tools.phase_six_a "${shared[@]}" --width "$screen_width" --output "$run/screen" \
  --followup --advance --diagnostics --secondary-inputs 4096 --profile --profile-batch 80 \
  --profile-label A0 --profile-label A2-1024 --profile-label A6-1024 --profile-label A7-1024 \
  "${execute[@]}" | tee "$run/screen.log"
cases=(--case A2)
if (( ${#execute[@]} )); then
  winner=$(python -c 'import json,sys; print(next((x.split("-")[0] for x in json.load(open(sys.argv[1])) if x.startswith(("A6-", "A7-", "A8-"))), ""))' "$run/screen/finalists.json")
  if [[ -n $winner ]]; then cases+=(--case "$winner"); fi
else
  # Show the upper set of possible finalists in the dry run.
  cases+=(--case A6 --case A7 --case A8)
fi
python -u -m tools.phase_six_a "${shared[@]}" --width "$validation_width" --output "$run/wide" \
  --mode validate --both-windows --compact 1024 "${cases[@]}" "${execute[@]}" | tee "$run/wide.log"
if (( ${#execute[@]} )); then
  export JAX_PLATFORMS=cuda,cpu
  export XLA_FLAGS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["environment"]["XLA_FLAGS"])' "$run/screen/manifest.json")
  snapshots=()
  shopt -s nullglob
  for path in "$run"/screen/batch-*/secondary-*.pickle; do snapshots+=(--snapshot "$path"); done
  (( ${#snapshots[@]} )) || { echo "Missing secondary samples" >&2; exit 1; }
  python -u -m tools.benchmark_phase_six_secondary --width 4096 --capacity 1024 \
    "${snapshots[@]}" --output "$run/secondary.json"
fi
