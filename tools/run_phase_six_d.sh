#!/usr/bin/env bash
# Run one prepared Phase 6D batch inside the verified CUDA runtime.
set -euo pipefail

usage() {
  echo "Usage: $0 WORKSPACE RESULTS [baseline|parity|regression|trace|sweep WIDTH|routing [R0|R1|R2|R1-R2]] [--execute]" >&2
  exit 2
}

(( $# >= 2 )) || usage
workspace=$(realpath "$1")
results=$(realpath -m "$2")
shift 2
execute=()
if [[ $# -gt 0 && ${!#} == --execute ]]; then
  execute=(--execute)
  set -- "${@:1:$#-1}"
fi
batch=${1:-baseline}
if (( $# )); then shift; fi
python_bin=${NINJAX_PHASE6D_PYTHON:-python}
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR="$workspace/cache/jax"
export JAX_PLATFORMS=cuda,cpu
if [[ ${XLA_FLAGS:-} != *xla_cpu_small_while_loop_byte_threshold* ]]; then
  export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536"
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=default
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export NINJAX_COMPACT_ROUTING=1
export NINJAX_COMPACT_STAT_EFFECTS=0 NINJAX_COMPACT_SAVED_MOVES=0
unset NINJAX_REALISTIC_PROFILE_DIR NINJAX_REALISTIC_PROFILE_STEPS
monitor=()
metadata="$results"
if [[ $batch == routing ]]; then
  case "${1:-R0}" in R0|R1|R2|R1-R2) ;; *) usage ;; esac
  metadata="$results/invocations/${1:-R0}"
fi
if (( ${#execute[@]} )); then
  mkdir -p "$metadata"
  exec 9>"$workspace/phase-six-d.lock"
  flock -n 9
  trap 'status=$?; for pid in "${monitor[@]}"; do kill "$pid" 2>/dev/null || true; done; echo "$status" > "$metadata/exit-status"; exit "$status"' EXIT
  printf '%s\n' "$$" > "$metadata/pid"
  mkdir -p "$workspace/cache/jax"
  nvidia-smi > "$metadata/gpu.txt"
  "$python_bin" -c 'import jax, jaxlib; print(jax.__version__, jaxlib.__version__, jax.devices()); assert (jax.__version__, jaxlib.__version__) == ("0.12.1", "0.12.1"); assert jax.default_backend() == "gpu" and "4090" in jax.devices()[0].device_kind' > "$metadata/runtime.txt"
  {
    date -u
    lscpu
    df -h "$workspace"
    free -m
    for file in /sys/fs/cgroup/{cpu.max,cpuset.cpus.effective,memory.max} /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
      if [[ -r $file ]]; then printf '%s ' "$file"; cat "$file"; fi
    done
  } > "$metadata/host.txt"
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current --format=csv -l 1 > "$metadata/usage.csv" 2> "$metadata/usage.err" 9>&- &
  monitor+=("$!")
  nvidia-smi dmon -s t -d 1 > "$metadata/pcie.log" 2>&1 9>&- &
  monitor+=("$!")
fi

run() {
  local label=$1 source=$2 catalogue=$3 r1=$4 r2=$5
  shift 5
  if (( ${#execute[@]} )); then
    printf '%s\n' "$label" > "$metadata/phase"
    date -u >> "$metadata/schedule.log"
    printf '%s\n' "$label" >> "$metadata/schedule.log"
    mkdir -p "$(dirname "$results/$label")"
    (cd "$workspace/$source"; NINJAX_SHARED_MOVE_CATALOGUE=$catalogue NINJAX_ROUTE_R1=$r1 NINJAX_ROUTE_R2=$r2 \
      "$python_bin" -u "$@" --output "$results/$label") > "$results/$label.log" 2>&1
  else
    printf '\n%s [%s catalogue=%s R1=%s R2=%s]\n' "$label" "$source" "$catalogue" "$r1" "$r2"
    printf ' %q' "$python_bin" -u "$@" --output "$results/$label"
    printf '\n'
    if [[ $1 == -m && $2 == tools.phase_six_a ]]; then
      (cd "$workspace/$source"; NINJAX_SHARED_MOVE_CATALOGUE=$catalogue NINJAX_ROUTE_R1=$r1 NINJAX_ROUTE_R2=$r2 \
        "$python_bin" "$@" --output "$results/$label")
    fi
  fi
}

validate=(-m tools.phase_six_a --bank "$workspace/bank" --reference "$workspace/reference"
          --cache "$workspace/cache/jax" --cpu-count 2 --mode validate --both-windows --compact 1024 --case A7)
replay=(-m tools.phase_six_c_replay --snapshots "$workspace/capture")

case "$batch" in
  baseline)
    (( $# == 0 )) || usage
    run baseline prepared 1 0 0 -m tools.phase_six_a --bank "$workspace/bank" \
      --reference "$workspace/reference" --cache "$workspace/cache/jax" --mode validate \
      --width 65536 --games 98304 --status-capacity 16384 --case A7 --compact 1024 --candidate-only "${execute[@]}"
    ;;
  parity)
    (( $# == 0 )) || usage
    run historical historical 0 0 0 "${replay[@]}"
    run current current 0 0 0 "${replay[@]}" --reference "$results/historical"
    run catalogue current 1 0 0 "${replay[@]}" --reference "$results/historical"
    ;;
  regression)
    (( $# == 0 )) || usage
    run historical historical 0 0 0 "${validate[@]}" --width 16384 "${execute[@]}"
    run current current 0 0 0 "${validate[@]}" --width 16384 "${execute[@]}"
    run catalogue current 1 0 0 "${validate[@]}" --width 16384 "${execute[@]}"
    run historical-repeat historical 0 0 0 "${validate[@]}" --width 16384 "${execute[@]}"
    ;;
  trace)
    (( $# == 0 )) || usage
    trace=(-m tools.phase_six_a --bank "$workspace/bank" --reference "$workspace/reference"
           --cache "$workspace/cache/jax" --cpu-count 2 --width 16384 --mode screen --case A7
           --compact 1024 --capture 80 --steady-batches 81 --samples 3 --diagnostics --profile --profile-batch 80)
    run historical historical 0 0 0 "${trace[@]}" "${execute[@]}"
    run current current 0 0 0 "${trace[@]}" "${execute[@]}"
    run catalogue current 1 0 0 "${trace[@]}" "${execute[@]}"
    if [[ ${NINJAX_PHASE6D_CONTINUATION_PROBE:-0} == 1 ]]; then
      run catalogue-fallback-probe prepared 1 0 0 "${trace[@]}" "${execute[@]}"
    fi
    ;;
  sweep)
    (( $# == 1 )) || usage
    steady=120
    case "$1" in
      16384|24576|32768|49152|65536) ;;
      98304) steady=60 ;;
      *) usage ;;
    esac
    run "catalogue-$1" prepared 1 0 0 "${validate[@]}" --width "$1" --steady-batches "$steady" \
      --steady-games 180224 --steady-reference "$workspace/steady-reference" "${execute[@]}"
    ;;
  routing)
    (( $# <= 1 )) || usage
    variant=${1:-R0}
    case "$variant" in
      R0) r1=0; r2=0 ;;
      R1) r1=1; r2=0 ;;
      R2) r1=0; r2=1 ;;
      R1-R2) r1=1; r2=1 ;;
      *) usage ;;
    esac
    reference=()
    if [[ $variant != R0 ]]; then
      reference=(--reference "$results/parity/R0")
    fi
    run "parity/$variant" prepared 1 "$r1" "$r2" "${replay[@]}" "${reference[@]}"
    run "performance/$variant" prepared 1 "$r1" "$r2" "${validate[@]}" --width 16384 "${execute[@]}"
    ;;
  *) usage ;;
esac
if (( ${#execute[@]} )); then
  echo complete > "$metadata/phase"
fi
