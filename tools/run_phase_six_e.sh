#!/usr/bin/env bash
# Preview or run Phase 6E using one workspace and a persistent JAX cache.
set -euo pipefail
module=tools.phase_six_e
phases='6E.1|6E.2|6E.3'
if [[ ${1:-} == --phase-six-f ]]; then
  shift
  module=tools.phase_six_f
  phases='6F.1|6F.2|6F.3|6F.4|status-check|status-profile|status-check-f4'
elif [[ ${1:-} == --phase-six-g ]]; then
  shift
  module=tools.phase_six_g_plan
  phases='screen|profile|confirm'
fi
usage() {
  echo "Usage: $0 WORKSPACE RESULTS [all|$phases] [--execute]" >&2
  exit 2
}
(( $# >= 2 && $# <= 4 )) || usage
workspace=$(realpath "$1")
results=$(realpath -m "$2")
shift 2
execute=()
if [[ $# -gt 0 && ${!#} == --execute ]]; then
  execute=(--execute)
  set -- "${@:1:$#-1}"
fi
phase=${1:-all}
(( $# <= 1 )) || usage
[[ $phase == all || "|$phases|" == *"|$phase|"* ]] || usage
python_bin=${NINJAX_PHASE6E_PYTHON:-python}
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR="$workspace/cache/jax"
export JAX_PLATFORMS=cuda,cpu
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=default
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export NINJAX_COMPACT_ROUTING=1 NINJAX_SHARED_MOVE_CATALOGUE=1
export NINJAX_COMPACT_STAT_EFFECTS=0 NINJAX_COMPACT_SAVED_MOVES=0
export NINJAX_ROUTE_R1=0 NINJAX_ROUTE_R2=0
unset NINJAX_REALISTIC_PROFILE_DIR NINJAX_REALISTIC_PROFILE_STEPS
if [[ $module == tools.phase_six_g_plan ]]; then
  # The Phase 6G worker controls variant flags while compiling each stage.
  unset NINJAX_BENCH_PENDING_COTTON NINJAX_BENCH_PENDING_CONTACT
  unset NINJAX_BENCH_PENDING_CONTACT_COMPACT NINJAX_BENCH_PENDING_CONTACT_GROUPED
  unset NINJAX_BENCH_PENDING_FINISH NINJAX_BENCH_PENDING_HITS
  unset NINJAX_BENCH_CORE_ROLLBACK NINJAX_BENCH_EVENT_ROLLBACK
fi
command=("$python_bin" -u -m "$module" --workspace "$workspace" --output "$results/data" --phase "$phase" "${execute[@]}")
if (( ! ${#execute[@]} )); then
  printf ' %q' "${command[@]}"
  printf '\n'
  (cd "$workspace/prepared"; "${command[@]}")
  exit
fi
[[ ! -e $results/data && ! -e $results/monitor ]] || { echo "Use a fresh results path" >&2; exit 2; }
mkdir -p "$results/monitor" "$workspace/cache/jax"
exec 9>"$workspace/phase-six-e.lock"
flock -n 9
monitor=()
cleanup() {
  status=$?
  trap - EXIT
  for pid in "${monitor[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${monitor[@]}"; do wait "$pid" 2>/dev/null || true; done
  printf '%s\n' "$status" > "$results/monitor/exit-status"
  if (( status == 0 )); then printf 'complete\n' > "$results/monitor/phase"; fi
  exit "$status"
}
trap cleanup EXIT
printf '%s\n' "$$" > "$results/monitor/pid"
printf '%s\n' "$phase" > "$results/monitor/phase"
date -u > "$results/monitor/start-time"
nvidia-smi > "$results/monitor/gpu.txt"
"$python_bin" -c 'import jax, jaxlib; print(jax.__version__, jaxlib.__version__, jax.devices()); assert (jax.__version__, jaxlib.__version__) == ("0.12.1", "0.12.1"); assert jax.default_backend() == "gpu" and "4090" in jax.devices()[0].device_kind' > "$results/monitor/runtime.txt"
{
  date -u
  lscpu
  df -h "$workspace"
  free -m
  for file in /sys/fs/cgroup/{cpu.max,cpuset.cpus.effective,memory.max,memory.current}; do
    if [[ -r $file ]]; then printf '%s ' "$file"; cat "$file"; fi
  done
} > "$results/monitor/host.txt"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current --format=csv -l 1 > "$results/monitor/gpu-usage.csv" 2> "$results/monitor/gpu-usage.err" 9>&- &
monitor+=("$!")
nvidia-smi dmon -s t -d 1 > "$results/monitor/pcie.log" 2>&1 9>&- &
monitor+=("$!")
(cd "$workspace/prepared"; "${command[@]}") > "$results/monitor/runner.log" 2>&1
