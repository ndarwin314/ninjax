# Staged step optimization targets

## Current staged benchmark baseline

Use the combined saved GPU schedule as the control for new experiments.
The schedule runs through the staged benchmark tools. The production battle
step has its own JAX entry point. [Architecture](../architecture.md#component-ownership)
The width-eight follow-up uses this control to measure compact dispatch
and grouped condition events. [Follow-up results](staged-compact-dispatch-events-results.md)

| Boundary | Enabled in the combined schedule |
| --- | --- |
| Attempt and routing | One executable runs `attempt → select_move → route_hit`. It preserves the routing output tree and the rollback snapshots consumed downstream. [Move-pipeline results](staged-move-pipeline-results.md) |
| Setup and queued passes | Setup returns the any-move and any-work flags in one scalar read. Skip the whole move pipeline on passes without moves, and keep the pre-pass carry when no lane has queued work. After pass two, recheck eligibility between later passes up to the six-pass limit. [Queue runner](../../tools/staged/staged_queue_gates.py) |
| Decision preparation | Gate ordinary queue preparation and replacement or revival work independently, while retaining accepted-lane event and phase updates. [Preparation gate](../../tools/staged/staged_prepare_gate_candidate.py) |
| Damage and status routing | Skip the compact damage callback when no lane selects immediate damage. The width-eight control already uses compact gated status routing. [Route gates](../../tools/staged/staged_route_experiments.py) |
| Hit finalization | Gate forced-switch work on live status drag or landed damaging drag. An eligible blocked attempt can still reveal an ability or trigger Wind Rider. [Forced-switch gate](../../tools/staged/staged_forced_switch_gate_candidate.py) |
| Dispatch and checkpoint | Gate switches, recharge, and the post-action checkpoint. Retain the order of switch and recharge handling, faint resolution, and ability cures. [Action gates](../../tools/staged/staged_action_gate_candidates.py) |
| End of turn | Gate field processing on accepted, drained, eligible lanes. Gate delayed impacts separately while retaining countdowns, impact order, and accepted-lane phase and reveal updates. [Field gate](../../tools/staged/staged_field_gate_candidate.py) |

The width-eight mixed median fell from 505.6 to 438.0 ms with command
buffers off and from 1,112.1 to 874.9 ms with them on, compared with the
attempt/routing fusion and whole-move gate alone. Both optimized schedules
matched all 401 public output leaves across the 66 fixture and configuration
combinations. The separate early scheduler checks added readbacks on active
passes and were omitted. The secondary mask also stayed out of the width-eight
configuration after both mixed passes regressed. The width-four buffers-off
archive still uses its existing secondary mask. [Gate audit and results](staged-gate-matrix-results.md#combined-replay-results)

## Optimization experiments and next targets

The counts below come from the combined width-eight replay with command
buffers off. Use unprofiled full-step samples to judge latency changes.
[Native trace counts](../../.profiling/staged-gate-matrix/off-8/native-counts.json)

### 1. Fuse hit and move finalization

The candidate runs `finalize_hit → finalize_move` in one executable. It
matched all 952 output leaves on 26 captured stage calls and all 401 public
output leaves on the 11 standard fixtures and a directed rollback fixture
in both width-eight modes.

| Command buffers | Mixed median, split → fused (ms) | Median paired saving (ms) | Faster pairs |
| --- | ---: | ---: | ---: |
| Off | 407.9 → 415.2 | −20.6 | 2 of 7 |
| On | 804.3 → 772.9 | 40.1 | 4 of 7 |

The mixed trace dropped from 4,952 to 4,922 finalizer kernels and from
20 to 18 finalizer graph launches with buffers on. Named copies rose
from 2,712 to 2,714 in both modes. Keep the split baseline. If revisiting
fusion, identify which rollback and state operands drive the remaining
copies before changing the boundary again.
[Fusion runner](../../tools/benchmark_finalizer_fusion.py) ·
[Buffers-off replay](../../.profiling/finalizer-fusion/off-8/replay.json) ·
[Buffers-on replay](../../.profiling/finalizer-fusion/on-8/replay.json)

Keep the hit-side `before_effects`, `before_accuracy`, and `before_hit`
snapshots and the move-side `before`, `before_use`, and `before_dispatch`
snapshots. Verify interruption before PP payment, caller-slot restoration,
charge release, hit history, event context, and forced switches before pivot
bookkeeping. [Staged finalizers](../../tools/benchmark_staged_step.py#L271) ·
[Compact hit finalizer](../../tools/staged/staged_compact_candidates.py#L21)

### 2. Trace the remaining damage-stage work

The width-eight mixed damage stage accounted for 13,860 kernels and 12
device-to-host reads, the highest stage counts for both metrics in that trace.
The native trace and the loaded executable's optimized HLO attribute six
reads to each pass.

| Predicate | Reads per pass |
| --- | ---: |
| Batch-wide immediate damage gate | 1 |
| Hit-loop continuation | 2 |
| Held-item reaction | 1 |
| Secondary slots | 2 |

Both mixed passes entered the hit loop once. The shared loop already accepts
route eligibility, so the next isolated experiment should hold live lanes
fixed and vary actual item and secondary work. Include successful multi-hit
damage, a later-hit miss, and contact that stops later hits. Compare full key,
hit history, and ordered events.
[Readback tool](../../tools/trace_stage_readbacks.py) ·
[Mixed damage readbacks](../../.profiling/staged-readbacks/mixed-damage-readbacks.json) ·
[Hit loop](../../ninjax/moves/multi_hit.py#L162) ·
[Previous readback analysis](../compilation/execution.md#graph-off-readbacks-in-optimized-hlo)

### 3. Gate the HP phases after status cures

The field finish stage still launched 11,783 kernels on both the width-eight
mixed and no-move traces. Both traces had just the field and delayed-impact
readbacks. The replacement-only trace had only the outer field readback.
Matching kernel names to HLO source stacks attributed 2,737 launches to the
HP residual groups, 208 to held-item updates, and 102 to Harvest and Cud Chew.
The attribution leaves shared and unnamed kernels unresolved.
[Field order](../../ninjax/battle/field.py#L65) ·
[Current field gate](../../tools/staged/staged_field_gate_candidate.py#L24) ·
[Native residual attribution](../../.profiling/staged-readbacks/residual-groups.json)

The staged candidate checks the six HP phases after status cures and
Leftovers. It skips the group when every lane has neither a possible effect
nor a pending faint. Otherwise it runs the original holder and phase order
with the original faint checkpoints. The outer field and delayed-impact
gates remain in use.

At width eight, all 16 finish-stage comparisons matched all 298 output
leaves in both command-buffer modes. The directed inputs cover burn, toxic
poison, Leech Seed with Liquid Ooze, passive healing, Curse, and delayed
impacts. The mixed finish trace went from 11,783 to 6,842 kernels and from
3,780 to 2,169 named copies in both modes. Reads rose from two to three.

| Command buffers | Mixed finish median, control → gate (ms) | Paired saving (ms) | One active lane paired saving (ms) |
| --- | ---: | ---: | ---: |
| Off | 64.0 → 39.6 | 25.0 | −3.0 |
| On | 50.7 → 42.1 | 7.1 | −12.5 |

Full-step replay matched all 401 public output leaves across the 11 fixtures
in both modes. The mixed replay's copy and kernel counts fell by the same
amount as in the finish-stage trace. With buffers on, it also used 41 fewer
graph launches. These launch reductions translated into repeatable mixed
latency savings with buffers off.

| Command buffers | Mixed full-step median, control → gate (ms) | Median paired saving (ms) | Faster pairs |
| --- | ---: | ---: | ---: |
| Off | 410.0 → 380.2 | 35.5 | 7 of 7 |
| On | 806.6 → 793.4 | −0.6 | 3 of 7 |

Peak full-step replay RSS was 6,102 MiB with buffers off and 6,150 MiB
with them on. The persistent compilation cache was disabled. Keep the
candidate available for staged buffers-off replays. The shared baseline
keeps the original finish stage given the buffers-on result and the cost
on active residual batches.

On batches with one active lane, the extra predicate leaves the whole
HP group to execute. For another group, first measure how often the group
is empty at its actual entry boundary. A general late-residual bypass also
needs to preserve Moody's PRNG advances and the berry phase flag.
[Candidate](../../tools/staged/staged_hp_residual_candidate.py) ·
[Benchmark runner](../../tools/benchmark_hp_residual_groups.py) ·
[Buffers-off replay](../../.profiling/hp-residual-groups/off-8/replay.json) ·
[Buffers-on replay](../../.profiling/hp-residual-groups/on-8/replay.json)

### 4. Reduce work on passes with switches and no moves

The width-eight no-move trace still recorded 8,438 dispatch kernels and
2,738 retirement kernels after bypassing the move pipeline. The
`dispatch_other → retire_action` candidate retains the switch, recharge
and checkpoint gates and removes one executable submission per queued pass.
Both width-eight builds matched all 299 output leaves on each of 26 stage
snapshots. In full-step replay, all 401 leaves matched on the 11 standard
fixtures and the directed Instruct control in both command-buffer modes.
Instruct and the repeated attack occurred in the expected order on all eight
lanes.

| Command buffers | Fixture | Median, split → fused (ms) | Median paired saving (ms) | Faster pairs |
| --- | --- | ---: | ---: | ---: |
| Off | Mixed | 379.6 → 365.0 | −2.1 | 3 of 7 |
| Off | No moves | 246.8 → 233.7 | 7.8 | 6 of 7 |
| On | Mixed | 885.3 → 803.8 | 68.6 | 7 of 7 |
| On | No moves | 389.9 → 332.2 | 40.6 | 6 of 7 |

Across both modes, the no-move stages fell from 11,176 to 9,634 kernels
and from 4,222 to 2,692 named copies. The mixed stages removed 1,540
kernels and 1,528 named copies. Both fixtures retained six device-to-host
reads. Graph launch counts were unchanged with buffers enabled. Keep the
fusion available as a benchmark option for command-buffer and switch-heavy
workloads using `--fusion dispatch`. The shared baseline retains separate
stages because the buffers-off mixed result varied across pairs.
[Dispatch and retirement](../../tools/benchmark_staged_step.py#L311) ·
[Queued-pass loop](../../tools/staged/staged_queue_gates.py#L17) ·
[Buffers-off replay](../../.profiling/dispatch-fusion/off-8/replay.json) ·
[Buffers-on replay](../../.profiling/dispatch-fusion/on-8/replay.json)

When screening another gate, count empty passes on untimed replays before
compiling. Measure zero, one and several eligible lanes. Use the existing
lane predicates inside the active branch, and account for any new readback
when comparing a batch-wide skip with the combined control.
[Gate audit](staged-gate-matrix-results.md#gate-locations)

## Replay and acceptance

1. Capture the entry and exit of the changed stage or block on each relevant
   queued pass. Check the output tree, shapes and dtypes, and compare every key,
   state and metadata leaf against the existing schedule. Then compare every
   public output leaf on full-step replay, including observations, events,
   rewards and accepted decisions. Keep a scalar public-step reference for
   new fixtures. [Reference checks](../../tools/benchmark_staged_step.py#L385)
2. Use the saved mixed and active-status fixtures. Add controls for whichever
   path the candidate changes. For the merge, cover an interrupted attempt,
   a failed or successful called move, a charge release, a delayed move and
   a blocked or missed hit. For the gates, compare zero and one live lane,
   including a landed damaging drag, a blocked status drag, a recharge-only
   pass, a pending replacement, a turn with two due delayed impacts and a
   Dancer follow-up that reaches a later pass.
   [Saved fixtures and delayed controls](../../tools/benchmark_staged_candidates.py#L126) ·
   [Scheduler controls](../../tools/benchmark_staged_optimizations.py#L119) ·
   [Called moves](../../unit_tests/moves/test_called_moves.py) ·
   [Charge and recharge](../../unit_tests/battle/test_charge_recharge.py) ·
   [Batched forced switching](../../unit_tests/batched/test_batch_forced_switch.py)

## GPU test matrix

Verify device access with the [ROCm smoke test](../rocm-gpu-access.md#verify-jax-can-execute-on-the-gpu)
before compiling the GPU schedules.

By default, run the control and each candidate at actual `vmap` width 8
with GPU command buffers both enabled and disabled. Run the full six-case
matrix at widths 4, 8 and 16 when explicitly requested.
For the local gate benchmark, pass `off-8 on-8` to
`.profiling/staged-gate-matrix/run-matrix.sh` to select the two default cases.

| Actual `vmap` width | GPU command buffers enabled | GPU command buffers disabled |
| --- | --- | --- |
| 4 | Stage parity and full-step replay | Stage parity and full-step replay |
| 8 | Stage parity and full-step replay | Stage parity and full-step replay |
| 16 | Stage parity and full-step replay | Stage parity and full-step replay |

- Compile each full-step schedule with a single device-resident batch of the
  given width. Use the full-step runner and its width-specific fixtures and
  archives. Sequential four-lane tiles measure serial scaling. Each wider
  matrix entry requires its own compiled stages.
  [Full-step width options](../../tools/benchmark_gate_matrix.py) ·
  [Previous scaling measurements](../compilation/execution.md#combined-replay-and-scaling)
- At each width, include a representative mix of single-hit, multi-hit and
  status moves, switches and replacement or recharge lanes. Include gate
  controls with zero eligible lanes, exactly one eligible lane and several
  eligible lanes. Use identical lane inputs, actions and PRNG keys for
  each control/candidate pair. Record eligible lanes and the share of
  passes that skip the block at each width.
- Use the benchmark wrapper's default XLA configuration for command buffers
  enabled. For disabled, set `XLA_FLAGS=--xla_gpu_enable_command_buffer=`
  inside the wrapper. Use fresh processes and separate archives for each
  width and flag setting. Record the effective flags and verify graph launch
  counts in native traces. Report an enabled run with zero graph launches as
  a run where the workload did not exercise command buffers.
  [Command-buffer control](../compilation/execution.md#staged-scheduler-and-routing-optimizations) ·
  [Replay setup](../compilation/execution.md#graph-off-replay-setup) ·
  [Archive metadata](../../tools/benchmark_staged_step.py#L464)
- Disable the persistent compilation cache and keep the 7,000 MiB process
  RSS guard for cold compilation and replay. Record compilation time and peak
  RSS for each configuration. After warmup, alternate synchronized samples
  and measure full-step latency and accepted decisions per second. Collect
  executable submissions, graph launches, named copies, total kernels,
  device-to-host reads and stream waits in separate native trace windows.
  Compare candidate and control within each width and command-buffer mode.
  [Read timing](../compilation/execution.md#combined-graph-off-replay-and-read-timing)
- If the pair exceeds the guard when loaded together, replay each variant
  in a separate fresh process with identical settings and saved reference
  outputs. If a standalone run reaches the guard or fails, record the width,
  command-buffer mode, last completed stage and peak RSS. Keep any isolated
  stage results alongside the full-step failure so the matrix shows where
  full-step parity and performance are still unverified.
