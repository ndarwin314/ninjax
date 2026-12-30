# Staged gate audit and benchmark

The width-eight screen starts from the previously tested attempt/routing
fusion and whole-move gate. Each new gate is checked against the saved stage
it replaces. Full-step replay compares the original staged control, that
previous pair, and the pair plus the selected new gates.
[Previous results](staged-move-pipeline-results.md)

## Gate locations

| Boundary | Batch eligibility and behavior to preserve | Experiment |
| --- | --- | --- |
| Decision preparation | Independently check accepted ordinary turns and accepted replacements or revivals. Keep event clearing and phase updates on accepted lanes. | Split the existing queue and replacement callbacks. [Candidate](../../tools/staged/staged_prepare_gate_candidate.py) |
| Queued-action entry and early passes | An unaccepted, terminal, drained or paused lane cannot execute a queued action. A queued move can still create Dancer or Instruct work. | Check before the first pass and after pass one. Compare the extra readbacks against idle and single-pass savings. [Candidate](../../tools/staged/staged_queue_gates.py) |
| Queued-action tail | After pass two, recheck the same scheduler eligibility as long as later passes could run. Keep the six-pass limit and stop before idle setup or retirement. | Extend the existing pass-two check. [Candidate](../../tools/staged/staged_queue_gates.py) |
| Move setup and pipeline | The previous gate can skip the move stages if no lane has branch zero, while retaining switch, recharge and retirement. When setup finds no queued work, retain the pre-pass carry. | Produce the move and queued-work flags together inside setup and read them together. [Candidate](../../tools/staged/staged_setup_mask_candidate.py) |
| Damage route | No lane may satisfy the existing ready, immediate damage predicate. Keep the live key, battle and rollback context when skipping. | Test a compact outer damage gate. [Candidate](../../tools/staged/staged_route_experiments.py) |
| Speculative secondaries | Mask secondary probabilities only in lanes where the damage callback result will be discarded. | Recheck the existing compact mask at width eight. [Candidate](../../tools/staged/staged_secondary_candidates.py) |
| Status route | Every lane must be outside the ready, immediate, non-forced status route. | Retain the existing compact status gate where used by the saved control. [Candidate](../../tools/staged/staged_route_experiments.py) |
| Forced-switch work after a hit | Use the live status-drag or landed damaging-drag predicate. A blocked attempt can still reveal abilities or trigger Wind Rider. Keep preparation inside the eligible block and preserve entry order. | Gate the switch block between the existing hit and pivot updates. [Candidate](../../tools/staged/staged_forced_switch_gate_candidate.py) |
| Switch, recharge and post-action checkpoint | Branch one switches, branch two spends recharge, and branches zero and one resolve pending faints and ability cures. Preserve their order and active lanes. | Test switch and recharge gates with and without a third checkpoint gate. [Candidate](../../tools/staged/staged_action_gate_candidates.py) |
| Field work at phase completion | Gate field processing on accepted, drained, nonterminal lanes with no outstanding replacement or Instruct request. Keep phase and reveal updates on accepted lanes. | Test with and without the delayed-impact gate. [Candidate](../../tools/staged/staged_field_gate_candidate.py) |
| Delayed impacts | A batch with no due hit can skip impact resolution while still ticking the countdowns. Preserve order when two hits are due. | Recheck the existing delayed gate at width eight. [Candidate](../../tools/staged/staged_rare_gates.py) |

Setup, dispatch and retirement on wholly idle queued passes are covered by
the scheduler exit. Gating retirement separately would leave the earlier
idle work in place. Charge, called-move and miss paths still need attempt
finalization and rollback state. An accuracy or damage predicate cannot
skip that whole tail. The field callback still has round counters,
conditions and item checks on an ordinary turn. Its smaller phases would
need independently verified predicates and a cost comparison for each
additional synchronization. Observation still produces the public state,
legal-action masks and event output for rejected or terminal decisions.
[Scheduler](../../ninjax/battle/scheduler.py) · [Field phase](../../ninjax/battle/field.py) ·
[Staged boundaries](../../tools/benchmark_staged_step.py)

## Width-eight scheduler screen

The scheduler control ran six passes with the previous pair. Rechecking
continuation after pass two stopped after pass three. The median fell from
1,051.2 to 848.0 ms with seven wins in seven timing pairs. The ordinary
mixed case still used two passes, with a paired median cost of 2.9 ms.

Adding separate checks before the first pass and after pass one skipped all
queued passes on the replacement-only and idle controls. Their paired
median savings were 168.4 and 147.7 ms. The extra checks cost 8.2 ms in the
mixed fixture and 18.8 ms in the recharge fixture at the paired median.
The fused setup-work flag tests the same idle exit without an additional
readback.

## Width-eight stage screen

Command buffers were disabled during stage screening. Each reported stage
compared seven paired calls on the same saved stage operands. The fixtures
include ordinary turns, accepted replacement, recharge, status-only and
forced-switch controls. The compiled branches also matched their saved
reference outputs.

| Gate | Example stage result | Hot-path accounting |
| --- | --- | --- |
| Queue preparation | Ordinary-only setup fell from 54.3 to 6.2 ms. Idle setup fell from 55.0 to 3.7 ms. | Mixed setup took 47.8 ms versus 44.2 ms. Replacement-only setup took 46.1 ms versus 41.3 ms. |
| Empty damage route | The first all-status pass fell from 18.6 to 8.0 ms. | The paired savings across the two mixed damage passes were −3.3 and +3.2 ms. The earlier whole-move gate already skips damage for the no-move control. |
| Secondary mask | It matched the control outputs. | Both mixed passes regressed at the paired median, by 5.4 and 13.5 ms. The previous four-lane control retains its existing mask. |
| Forced-switch block | The two mixed hit finalizers fell from 30.8 to 11.0 ms and from 24.8 to 10.1 ms. | The active Whirlwind pass was nearly flat by the paired median, with a 0.2 ms saving. |
| Switch and recharge | The second mixed dispatch fell from 34.5 to 13.0 ms. The recharge control saved 13.3 ms at the paired median in each pass. | The first mixed dispatch had a paired median cost of 3.8 ms when switching was live. |
| Post-action checkpoint | Compared directly with the switch/recharge gates, the combined variant reduced the first mixed dispatch from 36.7 to 18.9 ms and the two recharge dispatches from 9.1 to 6.4 ms and 8.4 to 6.6 ms. | The scheduler and second ordinary dispatch medians were close. |
| Field completion | The replacement-only finish fell from 76.1 to 5.1 ms. The idle finish fell from 77.5 to 6.5 ms. | The mixed and ordinary finish medians stayed within 2 ms of their isolated controls. |
| Delayed impacts | The countdown control fell from 75.7 to 71.9 ms and retained its pending timer. | Two due impacts took 81.0 ms versus 74.2 ms. The ordered path still completed both impacts. |
| Field and delayed gate together | The mixed finish fell from 71.4 to 62.2 ms. Replacement-only finish fell from 70.7 to 5.2 ms. | The paired cost when impacts were due was 3.4 ms. |

The scalar public step matched all 296 episode leaves and the valid and
accepted flags on sampled recharge, replacement and drag lanes. The stage
screen's original Dragon Tail fixture was immune, so the full replay uses
a neutral target for damaging drag and includes Wind Rider and Suction Cups
controls.

## Combined configuration

The replay retains the attempt/routing fusion and whole-move gate. It
also enables the fused setup flags and idle exit, scheduler tail exit,
queue/replacement gates, empty damage-route gate, forced-switch gate,
switch/recharge/checkpoint gates, and the combined field and delayed-hit
gate. It uses a single host read for the two setup flags. The standalone
early scheduler checks stay out of the combined configuration because
they add readbacks to active passes. The four-lane graph-off damage gate
retains that control's existing secondary mask.

The reference is the pre-candidate staged control in the same
configuration. The previous-pair column isolates the incremental
changes. The original four-lane controls use different surrounding
stages by command-buffer mode, so flag-only comparisons use the wider
controls. Each configuration runs actual `vmap` batches at its stated
width with persistent caching disabled, four pinned CPU cores for replay,
and a 7,000 MiB RSS guard.

Local reproduction uses
`.profiling/staged-gate-matrix/run-matrix.sh` through the approved ROCm
device-access path. The script builds missing gate executables,
checks complete output parity, and saves seven alternating samples and
separate native traces under `.profiling/staged-gate-matrix/`.
[ROCm access](../rocm-gpu-access.md) ·
[Benchmark runner](../../tools/benchmark_gate_matrix.py)

## Combined replay results

Both optimized schedules matched all 401 public output leaves on all 66
fixture and configuration combinations. The combined schedule lowered the
batch median on 61 of 66 combinations compared with the previous pair.
All five higher medians occurred on the no-move fixture. The largest
increase was 6.2% at width sixteen with command buffers on.

At width eight, the combined schedule won all seven timing pairs on ten of
the 11 fixtures in both modes. The no-move median stayed within 0.4 ms of
the previous pair. The scheduler median fell from 1,085.7 to 623.4 ms with
buffers off and from 2,006.9 to 1,096.8 ms with buffers on. Replacement-only
fell from 281.3 to 80.8 ms with buffers off and from 377.3 to 74.6 ms with
buffers on.

| Width | Command buffers | Mixed p50 original / previous pair / combined (ms) | Combined mixed decisions/s | Replay method | Peak replay RSS (MiB) |
| ---: | --- | ---: | ---: | --- | ---: |
| 4 | Off | 422.5 / 418.0 / 373.1 | 10.57 | Standalone | 6,915 |
| 4 | On | 2,035.1 / 2,001.0 / 1,362.6 | 2.93 | Standalone | 6,778 |
| 8 | Off | 546.7 / 505.6 / 438.0 | 17.60 | Paired | 6,841 |
| 8 | On | 1,027.2 / 1,112.1 / 874.9 | 9.30 | Paired | 6,406 |
| 16 | Off | 416.5 / 414.2 / 367.7 | 43.08 | Paired | 6,862 |
| 16 | On | 1,070.8 / 999.0 / 760.0 | 20.67 | Standalone | 5,951 |

The width-eight command-buffer runs were collected in different sessions.
Both width-four paired replays reached the 7,000 MiB RSS guard during
original-schedule warmup. The width-sixteen buffers-on paired replay reached
the guard while collecting the native scheduler trace. The corresponding
standalone replays use differences between medians from separate processes.
Every completed configuration used seven
samples per schedule and fixture with persistent compilation caching disabled.
The [full results CSV](../../.profiling/staged-gate-matrix/full-matrix.csv) records
all 66 fixture and configuration combinations.

| Width | Command buffers | Mixed kernels, previous → combined | Named copies | Device-to-host reads | Graph launches |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Off | 63,796 → 58,785 | 26,975 → 25,887 | 20 → 29 | 0 → 0 |
| 4 | On | 128,652 → 81,967 | 56,294 → 39,099 | 69 → 27 | 692 → 650 |
| 8 | Off | 68,838 → 58,952 | 28,182 → 25,767 | 17 → 29 | 0 → 0 |
| 8 | On | 68,838 → 58,952 | 28,182 → 25,767 | 17 → 29 | 527 → 512 |
| 16 | Off | 68,958 → 59,083 | 28,169 → 25,777 | 17 → 29 | 0 → 0 |
| 16 | On | 68,958 → 59,083 | 28,169 → 25,777 | 17 → 29 | 527 → 512 |
