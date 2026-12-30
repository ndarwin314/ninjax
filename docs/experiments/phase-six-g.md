# Phase 6G local event queue audit and writer screen

This page records historical Phase 6G settings. See the [subsequent core
and delta cleanup](phase-six-h.md#remaining-history-cleanup) for current
defaults. The confirmation suite still uses 98,304 games.

## 6G.1 · How much work reaches the queue?

Counting each Phase 6F reference decision once gives 5,742,940 accepted decisions,
5.591 rows on average, a median of 6, p95 of 9, p99 of 11, p99.9 of 14,
p99.99 of 17 and a maximum of 26. Counts above 16, 20 and 24 were 674,
29 and 2 respectively. Keep capacity 32. A smaller common path needs exact
recovery even on this suite. These counts describe committed history only.

The [source inventory](../../tools/audit_event_sites.py) found 125 lexical writer
calls, including 116 calls to emit. The packed queue holds six int32 columns,
one float and two apparent identities per row. At 65,536 lanes, 32 slots and
36 bytes per slot that is 72 MiB before counters. A branch returning a whole
queue can select across all that storage for one changed row. The main array
alone is 48 MiB. See [event storage](../../ninjax/records/events.py) for the
single-row writer, grouped boosts and the scan over 24 condition candidates.

The [scheduler](../../ninjax/battle/scheduler.py) can read announced moves before
the decision ends. Observations need apparent identities. Clear only accepted
lanes and preserve the prior history for rejected actions. Finalization in
[staged execution](../../tools/benchmark_staged_step.py) retains alternative
states. A safe optimization chooses the committed rows before writing, flushes
before dependent reads and donates only after the last reader of the old queue.
The route stage has one full main payload input and six outputs, finalize hit
has four inputs and one output, and finalize move has six inputs and three
outputs. These signature counts include snapshots and do not establish how
many allocations are live.

### Targeted replay

Phase 6F lacks per-hit history. Six selected historical Phase 6C lanes from
three batches were replayed eagerly at logical stage boundaries. All final
packed buffers matched the archive with exact discrete fields and float
rtol 1e-5, atol 1e-6. A bitwise check saw a 7.45e-9 HP fraction difference.
Batch 80 lane 80 added eight rows in damage over six hits (2, 1, 1, 1, 1, 2).
Batch 0 lane 7 added five in status and three in finalize move. Batch 250
lane 72 added five in finalize hit. These are net deltas on deliberately
busy cases. They cannot estimate speculative write frequency or prove a safe
per-stage limit. In 2,310 archived rows the apparent identities fit four bits
each including a sentinel. Packing both into spare metadata bits could save
16 MiB at full width. Prove ranges and check every consumer before pursuing it.

### Archived F4 compact-status GPU capture

Three workers covered 196,608 decisions at width 32,768. Durations below are
sums across device events and can overlap. 9,925 copies exactly matched the
24 MiB main array size, totaling 249.77 GB of 501.62 GB device-to-device and
232.89 ms of 880.69 ms copy time (8.5% of 2,733.8 ms total device duration).
The archive lacks allocation IDs to prove each copy belongs to events.

| Stage | 24 MiB copies, GB | Copy ms | Event-shaped select kernels, ms |
|---|---:|---:|---:|
| Damage | 82.39 | 80.71 | 143.08 |
| Finish | 45.45 | 46.53 | 77.85 |
| Attempt route | 21.14 | 19.84 | 30.22 |
| Finalize hit | 20.23 | 16.09 | 24.23 |
| Finalize move | 11.58 | 10.31 | 15.71 |
| Status | 1.01 | 1.53 | 11.27 |

Joining optimized HLO and trace events attributed 560.65 of 1,850.71 kernel ms
to fusions producing event-shaped arrays. Selects accounted for 389.31 ms.
Direct writer frames accounted for 168.81 ms (100.53 single, 68.28 boost).
Fused kernels include other work. These figures are not additive savings.
Of damage selects, 133.31 ms were full width and 9.77 ms were compact A7.
Start with Cotton Down in [move effects](../../ninjax/moves/effects.py)
(35.26 ms) and [contact reactions](../../ninjax/ability_effects.py) (31.73 ms).
Finish also has 48 static loops carrying the full payload. Direct condition
recorder fusions totaled only 3.69 ms, excluding loop and copy overhead.

## 6G.2 · Local experiments

[Writer runner](../../tools/phase_six_g.py) and [regression tests](../../unit_tests/batched/test_phase_six_g.py).
Run from the repository root with the project environment.

```bash
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR="$PWD/.profiling/jax-cache"
export XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
p=.profiling/phase-six-g
.venv/bin/python -m tools.audit_event_sites --output "$p/sites.json"
for w in 32768 65536; do
  .venv/bin/python -m tools.phase_six_g --width "$w" --repeats 21 --output "$p/cpu-$w.json"
done
```

Each width used a single process. Each variant was compiled once per shape,
checked and warmed, then timed in shuffled order with synchronization.
Fresh input preparation was excluded, including R9 ref creation. R9 includes
freezing. R12 includes copying scratch storage to preserve an original owner.
Synthetic masks were 25% enabled for one and eight candidates, 2% for 24,
with forced boundary cases. All R outputs were compared exactly against an
independent NumPy append including disabled lanes, row order, sticky overflow,
saturation and untouched storage. C uses real condition packing and compares
to the scheduler scan body on synthetic conditions. It is a separate workload.
JAX 0.12.1 rejected a direct ref write inside a vmapped conditional with
`State effect not supported in vmap-of-cond.` R4 moves the effect outside.

Warmed medians in milliseconds. Columns give width and candidate count. Alias and temporary storage are compiler estimates in MiB at 65,536 lanes and 24 candidates. External refs have a different signature.

| Case | Writer | 32k × 1 | 32k × 8 | 32k × 24 | 64k × 1 | 64k × 8 | 64k × 24 | Alias | Temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | Functional scan | 7.52 | 14.16 | 36.77 | 19.64 | 33.10 | 72.11 | 0.0 | 91.5 |
| R1 | Scan + donation | 0.93 | 7.33 | 29.46 | 1.79 | 13.96 | 61.52 | 72.31 | 91.5 |
| R2 | Local vmapped refs | 9.77 | 19.11 | 55.16 | 26.12 | 57.06 | 191.78 | 0.0 | 91.5 |
| R3 | Batched masked refs | 9.77 | 17.49 | 47.71 | 25.86 | 52.94 | 148.48 | 0.0 | 92.0 |
| R4 | Pending rows + batched refs | 10.06 | 17.53 | 41.59 | 25.48 | 52.08 | 131.96 | 0.0 | 92.0 |
| R5 | Grouped refs | 10.07 | 31.82 | 89.71 | 25.31 | 68.49 | 141.20 | 0.0 | 288.25 |
| R6 | Grouped functional scatter | 7.61 | 10.63 | 21.61 | 18.92 | 24.42 | 37.46 | 0.0 | 74.75 |
| R7 | Grouped scatter + donation | 0.97 | 4.73 | 13.12 | 1.73 | 9.42 | 25.03 | 72.31 | 75.0 |
| R8 | Batched refs + donation | 3.91 | 11.23 | 46.00 | 8.28 | 42.27 | 143.88 | 72.31 | 92.0 |
| R9 | Caller-owned refs | 3.78 | 11.47 | 42.77 | 8.56 | 42.66 | 119.32 | 72.0 | 92.0 |
| R10 | Conditional queue scan | 12.70 | 69.44 | 176.19 | 30.51 | 167.33 | 315.45 | 0.0 | 130.5 |
| R11 | Conditional scan + donation | 9.48 | 61.32 | 175.69 | 22.51 | 150.88 | 290.93 | 72.31 | 130.5 |
| R12 | Scratch copy + donated scan | 8.57 | 15.48 | 37.83 | 19.43 | 29.74 | 73.35 | 72.31 | 91.5 |
| C0 | Condition scan | — | — | 12.98 | — | — | 34.07 | 0.0 | 18.5 |
| C1 | Condition scan + donation | — | — | 5.24 | — | — | 9.89 | 72.31 | 18.5 |
| C2 | Grouped conditions | — | — | 19.49 | — | — | 50.12 | 0.0 | 72.0 |
| C3 | Grouped conditions + donation | — | — | 11.51 | — | — | 35.85 | 72.31 | 72.25 |

Process totals in seconds with persistent cache enabled. Wall includes input refresh, validation, compiler inspection and dispatch overhead. Warm sums synchronized samples.

| Width | Setup | Lower | Compile/load | Warmup | Warm | Wall | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 0.24 | 1.05 | 3.05 | 1.73 | 26.94 | 45.60 | 946.60 |
| 65536 | 0.53 | 1.03 | 3.12 | 4.91 | 61.47 | 113.44 | 1385.61 |

Both processes recorded 56 cache-eligible requests each and no reported hits.
The timing excludes interpreter startup. No cold-cache comparison was attempted.

## Runpod shortlist

1. **Move selection before append.** In full-width damage, compare the existing
   Cotton Down and contact paths against branches returning a small ordered
   block of valid rows. Append once after the branch. Preserve every other
   state change and PRNG progression. R10 versus R0 shows why this comes first.
   At 24 candidates donation alone left 290.93 ms of 315.45 ms. The masked
   functional scan took 72.11 ms even without donation. The exact integrated
   branch rewrite remains unmeasured.
2. **Test exclusive donation independently.** Compare the same writer with
   and without event-only donation after resolving rollback. At one candidate
   R1 reduced 19.64 ms to 1.79 ms, while saving the old queue via R12 cost
   19.43 ms. The compiler reported 72.31 MiB aliased in both donated cases.
   Avoid splitting out a new kernel just to donate without measuring launch
   overhead. Use C0/C1 as a small real-writer control.
3. **Group already available rows.** Compare R6/R7 against R0/R1 for ordered
   multi-row bursts. R7 was 2.46× faster than R1 at 24 candidates. Keep
   condition generation separate. C3 used 72.25 MiB of temporary storage
   versus 18.5 for C1 and took 3.63× as long. Do not generalize grouped
   scatter gains to producing every possible row.
4. **Defer a ref migration.** R8 and R9 achieved aliasing but paid for masked
   reads and writes. If GPU lowering remains uncertain, include R8 as one
   isolated comparison against R1. Skip grouped refs, caller-managed refs
   and the unsupported conditional pattern for integrated trials.

Use a shared runner and cache, width 65,536, packed 32, catalogue, A7 and
compact status with the 16,384 bucket. Reset all inputs between paired
runs. Check all 98,304 games including exact ordered rows, visible identities,
overflow, rollback, PRNG and final state with the established float tolerance.
Retain a candidate only for reproducible warmed throughput gains at parity.
Profile matched windows for select and scatter durations, D2D sizes and times,
allocation aliasing, temporary bytes, host RSS, device peak and launch gaps.
Measure compile/load separately. CPU writer ratios do not predict game speedup.

Local evidence lives under `.profiling/phase-six-g/`. See `distribution/summary.json`,
`sites.json`, `ranges.json`, `replay2.log`, `hlo/README.md`, `hlo/kernels.json`
and the two CPU JSON files for raw samples and optimized operation counts.

## 6G.3–6G.5 · Pending events in real mechanics

These prototypes were off by default during Phase 6G. Set each flag before importing the engine.
They retain the public battle state and use the existing event writers against
a bounded local buffer. They do not remove the final public history or change
its capacity.

- **G3** adds [pending blocks](../../ninjax/records/pending.py). Single and grouped
  writers now take capacity from the destination shape. One ordered scatter
  per changed payload field commits the valid prefix. The non-switch API leaves
  apparent switch destinations untouched, even when unused storage is nonzero.
  Overflow is sticky. A local overflow invalidates a trial and requires a wider
  block or baseline replay. There is no automatic retry.
- **G4** uses `NINJAX_BENCH_PENDING_COTTON=1` for a three-row block covering
  reflection, the speed drop and a reactive boost. `NINJAX_BENCH_PENDING_CONTACT=1`
  uses 16 rows for ability override, shield, Illusion, swap and start hooks.
  The latter is an experimental budget. Check all lifecycle combinations before
  adoption. Both paths commit after the branch, keeping previous history out of
  the conditional. They still carry a smaller queue inside it.
- **G5** uses `NINJAX_BENCH_EVENT_ROLLBACK=1` in the staged finalize-hit path.
  The three state and key gates remain in order. Capture the possible Fling
  release in one row, choose the surviving history once and append that row.
  All four history inputs still cross the stage boundary. Finalize-move
  rollback and donation of shared snapshots remain untouched.

### Paired CPU results

The [mechanic benchmark](../../tools/phase_six_g_mechanics.py) tiles a trusted
128-lane Phase 6C input to 2,048 lanes. It modifies ability, item, trigger,
history and rollback inputs to exercise both sides and edge cases. It checks
all output leaves exactly against the original, including keys, then alternates
the execution order on the same prepared arrays. Rollback uses independent
history inputs and synthetic core differences. Timings include returning
the whole state. They exclude the rest of the damage and finalize stages.

| Path | First 30 pairs, median ms | Repeat 60 pairs, median ms | Full payload HLO selects | Temporary MiB |
|---|---:|---:|---:|---:|
| Cotton Down | 16.87 → 16.38 | 16.46 → 16.00 | 2 → 0 | 3.05 → 1.49 |
| Ability contact | 27.97 → 26.32 | 25.07 → 24.17 | 22 → 0 | 19.98 → 14.06 |
| Hit rollback | 17.53 → 17.32 | 16.35 → 15.95 | 4 → 3 | 2.25 → 0.32 |

Select counts refer to optimized CPU HLO operations returning the main
[2048, 32, 6] array. Smaller selects and commit scatters remain. XLA lowered
the single four-way history choice to three selects. Compiler temporary
estimates exclude input and output buffers. Neither metric measures GPU traffic.
The modest timing gains have the same direction in both runs. Optimized HLO
text grew in all three cases, so there is no evidence of a compilation win.

| Run | Setup s | Lower s | Compile/load s | Warmup s | Warm s | Wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 0.38 | 9.90 | 14.98 | 0.14 | 3.72 | 29.88 | 1,432 |
| Repeat | 0.38 | 10.03 | 3.63 | 0.13 | 6.95 | 21.70 | 1,546 |

Both runs used JAX 0.12.1, the persistent cache and CPU testing flags above.
Setup includes the input preparation JIT. Each run reuses its compiled pairs.
The repeat benefited from prior work and is not a cold compile measurement.

### Reproduction

Use the packed-32 environment from G2 and the existing local Phase 6C capture.
The benchmark calls each variant explicitly, independent of the opt-in flags.

```bash
.venv/bin/python -m tools.phase_six_g_mechanics --output "$p/mechanics.json"
.venv/bin/python -m tools.phase_six_g_mechanics --repeats 60 --output "$p/mechanics-repeat.json"
.venv/bin/python -m tools.phase_six_g_commit --output "$p/commit.json"
```

Run [batched parity tests](../../unit_tests/batched/test_phase_six_g_pending.py)
with the ordinary pytest environment and `--run-batched`.

### Donation and validation

The [commit-only comparison](../../tools/phase_six_g_commit.py) used 65,536 lanes
and 30 alternating pairs per size, checking all leaves against the NumPy
oracle. The clean run after replay (`commit-clean.json`) gave these medians.

| Pending slots | Ordinary ms | Donated ms | Speedup |
|---:|---:|---:|---:|
| 1 | 20.64 | 5.32 | 3.88× |
| 3 | 22.58 | 7.24 | 3.12× |
| 16 | 41.00 | 24.17 | 1.70× |

Donation aliased 72.31 MiB with exclusive ownership. Fresh input preparation
is excluded from the samples. Persistent cache enabled, setup 0.41 s, lower
0.07 s, compile/load 0.28 s, warmup 0.11 s, warmed samples 3.63 s, wall
12.24 s and peak RSS 900 MiB. This is a separate boundary experiment.
No full battle state or shared rollback operand was donated.

All 18 batched and 17 condition/stat tests passed. With all three flags enabled,
six archived scalar replays matched prior stage and hit deltas and archived
event outputs under the G1 float tolerance. See `pending-replay.log` under
the local evidence directory. These examples do not cover the whole suite.

Prioritize paired GPU tests of contact and Cotton Down independently and
together. Include hit rollback as a separate arm and check actual copy traffic.
Test donation only with a demonstrated last reader. Preserve full 98,304-game
parity and reject new overflow before adopting any variant.

## Quick local GPU screen

Radeon RX 6650 XT using the [host ROCm setup](../rocm-gpu-access.md), gfx 10.3.0
override, default command buffer settings, preallocation off, persistent JAX
cache enabled, packed 32. JAX reported rocm:0 and the placement probe ran on
that device. ROCm reported missing firmware bandwidth data and unsupported
gfx1030 diagnostics for some fused reductions during compilation. All comparisons
completed and passed output checks. These are synchronized host timings for
isolated operations, including dispatch and full output handling.

| 16,384 lanes | Median paired time change, 40 pairs | Repeat, 60 pairs | Faster pairs combined |
|---|---:|---:|---:|
| Cotton Down | −26.8% | −27.9% | 75/100 |
| Hit rollback | −27.4% | −27.7% | 74/100 |
| Contact | +11.7% | +17.3% | 12/100 |

Each percentage is the median of (candidate − baseline) / baseline within
alternating pairs. At 2,048 lanes the separate medians differed by at most
1.3%. At 65,536 lanes a donated single-row commit fell from 0.928 to 0.232 ms
and won all 30 pairs. Three- and 16-row commits won 19/30 each with bimodal
latencies. Treat those as inconclusive. Prioritize Cotton Down and rollback
independently on CUDA. The original single contact block stayed disabled. The subsequent split implementation is now the default.

| Local JSON under .profiling/phase-six-g | Setup s | Lower s | Compile/load s | Warmup s | Warm s | Wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpu-mechanics.json | 0.68 | 10.55 | 11.13 | 0.52 | 2.17 | 27.11 | 1889 |
| gpu-wide.json | 1.79 | 10.17 | 11.65 | 0.54 | 4.53 | 39.46 | 3749 |
| gpu-confirm.json | 1.56 | 10.54 | 2.06 | 0.80 | 6.71 | 31.80 | 3493 |
| gpu-commit.json | 0.58 | 0.08 | 0.22 | 0.04 | 0.75 | 7.73 | 1756 |

## Architectural rewrite

Select flags before importing the battle modules. Cotton Down and split
contact now use pending rows by default. For the old writers set
`NINJAX_BENCH_PENDING_COTTON=0` and `NINJAX_BENCH_PENDING_CONTACT=0`
with compact and grouped overrides unset. Explicit contact=1 retains the
16-row benchmark. The Phase 6G plan pins each arm independently. Live
mechanics still receive a writer through the state interface.

| Flag set to 1 | Scope |
|---|---|
| `NINJAX_BENCH_PENDING_CONTACT_COMPACT` | Split contact into shield, two installs and two start hooks. Their capacities are 1, 2, 2, 8 and 8. Both installs precede either start. |
| `NINJAX_BENCH_PENDING_CONTACT_GROUPED` | Same operations, with one concatenated ordered scatter per payload field. Takes precedence over both older contact variants. |
| `NINJAX_BENCH_PENDING_FINISH` | Record each residual HP phase in 16 slots and commit before faint resolution. Covers scheduled, static and dynamic groups including binding and Salt Cure. |
| `NINJAX_BENCH_PENDING_HITS` | Keep the existing history outside the public multi-hit loop or the A7 continuation. Replay from the original loop key, cursor and history if 16 rows are insufficient. A7 keeps its first hit in the original stage. |
| `NINJAX_BENCH_CORE_ROLLBACK` | Omit history from six snapshots during attempt, use, dispatch, effects, accuracy and hit. Now the staged default unless G5 is requested. Historical 6G controls set this to zero. |

### Acceptance and recovery

The staged core variant derives cumulative predicates at each write boundary
from the same decisions used for key and state rollback. Attempt writes require
a move action, use additionally requires no interruption, and dispatch requires
a successful caller selection. Effects, accuracy and hits respectively add the
effect gate, absence of delay and hit readiness. Each tail restores its enclosing
predicate. The Fling release can still occur on a missed hit and has its own
one-row block. Finalization restores key and core together while keeping the
one committed history. Removing six history references changes the staged
interface. It does not prove that six independent physical copies were saved.

The hit fallback also gates the replay loop condition with overflow. A vmapped
conditional can evaluate both branches, so checking only at branch entry would
run a second hit loop even in batches without overflow. The retry code still
adds a second compiled body. Compile size and runtime on real multi-hit workloads
remain adoption checks. Contact and residual blocks instead rely on bounds from
the current emission paths. Require no new overflow on the complete reference
suite whenever these mechanics change.

### Checks and measurement

[Replay tool](../../tools/phase_six_g_replay.py) compares the eager staged baseline
and rewrite on six targeted archived input lanes, checks all six rollback
snapshots, and separately checks the archived public event buffers. Use the
packed-32 CPU environment above and run `.venv/bin/python -m tools.phase_six_g_replay`.
The staged move path runs for move actions in this scalar replay. The test
does not reproduce mixed-lane speculative dispatch on skipped actions.

[Residual coverage](../../unit_tests/batched/test_pending_finish.py) includes
Sitrus Berry, Cheek Pouch, Leech Seed, faints and sticky overflow. The
[multi-hit tests](../../unit_tests/batched/test_pending_multi_hit.py) use a
deterministic hit callback to force one-row overflow and compare the resulting
keys and full arrays on both public and A7 loops. The archived replay exercises
real hit callbacks. [Writer coverage](../../unit_tests/batched/test_phase_six_g_pending.py)
checks disabled scalar, switch, boost, block and partial-capacity writes.

Use the same ROCm setup as above with `tools.phase_six_g_mechanics`,
`--width 16384` and `--cases compact grouped residual core`. The contact
variants are compared separately against the unmodified ability switch.
`--cases merge` directly compares grouped against separate commits.
The residual benchmark runs a single phase before the faint checkpoint,
with phase varying by lane. The core benchmark uses three synthetic event
writes with real key/state rollback and Fling logic inside one executable.
It cannot measure savings from removing snapshot data across executables.

### Local rewrite results

Radeon RX 6650 XT, 16,384 lanes, same packed-32 ROCm settings and persistent
cache as the first screen. Each pair alternates order and checks all returned
leaves before timing. The CPU replay was also running, so synchronized host
time includes potential scheduling noise. ROCm again logged missing firmware
bandwidth data and unsupported gfx1030 reduction diagnostics during compilation.
All timed variants ran on the GPU and passed the output comparisons.

| Variant | Paired time change by run | Faster pairs | Main history selects |
|---|---|---:|---:|
| Contact, separate small commits | −33.1%, −30.0%, −10.8% | 146/150 | 22 → 0 |
| Contact, one grouped commit vs original | −19.5% | 41/50 | 22 → 0 |
| Grouped vs separate commits directly | +4.4% | 39/80 | 0 → 0 |
| Residual HP phase | +1.2%, −12.4%, −12.5% | 77/150 | 9 → 0 |
| Core rollback with full Fling branch | +88.0% | 19/40 | 4 → 1 |
| Core rollback with pending Fling | −3.0%, +52.2% | 55/110 | 4 → 0 |

The first two contact runs committed each block immediately. The third
collected the same blocks before issuing separate commits and allowed the
grouped comparison. Each percentage is the median within-pair change.
Variability is high, especially for the core test. Use separate small contact
commits as the leading CUDA candidate. The direct grouped comparison measured
21.63 ms for separate commits versus 22.08 ms grouped. Removing full-size
selections alone did not reliably predict elapsed time. No multi-hit GPU
speedup or end-to-end throughput improvement has been established.

| Evidence under .profiling/phase-six-g | Setup s | Lower s | Compile/load s | Warmup s | Warm s | Wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpu-rewrite.json | 1.31 | 11.62 | 11.65 | 0.91 | 5.16 | 40.34 | 3653 |
| gpu-rewrite2.json | 1.16 | 11.69 | 1.33 | 1.04 | 7.72 | 31.86 | 3469 |
| gpu-rewrite3.json | 1.11 | 15.72 | 12.19 | 1.59 | 9.17 | 52.22 | 3657 |
| gpu-merge.json | 1.15 | 4.40 | 0.21 | 0.59 | 3.59 | 13.48 | 3372 |

The six paired replays matched all 401 current output leaves per decision
exactly and matched archived histories with the established HP tolerance.
Batch 250 lane 72 differed from the older GPU capture in one observation
field, team HP fraction (1.00 locally versus 1.01 archived). Both local
paths agreed. See `paired-final.log`. The replay used the split contact
implementation before adding the final grouping comparison. The refactored
commit functions were checked independently by compiled GPU comparisons
and the packed batched tests. The 98,304-game CUDA run remains required
before enabling any of these paths by default.

## Runpod batch

Use [the combined launcher](../../tools/run_phase_six_g.sh) on one RTX 4090.
The [plan](../../tools/phase_six_g_plan.py) fixes width 65,536, one worker,
refill chunk 256, seed 904200, shared catalogue, packed 32, R0, A7-1024 and
compact status 16,384. Each throughput result includes all 98,304 reference
games through drain and checks 5,742,940 decisions. No reduced suite is used.

| Phase argument | Full trials | Additional work |
|---|---:|---|
| `all` (default) | 23 | 17 screens, six confirmation runs, two separate short GPU captures, isolated donation check |
| `screen` | 17 | Control, 15 candidates, repeat control and isolated donation check |
| `confirm` | 6 | Three alternating pairs against the specified candidate |
| `profile` | 6 | Same paired plan plus two short captures |

The individual arms are Cotton Down, the original 16-row contact block, split
contact, grouped contact, G5 rollback, residual HP, multi-hit and G8 core
rollback. Combination arms add the following changes to the same control.

| Candidate | Enabled changes |
|---|---|
| cotton-contact | Cotton Down and split contact |
| cotton-grouped | Cotton Down and grouped contact |
| damage-stack | Cotton Down, split contact and multi-hit |
| contact-rollback | Cotton Down, split contact and G5 |
| contact-finish | Cotton Down, split contact and residual HP |
| contact-core | Cotton Down, split contact and G8 |
| full | Cotton Down, split contact, multi-hit, residual HP and G8 |

The three contact implementations are mutually exclusive. G8 supersedes G5.
The separate donated writer check uses 1, 3 and 16 pending slots with and
without donation. It has exclusive ownership and is excluded from gameplay
rankings. Live shared battle snapshots are never donated.

### Prepare and run

Use the project environment and run `bash tools/prepare_phase_six_g.sh` from
the repository root after source changes. Transfer the contents of
`.profiling/phase-six-g-prep/transfer/` **dereferencing symlinks**. Follow
[Runpod preparation](../runpod-test-preparation.md) for SSH, monitoring, archive
verification and shutdown. Use a new workspace and the verified Python 3.14
runtime. For extraction from the saved image run the following on the pod.

```bash
incoming=/workspace/incoming
work=/workspace/phase-six-g
results=/workspace/phase-six-g-results
NINJAX_EXTRACT_SITE_PACKAGES=1 bash "$incoming/unpack.sh" "$incoming" "$work"
export PYTHONPATH="$work/runtime/usr/local/lib/python3.14/site-packages${PYTHONPATH:+:$PYTHONPATH}"
launcher="$work/prepared/tools/run_phase_six_g.sh"
bash "$launcher" "$work" "$results" all
nohup bash "$launcher" "$work" "$results" all --execute > /workspace/phase-six-g.log 2>&1 </dev/null &
```

Inside the verified image omit runtime extraction and the PYTHONPATH addition.
Use `NINJAX_PHASE6G_TARGET` to select an explicit candidate for standalone
confirm/profile runs (default `cotton-contact`). The combined plan selects
the highest-throughput non-control screen result, even if it trails control.
Confirm independently with alternating control/candidate order and report all
three gains. The adoption threshold requires positive gains in every pair
and a median gain of at least 5%. Never use the selection trial as confirmation.

### Compilation, parity and telemetry

One [worker](../../tools/phase_six_g_worker.py) constructs all schedules using
one immutable build example, a stage pool and a shared writable copy of the
verified Phase 6F cache. Only lowering sees candidate switches. Each new
configuration clears frontend traces while retaining explicit executables.
The optimized forced-switch adapter uses the same rollback selector as the
scalar finalizer. A7 is installed directly with its own device fallback,
avoiding an unused A0 build. The combined plan expects nine A7 device variants
for 16 schedules. The core layout gets its own route unpacker and reuses
compatible A7 device code. Pool entries check input trees, shapes and dtypes.
Inspect `data/reuse.json`, `builds/*/compile.json`, `builds/*/build.json` and
`session.json` for actual reuse, cache events, fingerprints and timing.

Each schedule's initial warmup checks all lanes' internal events, visible
transitions, acceptance and keys against control. Each trial starts fresh and
checks its first lane against the eager CPU oracle. Every active trajectory
checks game/turn coordinates, actions, transformations, event counts and
lengths. These checks do not compare all event payloads on every step.
Any unexpected public overflow invalidates the result, even if recovered.
Multi-hit internal retries are distinct from public overflow.

Monitor `monitor/runner.log`, `data/checkpoints.jsonl`, `data/samples.jsonl`
and `monitor/` GPU/PCIe logs. Only profile control and the selected candidate
after timing, at iterations 30–31 of separate diagnostic windows. Check
`data/selection.json`, `validated.json`, `complete.json`, trace summaries and
exit status. Investigate any profiling gaps. Archive results and cache
separately after the worker exits, verify both downloads, then stop the pod.
