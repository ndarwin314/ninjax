# CUDA test container and throughput sweep

For new sweeps use the [project test defaults](../../AGENTS.md#tests-and-compilation),
including the shared runner and persistent compilation cache. The historical
commands below reproduce the original process and cache settings.

Build from the repository root. The image contains the engine, test suite,
Showdown fixtures, mechanics reference data and benchmark tools. The build
context excludes project bytecode, cached compilations, profiler output, the
local virtual environment and repository credentials. JAX's CUDA wheels
provide the runtime libraries.

```sh
docker build --platform linux/amd64 -t ninjax-cuda-test:jax-0.12.1 .
docker run --rm -e JAX_PLATFORMS=cpu ninjax-cuda-test:jax-0.12.1 \
  python -m pytest --collect-only -q
```

Use an NVIDIA host with a CUDA 13 compatible driver. Tests and benchmarks are
separate entry points, so you can rerun either from the same image.

```sh
mkdir -p .profiling/cuda-width-sweeps
docker run --rm --gpus all \
  --mount "type=bind,src=$PWD/.profiling/cuda-width-sweeps,dst=/results" \
  ninjax-cuda-test:jax-0.12.1 \
  python -m tools.benchmark_width_sweep --output /results/rtx4090-run1
```

The sweep doubles `vmap` width from 32. It runs the mixed staged singles step
with one invocation in flight and an untimed check against the scalar public
step. The compiler uses its default flags. Each width starts a new process
with persistent compilation caching disabled. The peak is the highest
measured rate of accepted battle decisions per second. The sweep stops after
two consecutive doublings without a gain of at least 3% over the last material
improvement, at the width cap (4096 by default), or if a width fails. The cap
and per-width timeout bound the run. A cap or failure gives a best measured
width without establishing a plateau.

Use `--rss-limit-mib 0` if the benchmark may use all available host memory.
The default 6656 MiB guard applies to each benchmark process.

Each results directory contains raw synchronized latency samples, throughput
windows, device telemetry, per-stage compilation time, peak host memory,
and the subprocess log for every attempted width. Use `comparison.csv` for
comparisons and `sweep.json` for the hardware, settings, and stop reason.
The staged benchmark compiles from source at every width. Archived compact
dispatch results used a different stage schedule, so compare them separately.

## Optimized replay batch

Rebuild the image from this checkout before running the batch. Preview the
commands without allocating a device or launching any benchmarks.

```sh
python -m tools.benchmark_cuda_batch --output /results/rtx4090-batch1
```

To execute inside the rebuilt image, mount a results directory as above
and use the following command. Choose a new output directory for each batch.

```sh
python -m tools.benchmark_cuda_batch --output /results/rtx4090-batch1 --execute
```

| Question | Schedule and widths |
| --- | --- |
| Does the optimized schedule increase accepted decisions/s? | Baseline and optimized at 2048, 4096 and 8192 |
| How much does early termination contribute? | Queue-only at 4096 and 8192 |
| Where does throughput peak or memory run out? | Optimized at 10240, 12288, 14336 and 16384 |
| How do command buffers affect latency and capacity? | Optimized with buffers disabled at 8192 and 16384 |
| Does changing the allocator budget help? | Optimized at 16384 with a 90% GPU memory fraction |

The baseline runs all six queued passes. Queue-only adds the setup work and
move flags, skips empty move work and checks for continuation after the
second and later passes. Optimized also fuses attempt, selection and routing,
gates preparation, damage, status, forced switches and field work, and uses
compact action dispatch. Grouped condition events remain separate.

Each case uses a new process, disabled persistent compilation caching, the
same cyclic mixed fixtures, a scalar public-step parity check, 21 synchronized
latency samples and at least 10 seconds of throughput timing with one call
in flight. The default buffer setting leaves XLA flags empty. The batch
disables host RSS enforcement for Runpod. Set `--rss-limit-mib 6656` for
a guarded local run. The per-case timeout defaults to 1800 seconds.
Inspect `comparison.csv` alongside `manifest.json` and each JSON report
and log. Use only completed, parity-checked cases when ranking throughput.
The runner proceeds after a failed case and exits nonzero if any failed.
Compiled memory estimates are per executable. Allocator statistics after
warmup and timing describe the process when the backend provides them.

For a single arbitrary positive width, including a partial fixture cycle,
run the source-based benchmark directly. Add `--queue-only` for the control.

```sh
JAX_ENABLE_COMPILATION_CACHE=false python -m tools.benchmark_optimized_step \
  --backend gpu --mapping vmap --batch-size 4097 --workload mixed \
  --inflight 1 --rss-limit-mib 0 --output /results/optimized-4097.json
```

The separate archived comparison `tools.benchmark_compact_events replay`
accepts `--width N` (default 8) and requires matching move, gate and
compact executable archives for the device, width and buffer mode.
Its directed condition oracle is reused cyclically. The batch above builds
from source and requires no such archives.

## Phase 1 throughput experiments

Preview with `python -m tools.benchmark_cuda_batch --phase-one --output /workspace/phase-one`.
Append `--execute` on the GPU pod. Use the current source bundle with the
saved CUDA image's Python environment. The runner creates the output directory.

- At 16384 compare retaining and releasing the warmup output and old queue
  carry under both the default allocator limit and a 90% limit.
- With release enabled and 90% memory, compare one invocation per barrier
  against groups of 8 at 2048, 4 at 4096 and 2 at 8192. The 16384 single
  invocation serves as the fourth equal-work comparison. Queue gates still
  synchronize with the host. Inspect traces for actual overlap.
- Record two warmed JAX trace windows after timing at 4096, 8192 and 16384
  for each release configuration at 90%. Check stage markers, move and
  continuation waits, and GPU activity. Latency samples time individual calls.
- Extend the single-invocation sweep from 17408 to 21504 in steps of 1024.

Each case collects three throughput windows of at least ten seconds in
one fresh process. The CSV aggregates elapsed time across them. JSON retains
the individual rates, allocator snapshots, and raw durations. Compare paired
runs at equal settings and check parity and logs before ranking throughput.

## Phase two

Run from the updated source overlay using the same CUDA image as phase one.
Preview the manifest by omitting `--execute`. Use a fresh output directory.

```sh
python -m tools.benchmark_cuda_batch --phase-two --output /workspace/phase-two --execute
```

At width 20,480, run the phase one release control, then change one feature
at a time. Repeat the control after the candidates to measure drift.

- `scalar-stats` selects the two damage stats before applying stage multipliers.
- `hybrid` runs two masked passes without reading move flags on the host.
  The continuation check and gated overflow passes remain active.
- `donate` gives XLA permission to reuse compact damage and status key/state
  buffers. Check each stage's alias bytes and peak allocator use.
- `fusion` combines hit and move finalization in one executable.

Capture two warmed trace windows after timing the first control and each
candidate. Compare accepted decisions per second against both controls and
inspect all three timing windows. Require successful scalar parity and a
complete report before ranking. The final three controls probe 22,528,
23,552 and 24,576 lanes. A failed allocation leaves a log and the batch
continues. All nine cases use one batch in flight, released buffers, a 90%
allocator fraction by default, and a fresh process with compilation cache
disabled. Host RSS is unrestricted by default on the pod.

## Phase 3A

Use the updated source overlay on the Phase 2 CUDA image. Preview by omitting
`--execute`. The output directory must be new.

```sh
python -m tools.benchmark_cuda_batch --phase-three-a --output /workspace/phase-three-a --execute
```

Run seven configurations once each at width 20,480. The full 128-row control
writes the four mixed scalar fixtures' expected results to a local pickle.
Only load the trusted reference created by this batch. The remaining processes
test combined fusion and donation, 64/32/16 rows, recording disabled with
128 rows allocated, and grouped condition appends. The batch stops if the
control fails. Each case uses one 10-second minimum throughput window, 21
individual latency samples and one separate warmed profiler invocation.
The compilation cache is disabled. Keep the 90% allocation limit, released
buffers and one batch in flight.

The runner sets NINJAX_BENCH_EVENT_CAPACITY only in the child process.
Reduced capacities compare the retained prefix of internal events and both
player views, including clipped counts and overflow. Disabled recording checks
empty counts and excludes event blocks from comparison. Every other leaf must
match. These four diagnostic cases change the output contract and are excluded
from performance records. Only the control, fusion-donate and grouped cases
qualify with full parity. Compare the event histogram against the reference
maximum before interpreting overflow.

The comparison CSV reports average device-to-device copy bytes per profiled
invocation and the count and summed duration of copies matching the integer
event buffer size. A size match alone cannot identify a buffer. Inspect the
trace error column and retain the raw traces for stage attribution.

## Phase 3B — event packing and capacity

Use the same CUDA image and extract the current source overlay first. Run in
a fresh output directory so the control creates this batch’s reference.

```bash
python -m tools.benchmark_cuda_batch --phase-three-b --output /workspace/phase-three-b --execute
```

At width 20,480 compare original and packed layouts at 128, 64, 48, 40, 32
and 16 slots. Then compare both layouts with fusion and donation together
at 128 slots and probe packed 128 at widths 24,576 and 28,672. All 16 cases
use one timing window of at least ten seconds, 21 latency samples and a
separate warmed trace. Compilation caching is disabled in each fresh process.

The child setting `NINJAX_BENCH_PACKED_EVENTS=1` combines validity, event
kind, source, target, slot and cause in one int32. Five int32 payloads and
three side arrays retain their precision. Internal storage drops from 56 to
36 bytes per row, excluding count and overflow. Public views still expand
all fields. Compare accepted decisions/s, latency, peak allocation and
device copy bytes within each pair. Copy size matching uses the actual
integer column count (11 or 6). It cannot measure total memory traffic.

The first original 128-slot case supplies the trusted reference. Packed
rows expand on the host for parity outside timing. Reduced capacities check
retained prefixes and overflow for both views and internal storage. Treat
them as diagnostics even when the mixed workload fits. Rank only full
128-slot cases that pass parity. The production default remains unchanged.

## Gen 9 random battle event study

Generate seeded teams on the host with the pinned, built Showdown checkout.
The resulting JSONL can be moved to a machine with only Ninjax installed.

```bash
SHOWDOWN_REVISION=$(git -C /home/mathy/pokemon-showdown rev-parse HEAD) node tools/showdown/generate_event_teams.cjs /home/mathy/pokemon-showdown 20 42 > teams.jsonl
NINJAX_BENCH_PACKED_EVENTS=1 python -m tools.event_study teams.jsonl study
```

Use a fresh output directory. The default schedule assigns each 20 pairings
to 6 uniform, 5 damage, 3 switch, 3 status and 3 mixed games. Both sides
use the assigned policy. Use `--policy all` for matched comparisons on each
pair, or `--smoke` for one eager decision per pairing and policy.
Uniform samples all legal columns. Switch-heavy attempts a switch 70% of
the time when both moves and switches are available. Damage and status
switch 5% of the time and prefer highest base power or status moves,
respectively. Mixed switches 15% of the time and favors status on 30% of
move choices. These three move preferences explore uniformly 10% of the
time. Every policy requests Tera on 10% of eligible selected actions.

The scalar runner plays to the engine's terminal state, including the
100-turn limit. It saves action and transformation traces, projection
omissions, counts and overflow flags in games.jsonl. Retain the input file
for replay. A 128-slot overflow or decision guard failure stops the study
after saving the failing trace. summary.json counts accepted decisions by
policy and event count, including strict exceedances at candidate capacities.
The schedule weights games. Longer games contribute more decisions.

### Batched event study on CUDA

The team generator accepts an optional zero-based start game after the seed
for parallel preparation. Concatenate the ordered shards before building the
bank. Generate the bank once locally. It contains trusted pickled NumPy
templates and per-game indices for Pokémon and move slots.

```bash
python -m tools.event_team_bank teams.jsonl bank
bash tools/run_event_study.sh /workspace/bank /workspace/event-results --width 16384 --target 10000000
```

Run the second command from the source overlay on a CUDA host with the
bank extracted. Use a fresh results path. The launcher selects packed
32-slot recording and disables compilation caching. Set NINJAX_BENCH_EVENT_CAPACITY=128
for a full-capacity reference run. The optimized step
compiles once. Its first result in lane zero is checked against an eager
public CPU step. The GPU policy uses independent JAX keys with the same
choice probabilities as the scalar study. Seeds and game IDs come from
the bank manifest. Team preview and sleep clause use Battle defaults.

Each cohort plays through termination, excluding finished lanes from
statistics. The run stops at the first complete cohort meeting the target.
If the suite runs out first, the summary marks the run incomplete and the
process exits with an error. Cohort padding has an inactive flag. The
summary includes pooled and per-policy counts, and batches.csv records
simultaneous exceedances alongside active width. These widths decline
throughout each cohort. Use the active column when estimating replay costs.

Each games-*.npz contains game IDs, policy indices and a uint8 trace shaped
(decisions, lanes, 7). Columns are active, event count, overflow, both
encoded choices, then both transformation IDs. Replay an active lane by
resetting its indexed teams with the seed folded with its game ID, then
feeding the saved choices through BattleAction.from_legacy and restoring
the transformation field. Invalid decisions or 128-slot overflow halt the
study with failure.npz for diagnosis. Preserve the bank and source checksums
with the result directory.

For a packed 32-slot overflow the host reruns only the affected active lanes
in a fresh CPU process with 128 slots using the original state, keys and
actions. Before selecting the next action it merges the corrected state and
observations into the batch. The fixed-size carry retains the first 32 rows
and the overflow marker. The trusted local replay-START-STEP.pickle file
contains the affected lane indices and complete public results in that order.
Trace counts and histograms use the full recovered count. The trace overflow
bit records the original overflow. Summary fields replayed, replay_batches
and replay_seconds measure fallback use and elapsed recovery time. A failed
replay stops collection and saves the input trajectory in failure.npz.

## Phase 4 — packed 32-slot scheduling and replay

Extract the source overlay into the existing CUDA image environment. Extract
the event bank and Phase 4 reference archive under /workspace. The reference
contains the first six saved 128-slot cohorts and the trusted scalar Phase 3B
fixture pickle. Generate the plan without --execute. Start a fresh run with

```bash
python -u -m tools.phase_four --output /workspace/phase-four --execute
```

Each case runs once in a fresh process with compilation caching disabled.
The first test drains fixed batches at width 16,384. The next five tests
replace completed battles at widths 16,384, 20,480, 24,576, 28,672 and
32,768. Each uses game IDs 0 through 98,303. The final partial batches
drain until every game terminates. Per-game policy randomness uses the
decision index within the game. A padded reset chunk contains 256 teams
per side. Out-of-range scatter indices discard unused reset rows.

Compare accepted decisions per second, active fraction, and refill and
replay seconds in each summary. The rate includes subsequent resets, policy
selection, the final drain and host accounting. Initial reset, compilation,
warmup, CPU parity and trace compression are excluded. Elapsed wall time
also includes setup. A refill trace stores the game ID and zero-based step
at each position alongside the existing seven trace columns. The launcher
compares every active count, both actions and both Tera choices with the
archived 5,742,940 decisions, including differences in game length. Only
the first lane of the first step receives full state and observation parity.
A failed fixed control stops the batch. Independent cases continue after
later failures, including out-of-memory failures on exploratory widths.

The recovery benchmark times zero, one and four selected lanes of a
synthetic 43-event decision at width 16,384. It includes fresh CPU process
startup and full sidecar writes when recovery occurs. Read recovery/report.json
for each synchronized duration. The final five profiler cases use the
four-scenario mixed benchmark at width 20,480. Compare fused routing,
split attempt, fully separate routing, and damage/status donation with
both fused and split attempt routing. Each uses one 10-second minimum
throughput window, 21 latency samples and a separate warmed trace.
Use comparison.csv with the per-case logs, reports and traces.

## Phase 6A

Use the current CUDA source overlay, Phase 4 bank and reference mounts, and
a writable persistent cache. The [Phase 6A runbook](phase-six-a.md) covers
the shared-process damage screen, secondary capture and finalist validation.
