# Execution and branching benchmark

The benchmark measures one configuration per process. It starts from curated
teams sampled with seed 0 and enables their represented abilities and items.
The timed workload reuses those device-resident input snapshots. New
measurements use `vmap` by default. Pass `--mapping map` or `--mapping scalar`
for a comparison. A public `step` invocation returns the normal state and
observation. A horizon greater
than one uses `scan` to advance legal sampled actions and returns all public
time steps in the horizon. Throughput counts accepted, nonterminal decisions
or component calls. Each timed group waits for every queued invocation.

## Reproduce

Run with the configured project interpreter. Select the backend explicitly
when comparing CPU and GPU results. These commands run fresh processes and
disable the persistent JAX compilation cache before importing the engine.

```sh
.venv/bin/python -m tools.benchmark_execution --backend gpu --target hit \
  --mapping vmap --batch-size 32 --workload single --output /tmp/hit-vmap32.json

.venv/bin/python -m tools.benchmark_execution --backend gpu --target hit \
  --mapping map --batch-size 32 --workload single --output /tmp/hit-map32.json

.venv/bin/python -m tools.benchmark_execution --backend cpu --target step \
  --mapping scalar --stage trace --workload mixed --branch-samples 12 \
  --output /tmp/branches-step.json
```

Use `--gpu-pci-id` to identify the board supplying telemetry if the process
sees a subset of the host GPUs. `map` runs one scalar lane at a time inside
the compiled invocation. `vmap` transforms the entire batch. The workload
cycles through its scenarios when assigning lanes. Scalar timing uses the
first scenario. See `batch_scenarios` for the exact mix. For damage components,
`single` selects Tackle, `multi` selects Population Bomb, and `mixed`
alternates them. Population Bomb can stop early. The report includes the
number of successful hits per lane for the untimed warm-up result.

On the measured host, the ROCm plugin lives in the existing `rayTracer`
virtual environment. These process-only settings reproduce the hit
benchmark with the standard XLA passes.

```sh
env -u XLA_FLAGS NINJAX_ROCM_SITE="$PWD/../rayTracer/.venv/lib/python3.14/site-packages" \
HSA_OVERRIDE_GFX_VERSION=10.3.0 JAX_PLATFORMS=cpu,rocm \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python -c 'import os, sys; sys.path.append(os.environ["NINJAX_ROCM_SITE"]); from tools.benchmark_execution import main; main()' \
  --backend gpu --gpu-pci-id 0000:2d:00.0 --target hit --mapping vmap \
  --batch-size 32 --workload single --output /tmp/hit-vmap32.json
```

Use `--stage lower` to inspect the transformed StableHLO without backend
compilation. The JSON report records the last completed phase if the RSS
guard stops a compile. Choose the number of simultaneously running processes
and their `--rss-limit-mib` values within the repository's 8 GB test budget.
The extended full-step diagnostic uses a 10-minute wall timeout and a
7,000 MiB process RSS guard. Run it serially on a host with sufficient
available RAM.

```sh
timeout --kill-after=10s 600s \
  .venv/bin/python -m tools.benchmark_execution --backend cpu --target step \
  --mapping vmap --batch-size 1 --workload single --stage lower \
  --rss-limit-mib 7000 --cpu-count 2 --output /tmp/step-vmap.json
```

`--seconds` sets the minimum throughput sampling window. `--inflight` controls
the number of independent calls between synchronization barriers.

Add `--profile-dir /tmp/ninjax-trace` for a separate warmed JAX/Perfetto trace.
On ROCm, `rocprofv3 --kernel-trace --memory-copy-trace --stats --output-format csv --`
can also wrap the benchmark command to capture device kernel and transfer
events. The latter captures process startup and compilation as well as warm
execution.

```sh
.venv/bin/python -m tools.compare_execution_benchmarks /tmp/hit-vmap32.json /tmp/hit-map32.json
```

## Reading the metrics

- **Throughput** counts completed decisions or component calls per second.
  Synchronized invocation latency includes host dispatch and waiting. Compare
  configurations with the same target, scenario mix, horizon and inflight count.
- **GPU telemetry** samples device-wide utilization, VRAM, and available clock,
  power, temperature, and memory counters. These readings include display and
  any other work on the board. Short kernels can fall between samples. The JAX
  allocator and compiler memory estimates describe different scopes.
- **Dynamic branches** count one reached scalar Jaxpr `cond` or `switch`
  and one decision per `while` predicate evaluation, including the final false
  check. Fixed scan trips have their own metric. CPU shadow replay follows each
  legal decision on evolving snapshots outside the timed benchmark.
- **Transformed control flow** reports distinct Jaxpr sites and static
  StableHLO `case`, `while` and `select` counts. A batched predicate can
  become selects that evaluate alternative paths before combining results.
  StableHLO selects also cover ordinary elementwise masking. GPU wavefront
  divergence would require device instruction counters.

## Branches in public singles steps

Twelve CPU shadow decisions on four evolving lanes produced the following
results. The lanes started with ordinary attacks, a Population Bomb attempt,
a voluntary switch, and a replacement. Four sampled decisions were in
replacement and eight were ordinary turns. A separate scalar replay matched
all 400 output leaves against a public eager step.

| Measure | Minimum | Mean | Maximum |
| --- | ---: | ---: | ---: |
| Branch decisions, all 12 | 53 | 288.83 | 491 |
| Branch decisions, 8 ordinary turns | 362 | 406.75 | 491 |
| Branch decisions, 4 replacements | 53 | 53.00 | 53 |
| Distinct reached branch sites | 40 | 133.58 | 198 |
| Fixed scan trips | 70 | 148.08 | 201 |
| While body trips | 0 | 16.00 | 24 |

The scalar trace had 479 conditionals, 94 scan sites and three while sites.
The 12 decisions evaluated 3,186 `cond` or `switch` selections and 280 while
predicates. The most frequently reached source sites were the residual HP
loop (280 while predicates), pending-faint iteration (232 conditions), and
the residual HP effect gate (192 conditions). These are call-frequency
findings. The comparable runtime traces cover GPU execution separately.
[Residual processing](../../ninjax/battle/residuals.py#L159) ·
[Faint processing](../../ninjax/side/faint_effects.py#L122)

## GPU execution profile

The host uses a Radeon RX 6650 XT and JAX/JAXlib 0.12.1. The installed ROCm
plugin rejected the card's native `gfx1032` target. Measurements used the
same existing ROCm plugin with the process-local `HSA_OVERRIDE_GFX_VERSION=10.3.0`,
GPU preallocation disabled, two host CPUs, and the persistent cache disabled.

| Target and configuration | Calls/s | p50 / p95 ms per invocation | Backend compile s |
| --- | ---: | ---: | ---: |
| CPU `observe`, `vmap` 32 | 53,990 | 0.70 / 1.11 | 2.45 |
| GPU `observe`, `vmap` 32 | 13,011 | 0.96 / 2.29 | 1.17 |
| GPU `hit`, scalar | 38.9 | 11.3 / 22.7 | 100.8 |
| GPU `hit`, `map` 32 | 107.2 | 285.8 / 310.6 | 105.0 |
| GPU `hit`, `map` 32 with both Triton workarounds | 116.3 | 256.8 / 292.0 | 91.8 |
| GPU `hit`, `vmap` 32 with both Triton workarounds | 297.7 | 100.3 / 102.0 | 74.1 |
| GPU `multi_hit`, mixed `map` 16 | 34.8 | 432.7 / 454.5 | 124.1 |

The `hit` batch carried one successful hit per lane. The mixed `multi_hit`
batch alternated one and six successful hits per lane. Observation construction
favored the CPU in this configuration. The sampled Radeon busy counter stayed
at 99% during timing. Twelve samples between GPU processes ranged from 0% to
5%. For the mixed multi-hit run, the board's memory activity averaged 0.32%
and board VRAM peaked at about 1,357 MiB. The JAX allocator reported a 6 MiB
peak, and board power averaged 32.6 W. Use the kernel trace for
process-specific activity.

| Hit transform | StableHLO cases | Whiles | Selects |
| --- | ---: | ---: | ---: |
| Scalar | 138 | 46 | 11,640 |
| `map` 32 | 138 | 47 | 11,640 |
| `vmap` 32 | 6 | 46 | 73,469 |

`map` keeps scalar control flow and adds a batch loop. `vmap` removed 132
case operations and increased select operations 6.31-fold before backend
optimization. These counts describe the expanded compiler input.

The scalar public `step` lowered on the GPU after 42.4 seconds of tracing and
22.5 seconds of lowering. Its 77.9 MB of StableHLO contained 683 cases,
288 whiles and 56,058 selects. The backend compile crossed the configured
6,200 MiB host RSS guard. This run produced no full-step GPU rate. A CPU
`vmap` eight-lane public step also crossed its 2,400 MiB trace guard, and
a scalar four-decision `scan` traced successfully at about 1,222 MiB RSS.

The mixed 16-lane damage scan resolved one Tackle hit or six Population Bomb
hits per lane, with eight lanes of each. Four warmed `lax.map` invocations
recorded 321,700 GPU kernels. Device kernels occupied 455 ms of the 5,446 ms
marked trace windows, or about 8.3%. These trace windows include profiler
overhead. Uninstrumented synchronized p50 latency was 433 ms per batch.
The trace recorded one block for 99.2% of kernel launches. Its most frequent
shape was a single block with one thread.

With identical compiler settings, the 32-lane hit `vmap` ran **2.56 times**
as many calls per second as `map`. The warmed traces averaged 17,960 GPU
kernel launches per `vmap` invocation and 54,357 per `map` invocation.
Single-block launches accounted for 72.6% and 97.8%, respectively. The union
of device kernel spans occupied 31.8% of the profiled `vmap` invocation windows
and 7.4% of the profiled `map` windows. These windows include profiler overhead.

- ROCm's device copy kernel accounted for 89,828 launches and 145 ms of
  device kernel time. Two clamp fusions contributed 60,928 launches and
  88 ms combined. Both clamp kernels launched a single block of four threads.
- The scan schedules ten candidate hits for every damaging move, including
  a single-hit move. A scalar branch skips inactive hits. The live path still
  carries battle state through many small conditionals, copies and scatters.
  The prominent copy and clamp kernels support investigating state movement
  and launch overhead first. These kernel names do not identify individual
  source lines. [Damage scan](../../ninjax/moves/multi_hit.py#L157)
- The original 32-lane `vmap` hit failed at a Triton scan. Disabling that scan
  exposed a Triton softmax fusion failure during the normalization of the
  same three exclusive-secondary probabilities. The engine now computes
  the three interval endpoints with scalar arithmetic. With default XLA
  passes and the same architecture override, the isolated change compiled
  the batched hit in 80.90 s and ran 322.38 hit calls/s. ROCm still printed
  unsupported-target diagnostics during autotuning.
  [Exclusive-secondary calculation](../../ninjax/moves/effects.py#L375)

## Full-step graph follow-up

Attack and switch actions now share the ordinary faint and ability-cure
checkpoint. Six mutually exclusive defender stat reactions share one
stat-stage write and event loop. The public step computes the legal mask
once at validation, shares the next decision's masks between observation
and extras, and constructs one time step from the outcome.
[Actions](../../ninjax/battle/actions.py) ·
[Hit callbacks](../../ninjax/moves/effects.py) ·
[Environment](../../ninjax/battle/environment.py)

The GPU hit component was measured on the Radeon with 32 `vmap` lanes and
one Tackle hit per lane. Both runs included the fusion fix, used default
XLA passes and disabled the persistent compilation cache.

| Measure | Fusion fix only | With graph changes |
| --- | ---: | ---: |
| Unique Jaxpr equations | 320,841 | 311,243 |
| StableHLO size (MiB) | 33.99 | 33.64 |
| StableHLO cases / whiles / selects | 6 / 46 / 73,469 | 6 / 41 / 72,979 |
| Backend compile (s) | 80.90 | 87.40 |
| Peak host RSS (MiB) | 4,442.5 | 4,428.8 |
| Warmed hit calls/s | 322.38 | 344.50 |
| Synchronized p50 / p95 (ms) | 90.31 / 100.23 | 76.44 / 81.98 |

The hit component exercises the shared stage write. The action checkpoint
and decision-mask changes are outside this component. Each column is one
run, so the latency and compilation times describe the observed runs.

The fresh CPU full-step `vmap` runs used one lane, two pinned host CPUs,
default XLA flags, a 5,700 MiB RSS guard, and a 300-second time limit.
The baseline timed out before reporting a trace. With the graph changes,
tracing completed in 239.50 s with 1,472,502 unique equations, 20
conditional sites, 180 scan sites, and 3 while sites. Host RSS peaked at
4,361.4 MiB at the trace checkpoint. The process timed out during lowering.
The persistent compilation cache was disabled. A full-step `vmap`
StableHLO size and execution rate remain unmeasured.

Matched scalar full-step runs on the same CPU lowered successfully. They
used the same two pinned cores, workload, RSS guard and cache setting.

| Measure | Fusion fix only | With graph changes |
| --- | ---: | ---: |
| Unique Jaxpr equations | 268,964 | 266,009 |
| Unique Jaxpr conditional sites | 479 | 473 |
| StableHLO size (MiB) | 74.32 | 73.59 |
| StableHLO cases / whiles / selects | 683 / 302 / 56,286 | 677 / 297 / 55,798 |
| Trace / lower (s) | 31.43 / 22.96 | 32.16 / 21.38 |
| Peak host RSS (MiB) | 2,735.9 | 2,727.6 |

At this checkpoint the stage-event writer accounted for 39 unique loop sites
in the scalar trace and 123 in the transformed `vmap` trace. The end-of-turn
HP scheduler invoked its shared loop four times with three phase-list
shapes.

## Packed boost events and shared residual groups

Boost updates now compact changed rows in stat order and write them into the
event buffer as a group. Event attribution and the overflow flag follow the
same rules as sequential appends. The field scheduler now passes its HP group
to one loop with dynamic bounds. Status cures, binding ticks, berry abilities
and faint resolution stay at their established points in the residual schedule.
[Boost event writer](../../ninjax/records/events.py) ·
[HP residual groups](../../ninjax/battle/residuals.py) ·
[Field schedule](../../ninjax/battle/field.py)

Both one-lane public-step `vmap` runs lowered on the CPU with the 600-second
timeout, 7,000 MiB RSS guard, two pinned CPU cores, and the persistent JAX
compilation cache disabled. The baseline already included the fusion fix and
the first round of graph changes.

| Measure | Before compaction | Packed boosts and shared HP groups |
| --- | ---: | ---: |
| Unique Jaxpr equations | 1,472,502 | 1,465,788 |
| Jaxpr conditional / scan / while sites | 20 / 180 / 3 | 20 / 53 / 5 |
| StableHLO size (MiB) | 166.21 | 162.65 |
| StableHLO cases / whiles / selects | 21 / 303 / 367,752 | 21 / 77 / 365,574 |
| Trace / lower (s) | 221.25 / 33.45 | 233.82 / 30.21 |
| Peak host RSS (MiB) | 5,774.5 | 5,680.6 |

The optimized trace no longer lists the 123 sites from the old boost writer.
The 22 `stat_changes` scan sites and four condition-event capture loops remain.
The table describes the lowered graph. Full-step backend compilation and
throughput remain unmeasured.

The Radeon hit component isolates the boost writer from the residual changes.
Matched fresh processes ran the same 32-lane `vmap` batch with default XLA
passes, the architecture override, and the persistent cache disabled. Each
process alternated one and four invocations in flight, measuring two windows
of at least four seconds per queue depth.

| Measure | Before compaction | Packed boost events |
| --- | ---: | ---: |
| Hit calls/s, one invocation in flight | 379–384 | 824–854 |
| Hit calls/s, four invocations in flight | 328–338 | 162–167 |
| Synchronized invocation p50 (ms) | 81.60 | 38.65 |
| StableHLO whiles | 41 | 4 |
| Backend compile (s) | 76.38 | 87.78 |

The four-in-flight throughput loss reproduced in both measurement windows.
The [queue diagnosis](#radeon-four-in-flight-diagnosis) traces the slowdown
to host-side command-buffer updates.

## Radeon four-in-flight diagnosis

The diagnostic timed each call into the same warmed 32-lane hit executable
and then timed the final `jax.block_until_ready` over every output. The
unprofiled run interleaved fourteen windows per mode. Separate marked
Perfetto windows recorded XLA host activity and Radeon device activity.

| Four calls queued | Before boost packing | Packed boosts |
| --- | ---: | ---: |
| Median unprofiled window (ms) | 384.9 | 846.1 |
| Median submission by call (ms) | 61.7 / 75.9 / 87.7 / 90.7 | 210.0 / 201.7 / 200.1 / 199.6 |
| Median final wait (ms) | 67.9 | 25.1 |
| Median CPU time on the calling thread (ms) | 315.5 | 814.7 |
| XLA command-buffer updates in the profiled window (ms) | 379.2 | 679.1 |
| GPU kernel time in the profiled window (ms) | 186.0 | 53.6 |

In the packed trace, the first call took 37.6 ms to submit and recorded no
command-buffer updates. The other three calls spent 209–261 ms each updating
command buffers. The largest gap between device activities was 199 ms. The
trace showed 33,980 kernels on one GPU stream. The extra time was spent on
the host between kernel bursts. The traces do not identify which buffer
addresses required updates. [OpenXLA command-buffer guidance](https://openxla.org/xla/command_buffer_tutorial)

The mixed-depth run measures behavior after switching queue modes. Use the
earlier warmed single-depth runs for steady-state single-call throughput.
The traced windows include profiler overhead, so use the unprofiled rows
for timing comparisons and the traces for attribution. Standalone reports,
timing samples and trace captures are under `.profiling/queue-diagnosis/`.

A fresh packed-build control disabled command buffers with
`XLA_FLAGS=--xla_gpu_enable_command_buffer=`. It warmed and timed each depth
in a separate block. The four-call median fell to 220.2 ms, and the traced
window recorded zero command-buffer update events. Throughput rose to 570
hits/s at four in flight. At one in flight the same setting delivered 538
hits/s, compared with 824–854 for the earlier graph-enabled run.

| Packed hit workload | Command buffers | Invocations in flight | Hits/s |
| --- | --- | ---: | ---: |
| `vmap(32)` | Enabled | 1 | 824–854 |
| `vmap(32)` | Enabled | 4 | 162–167 |
| `vmap(32)` | Disabled | 1 | 538 |
| `vmap(32)` | Disabled | 4 | 570 |
| `vmap(128)` | Enabled | 1 | 3,310 |

The single 128-lane invocation completes the same number of hits as four
32-lane calls. On this fixture its median window was 37.3 ms. Its profiled
window had no command-buffer updates. Prefer a wider single submission where
the workload and memory allow it. If the caller needs several independent
submissions in flight, disabling graphs traded single-call throughput for
more predictable queued throughput. These measurements cover the hit
component. [Machine-readable timings](vmap-graph-results.json)

## Full public step on the Radeon

The runs use the default public singles step with legacy actions, complete
state and observations, one invocation in flight, a 600-second timeout,
and a 7,000 MiB host RSS guard. The ROCm architecture override is active
and the persistent compilation cache is disabled. The mixed workload has
one ordinary attack, one Population Bomb decision, one voluntary switch,
and one replacement. The timed batches reuse device-resident snapshots.

| Monolithic GPU build | StableHLO (MiB) | StableHLO selects | Peak RSS (MiB) | Last phase |
| --- | ---: | ---: | ---: | --- |
| `vmap(1)`, one attack | 162.7 | 365,574 | 7,016 | RSS guard during backend compilation |
| `lax.map(4)`, mixed | 70.3 | 54,064 | 7,006 | RSS guard during backend compilation |
| `lax.map(4)`, mixed, tracing caches released, compiler parallelism capped at one | 70.3 | 54,064 | 7,006 | RSS guard during backend compilation |

Releasing the tracing caches reduced the resident memory immediately before
backend compilation from 3,456 MiB to 1,895 MiB. The fallback still crossed the
guard during compilation. The roughly 6.8-fold difference in select count
is a compile-graph measurement. JAX turns a conditional with a batched
predicate into selects, so scalar predicates at heavy branch boundaries
are a concrete target for reducing this expansion. [JAX conditional semantics](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html)

The first staged run stopped after lowering the queued-action resolver and
left no timing result. On retry with lower LLVM optimization and compiler
parallelism capped at one, validation and turn setup compiled. The resolver
then crossed the host RSS guard at 7,005 MiB. Its 54.6 MiB of StableHLO is
about 78% of the size of the monolithic `lax.map(4)` graph. This is a large
region to split before retuning observations or GPU launch settings.
[Queued-action scheduler](../../ninjax/battle/scheduler.py)

A second staged attempt compiled validation, turn setup, and queued-action
setup. It split selected-move execution from switches, recharge, and the
scheduler aftermath. The selected-move stage alone lowered to 49.3 MiB and
crossed the same guard at 7,002 MiB. The staged tests stopped before output
parity and throughput timing. The next compile experiment is to isolate move
preparation and routing from damage and status execution, then compare every
output leaf with the public step on the mixed fixtures.
[Move execution](../../ninjax/moves/execution.py) ·
[Full-step run records](vmap-graph-results.json)

### Host-memory retry

The host reported 10,465 MiB available out of 15,908 MiB total at the start
of a later run. The mixed monolithic `lax.map(4)` retry used a 9,000 MiB
RSS guard, a 600-second timeout, one compiler worker, and the same
frontend-cache release. After releasing the caches, its resident memory
before backend compilation was 1,889 MiB. The guard stopped the backend
at 9,004 MiB, before throughput timing. [Full-step run records](vmap-graph-results.json)

## Selected-move compile investigation

The selected-move dispatcher was traced in fresh CPU processes with a
dynamic one-lane `vmap` and the persistent cache disabled. Each ablation
omits one callback and measures the resulting compiler input. These cuts
change mechanics, and their effects can overlap. The baseline traces the
same routing branches the engine uses for damage, status and other moves.

| Variant | Unique Jaxpr equations | StableHLO (MiB) | StableHLO selects |
| --- | ---: | ---: | ---: |
| Unchanged dispatch | 1,021,499 | 107.1 | 236,920 |
| Damage route omitted | 642,053 | 66.5 | 152,644 |
| Status route omitted | 748,730 | 74.9 | 161,453 |
| Forced-switch callback omitted | 891,375 | 94.3 | 207,685 |
| Per-hit ability and contact callbacks omitted | 900,298 | 98.3 | 220,204 |
| Secondary-effect application omitted | 977,646 | 102.4 | 226,503 |
| Exclusive-secondary roll omitted | 1,021,483 | — | — |
| Move effects mapped with scalar control flow | 248,923 | 54.0 | 53,000 |

The exclusive-roll cut completed tracing and crossed the pair's 3,700 MiB
RSS guard before reporting StableHLO. Its 16-equation change is small even
relative to omission of the broader secondary-effect callback. Ordinary and
called moves already converge on one selected-move dispatcher. The damage
and status paths within hit routing account for the largest cuts measured
here. [Secondary roll](../../ninjax/moves/effects.py#L375) ·
[Selected/called dispatch](../../ninjax/moves/execution.py#L545) ·
[Hit routing](../../ninjax/moves/routing.py#L484)

The final row uses the existing preparation, effect application, and
finalization code. It applies `vmap` to preparation and finalization and
`lax.map` to effect application in the same compiled function. It retained
453 StableHLO cases, compared with 17 in the baseline. Peak host RSS for
tracing and lowering fell from 3,785 MiB to 1,983 MiB. This measures
compiler input and frontend memory. The four-lane prototype crossed the
6,600 MiB guard during CPU backend compilation. An eager four-lane
comparison matched all 282 output leaves against the scalar dispatcher
for Tri Attack, Population Bomb, Calm Mind, and Roar. The existing compiled
exclusive-roll interval and reduction-free lowering test also passed.
The prototype's ROCm compilation and full-battle throughput require
separate measurements. [Raw records](vmap-graph-results.json)

### Isolated damage and status compilation

These runs compile the two production callbacks called by hit routing on
the Radeon RX 6650 XT. Damage includes multi-hit resolution and move
finalization. Status includes the generic and specialized status handlers.
The surrounding hit checks and shared forced-switch commit are outside
the compiled boundary. The attached forced-switch study measured a
different boundary on CPU with JAX 0.12.0.1.
[Hit routing](../../ninjax/moves/routing.py#L484) ·
[Forced-switch study](compilation-forced-switch-request.json)

Each fresh process takes four lanes with dynamic move metadata, battle
state, acting player and PRNG key. Damage uses Tackle, Tri Attack,
Population Bomb and Drain Punch. Status uses Calm Mind, Thunder Wave,
Stealth Rock and Rest. The runs use JAX 0.12.1, two pinned CPUs, a 600-second
timeout and a 7,000 MiB host RSS guard. The persistent cache is disabled.
The backend timer starts after lowering and frontend cache release.

| Route and mapping | Jaxpr equations | StableHLO (MiB) | Cases / whiles / selects | Trace / lower / backend (s) | Peak host RSS (MiB) | Calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Damage, `vmap(4)` | 420,805 | 41.74 | 10 / 7 / 86,368 | 55.2 / 8.1 / 119.1 | 4,789 | 8.0 |
| Damage, `lax.map(4)` | 82,172 | 19.64 | 198 / 8 / 15,890 | 8.7 / 5.4 / 124.3 | 4,449 | 36.0 |
| Status, `vmap(4)` | 349,814 | 37.48 | 4 / 18 / 83,476 | 31.2 / 5.9 / 90.7 | 4,051 | 127.4 |
| Status, `lax.map(4)` | 64,312 | 16.27 | 164 / 19 / 13,554 | 6.9 / 4.2 / 127.9 | 3,930 | 187.7 |

All four executables matched 282 batched output leaves each against scalar
CPU execution, including keys and events. The checks also confirmed damage
to the target in each damage lane and the intended status effects in each
status lane. ROCm printed unsupported-target fusion diagnostics for all
four runs, with counts of 5, 21, 6 and 14 in table order. Each executable
compiled and ran.

`lax.map` retains per-lane conditionals. It reduced the StableHLO select
count by 82% for damage and 84% for status. The counts describe static IR.
Damage throughput rose 4.5× with `lax.map`, and its combined trace, lower
and backend time fell from 182 to 139 seconds as tracing and lowering sped
up. Status throughput rose 47% and its combined compile time rose
from 128 to 139 seconds. The timings use one warm three-second window per
configuration and count individual route calls across four lanes. The
damage `vmap` window contained six batches. These fixtures give the
largest measured runtime improvement in the damage route. The timings
apply to whole route callbacks on the listed move mixes.
[Raw records](vmap-graph-results.json#L2089)

### Damage pipeline profile

A 12-second warmed run of the four-lane damage mix measured 8.38 route
calls/s over 26 synchronized batches. Its median batch latency was 466 ms.
Four separately profiled batches averaged 83,795 GPU kernel launches each
(range 83,794–83,795). Single-block kernels made up 91.9% of launches.
ROCm's device copy kernel alone launched 26,016 times per batch and took
83.7 ms per batch on average. Observed kernel spans occupied 29.7% of each
marked window on average. Profiling raised the mean marked batch time to
867 ms, so the launch counts and timing are reported separately from
unprofiled throughput. These measurements point to launch and state-copy
overhead across the damage route.

#### Fixed-point modifier chain

`chain_modifier` applies each 4096-based factor in order and rounds its
intermediate result half up. `apply_modifier` applies the completed factor
with half-down rounding. The probe compares the stock helper with shifts
for power-of-two factors and selection after rounding. The three variants
agree exactly for 262,144 dynamic signed integer inputs and for 8,192
dynamic lanes through the base power, stat and final damage functions.
[Modifier arithmetic](../../ninjax/calculations/modifiers.py#L61)

| Variant | Chain batch median (µs) | Damage formula batch median (µs) |
| --- | ---: | ---: |
| Stock | 102.6 | 287.6 |
| Use shifts for power-of-two factors | 103.4 | 292.1 |
| Select after rounding | 113.5 | 524.5 |

Each value is the median of seven interleaved trials of 40 synchronized
calls. The isolated chain lowers to one GPU fusion in every variant. Shifts
replaced 23 multiplications in the optimized damage formula and kept its
16 fusions. The timings varied across trials and neither rewrite improved
the median. An optimized stock damage executable has 355 instructions
with direct `chain_modifier` metadata out of 274,031 instructions. Four
kernel names associated with that metadata matched the trace, covering
1.94 ms of 1,032 ms summed kernel time across the four profiled batches.
The matches include shared fusions and depend on retained source metadata.
The engine retains the stock arithmetic.

#### Hit loop granularity

The fixed hit scan schedules ten positions whether the batch contains a
single-hit attack or a multi-hit attack. The experimental loop stops when
every lane is done and otherwise uses the current hit attempt. The mixed
fixture recorded 1, 1, 10 and 1 hits in its four lanes. That makes 13
successful hits across 40 lane positions, with one lane keeping the adaptive
loop live through all ten iterations. Both versions agreed with the same
scalar reference across 282 output leaves. The adaptive mixed trace
averaged 83,826 launches, close to the stock 83,795. In this fixture the
adaptive loop retains almost all of the state movement.
[Hit loop](../../ninjax/moves/multi_hit.py#L157)

| Hit loop | Mixed calls/s | Single-hit calls/s | Backend compile (s) | StableHLO (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stock, repeated run | 8.20 | 7.63 | 122.5 | 41.74 |
| Early exit | 7.69 | 58.04 | 118.5 | 41.60 |

The single-hit workload reuses each executable with four Tackle inputs.
Early exit raised throughput 7.6× there. The mixed run was 6% slower.
The payoff depends on the longest hit sequence in the batch. Grouping work
by hit-count policy is a candidate for testing with more lanes and a
representative move mix.

#### Apply only triggered secondaries

The secondary loop now packs the successful rolls in their original slot
order and uses the number of successes as its loop bound. The initial
random split, target eligibility snapshot, user eligibility checks and
independent King's Rock roll retain their original ordering. The candidate
matched all 282 output leaves against the stock scalar route on both the
mixed fixture and an extra batch with zero to three triggered slots.
[Secondary effects](../../ninjax/moves/effects.py#L409)

| Secondary loop | Mixed calls/s | Single-hit calls/s | Backend compile (s) | StableHLO (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stock, fixed three slots | 8.20 | 7.63 | 122.5 | 41.74 |
| Apply triggered slots, prototype | 28.01 | 25.77 | 124.3 | 41.79 |
| Apply triggered slots, integrated | 28.22 | 25.61 | 120.2 | 41.78 |

The integrated code matched 282 output leaves against scalar execution.
It reduced observed launches from 83,795 to 37,255 per mixed batch and
device copy launches from 26,016 to 10,966. Fewer runtime iterations
explain the observed throughput improvement. The compiled graph remains
roughly the same size. The benchmark covers four-lane component calls
using JAX 0.12.1 on the Radeon RX 6650 XT with the persistent cache disabled.
All eight focused CPU tests passed with peak RSS of 3,570 MiB. The compiled
`vmap` regression checks capped stat order, a user boost through Shield Dust,
King's Rock with no triggered move slots, and confusion key advancement.
[Damage pipeline results](damage-pipeline-results.json)

### Damage workload with 90% single-hit moves

The target mix has 90% ordinary single-hit moves and 10% other damaging
moves, represented by fixed-count and variable-count multi-hit moves,
per-hit accuracy, and Beat Up. The ratio is a benchmark assumption. A
10-lane run uses 100 distinct inputs, including nine single-hit move
types. It holds the chosen moves, battle states, and RNG keys fixed
across layouts. Every layout uses the same executable. Inputs are already
batched when timing begins.

- **Even spread** places one multi-hit or Beat Up lane in each batch at width 10.
- **Shuffled** uses a seeded permutation of the same 100 inputs.
- **Grouped** processes nine single-hit batches and one batch of the other moves.

The benchmark uses `vmap` and rotates layout order over three timed
passes. It synchronizes after each batch. It also compares full-output
digests across layouts and reports recorded hit attempts per lane.
[Damage mix benchmark](../../tools/benchmark_damage_mix.py)

| 10-lane layout | All-single batches | Mean longest hit sequence | Fixed scan calls/s | Early exit calls/s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even spread | 0 of 10 | 3.6 | 38.62 | 70.98 | 1.84× |
| Shuffled, seed 19 | 5 of 10 | 3.0 | 41.08 | 83.62 | 2.04× |
| Grouped | 9 of 10 | 1.9 | 39.35 | 91.49 | 2.33× |

The early-exit probe uses the prior dynamic hit loop and the integrated
secondary-effect optimization in both builds. All 100 moves recorded 126
hit attempts in total. The full 282-leaf outputs, including PRNG keys,
matched across layouts and loop variants. Cold backend compile took
109.7 seconds for the fixed scan and 107.7 seconds for early exit. Peak
host RSS was 4,608 and 4,561 MiB respectively.

The shuffled workload doubled throughput with early exit. Presorting
the same workload raised its throughput by another 9.4%, before the
cost of arranging inputs. The shuffle is the primary workload for evaluating
the hit loop. Grouped timing measures the benefit available from grouping.
[Raw 90/10 results](damage-mix-results.json)

On the ROCm host, run the direct damage callback with the 10-minute timeout
and a 7,000 MiB host RSS guard as follows.

```sh
env -u XLA_FLAGS JAX_ENABLE_COMPILATION_CACHE=false JAX_PLATFORMS=cpu,rocm \
  HSA_OVERRIDE_GFX_VERSION=10.3.0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
  NINJAX_ROCM_SITE="$PWD/../rayTracer/.venv/lib/python3.14/site-packages" \
  timeout --kill-after=10s 600s taskset -c 0,1 .venv/bin/python \
  -c 'import os, sys; sys.path.append(os.environ["NINJAX_ROCM_SITE"]); from tools.benchmark_damage_mix import main; main()' \
  --output .profiling/damage-90-10/stock.json
```

## Hit pipeline optimization experiments

Prioritize the hit loop and the stateful work it repeats. The early-exit
probe doubled throughput on the shuffled 90/10 workload, and compacting
successful secondary rolls cut copy launches in the four-lane damage
trace. Compare changes first against the current engine, which already
compacts secondary rolls. Use the shuffled 90/10 `vmap` workload for the
primary comparison, the even spread for persistent mixed lanes, and the
grouped layout to measure the benefit of prearranged inputs.
[90/10 results](damage-mix-results.json) ·
[Damage pipeline profile](damage-pipeline-results.json)

### 1. Stop the hit loop when its lanes finish

Compare the fixed ten-position scan with the early-exit loop using the same
move inputs, states, and keys. Repeat the shuffled comparison across seeds
and widths 4, 10, and 32. Include an all-single control and a batch with a
ten-hit Population Bomb. If the widest batches frequently run to ten, test
whether smaller groups within the batch recover the gain. Time forming the
groups and restoring lane order when measuring an end-to-end grouping variant.
Record the min, mean, and max attempts per lane and loop iterations per
batch, along with throughput. Check first and later misses, fainting between
hits, contact-induced sleep and Sleep Talk, Loaded Dice, Skill Link, and Beat
Up's contributor order. [Hit loop](../../ninjax/moves/multi_hit.py#L157) ·
[Multi-hit tests](../../unit_tests/test_multi_hit.py) ·
[Batched hit-loop tests](../../unit_tests/batched/test_batch_multi_hit.py)

### 2. Carry less state through per-hit ability and item reactions

Start with `after_every_hit` and `after_hit`, which can perform several
conditional updates to battle state on each hit. Profile batches with no
eligible reactions, with sparse reactions, and with reactions on every
lane. For one callback family at a time, compare the current batched
conditionals with a narrow update to the fields that family owns. Try a
scalar map around that family if sparse lanes still run expensive branches
under `vmap`. Track kernel launches, copies, and optimized loop carry size.
Check contact and noncontact moves, Substitute, Cursed Body on a knockout,
and Toxic Chain with Shield Dust or Covert Cloak. Preserve the order of
each defender, attacker, contact, and held-item callback.
[Ability reactions](../../ninjax/moves/effects.py#L138) ·
[Held-item reactions](../../ninjax/side/item_effects.py#L688) ·
[Ability callback tests](../../unit_tests/test_damaging_hit_abilities.py)

### 3. Reduce HP, hit history, and event-buffer traffic

Compare holding the current hit's recipient and actual HP loss in local
values with writing the record and reading it back for subsequent callbacks.
Separately test carrying a running damage total for Innards Out and recoil
in place of repeated hit-history reductions. Compare the added carry cost
against the eliminated gathers and reductions. If copies remain prominent,
test combining adjacent event writes within one mechanic while preserving
their visible order and overflow behavior. Start with a normal hit, then
exercise Substitute breaking mid-move, Focus Sash and Sturdy, Berry healing,
drain, and recoil. Verify distinct before-and-after HP values, damage
attribution, ordered events, and the result of the next hit.
[Hit application](../../ninjax/moves/hit_resolution.py#L355) ·
[HP commit](../../ninjax/side/faint_effects.py#L203) ·
[Hit records](../../ninjax/records/hits.py#L78) ·
[Event append](../../ninjax/records/events.py#L160)

### 4. Skip secondary slots that have no eligible recipient

The current loop compacts successful rolls. Test also omitting a rolled slot
when the target eligibility snapshot is false and the slot carries no user
stat change. Keep the roll, original slot index, live user eligibility check,
and King's Rock processing at their current points. Compare the number of
rolled slots with the number visited, and measure device copies and
throughput. Use mixed lanes with zero rolls, blocked target effects with and
without a user boost, independent multi-slot effects, and exclusive effects
such as Tri Attack. Verify gapped slot order, confusion key advancement, and
King's Rock even when no move effect applies.
[Secondary loop](../../ninjax/moves/effects.py#L409) ·
[Batched secondary tests](../../unit_tests/batched/test_batch_secondaries.py)

### 5. Reuse reads within a single hit phase

Within `resolve_damaging_hit`, compare gathering the two active slots and
their effective fields once for the damage calculation with repeating the
same reads through separate helpers. Start with one repeated lookup, such as
move-bank metadata for the Tera power floor or the effective held item used
by base power and stats. Inspect optimized HLO to see which gathers and
clamps survive before judging the refactor. Recompute live fields at the
existing refresh points after HP, item, type, ability, or status changes.
Check Multiscale across hits, Tera Shell and Stellar boosts, and item removal
followed by a later hit. This experiment targets redundant reads in a phase
where the relevant inputs are stable.
[Hit setup](../../ninjax/moves/hit_resolution.py#L140) ·
[Effective stat queries](../../ninjax/side/queries.py#L193) ·
[Hit damage tests](../../unit_tests/test_damage_modifiers.py)

### 6. Isolate routing and finalization for compile measurements

The damage callback benchmark starts inside the hit routing switch and
includes damage finalization. Locate compile pressure by comparing a single
hit, the multi-hit loop with finalization, and the selected-move dispatcher
on matched inputs. Probe a split that passes dynamic routing
results into separately compiled damage and status callbacks, then runs
their existing finalization and forced-switch handling. Compare peak host
RSS, total cold time, and the cost of the extra warmed dispatches against
the combined graph. Include misses, protection, immunity, damaging drag
moves, and recoil or item callbacks that run once per move.
[Hit routing](../../ninjax/moves/routing.py#L484) ·
[Move finalization](../../ninjax/moves/finalization.py#L72) ·
[Selected-move measurements](#selected-move-compile-investigation)

### 7. Reduce redundant modifier operations only where parity is clear

Keep the fixed-point chain low in the queue. The arithmetic rewrites tested
so far gave no median speedup in the damage formula, and source-tagged
modifier fusions covered about 2 ms of the 1,032 ms of measured kernel time
in the stock trace. A more targeted experiment is to select one numerator
for mutually exclusive priority-zero `PowerRule` factors after the
Expanding Force factor. Compare the damage formula and whole-hit graphs
against stock. Verify cumulative intermediate half-up rounding, final
half-down rounding, Technician eligibility, and the order of attacker and
defender modifiers with faster and tied holders.
[Move power chain](../../ninjax/calculations/damage.py#L282) ·
[Final damage order](../../ninjax/calculations/damage.py#L411) ·
[Fixed-point helpers](../../ninjax/calculations/modifiers.py#L61)

### How to compare candidates

- Use `--target hit` for local changes to calculation, HP, or callbacks.
  Recheck those changes with `--target multi_hit` and the 90/10 damage
  benchmark. Lower the selected-move dispatcher to check the graph after
  routing and move finalization are included. When the dispatcher or public
  step compiles within the available budget, measure its runtime separately.
  [Component benchmarks](../../tools/benchmark_execution.py)
- Use fresh cache-disabled processes with matching compiler flags, batch
  inputs, and RSS guard. Record cold trace, lowering, and backend time,
  peak host RSS, StableHLO size and static control-flow counts. For warmed
  runs, record throughput, p50 and p95 latency, and separate trace counts
  for kernels, copies, and host waits. Hold the in-flight count fixed so
  command-buffer updates do not confound the comparison. Report dynamic
  branch-decision counts as min, mean, and max when using scalar replay.
  Keep those counts distinct from static `case`, `while`, and `select`
  counts and from batch loop iterations.
- Compare complete output state, PRNG keys, hit history, and ordered events
  with stock on the same inputs. Run the focused mechanics and compiled
  `vmap` and `scan` tests for the path under test. Judge changes on repeatable
  runtime or compilation gains with those behaviors preserved.

### Separate single-hit path and shared early exit

A separate single-hit branch can run directly when the predicate is scalar.
When that predicate varies by lane under `vmap`, JAX batches the two
branches and selects their results. The split probe includes a direct hit
and the fixed multi-hit scan in the same executable. The shared early-exit
loop keeps one hit body and runs until the last eligible lane finishes.
Finished lanes retain their carry. Both designs aim to avoid unused hit
work, but they expose different graphs to the compiler.

In the shuffled 90/10 GPU run at width 10, the split probe produced the
same full output digest as the fixed scan. Its StableHLO grew from 42.51
to 62.35 MiB, cold backend time rose from 109.7 to 201.1 seconds, and
throughput fell from 41.08 to 34.36 calls/s. The shared early-exit probe
from the same comparison reached 83.62 calls/s with 42.37 MiB of
StableHLO. These are component results for a per-lane split. A host
that can submit already homogeneous batches can specialize separate
executables, with separate compile and scheduling costs.
[90/10 baseline](damage-mix-results.json)

### Matched GPU experiment results

The 10-lane comparison repeats three shuffles of the same 90/10 move
workload. The item controls each add 10 or 100 activations over the 100
input lanes. A separate secondary control includes eligible target effects,
blocked target effects, and user boosts. Use `--extra-seed` and `--panel`
on the damage-mix benchmark to reproduce those controls within one
compiled executable. Each runtime candidate below matched the full output
digest on all shared layouts, including state, PRNG keys, and ordered events.
[Damage-mix benchmark](../../tools/benchmark_damage_mix.py)

| Probe | Shuffled calls/s across the three seeds | Backend compile (s) | Decision |
| --- | ---: | ---: | --- |
| Fixed scan reference | 40.88–41.21 | 115.0 | Baseline |
| Shared early-exit loop | 76.25–82.18 | 107.1 | Integrated |
| Gate inactive held-item reactions | 92.28–101.48 | 113.7 | Integrated with early exit |
| Share mutually exclusive item consumption | 62.50–78.40 | 101.7 | Keep the gated callback |
| Reuse the recorded hit recipient and damage | 60.87–77.15 | 103.2 | Keep the existing hit-record read |
| Skip rolled slots with neither recipient eligible | 60.74–77.49 | 104.9 | Keep the current secondary loop |
| Pack move-bank fields before gathering | 58.89–72.48 | 106.3 | Keep the existing reads |
| Combine exclusive move-power factors | 60.05–78.24 | 105.1 | Keep the existing modifier chain |
| Final production build | 90.38–100.83 | 112.4 | Both accepted changes |

The held-item gate improved all three shuffles by 21–23% over early exit
alone. It also improved the sparse and dense item controls by about 17%.
The gate retains the existing effectiveness and survival checks and runs
consumption and boosts in their original order. In a batched run it can
skip the item callback when none of the entered lanes qualifies.
The final production run reproduced the improvement at 2.19–2.47× the
fixed-scan throughput, with 42.45 MiB of StableHLO and 4,840 MiB peak host
RSS. Its digests match the fixed scan across all three shuffles and the
item and secondary controls. In the separately profiled all-single batch,
mean launches fell from 37,484 to 5,375 and mean device copies fell from
10,986 to 1,756.
[Hit loop](../../ninjax/moves/multi_hit.py#L157) ·
[Held-item reactions](../../ninjax/side/item_effects.py#L710) ·
[Raw experiment measurements](hit-experiment-results.json)

The isolated modifier formula matched all outputs across 8,192 lanes
covering active and inactive move power rules. The grouped factors removed
three optimized integer products and kept the same 16 fusions. The seven
interleaved windows varied substantially, with medians of 296 µs for stock
and 552 µs for the proposed grouping. Together with the whole-route runs,
the microbenchmark gives no runtime reason to adopt the rewrite.

#### Batch width and longest hit sequence

The width sweep keeps the held-item gate in both builds to isolate the
loop change. Each width uses two shuffles of an exact 90/10 mix. Full
output digests also match on the item activation controls.

| Lanes | Fixed scan shuffled calls/s | Early exit shuffled calls/s | Paired speedup | Mean longest sequence across batches |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 20.06–20.25 | 43.03–46.16 | 2.15–2.28× | 1.4–1.5 |
| 32 | 125.17–130.44 | 233.26–234.79 | 1.80–1.86× | 4.8–5.2 |

Each 32-lane shuffle had two batches that reached ten hit attempts. In
the pregrouped control, only one batch reached ten and the other nine
stopped after one attempt. That control reached 422.13 calls/s with early
exit. Its timing begins with the lanes already grouped.

#### Routing boundaries and the compile budget

The routing experiment uses eight lanes with damaging moves, status moves,
forced and damaging switches, type immunity, and protection. The combined
`vmap` executable lowered to 98.70 MiB of StableHLO and reached the 7,000 MiB
RSS guard during backend compilation. The five-stage build peaked at 4,933
MiB and matched all 282 output leaves against scalar routing. The benchmark
stages run from the hit-routing boundary through forced-switch handling.
[Hit routing](../../ninjax/moves/routing.py#L484)

| Staged executable | StableHLO (MiB) | Backend compile (s) |
| --- | ---: | ---: |
| Prepare routing | 6.12 | 11.5 |
| Damage and its move finalization | 41.99 | 114.8 |
| Status effects | 37.72 | 99.7 |
| Other routing branches | 1.65 | 2.5 |
| Post-hit routing and forced switches | 15.90 | 49.9 |

The five executables reached 99.23 mixed routing calls/s with one
synchronization after the last stage. Median batch latency was 74.0 ms.
The combined run ended before warm timing, so these results establish a
compilation option within the guard. Production routing uses one JAX
function for its `jit`, `vmap`, and `scan` callers. The staged benchmark
uses separate host dispatches.
[Routing run records](hit-experiment-results.json)

#### Mechanics validation

Six batched tests and five ordinary mechanics tests passed with JIT
enabled where the tests exercise compiled functions. The cases cover
`vmap` and `scan` composition, later-hit misses, fainting and recoil,
Beat Up contributors, Substitute breaking between hits, and held-item
consumption before the stat boost. Six additional checks passed with JIT
disabled, covering first-miss PP, Sleep Talk, and held-item interactions
through the dispatcher. The wider compiled CPU dispatcher checks reached
the RSS guard in several configurations.
[Test records](hit-experiment-results.json)

The [original execution results](execution-results.json) contain the run
reports, per-decision branch counts and trace summaries. The local traces
and standalone reports are under `.profiling/execution-benchmark/`. The
[graph follow-up results](vmap-graph-results.json) summarize the matched
runs above. Their standalone reports are under `.profiling/exclusive-secondary/`
and `.profiling/stage-event-compaction/`.

## Staged full-step runtime

The staged benchmark compares the public singles decision using four mixed
lanes. Each batch contains a single-hit move, Population Bomb, a voluntary
switch, and a requested replacement. Inputs are device-resident snapshots.
The runner compiles separate stages for validation, turn setup, queued action
preparation, hit routing, damage, status, action finalization, residuals,
and observation. Fourteen separate executables provide 64 dispatches per
batch, including reuse across six scheduler passes. The caller waits once
for the full result. Both mappings matched 401 output leaves against the
public step on CPU, including state, random keys, observations,
events, rewards and accepted-decision counts.

| Four-lane GPU build | Cold compile peak RSS (MiB) | Warm median batch latency (s) | Decisions/s |
| --- | ---: | ---: | ---: |
| Monolithic `vmap` | 7,007 (guard) | — | — |
| Saved stages, `vmap` | 5,652 | 7.05 | 0.594 |
| Saved stages, `lax.map` | 5,214 | 4.22 | 0.968 |

These runs used the Radeon RX 6650 XT with JAX 0.12.1. The matched timings use
three synchronized latency samples and two throughput batches per mapping.
Staged `lax.map` delivered 1.63× the throughput of staged `vmap`. First
invocation latency was 394 s for `lax.map` with a diagnostic wait after each
stage and 125 s for `vmap` with one final wait. Those first invocations are
outside the warm timings. The largest first-use scope in the `lax.map`
diagnostic was end-of-turn processing at 116 s. The original in-process
staged `vmap` used 6,638 MiB through warm timing and measured 11.55 s median
batch latency across 20 samples. The in-process `lax.map` build hit the guard
at 7,017 MiB compiling status.

Unprofiled runtime samples use one batch in flight. A second, warmed run
records GPU activity inside synchronized invocation windows. The time
breakdown uses the union of device intervals within those windows and
reports overlapping categories separately. Named buffer-copy kernels are
classified as copies. Other kernels include fusions with memory operations,
so kernel attribution alone cannot quantify all memory traffic. Host
submission and wait scopes can overlap device work.

| Share of profiled batch wall time | Staged `vmap` | Staged `lax.map` |
| --- | ---: | ---: |
| Non-copy GPU kernels | 12.22% | 3.84% |
| Named GPU buffer-copy kernels | 6.28% | 2.34% |
| No recorded GPU activity | 81.50% | 93.82% |

The percentages use two native ROCm windows for `vmap` and one JAX window
for `lax.map`. Trace overhead and the collector differ across the profiles.
Neither trace supplied device transfer intervals for the HIP copy calls.
Those calls appear separately in the host profiles. Derived XLA timeline
rows are excluded from device activity because they span scheduling gaps.

Time within stage calls without a recorded device event accounted for 81.32%
and 93.79% of full traced wall time, respectively. The `vmap` damage and
status stage calls occupied 40.49% and
21.33% of profiled wall time, including work and blocking inside each
call. In the `lax.map` trace, host command-buffer update scopes covered 35.87%
of wall time and can overlap device work. The native SDK captured the `vmap`
trace at 5,068 MiB peak RSS. The `lax.map` JAX export crossed the RSS guard
at 7,025 MiB after writing its raw XPlane. Offline conversion peaked at
1,056 MiB. [Run records and profile summaries](staged-runtime-results.json)

To reproduce on the Radeon, save and release each executable as it compiles,
then load the saved stages in a fresh profiling process. The runner uses a
600-second progress timeout between stage checkpoints and a 7,000 MiB RSS
guard for each process. The persistent compilation cache is disabled.

```bash
ninjax_rocm_site="$PWD/../rayTracer/.venv/lib/python3.14/site-packages"
ninjax_rocm_core="$ninjax_rocm_site/_rocm_sdk_core"
mkdir -p .profiling
run_dir=$(mktemp -d .profiling/staged-runtime.XXXXXX)
gpu_benchmark() {
  taskset -c 0,1 env -u XLA_FLAGS HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false \
    OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
    NINJAX_ROCM_SITE="$ninjax_rocm_site" \
    NINJAX_ROCTX_LIBRARY="$ninjax_rocm_core/lib/librocprofiler-sdk-roctx.so.1" "$@"
}

for mapping in vmap map; do
  prefix="$run_dir/$mapping"
  args=(--backend gpu --gpu-pci-id 0000:2d:00.0 --mapping "$mapping"
        --batch-size 4 --workload mixed --rss-limit-mib 7000 --inflight 1)
  gpu_benchmark .venv/bin/python tools/benchmark_staged_step.py "${args[@]}" \
    --stage compile --save-stages "$prefix-stages" --output "$prefix-export.json"
  gpu_benchmark .venv/bin/python tools/benchmark_staged_step.py "${args[@]}" \
    --load-stages "$prefix-stages" --seconds 8 --latency-samples 3 \
    --output "$prefix-timing.json"
done

args=(--backend gpu --gpu-pci-id 0000:2d:00.0 --batch-size 4
      --workload mixed --rss-limit-mib 7000 --inflight 1)
gpu_benchmark .venv/bin/python "$ninjax_rocm_core/bin/rocprofv3" \
  --kernel-trace --memory-copy-trace --marker-trace --hip-runtime-trace \
  --selected-regions true --output-format csv --output-directory "$run_dir/vmap-native" -- \
  .venv/bin/python tools/benchmark_staged_step.py "${args[@]}" --mapping vmap \
  --load-stages "$run_dir/vmap-stages" --roctx-profile --profile-dir "$run_dir/vmap-native" \
  --seconds 1 --latency-samples 1 --profile-invocations 2 --output "$run_dir/vmap-profile.json"
node tools/summarize_staged_runtime.cjs "$run_dir/vmap-native" > "$run_dir/vmap-summary.json"

gpu_benchmark .venv/bin/python tools/benchmark_staged_step.py "${args[@]}" --mapping map \
  --load-stages "$run_dir/map-stages" --profile-dir "$run_dir/map-jax" \
  --seconds 8 --latency-samples 3 --profile-invocations 1 --output "$run_dir/map-profile.json"
```

If JAX saves the raw XPlane and reaches the guard before producing the
Perfetto file, convert it in a fresh process with the existing XProf
installation.

```bash
.venv/bin/python - "$run_dir/map-jax" <<'PY'
import gzip
from pathlib import Path
import sys
from xprof.convert.raw_to_tool_data import xspace_to_tool_data

root = Path(sys.argv[1])
source, = root.glob("plugins/profile/*/*.xplane.pb")
trace, _ = xspace_to_tool_data([str(source)], "trace_viewer", {
    "use_saved_result": False,
    "trace_viewer_options": {"full_dma": True},
})
with gzip.open(root / "perfetto_trace.json.gz", "wt") as output:
    output.write(trace)
PY
node tools/summarize_staged_runtime.cjs "$run_dir/map-jax" > "$run_dir/map-summary.json"
```

## Staged scheduler and routing optimizations

The experiments use the four mixed decisions and saved `vmap` stages above.
The timed samples alternate variants within a process when the executables can
share a ROCm runtime. This keeps the first execution of each variant outside
timing. Native ROCprofiler collection is paused during the timing samples.

The early-exit variant checks one batch-wide continuation flag after the
second queued-action pass. An empty queue goes straight to end-of-turn
handling. If any lane can still act, the runner uses all six passes. The check
uses the accepted-action, winner, and replacement gates from the scheduler.
The early-exit mixed batch made 24 stage dispatches and one scalar device
check, compared with 64 stage dispatches in the fixed schedule.

Over three alternating timing pairs, the median fell from 6.89 s to 2.20 s
per batch and measured throughput rose from 0.582 to 1.819 decisions/s. All
401 output leaves matched the fixed schedule. A separate four-lane control
batch covered a Dancer follow-up requiring a third pass, a Baton Pass
replacement request, a rejected decision, and a terminal lane. It matched
all 401 leaves as well.

The command-buffer control used a fresh archive with
`XLA_FLAGS=--xla_gpu_enable_command_buffer=`. All 14 stages had the same
StableHLO byte counts as the graph-enabled archive. The graph-off build peaked
at 5,659 MiB RSS with persistent caching disabled. In three warmed samples
with the same early exit, median latency fell from 2.20 s to 0.74 s, giving
5.420 decisions/s. All 401 output leaves matched. The native graph-off
profile recorded zero graph launches. That traced window lasted 2.01 s,
including 1.74 s with no recorded GPU activity. Use the warmed samples
for the throughput comparison.

The damage and status trials added a scalar batch gate outside `vmap`. Their
compact variant also keeps the unchanged rollback state on the caller side
of the compiled boundary. Both variants matched all 3,077 stage output
leaves on live and empty route snapshots. The compact version reduced
logical executable inputs from 3,077 leaves to 348 and outputs from 3,077
to 282. Compiling the two candidate stages peaked at 5,722 MiB for the full
boundary and 4,771 MiB for the compact boundary. Loading all three runtime
variants together exceeded the guard during warmup, so the runtime retries
pair each candidate individually with the shared early-exit reference.

| Route pair, command buffers enabled | Early-exit control p50 (s) | Candidate p50 (s) | Candidate decisions/s |
| --- | ---: | ---: | ---: |
| Batch gates, full route boundary | 2.05 | 1.63 | 2.425 |
| Batch gates, compact route boundary | 2.17 | 1.64 | 2.456 |

Both damage passes had eligible lanes. Both status passes were empty, so the
status gate skipped two callbacks per batch on this fixture. Both candidates
matched all 401 full-step leaves. Their paired replay peaks were 6,150 MiB
and 6,017 MiB. The two candidate medians were within 5 ms across separate
processes. The clearest measured benefit of compaction was lower cold
compile RSS. The command-buffer-off run used the original route stages.

| One synchronized native trace per listed variant | Recorded GPU kernels | Graph launches | Time with no recorded GPU activity (s) |
| --- | ---: | ---: | ---: |
| Fixed six passes | 419,568 | 2,116 | 7.67 |
| Early exit, full-boundary pair | 135,470 | 696 | 3.08 |
| Early exit and full-boundary gates | 121,660 | 564 | 2.29 |
| Early exit, compact-boundary pair | 135,470 | 696 | 2.47 |
| Early exit and compact-boundary gates | 111,200 | 560 | 2.18 |
| Early exit, command buffers disabled | 135,470 | 0 | 1.74 |

The [benchmark runner](../../tools/benchmark_staged_optimizations.py) and
[routing variants](../../tools/staged_route_experiments.py) implement these
experiments.
The timing reports, compile records, route masks and trace attribution are
in [staged optimization results](staged-optimization-results.json).

### Remaining dispatch costs with command buffers off

The fastest replay had a 0.74 s warm median. Its single native profile
lasted 2.01 s. The table attributes each recorded kernel to the stage
containing its correlated HIP launch or copy call. The gap column measures
the overlap between the stage scopes and intervals with no recorded device
activity. Compare absolute gaps within matched profiles and use unprofiled
replays for speedups.

| Stage | Recorded kernels | Named buffer-copy kernels | Gap overlap (ms) |
| --- | ---: | ---: | ---: |
| Damage, both passes | 50,517 | 19,193 | 625.7 |
| Status, both passes | 20,110 | 10,152 | 320.5 |
| End of turn | 14,046 | 4,708 | 126.8 |
| Hit finalization, both passes | 9,908 | 5,412 | 127.0 |
| Hit routing, both passes | 7,150 | 6,170 | 92.2 |

Across 135,470 recorded kernels, 94.2% used one workgroup. Median named-copy
and other kernel durations were 1.52 and 1.84 µs, respectively. Named copy
kernels accounted for 46.5% of dispatches. These counts support measuring
dispatch reduction alongside device execution time.

The benchmark lane labeled multi-hit announced Population Bomb and recorded
immunity. Tackle also encountered immunity. The only direct move damage in
the saved batch came from three single-hit Moonblasts. Yet damage pass two
recorded 40,842 kernels and 32 device-to-host copy calls with one eligible
lane. Pass one recorded 9,675 kernels and five device-to-host copy calls
with two eligible lanes. The three preceding reduction kernel names gained
nine occurrences each. One hypothesis is that a masked lane still
lengthens the speculative batched hit loop. The trace does not resolve the
reductions to a source predicate.

1. Test the batch-wide status gate with command buffers off. Both status
   stages were empty in this trace and still submitted 20,110 kernels.
   Retain the matched fixture and add a status-active batch.
2. Hold the live damage lane fixed and change only the inactive Population
   Bomb lane's hit metadata in a saved second-pass routing snapshot. Count
   loop iterations and predicate reads. If the inactive lane drives the
   loop, pass route eligibility into its continuation predicate. Verify
   state and PRNG parity on the live lane and retain the existing skip
   behavior on the inactive lane. Include a separate fixture with
   successful multi-hit damage.
3. Map the 29 device-to-host reads in end-of-turn processing to optimized
   HLO loops before changing residual scheduling. For state traffic, start
   with hit routing, which submitted 6,170 copy kernels, and test narrowing
   rollback selection or merging one neighboring stage under the 7,000 MiB
   guard. Copy kernel names identify the runtime operation while leaving its
   source state field unclassified.
