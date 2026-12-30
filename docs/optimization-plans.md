# Ninjax GPU optimization plan · Phases 6 and 7

**Goal** — Maximize sustained accepted decisions per second on an RTX 4090
running continuously replenished Gen 9 random battles. Count each accepted
battle decision once, including recovered decisions. Charge the workload for
policy selection, replacement, overflow recovery, transfers and synchronization.

## Current priorities after the catalogue run

Start with the [results and handoff](gpu-handoff.md) and the
[prepared Phase 6D batch](experiments/phase-six-d.md). Compact routing with
the shared catalogue is the experimental baseline. At 16,384 lanes it
improved complete A7 throughput from 11,504 to 16,001 decisions/s on one
pod and reduced sampled GPU memory from 17.05 to 2.87 GiB. The earlier
routing run reached 19,370 on another host.

1. **6D.1** compares historical routing, current routing and catalogue on
   one host to isolate the slowdown.
2. **6D.2** measures catalogue scaling through 65,536 lanes if memory permits.
3. **6D.3** extends [compact routing](experiments/phase-six-c.md#remaining-routing-work)
   to setup and finalization. The first two adapters are ready for GPU parity
   and performance checks. The narrower rollback snapshots remain follow-up
   work.
4. Use traces to prioritize dispatch, catalogue lookups and A7 capacity.
   Defer sparse queues and refill changes until measured costs justify them.

The sections below preserve the original Phase 5 evidence and experiment
designs. The shared runner, 6A damage screens, 6C representation tests and
catalogue comparison have run. The original D1–D9 specialization ideas
remain a separate backlog from 6D.1 and 6D.2.

## Baseline and evidence

| Workload | Width | Accepted decisions/s | Interpretation |
| --- | ---: | ---: | --- |
| Phase 4 repeated fixtures | 20,480 | 52,650 | Historical comparison with limited mechanic diversity |
| Phase 4 continuous battles | 24,576 | 16,010 | Complete suite including drain |
| Phase 5 control | 24,576 | 15,917 | 98,304 games and 5,742,940 decisions |
| Phase 5 full lanes | 16,384 / 20,480 / 24,576 / 28,672 | 15,754 / 14,426 / 14,358 / 17,280 | First 160 fully occupied calls at each width |
| Phase 5 preinitialized pool | 24,576 | 17,849 / 14,185 | Excluding / including 83.1 seconds of construction |
| Phase 5 narrower drain | 24,576 → 8,192 | 16,248 | Excludes 654 seconds of extra stage compilation |

The Phase 5 control spent 57.2 of 360.8 timed seconds replacing battles.
Its process took 1,174 seconds overall, including 641 seconds of stage tracing,
lowering and compilation. The eight cases consumed about three hours of
aggregate process time. Reusing compiled stages should shorten future sweeps.

Two [Phase 5 captures](experiments/phase-five.md) guide the order of investigation.

| Metric | Full batch 80 | Draining batch 250 |
| --- | ---: | ---: |
| Active battles out of 24,576 | 24,576 | 6,099 |
| GPU busy time / activity span | 895 / 1,216 ms | 722 / 990 ms |
| Damage and status module, summed GPU durations | 503 ms | 330 ms |
| Explicit device-to-device copies | 227.8 GB | 181.4 GB |
| Move-eligible lanes on queue pass three | 7 | 1 |

The full capture spent about 56% of GPU busy time in the combined damage
and status module. The earlier fixture capture recorded 41 ms in that module
at width 20,480. The captures differ in width and move mix. They identify
where to investigate but leave the contribution of individual hit iterations
unresolved. The queue counts cover the move branch only.

At width 24,576, XLA estimated 11.79 GiB for the routing stage, including
8.86 GiB of outputs. Phase 4 ran out of memory at 32,768. Phase 5 recorded
stage estimates only, so the next sweep needs actual peak device allocation.

Local evidence lives under `.profiling/phase-four/results/phase-four/` and
`.profiling/phase-five/results/`. The Phase 5 control is in `phase-five/`,
with the other seven cases and profiler captures in `phase-five-remaining/`.

## Common experiment design

Follow the [project compilation defaults](../AGENTS.md#tests-and-compilation).
The historical Phase 5 launcher forces fresh processes and disables caching.
Use the Phase 6 shared runner for new comparisons.

1. **Share compiled work.** Use one long-lived runner per compatible group,
   the project's faster CPU testing settings, the intended CUDA flags and a
   writable persistent JAX compilation cache. Reuse unchanged stages. Compile
   only changed variants and new shapes. Retain trusted cache artifacts for
   compatible pod sessions. Record effective flags, versions and cache hits.
2. **Match inputs.** Capture replayable pre-step states, legal masks, actions,
   game IDs and PRNG keys from a seeded continuous rollout. Cover full batches,
   sparse continuations, switching, status, multi-hit and the final drain.
   Existing decision logs supply reference coordinates. Regenerate the full
   states needed for replay. Reset inputs and counters between candidates.
3. **Screen candidates.** Use one warmed timing run per configuration with
   multiple synchronized samples. Compare against a matched control in the
   same session. Keep profiling separate. Treat small differences and the
   uneven Phase 5 width results as provisional.
4. **Verify correctness.** Compare all output leaves on matched snapshots,
   including PRNG keys, ordered events, legal masks, rewards and terminal
   flags. Exercise zero, one, exact-capacity and over-capacity lane counts.
   Preserve packed 32-slot events with deterministic replay on overflow.
   Keep the full-width path available when a compact batch cannot hold all
   eligible lanes.
5. **Validate winners.** Run continuous battles at matched widths, then the
   complete 98,304-game suite. Check game lengths, actions, transformations
   and event counts by game and decision against the reference. Reject any
   divergence. Report steady-state and finite-suite rates separately.

Save the manifest, source revision and working-tree changes, seed, hardware,
raw samples, parity results, traces and comparison table locally. Measure
setup, compilation or cache loading, warmup, timed execution and total wall
time separately. Record median and p95 batch latency, stage time, active and
eligible lane counts, iteration distributions, host RSS, allocator peaks,
device memory, GPU activity, clocks, power and temperature. Use diagnostic
captures for kernel counts, copy bytes and durations, host waits and hardware
counters where available. Distinguish sampled GPU activity from SM occupancy.

## Phase 6A · Damage and secondary effects

The [earlier split experiment](compilation/execution.md#separate-single-hit-path-and-shared-early-exit)
reached 34.36 calls/s versus 83.62 for the shared early-exit loop on a shuffled
90/10 mix at width ten. A lane-dependent condition under `vmap` can evaluate
both branches. Test specialization by feeding smaller or homogeneous batches
to separate executables.

Instrument attempted and successful hits per lane, exits after misses and
faints, damage formula categories, triggered secondary slots and damage/status
eligibility. Attribute GPU time and copy traffic to iterations where possible.
Measure how often the longest sequence forces most lanes to wait.

| Case | Change |
| --- | --- |
| A0 | Current shared early-exit loop |
| A1 | Dedicated single-hit executable on homogeneous inputs |
| A2 | Shared first hit, then compact lanes requiring further attempts |
| A3 | Group single-hit and multi-hit moves before damage |
| A4 | Reduce state carried through the existing hit loop |
| A5 | Combine the strongest specialization with reduced loop state |

Try compact widths 256, 1,024 and 4,096. Include packing, transfers, scatter
and synchronization in the comparison. Preserve per-hit accuracy, Beat Up
contributor order, item and ability reactions, fainting and RNG consumption.

Then compare **S0** current triggered-effect loop, **S1** a shared first
secondary followed by compact continuation, **S2** all eligible effects
compacted, and **S3** common effects separated from exceptional callbacks.
Preserve roll order, recipient eligibility snapshots and event ordering.

**Decision** — Identify the eligible lane counts where compaction lowers
whole-step latency. Reuse the mechanism in Phase 6B only where measured
savings cover its overhead.

## Phase 6B · Sparse queues and action grouping

Start from **B0**, the current queue. After pass two, identify every lane
with pending actions, including non-move work. Gather state, run the remaining
queue, and scatter results back to original lane IDs.

- **B1–B4** test fixed continuation widths of 32, 128, 512 and 2,048.
- **B5** selects the smallest sufficient compiled width dynamically.
- **B6** separates moves and switches. **B7** groups damage, status,
  switching and other actions independently.

Measure eligibility checks, index creation, gathering, execution, scattering
and synchronization separately. The offline grouping screen estimated 60%
less action-category work at chunk size 256 with about 9% more padded slots.
Use GPU timing to determine whether those savings survive state movement.

**Decision** — Choose thresholds per stage and retain the full-width path
where it wins. Verify queue ordering and original lane identity after scatter.

## Phase 6C · Battle state and memory traffic

Inventory bytes per lane and per stage for team identity, move definitions,
active state, volatile and field conditions, events, queues, legal masks
and routing intermediates. Identify large arrays copied unchanged.

| Case | Change | Primary measurement |
| --- | --- | --- |
| C0 | Current representation | Baseline peak VRAM and copy volume |
| C1–C2 | Exclude immutable team data and share unchanged move banks | Bytes copied per accepted decision |
| C3 | Compact routing outputs around a common base state | Peak live allocation |
| C4 | Carry only fields modified during hit resolution | Loop traffic and latency |
| C5 | Separate frequently accessed fields from rarely used state | Kernel time and bandwidth |
| C6 | Donate buffers after their last consumer, preserving replay inputs | Allocator peak and parity |
| C7 | Combine successful changes | Throughput and maximum feasible width |

**Decision** — Compare at equal width before testing 32,768 and above.
Retain capacity improvements when they enable higher sustained throughput
or materially reduce the memory required for a target rate.

## Deferred compilation trade-off audit · original Phase 6D

Begin the historical review alongside 6A. Start with commit `57a9104`,
the [compilation studies](compilation/README.md) and the
[optimization review](experiments/codebase-optimization-review.md). For each change,
record the original constraint, affected code, current activation frequency,
existing measurements and a recommendation to retain, reevaluate or specialize.

| Cases | Candidates |
| --- | --- |
| D1–D3 | Ordinary and exceptional damage formulas, modifiers and hit mechanics |
| D4–D6 | Common status effects, HP reactions and exceptional faint callbacks |
| D7–D9 | Residual groups, switching paths and move finalization |

Prioritize high-cost paths identified by the traces. Compare latency, kernel
count, copies, peak memory, compilation time, executable size and output parity.
Earlier routing splits reduced fixture throughput. Require realistic evidence
before reopening that merge.

**Decision** — Divide extra compilation seconds by seconds saved per batch
to estimate the reuse needed to break even. Evaluate this against the
expected training duration and cache reuse.

## Phase 6E · Replacement and scheduling

The preinitialized pool cut replacement time from 57.2 to 16.0 seconds,
but building it cost 83.1 seconds. Measure whether a bounded producer can
keep up while simulation runs.

The [prepared 6E matrix](experiments/phase-six-e.md) uses E0/F0 as a shared baseline,
E1–E3 for synchronous chunk sizes, E4 for the bounded replacement queue
and F1–F5 for concurrency and width. Deferred refill thresholds and a
device-resident pool remain possible follow-ups.

Track queue depth, starvation, idle lanes, transfer overlap, contention and
host memory. Include all production work in sustained throughput. Report
startup and drain separately and ensure the pool ends at a comparable fill
level so prebuilt inventory cannot inflate the result.

## Phase 7 · Combined validation and scaling

Combine winners incrementally and compare each addition with the previous
configuration. Sweep 8,192, 16,384, 20,480, 24,576, 28,672 and 32,768 lanes.
Try 40,960, 49,152 and 65,536 while capacity and throughput justify expansion.
Use enough replacement games to maintain full occupancy at every width.

Run the strongest configuration for an extended continuous session. Check
for memory growth, pool starvation, clock drift, overflow recovery and parity.
Publish the throughput curve, latency distribution, memory ceiling and the
best sustained rate with its exact runner configuration.

| Engineering milestone | Target accepted decisions/s |
| --- | ---: |
| Damage and sparse execution | 25,000 |
| Memory and state representation | 30,000 |
| Specialized mechanics and scheduling | 40,000 |

These targets guide prioritization. Improvements can overlap. Keep the
52,650 decisions/s fixture result as a separate historical comparison.
