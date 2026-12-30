# Phase 6E · Local computation graph audit

The first Phase 6F tests should reduce packed event movement and measure the
cost of repeated A7 continuation work. CUDA graph capture already covers
almost all sampled device activity. The current production defaults remain
unchanged. No Phase 6F results are implied.

## Evidence and measurement boundaries

Runpod pod `3x68mt7i5aw2bi` completed 22 timed windows and 10 diagnostic
captures on an RTX 4090. Both downloaded archives passed SHA-256 checks.
The pod was stopped and confirmed EXITED. See the [matrix](phase-six-e.md).
The 169 archived source hashes matched the checkout during analysis.
The local evidence directory is `.profiling/phase-six-e-results/`.
The audit uses the existing traces, with no GPU reruns.

E0 is one worker at width 65,536. F4 is three at 32,768. Each capture
includes steps 30 and 31 per worker, or 131,072 and 196,608 decisions
respectively. Compare shares or costs per decision across captures.
Throughput comes only from the separate unprofiled measurements. F4
delivered 64,226 steady decisions/s. F1 (two workers at 32,768) led the
complete suite at 35,725 decisions/s. Different steady prefixes and
sequential width groups limit attribution.

The dynamic hierarchy is case → annotated launch stage → CUDA graph ID
→ device event. The static hierarchy is executable → HLO computation →
instruction. These are different views of the same program. An HLO
instruction can run repeatedly or never run. A CUDA graph can span many
operations. An ID is local to its capture.

## CUDA coverage

Summed durations include recorded kernels and transfers. They can overlap
and exclude gaps. Kernel count and kernel time use only device kernels.
A reused ID had at least two host launches in the capture.

| Case | Host graph launches | IDs reused / seen | Graph kernel count | Graph kernel time | Graph device time |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 2,289 | 173 / 175 | 99.55% | 99.87% | 99.80% |
| E1 | 2,241 | 173 / 175 | 99.66% | 99.90% | 99.84% |
| E2 | 2,209 | 173 / 175 | 99.74% | 99.92% | 99.88% |
| E3 | 2,193 | 173 / 175 | 99.78% | 99.93% | 99.89% |
| E4 | 2,209 | 173 / 175 | 99.75% | 99.92% | 99.60% |
| F1 | 4,273 | 174 / 175 | 99.65% | 99.84% | 99.75% |
| F2 | 4,373 | 174 / 175 | 99.61% | 99.87% | 99.80% |
| F3 | 4,441 | 174 / 175 | 99.57% | 99.88% | 99.80% |
| F4 | 6,960 | 175 / 175 | 99.67% | 99.84% | 99.75% |
| F5 | 2,697 | 174 / 175 | 99.49% | 99.90% | 99.84% |

More than 99.99% of D2D bytes were graph-associated in every trace.
Host-to-device and device-to-host copies together took 2.47 ms of F4's
3,264.9 ms summed device activity. F4 graph launches averaged 1,160 per
worker step, close to E0's 1,145. F4 had 2,648 launches of graph IDs
averaging under 100 µs of device work per launch. These IDs contributed
only 49.9 ms of summed device time. This leaves room to reduce dispatch
costs, but a blanket graph-enable experiment has little justification.

### Where the gaps fall

Merge GPU intervals across streams, then classify the activities immediately
before and after each uncovered interval. Within-launch takes precedence.
Outside includes work lacking an enclosing battle-stage annotation, such as
policy, replacement and readback. Different workers can share stage names.

| Gap endpoints | E0 ms | F4 ms |
| --- | ---: | ---: |
| Same graph launch | 18.3 | 56.1 |
| Same stage label, different submission | 569.5 | 811.3 |
| Different annotated stages | 41.9 | 199.5 |
| At least one outside the annotated stages | 700.4 | 754.1 |
| Total | 1,330.1 | 1,820.9 |

Gaps of at least 100 µs contributed 92% and 91% of idle time respectively.
Endpoint labels do not establish the cause or the amount recoverable.
The profiler perturbs host scheduling. F4's trace has 35.9% uncovered
time while the unprofiled steady window averaged 92.9% sampled GPU
utilization. Do not use trace idle fractions as projected speedups.
Instrument the host queue, flag reads, refill and policy separately before
attempting fusion. Measure per-thread waits separately from CUDA copy time.

## Compiled program inventory

The optimized HLO metadata contains 1,017,082 E0 and 1,120,009 F4
instructions across the twelve primary stage modules, including fusion
bodies and all branch alternatives. The separately built control damage
module is excluded. F4 also built 156,113 control damage instructions.
The A7 overflow branch is embedded in A7. Verify whether building and
warming control damage can be skipped when constructing the stage layout.

| F4 stage | Instructions | While | Conditional | Select | Copy | Gather | Scatter | Packed event shape copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| damage | 459,396 | 21 | 3 | 26,485 | 4,814 | 10,587 | 6,237 | 253 |
| finish | 210,624 | 48 | 2 | 14,809 | 2,810 | 4,451 | 2,625 | 171 |
| status | 124,454 | 15 | 1 | 8,861 | 1,611 | 2,243 | 1,983 | 121 |
| prepare | 75,859 | 6 | 2 | 5,006 | 1,302 | 1,606 | 1,185 | 64 |
| finalize hit | 68,004 | 1 | 1 | 4,599 | 929 | 1,455 | 1,134 | 58 |
| dispatch other | 65,365 | 3 | 3 | 3,843 | 1,154 | 1,440 | 1,147 | 64 |
| attempt route | 46,244 | 1 | 0 | 3,035 | 1,091 | 1,004 | 412 | 39 |
| retire action | 30,449 | 1 | 0 | 1,991 | 271 | 570 | 472 | 30 |
| finalize move | 27,267 | 2 | 0 | 2,270 | 765 | 501 | 325 | 17 |
| setup action | 6,637 | 2 | 0 | 410 | 745 | 122 | 66 | 7 |
| observe | 4,155 | 0 | 0 | 172 | 259 | 93 | 47 | 1 |
| validate | 1,555 | 0 | 0 | 53 | 253 | 22 | 0 | 1 |

The packed shape is int32 [worker width, 32, 6]. The counts describe
static HLO operations, not measured live buffers or kernel launches.
The GPU summaries cover all work including operations outside these modules.

## Dynamic hotspots

Damage, status and finish account for 62.3% of E0 and 66.9% of F4 summed
device activity. Selection fusions and D2D transfers together account for
75.0% and 60.3% respectively, across all stages. These classifications overlap.

| F4 stage | Device ms | Graph launches | Kernels | D2D copies | Selection ms | D2D ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Damage | 1,145.1 | 1,722 | 391,551 | 166,957 | 245.8 | 327.9 |
| Status | 672.1 | 1,440 | 100,700 | 44,320 | 239.7 | 217.8 |
| Finish | 366.9 | 972 | 58,170 | 27,444 | 119.9 | 112.5 |

- **A7.** F4 graph IDs 1580 and 1586 ran 108 times each. Their 464.5 ms
  combined is 40.6% of damage and 14.2% of device time. Graph 1580
  alone issued 154,332 kernels and 60,372 D2D copies. The dominant gather
  symbols map to 1,024-lane operations in the compact continuation while
  body. Examples include PP restoration, held item consumption and HP/faint
  updates. A shared compiled kernel can serve multiple paths. These frames
  do not measure activation counts for those mechanics. The full graph
  duration cannot be attributed to gathers alone. See
  [continuation](../../tools/phase_six_runner.py#L196) and
  [loop carry](../../tools/phase_six_damage.py#L106).
- **Status.** F4 graph 1727 ran 20 times for 197.7 ms. Selection fusions
  and copies took 134.2 ms of that. E0's largest graph, status 4814,
  used 119.4 of 142.9 ms on these categories. Look at the
  [16-way handler](../../ninjax/moves/status.py#L441),
  [padded stat scan](../../ninjax/side/stat_effects.py#L119) and
  [batch eligibility gate](../../tools/staged/staged_route_experiments.py#L73).
  Only one HLO conditional remains in the status module. A scalar source
  branch does not guarantee skipped work under vmap.
- **Events.** F4 recorded 355.97 GB of exactly 24 MiB D2D transfers,
  57.6% of all D2D bytes. E0 recorded 231.88 GB of 48 MiB transfers,
  58.0%. These sizes match the packed event array at both widths.
  F4's three main stages alone spent 373.7 ms on selection kernels
  associated with that output shape. HLO shapes support this diagnosis,
  but byte-size matching does not identify every physical allocation.
- **Finish.** A batch-level [delayed attack gate](../../tools/staged/staged_rare_gates.py#L57)
  already exists. Measure due-lane density when this gate opens. Keep the
  countdown on every relevant lane and compact only due impacts if sparse.

## Phase 6F experiments in order

1. **Event movement.** Keep packed 32 as control. Prototype pending
   single-event records with one ordered append outside a conditional,
   beginning with an isolated stat or contact reaction. Separately test
   packed 24 as a diagnostic after generalizing the [32-specific replay
   path](../../tools/event_recovery.py#L76) and all capacity checks. Replay
   from original state and keys and compare full output including overflow
   sidecars. In E0 only 2 decisions in 2 batches exceeded 24, compared with
   674 decisions in 117 of 170 batches above 16. Never truncate or delay
   past [public knowledge consumption](../../ninjax/battle/scheduler.py#L281).
2. **A7 continuation.** Collect initial continuation count, live lanes per
   hit, iterations, max hit count and overflow frequency in separate
   diagnostic runs. Test 512 versus 1,024 only after inspecting the
   distribution. Compare a narrower carry at 1,024 independently. Keep
   exact full-width fallback, hit order and random draws. Compare the
   continuation graph families by source and shape, not by numeric ID.
3. **Status.** Count eligible lanes, handler mix and nonzero stat entries.
   Compare a narrow stat carry with the original padded scan, then test
   fixed-size eligible-lane compaction with exact overflow fallback. Preserve
   stat order, reactive abilities, failed moves, emitted events and keys.
4. **Scheduling and compilation.** Profile non-stage intervals using
   lightweight host markers. Try coalescing one frequent sync boundary
   only if unprofiled waits support it. Separately diagnose persistent
   cache misses with a same-host restart and cache-key logs. A7 missed
   at every width. A7 plus control build consumed about 57 minutes across
   four widths including lowering and cache loading.

Use one warmed process at width 32,768 for compatible F1/F4 comparisons.
Bracket candidates with repeated controls and compare identical game IDs,
seeds and worker layouts within each pair. Retain all 98,304 reference
games and 5,742,940 decisions. Require exact state, event content and order,
observation, reward and PRNG parity on targeted inputs including forced
overflow. Full trajectory comparisons alone do not check every event field.
Report decisions/s, D2D bytes per decision, launch and kernel counts,
memory, build cost and total wall time. Use a repeatable 5% gain as a
suggested screening threshold, with no correctness loss.

## Local evidence

Under `.profiling/phase-six-e-results/audit/`, `coverage.csv` contains all ten
captures. E0 and F4 each have `-links.csv` (stage → graph), `-hot.csv`
(top five kernel symbols per graph), `-hlo.csv` (static inventory) and
`-stages.json` (full timing and count totals). `gaps.log` and `gather.log`
contain boundary classifications and sample source stacks. Analysis scripts
are local to the results directory. The parser assumes the archived Perfetto
encoding and device PID 1. CUDA correlation IDs join host calls to device
events. The stage is the enclosing host annotation, not the host frame
running at device execution time. Cross-checks matched kernel and transfer
counts, D2D bytes and idle interval unions against every trace summary.
Graph launch totals and summed durations reconcile with their parent stages.
