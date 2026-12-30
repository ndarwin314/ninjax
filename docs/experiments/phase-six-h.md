# Phase 6H.3 local copy and selection audit

See the [event-history elimination guide](../event-history.md) and [function index](../event-history-sites.md) for the current source inventory.

The Phase 6G RTX 4090 captures cover iterations 30–31 at 65,536 active
lanes. Counts and cumulative GPU times below span both iterations. They
exclude the sparse tail. A fusion can do other work besides selection.
Kernel time and copy time are device operation sums, not end-to-end savings.

## Stage attribution

| Control stage | D2D GB | D2D ms | Select ms | 48 + 8 MiB copy ms | Packed row select ms |
|---|---:|---:|---:|---:|---:|
| Damage | 102.90 | 188.92 | 211.95 | 121.61 | 140.91 |
| Finish | 47.48 | 77.44 | 115.65 | 61.33 | 87.34 |
| Dispatch other | 27.32 | 42.79 | 63.69 | 31.35 | 46.58 |
| Prepare | 24.44 | 37.11 | 62.22 | 27.50 | 42.61 |
| Finalize hit | 22.75 | 35.04 | 61.67 | 25.59 | 39.84 |
| Attempt route | 25.17 | 46.65 | 44.30 | 25.95 | 31.49 |
| Finalize move | 15.85 | 29.61 | 35.28 | 14.20 | 18.08 |
| Retire action | 14.12 | 19.86 | 40.35 | 16.77 | 27.21 |
| Status | 29.78 | 40.12 | 15.21 | 1.60 | 0 |
| Setup action | 11.26 | 25.00 | 12.59 | 7.41 | 7.88 |
| Observe | 0.89 | 2.31 | 0.98 | 0.31 | 0 |
| Validate | 0.84 | 2.21 | 0.09 | 0.31 | 0 |
| Outside stage annotations | 6.23 | 25.09 | 3.82 | 2.03 | — |

The last column counts single-output int32[65536,32,6] fusions. Status has
another 7.05 ms at width 16,384 and damage 2.96 ms at width 1,024.
Leave tuple results (192.31 ms across annotated stages) unattributed.

## Buffer evidence

* 3,341 copies of 48 MiB cost 283.62 ms and moved 168.16 GB. The only
  matching inspected HLO copy shape is int32[65536,32,6], the packed
  EventBuffer.data array. Its select fusions cost 441.95 ms of 667.80 ms.
* 6,749 copies of 8 MiB cost 52.33 ms and moved 56.61 GB. Matching HLO
  shapes are float32[65536,32] (hp_fraction_change) and int32[65536,32]
  (apparent_slot or apparent_switch_to). The trace cannot distinguish
  individual copies of equal size. Treat these as candidate event traffic.
* Combined these sizes explain 68.3% of bytes and 58.7% of copy time.
  The 3 MiB class (29.96 GB) includes team arrays [65536,2,6] and masks.
  The 12 MiB class (26.97 GB) includes compact status event rows, full
  move-slot arrays and smaller pending histories. Avoid assigning all
  12 MiB copies to events. Status alone moved 16.84 GB in this class.
* Grouped contact reduced damage from 102.90 to 95.68 GB, 188.92 to
  177.77 copy ms and 211.95 to 195.11 select ms. Other stage byte totals
  were unchanged. Damage lost 110 row-sized and 220 companion-sized copies
  (7.38 GB), partly offset by increases in other sizes. Full-width row
  selection fell from 140.91 to 126.85 ms in damage. The three paired
  full-suite gains were +1.25%, +3.52%, −1.42%. Keep current defaults.

## Where to intervene

1. **Prove donation on finish first.** The flat gated finish adapter in
   tools/staged/staged_field_gate_candidate.py consumes a single state and returns
   its successor before observation. Identify the input leaf indices from
   the actual tree, first data alone, then data plus the three companions.
   Leave counts, flags, PRNG, valid and accepted alone. Check 48 then 72 MiB
   of aliasing. Sixteen variants share inputs for warmup, so use fresh
   device-owned inputs for each invocation and keep reference snapshots
   independent. Never donate a leaf shared with another argument or caller.
2. **Largest target by volume is A7 damage.** Scope donation to the
   A7 device executable lowered via tools/phase_six_runner.py lower_flat.
   Keep the route unpacker, returned context prefix, fallback operands and
   shared compiler defaults intact. Check route state leaves for aliases
   with context, snapshots and diagnostic taps. Key the stage pool by the
   donation signature. Test damage alone and then with finish.
3. **Measure internal updates separately.** Six damage calls issued 1,207
   row-sized copies and two finish calls issued 602. Eliminating one row
   copy per call would save only 384 MiB across those stages. Donation may
   enable further reuse, but aliasing alone cannot predict that. Compare
   copy counts and GPU times after donation. If internal traffic persists,
   test passing a small event delta through conditional branches and
   selecting that delta before updating retained history once. Start with
   the Cotton Down boost path (33.30 ms), contact_events (26.43 ms) and
   after_every_hit (21.99 ms). Finish candidates include _apply_hit_item_once
   (19.51 ms). These are fusion stack origins, not exclusive mechanic costs.
4. Next inspect dispatch_other, prepare and finalize_hit. Defer broad state
   donation and compact status until buffer assignment resolves collisions.
   Keep observation outputs and rollback histories live until last use.

Require identical public and internal events, identity fields, RNG, accepted
decisions, overflow behavior and full 98,304-game trajectories. Compare
compiled alias bytes, temporary bytes, peak live memory and paired unprofiled
throughput. Include a sparse capture as well as the dense pair.

## Reproduction and limitations

Run from the repository root with the project environment.

```bash
.venv/bin/python -m tools.phase_six_h_audit \
  .profiling/phase-six-g-results/phase-six-g-results/data .profiling/6h3
```

The two case CSVs group by stage, module, operation, bytes per copy and
command buffer. Sum ms across command buffers for each kernel. CUPTI
correlation IDs connect GPU events to host launch threads and enclosing
stage spans. Both profiles reconcile counts, durations and bytes with the
original trace summaries. No unmatched operations remained. Outside
annotations are retained. The parser targets these JAX Perfetto exports
(GPU pid 1) and the archived XPlane wire layout.

The inventory CSV contains optimized HLO copies and select fusions from
large modules in the control XPlane, which includes the whole build pool.
Static instructions include untaken paths. The select CSVs require all
observed select names for each stage to occur in the same module and
retain competing IDs. Control damage matches 1055 and 4138, status 1755
and 4549. Use the earliest IDs given control-first compilation, the later
multi-hit and core variants and the control's full history layout. Grouped
damage matches 3905 uniquely. These are inferred program joins. CUPTI
command-buffer labels do not expose individual allocation addresses.
The stage totals are independent of this inference. No donation speedup
has been measured in the integrated engine.

## Why the combined Phase 6G screen regressed

Only control and grouped contact have CUDA timelines. For core and full,
use the build manifests, optimized HLO inventory, timed samples, and all
170 batch durations and host markers in each screen. No stage-level GPU
time or dynamic copy count for full can be inferred directly.

### What separation changed

G8 removes history from six speculative snapshots in benchmark_staged_step
and gates writes against cumulative acceptance. Live state still carries
history. Core reuses the control A7 device executable and finish. Full
uses core routing and finalizers, the same A7 executable as damage-stack,
and the residual variant of finish. All device stages had already been
built. No new whole-step fusion was compiled for full.

| Compiler measurement, MiB | Control | Core |
|---|---:|---:|
| Attempt route outputs | 1904.01 | 1558.45 |
| Attempt route temporaries | 288.04 | 336.04 |
| Finalize hit inputs | 1582.64 | 1365.70 |
| Finalize move inputs | 2395.88 | 2178.94 |
| Finalize hit temporaries | 665.88 | 670.63 |

These are logical executable sizes. Do not add them as physical traffic.
For attempt route, status, finalize hit and finalize move combined, the
control and core HLO modules respectively contain 237 and 235 full-width
packed-row copy instructions and 141 and 139 packed-row select fusions.
Count inventory.csv copy opcodes and select fusions of shape 65536x32x6 in
programs 863/1755/2357/2502 versus 4502/4549/4558/4572, using build order.
Static counts include untaken paths. The reduced interface coexists with
nearly unchanged internal operations. All four report zero alias bytes.

The pending multi-hit continuation preserves a replay body. Relative to
cotton-contact, adding hits increased A7 temporaries from 1067.7 to 2086.9
MiB and lowering plus compilation/loading from 467 to 781 seconds.
The same executable reached 157.6 seconds in damage-stack. Neither
compilation time nor its footprint establishes the cause of the slow trial.

### Where elapsed time increased

| Screen | Timed s | Inside run s | Readback s | GPU utilization |
|---|---:|---:|---:|---:|
| Control | 165.5 | 140.83 | 14.82 | 74.8% |
| Core | 164.7 | 141.02 | 14.25 | 74.4% |
| Cotton + contact | 165.4 | 141.02 | 13.92 | 73.8% |
| Cotton + contact + core | 166.1 | 142.67 | 13.73 | 72.9% |
| Full | 189.9 | 164.67 | 11.84 | 63.7% |
| Immediately repeated control | 175.8 | 151.04 | 13.40 | 72.0% |

Sum readback minus dispatch and received minus readback in host-markers.json.
The run interval includes submission and any waits inside the call. It is
not a CPU-only timer. Use batch-seconds.npy for total time because the
markers include excluded parity work. Relative to the adjacent control,
full was slower in 149/170 batches (median difference 77 ms). By active
lanes the excess was 4.6 s at full width, 5.4 s at 16,384–65,535 and
4.1 s below 16,384. Both runs replaced 32,768 games and used 10,742 MiB
at 2775 MHz. Sampled utilization times elapsed suggests approximately
121 versus 127 GPU-active seconds. Sampling cannot resolve stalls.

The earlier control was 10.3 s faster than the repeated control. Even
trace serialization outside timing rose from 16.3 to 24.0 s. Host
conditions or dispatch overhead are plausible contributors. One full
screen cannot identify a causal interaction. Repeat alternating full and
control, then toggle hits and residual buffering independently on a fixed
cotton-contact-core baseline. Capture matched dense and sparse CUDA windows,
per-stage host waits, CPU scheduling and internal replay predicates. Public
overflow counts cannot establish whether pending buffers replayed.

## Remaining history cleanup

The scheduler now carries a core snapshot and scalar cursor beside the
live action. Called-move restoration, decision masks and observation fields
use cores. The staged default uses the six core rollback snapshots. Historical
Phase 6G timings predate these changes. Do not reuse old flattened scheduler
inputs as if their PyTree layout were unchanged.

Rebuild the source inventory with
`.venv/bin/python -m tools.audit_event_sites --output .profiling/6h3/post-core-sites.json`.
The audit after integration found 125 syntactic writer calls including 116
direct emit calls. These are source counts, not runtime frequencies. Review
the transitive callees of each branch before excluding history.

### Local results for the first two changes

Staged setup saves a history-free fallback core. Its Tera and Dancer
writes require work. Inactive lanes therefore recover the unchanged live
writer at retirement. This removes six leaves (1,157 bytes per lane with
32 packed rows, or 72.3125 MiB at width 65,536) from the *logical*
fallback at every intermediate boundary. The post-transformation event
cursor is still available to the move revelation code.

At width 16, ordinary setup output shrank by 18,560 bytes including
alignment. The optimized R2 adapter already forwarded those six leaves.
Its 439 unique outputs still occupy 1,247,556 bytes. Retirement inputs
fell by 18,512 bytes, but packed row selects and copies stayed at 34 and
30. Do not count the missing fallback as a physical GPU copy saved.
The local boundary check compared all 299 output leaves after forwarding
setup through retirement, bypassing intervening mechanics. The six
archived staged decisions independently matched all 401 leaves each
against the pre-cleanup checkout, including the actual move stages.
An inactive lane also retained every state leaf after all speculative
stages with a full buffer or sticky overflow, under both rollback modes.

Cotton Down now uses three local rows. Contact reactions default to
ordered split commits with capacities 1, 2, 2, 8 and 8. Each conditional
operates on just its own delta before committing to the live writer.
The table counts **static optimized CPU HLO** operations with packed
int32[2048,32,6] outputs in isolated vmapped callbacks. Conditional path
frequency, GPU fusion and actual device traffic require a new GPU capture.

| Callback | Selects | Copies | Scatters | Temporary MiB | Median ms |
|---|---:|---:|---:|---:|---:|
| Cotton Down, historical | 2 | 2 | 3 | 3.05 | 22.11 |
| Cotton Down, delta | 0 | 1 | 1 | 1.49 | 21.11 |
| Contact, historical | 22 | 22 | 57 | 19.98 | 30.46 |
| Contact, split | 0 | 1 | 5 | 6.72 | 26.75 |

The paired screen used 25 alternating synchronized repetitions per
implementation with exact output checks. JAX 0.12.1 CPU testing flags,
persistent cache enabled. Setup took 0.39 s, lowering 8.16 s, compilation
or cache loading 6.53 s and warmup 0.10 s. Wall time was 18.37 s,
peak RSS 1,201 MiB. Local artifacts live in `.profiling/6h-cleanup`.
Use the [packed CPU environment](phase-six-g.md#6g2--local-experiments)
and the trusted Phase 6C archive to repeat the writer measurements.

```bash
.venv/bin/python -m tools.phase_six_g_mechanics --width 2048 --repeats 25 \
  --cases cotton compact --output .profiling/6h-cleanup/writers.json
```

### Residual and item cleanup

CPU comparison with 2,048 mixed lanes and packed capacity 32. Each cell
shows the old path followed by the local event block. Static optimized HLO
counts refer to packed rows only. Execution uses 30 synchronized samples
after two warmups. All output leaves matched, including stale padding.

| Callback | Selects | Copies | Scatters | Temporary MiB | Lower + compile/load s | Median ms |
| --- | --- | --- | --- | --- | --- | --- |
| Leech Seed phase | 3 → 0 | 3 → 1 | 10 → 1 | 5.12 → 2.04 | 3.52 → 3.58 | 18.51 → 18.51 |
| Cure and Speed Boost | 2 → 0 | 3 → 1 | 3 → 3 | 3.09 → 1.06 | 1.41 → 1.27 | 17.94 → 15.86 |
| Post-hit items | 3 → 0 | 4 → 1 | 4 → 1 | 6.46 → 2.39 | 1.30 → 1.34 | 17.17 → 15.19 |

Testing CPU flags and persistent cache were enabled. Initial setup took
2.93 s, total time 21.44 s and peak RSS 974 MiB. Other local work ran
concurrently, so treat timings as directional. Six archived staged CPU
replays with JIT disabled matched all 401 leaves per case against the
pre-change snapshots, including both observations and PRNG state.

### Stage donation

Set `NINJAX_DONATE_DAMAGE_EVENTS` for A7 or
`NINJAX_DONATE_FINISH_EVENTS` for gated finish before constructing a
session. Each defaults to `off`. Select `data` for packed rows or `all`
for rows, HP fractions and both apparent-slot arrays. Counters and keys
stay outside donation. A session makes private copies of the union once
at step entry because validation and overflow replay retain their inputs.
A7 requires core-only retained context. Use separate sessions for different
ownership contracts and disable donation for damage diagnostic taps.

The local CPU probe replicated one eligible archived lane (batch 0,
lane 53) 16 times. Finish used the delayed gate. Damage ran A7 first hit
and finalization and asserted that no lane required continuation. The
complete A7 graph lowered with the expected input-output aliases for data
and all four payloads after accounting for two constant arguments. The
complete A7 executable exceeded the 7,200 MiB RSS guard in two compilation
attempts, including one with reduced CPU code generation parallelism and
backend optimization. The damage numbers exclude the continuation and
fallback branches. All 298 finish and 283 damage probe leaves matched the
respective controls, including the continuation mask for damage.

| Stage | Mode | Alias KiB | Temporary bytes | Packed copies | Lower s | Compile/load s | Stage ms | With private copy ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Finish | off | 0 | 131472 | 153 | 25.26 | 69.70 | 8.44 | 8.44 |
| Finish | data | 12 | 131472 | 152 | 3.44 | 72.39 | 8.26 | 8.42 |
| Finish | all | 18 | 131472 | 152 | 3.51 | 74.84 | 10.13 | 10.52 |
| Damage subset | off | 0 | 281368 | 105 | 45.61 | 90.60 | 6.84 | 6.85 |
| Damage subset | data | 12 | 295704 | 105 | 35.62 | 92.42 | 7.61 | 7.76 |
| Damage subset | all | 18 | 301528 | 105 | 36.09 | 92.75 | 7.96 | 8.29 |

Setup, total wall time and peak RSS were 0.89 s, 259.69 s and 3,861 MiB
for finish and 1.40 s, 410.39 s and 6,491 MiB for the damage subset.
Both used testing CPU flags and the persistent cache. Medians cover 30
synchronized calls after two warmups. Private copies were synchronized
separately for each isolated stage. An integrated run shares the copy
across stages. Some finish samples overlapped local testing. Packed selects
stayed at 169 for finish and 124 for damage. The extra damage temporary
bytes exceeded the aliased bytes in both modes. Leave donation off by
default and prioritize reducing internal selections. These local results
do not establish full-width GPU throughput.

### Follow-up work

1. **Validate on GPU.** Compare the local blocks independently and together
   before testing stage donation on the same mechanics. Include replay
   protection in whole-step timings.
2. **Keep genuine readers explicit.** Move revelation consumes announcements
   since the action cursor. Observation needs the recorded apparent identities
   and HP fields. Preserve these boundaries until an equivalent compact
   summary has visibility and overflow parity. Leave the multi-hit replay
   path alone until fallback frequency and live temporaries are measured.

For each step compare exact key, count, overflow, every row including padding,
both player views and non-event leaves. Require paired full-suite validation
before making throughput claims.
