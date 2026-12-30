# Codebase optimization review

Start with two independent experiments. Compact the split dispatch executable's
outputs to the live key and battle, and replace the condition-event scan with
an ordered append. The first applies an already measured boundary technique
to a stage still carrying 664 unchanged outputs. The second removes repeated
event-buffer updates from action retirement, replacement and field completion
without a new batch predicate. The largest runtime investigation is still the
damage stage.
[Width-eight follow-up](staged-compact-dispatch-events-results.md)

The review covers the public battle path, scheduler, move and side mechanics,
calculations, records, observations, team construction, prototype and local
benchmark runners. New evidence comes from archived width-eight stage operands,
abstract JAX traces and source inspection. Latency and native trace metrics
come from existing runs.

## What the earlier experiments establish

- The combined staged schedule with the attempt/routing fusion and selected
  gates matched all 401 public output leaves on 66 fixture/configuration
  combinations. At width eight its mixed median was 438.0 ms with command
  buffers off and 874.9 ms with them on. Relative to the preceding fusion and
  whole-move gate, the buffers-off trace went from 68,838 to 58,952 kernels and
  from 28,182 to 25,767 named copies, with reads increasing from 17 to 29.
  [Gate matrix](staged-gate-matrix-results.md#combined-replay-results)
- Compact status, damage and hit finalization already keep context in the
  staged caller. The earlier flat status adapter removed 5,558 named copies
  across two passes. Its first, tree-rebuilding adapter regressed full-step
  latency. Retain precomputed flat indices for any new boundary experiment.
  [Compact status results](../compilation/execution.md#compact-status-boundary-and-native-host-samples)
  · [Compact route adapters](../../tools/staged/staged_compact_candidates.py#L34)
- Keep the combined schedule as the staged control. The width-eight secondary
  mask regressed both mixed passes. The hit/move finalizer fusion had mixed
  timing and copy results. The dispatch/retire fusion had seven of seven
  mixed wins with command buffers on and three of seven with them off.
  The HP residual gate was repeatable on the buffers-off mixed workload
  and cost time when one lane needed that group. Use those experiments as
  controls where relevant.
  [Move-pipeline results](staged-move-pipeline-results.md)
  · [Subsequent experiments](staged-step-optimization-targets.md#optimization-experiments-and-next-targets)
- Measure the production public step separately. The staged runner extracts
  engine spans into separate executables. A historical monolithic Radeon
  `vmap(1)` lowering reached 162.7 MiB of StableHLO and 365,574 selects,
  then hit the 7,000 MiB RSS guard during backend compilation. Past
  read-only helper signature narrowing showed no paired compile gain.
  Target redundant outputs, repeated state writes and expanded control flow.
  [Public-step compilation](../compilation/execution.md#full-public-step-on-the-radeon)
  · [Narrow helper comparison](../compilation/README.md#remaining-pure-helpers-and-paired-compilation-check)
  · [Staged source extraction](../../tools/benchmark_staged_step.py#L46)

## Unchanged output leaves

The snapshot audit uses the buffers-off width-eight captures from the
**previous** fusion and whole-move gate schedule. It compares corresponding
input and output positions with identical shapes and dtypes and exact array
value equality, including typed PRNG key data. Each count is for a whole
batch leaf, so an update in one lane makes that leaf count as changed.
There are 11 calls each for preparation and finish and 26 calls each for
queued stages across 11 fixtures. The context counts are source-level
passthroughs under the full flat stage interfaces. The live counts are
observed equality for the output corresponding to the input battle and
key or episode. [Snapshot capture and format](../../tools/benchmark_gate_matrix.py#L161)

| Stage | Full output leaves | Source passthrough outside live result | Direct input vars in Jaxpr | Live leaves equal in every capture | Live leaves equal on mixed calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepare decision | 299 | 2 flags | 6 | 275 / 296 | 275 / 296 |
| Damage | 3,077 | 2,795 context | 2,715 | 261 / 282 | 270, 263 / 282 |
| Finalize hit | 2,103 | 1,821 move context | 1,767 | 263 / 282 | 279, 277 / 282 |
| Dispatch other | 946 | 664 context | 648 | 261 / 282 | 270, 280 / 282 |
| Finish turn | 298 | 2 flags | 11 | 272 / 296 | 273 / 296 |

For the Jaxpr column, trace the full-ABI stage body with `jax.make_jaxpr`
using the archived batched shapes and dtypes and the same
`vmap` and flattening as the staged compiler. Count a result only when its
top-level variable is also an input variable, before compiler simplification.
The live key/state outputs contributed zero of these direct variables in
damage, hit finalization and dispatch. Preparation forwarded four episode
leaves directly and finish forwarded nine. Reconstructed fields and results
that emerge from a conditional can still have the same value.
[Batch-stage trace wrapper](../../tools/benchmark_staged_step.py#L408)

The dispatch context contains two 296-leaf episode snapshots plus 72
action, move and flag leaves. It accounts for about 764 KiB of its
1,142 KiB logical output payload per width-eight call. Damage and hit
finalization already keep about 3.00 MiB and 1.88 MiB of forwarded
context, respectively, in the staged caller. Their live output still has
282 leaves. All 58 move-bank leaves were value-identical in the prepare and
finish captures, even though some other branches can edit the bank.
Value equality is fixture-specific, and logical bytes do not measure
device traffic. Confirm candidate opportunities with optimized HLO origins
and GPU buffer/copy traces.
[Stage bodies](../../tools/benchmark_staged_step.py#L243)
· [Current dispatch adapter](../../tools/staged/staged_action_gate_candidates.py#L58)
· [Move-bank restoration and copying](../../ninjax/side/property_effects.py#L212)

The six rollback snapshots each carry 282 leaves, or 378 KiB per batch.
Across the 26 captures, the number of leaves that ever differed between
consecutive versions was 3, 10, 0, 0, 2 and 1, from `before` through
`before_use`, `before_dispatch`, `before_effects`, `before_accuracy`,
`before_hit` and the live damage input. This supports measuring the writes
between each checkpoint individually. Directed delayed, self-fainting,
interrupted and called-move fixtures are needed to establish the full
write sets.
[Rollback snapshot producers](../../tools/benchmark_staged_step.py#L194)

Additional passthroughs visible in source include 296/302 outputs in
`validate`, at least 299/952 in `setup_action` before the combined
scheduler flag, at least 952/3,077 in fused attempt/routing, and 670/952
in `finalize_move`. The observe stage directly returns 294 episode leaves
out of its 401 total outputs. Its outcome calculation can update phase
and acting-player mask. Inside production replacement, revival writes
four team fields and forwards the other 278 of 282 key/state leaves
before the shared aftermath. Rejected decisions forward the incoming
episode at the scheduler boundary and still compute outcome and the
public time step.
[Staged validation and setup](../../tools/benchmark_staged_step.py#L97)
· [Attempt and routing](../../tools/benchmark_staged_step.py#L194)
· [Move finalization](../../tools/benchmark_staged_step.py#L292)
· [Revival and replacement](../../ninjax/battle/scheduler.py#L340)
· [Public decision output](../../ninjax/battle/environment.py#L242)

## Ranked experiments

| Priority | Target | First experiment and evidence |
| --- | --- | --- |
| 1 | **Dispatch output and move rollback** | For split dispatch, pass only the branch, player, action and live key/battle required by the callbacks. Return 282 leaves and reassemble the 664 context leaves with precomputed indices. Mixed combined dispatch still used 2,989 named copies across two passes. Compare the compact split against both the split control and the existing retirement fusion. Next, retain the 670 forwarded leaves outside `finalize_move`. Trace the six hit/move rollback snapshots back to their producers before narrowing the selects. Elide a select for a field only when both versions derive from the same source along that rollback interval. Keep all PP, caller-slot, event-context and history rollback behavior. [Dispatch callbacks](../../tools/staged/staged_action_gate_candidates.py#L21) · [Rollback selects](../../tools/benchmark_staged_step.py#L266) |
| 2 | **Condition-event append** | `capture_conditions_from_values` scans 24 possible rows, carrying the event buffer and issuing masked appends even when values agree. Adapt the existing boost writer's ordered prefix ranks and drop-mode scatter to write changed rows in one group. Preserve weather, terrain and side row order, actual and apparent slots, unchanged `apparent_switch_to`, and exact count/saturation/overflow behavior. Check empty, sparse, all-changed and nearly full buffers. Measure retirement and finish before timing the whole step. [Condition scan](../../ninjax/records/events.py#L254) · [Grouped boost append](../../ninjax/records/events.py#L212) |
| 3 | **Temporary move-bank writes** | Scheduler setup and retirement gather and scatter across the move tree for Dancer, with each disabled write selecting the old value and writing it back to the bank. Examine these operations first, since the mixed setup and retire stages retained 1,828 and 630 named copies respectively across two passes. Test a drop-mode write for disabled lanes as a local candidate. If it remains expensive, prototype an action-local selected-slot payload and audit the same pattern for Copycat and Metronome. Preserve caller PP and Leppa, interrupted and continued copies, Instruct ordering, and Transform/Imposter and switch-out move restoration. [Dancer install/restore](../../ninjax/battle/scheduler.py#L198) · [Dancer slot write](../../ninjax/battle/scheduler.py#L299) · [Called-move path](../../ninjax/moves/execution.py#L545) |
| 4 | **Nested hit work and stat reactions** | The mixed damage stage accounts for 13,860 kernels and 12 reads, including two secondary-loop reads and one held-item read per pass. Hold the live hit schedule fixed and vary actual successful secondary and item work. Test narrowing the secondary or padded stat-vector carry at one boundary by deriving its write set from the callbacks, then hoisting invariant operands. Preserve secondary rolls, user effects, King's Rock, reaction order and PRNG advances. The hit loop already hoists the move bank and 12 invariant fields. Earlier probes that skipped blocked secondary slots, reused hit records or packed move gathers did not improve the tested workload. Include a later-hit miss, a contact reaction that stops the sequence, and batches with one or several active lanes. [Hit loop](../../ninjax/moves/multi_hit.py#L139) · [Secondaries](../../ninjax/moves/effects.py#L394) · [Stat scan](../../ninjax/side/stat_effects.py#L116) · [Readback attribution](staged-step-optimization-targets.md#2-trace-the-remaining-damage-stage-work) · [Earlier hit probes](../compilation/execution.md#matched-gpu-experiment-results) |
| 5 | **Production queued-action loop and replacement** | Public `advance_turn` runs six iterations with a per-lane no-work conditional. Compare a bounded continuation loop after the two common passes, or preserve scalar branch execution for smaller mapped groups on the target backend. The staged scheduler's success motivates the test. A device-loop predicate or scalar mapping can add latency, and earlier monolithic `lax.map` still exceeded the GPU compile budget. Preserve drained and paused lanes, Tera order, deferred field processing, and Dancer/Instruct follow-ups. For prepare-heavy workloads, test moving the revival-only four-field update outside the wide switch result or narrowing the switch/replace state around specific branch updates. [Production scheduler](../../ninjax/battle/scheduler.py#L352) · [Staged scheduler screen](staged-gate-matrix-results.md#width-eight-scheduler-screen) |
| 6 | **Residuals and switching** | The finish stage recorded 11,783 kernels and 3,780 named copies on the mixed fixture. Start from the measured HP-group candidate and attribute the remaining work before adding a gate. One repeated callback to screen is Paradox refresh, which calculates boosted stats and checks Booster Energy at retirement, replacement and field boundaries. Test avoiding the best-stat calculation when it cannot change, while preserving activation, disclosure and clearing on suppression. For switch-heavy workloads, isolate inactive hazard and entry-ability writes inside the switch callback. Include hazard-active, ability-bypass and entry-KO controls. Keep faint checkpoints, holder order, key advancement and berry timing. [Residual order](../../ninjax/battle/field.py#L86) · [Paradox refresh](../../ninjax/side/item_effects.py#L636) · [Switch entry](../../ninjax/battle/switching.py#L340) · [HP-group results](staged-step-optimization-targets.md#3-gate-the-hp-phases-after-status-cures) |

Stage kernel and named copy counts in this table refer to the archived combined
mixed trace at width eight with buffers off. The trace covers one profiled
window, separate from the timing rounds.
[Native stage counts](../../.profiling/staged-gate-matrix/off-8/native-counts.json)

## Lower-priority areas

- **State layout.** If narrow boundaries show a sustained win, separate
  move-slot identity and mostly read-only definition data from PP, disable
  flags and sparse runtime overrides. Account for caller-supplied definitions
  and temporary move replacement. Avoid baking the teams into each executable.
  This has a larger migration cost than moving known invariant leaves outside
  one loop or executable. [Move PyTree](../../ninjax/moves/model.py#L50)
  · [Pokémon PyTree](../../ninjax/pokemon.py#L12)
- **Damage calculations.** Before changing formulas, inspect surviving active
  field gathers and stat recomputations within a hit, plus the selection among
  power rules. Share reads only within a phase where the inputs remain stable.
  Preserve fixed-point rounding and recompute after HP, item, ability or type
  changes. The archived post-compaction baseline already identifies repetitive
  reads as a target. [Hit setup](../../ninjax/moves/hit_resolution.py#L140)
  · [Power rules](../../ninjax/calculations/damage.py#L80)
- **Observation and validation.** Test consolidating Illusion gathers and
  scatters across observers, or return only phase and acting-mask updates
  with the public time step at the staged observation boundary. Observation
  used 490 kernels and 305 named copies, under 1% of the mixed kernel count.
  The current environment already shares action masks with timestep extras.
  Preserve revealed move slots, Illusion identity, open sheets and event
  visibility. [Observation projection](../../ninjax/observations.py#L185)
  · [Shared masks](../../ninjax/battle/environment.py#L128)
- **Team and prototype work.** Curated pool construction projects the input
  list twice and takes the first side. Single-side projection could cut
  setup work. Profile pool creation separately from the two complete
  permutations used to sample six entries per side. The prototype also
  synchronizes the host for per-decision checks and logging. If running
  many prototype episodes, collect decision data on device in bounded
  chunks before materializing logs. Preserve the policy key, sampling
  behavior and reported log. [Pool and sampling](../../ninjax/teams/curated.py#L114)
  · [Prototype run loop](../../ninjax/prototype.py#L56)

## Validation

1. Capture exact stage operands and results from the combined control. Compare
   each output tree, shape and dtype, and every state, key, observation and
   event leaf against the control and the scalar reference for new fixtures.
   Include rare branches that can change leaves which stayed equal in this
   audit. Check the normal entry points under `jit`, `vmap` and `scan` for
   production changes.
2. Use actual width eight with command buffers on and off. Keep empty,
   one-active-lane and mixed cases. Use alternating synchronized full-step
   samples for latency and throughput and separate native windows for
   launches, copies and reads. Quantify which unchanged outputs survive as
   selects or copies in optimized HLO and the native trace. For the production
   step, also record StableHLO size and conditional/select counts, cold
   compilation time and peak RSS. Disable the persistent cache for compilation
   measurements and stay within the documented memory budget.
   [Existing replay and GPU protocol](staged-step-optimization-targets.md#replay-and-acceptance)
