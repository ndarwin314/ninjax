# Event-history refactor handoff

**Goal** — Remove accumulated transition history from `BattleState` while
preserving observable behavior at every step. The hybrid design is the
migration path. Mechanic-local buffers are a building block, and their
commit boundaries can move outward as correctness and measurements permit.

Read [AGENTS.md](../AGENTS.md) first. Use the [elimination guide](event-history.md)
for design constraints and the [source index](event-history-sites.md) to
locate callers. Check the working tree before editing and preserve existing work.

## Destination and current state

The battle core holds everything needed to simulate mechanics. A pipeline
takes core and explicit keys and returns updated core, keys and ordered new
rows. An outer transition owner retains accumulated rows, commits accepted
output and supplies observation and replay. Keep the public step and
observation contracts working throughout migration.

| Step | State and next action |
| --- | --- |
| 1. Core snapshots | Implemented. `BattleState` has no event field. `BattleWithWriter.core()` returns its bare mechanics operand. Scheduler snapshots retain a cursor. Staged rollback uses six core snapshots. A raw core cannot emit. |
| 2. Local writers | Partial. Cotton Down, compact contact, residual HP, cures, Speed Boost and post-hit items use bounded rows. Several enclosing loops still carry accumulated history. |
| 3. Pipeline separation | Residual HP groups and the phase-list scan retain accumulated history outside their loops. Holder effects and phase-local faint checkpoints append to one group block. |
| 4. Batched commits | Combine ordered prefixes at the outer safe boundary. Repeat for hit reactions, continuation, switching and move execution. Measure each change independently. |
| 5. Internal readers | The scheduler queries the sparse index of stored MOVE announcements after its saved cursor. Public event views still read the full rows. |
| 6. Outer transition ownership | Public reset, step, and staged decision boundaries keep committed history in `EpisodeState.transition_events`. Scalar emitting phases commit local prefixes. The staged route and standalone callbacks carry explicit `BattleWithWriter` operands where they emit. |

## Residual HP group boundary

The static scheduler groups, traced group selector and phase-list scan
keep accumulated history outside their loops. A local writer captures
ordered HP changes, berry reactions and faint resolution. Faints still
resolve after every phase, before the next phase reads the core.
Binding and Salt Cure still run in holder order within a shared phase.

The fixed group capacities allow eight HP rows per ordinary phase,
sixteen for Leech Seed or Binding and Salt Cure, and seventeen for
faint checkpoint reactions. Capacity is capped at the destination size.
The group contains no switches, revivals, or MOVE announcements.

Set `NINJAX_PENDING_HP_GROUPS=0` to evaluate the historical controls.
In that mode, `NINJAX_BENCH_PENDING_FINISH=1` selects the 16-row phase
writer and the default control writes after each holder. Phase 6G pins
group buffering off.

## Residual ability, Leftovers and Moody boundaries

`NINJAX_PENDING_RESIDUAL_CALLBACKS=1` puts a two-row writer around
each ability pass and an eight-row writer around Leftovers. The ability
pass can emit a status cure, a Slow Start expiry or a Speed Boost for
each holder. Leftovers retains the reactive berry check even with a zero
healing fraction. Each loop commits once at its existing scheduler
boundary. Moody uses the same option for a four-row phase writer. It
preserves the raise-before-drop order and splits keys for both holders
regardless of eligibility. The option is independent of the HP-phase
control. Local staged-finish parity covered Shed Skin, Leftovers and
Moody together with the flag on and off, comparing the episode, key
and both observation event views.

## Damage and status boundaries

`NINJAX_BENCH_PENDING_ROUTES=1` keeps accumulated rows outside the
A7 damage and compact status routes, including their full-width bucket
fallbacks. The full-width optimized damage and status adapters can use
the same option. The route carries up to 16 new rows per lane. A lane
replays from the original input if the block omits rows that would fit
in history or if an accepted switch needs apparent destination metadata.
Local writes on rejected lanes do not change the destination.

The scalar hit loop retains its destination outside the loop, using a
local prefix sized to the destination so saturation needs no replay.
Damage also buffers hit-recipient and Illusion rows, early item and
drain effects, on-hit theft, secondary effects, and post-hit cleanup.
The status dispatcher has a conservative bounded writer. Forced switches
stay at their existing writer boundary. Shared stage scans keep ordered
Mirror Armor and opposing-drop responses, and status reactions preserve
their Speed order and key use.

The damaging aftermath commits after recoil, self stages, threshold
and berry reactions, Pickpocket, Magician, later item effects, and
self-KO. Failed-attempt cleanup buffers both holders' item checks.
Dispatch cleanup also separates lock expiry and Charge consumption,
and the called-move tail buffers Leppa after restoring the caller slot.

Local validation passed five eager callback comparisons, nine packed
route and stat-scan checks, and four compiled multi-hit checks. The
eager comparisons cover gated and saturated histories, both theft
abilities, received White Herb, Teatime, reflected secondaries and
staged rampage cleanup.

Historical host-split damage variants retain their compiled interfaces.
Full-width parity and performance measurement are required before
enabling the staged option by default.

## Switching and replacement

Forced-switch preparation buffers at most two prevention rows and
keeps selection and entry keys separate. `swap_out` computes the
incoming appearance on core and emits SWITCH on the live writer.
Departure and hazards use separate 16-row blocks. Departure commits
before the transferred entry effects, and hazards commit before the
survivor check. Passed Power Trick and revival party updates use core.

Surviving-entry callbacks commit a bounded prefix in their original
order. The replacement loop retains accumulated history outside the
loop and commits a destination-sized prefix after both holders. Its
switch-aware commit preserves both apparent slots and leaves stale
switch destinations untouched for all other event kinds. Condition
capture still runs after each holder. The low-memory switch fixtures in
`unit_tests/benchmarks/test_switch_callback_history.py` cover entry order,
replacement parity and switch metadata in packed and unpacked layouts.

## MOVE announcements

The event writer indexes stored MOVE rows by original row position,
source, actual slot and move ID. The scheduler checks that sparse index
after its saved cursor, with the existing used-move, Dancer, PP and
called-move predicates. Gated or saturated writes do not create entries.
Pending blocks that can emit MOVE must opt into tracking so their
accepted prefixes can be rebased on commit. Resizing a recorded history
retains only the index entries whose rows survive. Public event rows
and both observation views keep their existing layout.

## Outer transition ownership

`Battle.reset` and `Battle.step` return history-free battle cores.
The episode owns committed rows, which observation projects for both
players. Rejected decisions retain the prior transition, and accepted
decisions start a fresh writer. The scalar scheduler leaves history
outside the action loop and opens local writers for emitting phases.
It commits the action prefix before querying stored MOVE announcements.

Staged decision boundaries, replay, recovery and reporting use the
episode-owned writer. Staged mechanic executables carry a core and writer as a `BattleWithWriter`
pair. The compact route adapter passes the two operands separately. Rebuild flat inputs and compiled
stage artifacts for the new episode layout. Focused local checks covered
reset, preview, rejection, switching, Leppa revelation, saturated MOVE
writes, staged rollback, donation and replay projection. The saturation
and staged rejection checks also passed with packed 32-row history.

The writer split passed 67 focused local checks, including explicit
standalone switch operands, compiled core/writer routing under JIT and
vmap, packed damage and status recovery, and the eager Leppa regression.
Full-width compilation and throughput were not measured.

## Correctness gates

- Preserve keys and draw order, player symmetry, event context, hit results,
  damage and move history, faint queues and knowledge. Keep JIT, vmap and scan.
- Reject speculative rows **and** their overflow together. Preserve all stale
  padding and prior history on rejected decisions. Prove capacity or replay
  from original inputs and keys. Never commit a partial attempt twice.
- Capture apparent identity and HP at emission. When buffering SWITCH, commit both
  apparent slots and preserve stale destinations for other rows. Preserve announcement
  cursor, source, slot, move ID, Leppa, Dancer, disguise and full-queue behavior.

## Verification and reporting

Run from the repository root, serially within the 8 GB test budget.
The full scalar move-dispatch tests can exhaust memory on this host.
For local damage/status validation, use small compiled route fixtures and
exercise changed scalar callbacks directly with JIT disabled. Reserve
full-dispatch parity for a runner with sufficient memory.

```bash
.venv/bin/python -m pytest -q unit_tests/battle/test_core_separation.py
.venv/bin/python -m pytest -q --run-batched unit_tests/batched/test_pending_finish.py unit_tests/batched/test_residual_item_history_cleanup.py unit_tests/batched/test_core_rollback_scan.py
```

Add differential cases for mixed gates, both orders, empty, nearly full,
full and already-overflowed queues. Compare every leaf including keys, both
views and padding. Run the [batched suite](../unit_tests/README.md) at major
checkpoints. Rebuild flattened inputs after layout changes.

Record optimized HLO copies, selects, scatters, temporary bytes, peak RSS,
cache settings, setup, compilation/cache load, warmed execution and total time.
[Phase 6H](experiments/phase-six-h.md#stage-donation) found little benefit
from donation. Keep it opt-in. Full A7 exceeded the local compilation guard,
so its damage timings cover only first hit and finalization.

For an authorized GPU comparison follow the [runbook](runpod-test-preparation.md).
Use all 98,304 games, width 65,536, shared catalogue, A7-1024, R0, compact
status 16,384 and packed capacity 32 with recovery. Reuse unchanged stages.
Report parity, fallback frequency and whole-run throughput before adoption.
Update this handoff with the last verified boundary and remaining gaps.
