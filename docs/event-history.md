# Where battle code can stop carrying event history

See the [refactor handoff](event-refactor-handoff.md) for the migration sequence and first implementation task.

Start with **damage hit resolution and end-of-turn callbacks**. Keep one
owner of the accumulated transition rows outside each branch or loop.
Pass only the state needed for mechanics into a pure operation. Let a
writer return ordered new rows, then append the accepted rows once.
Keep the existing writer on paths whose ordering, capacity or switch
metadata cannot yet be reproduced.

The [function and line index](event-history-sites.md) locates individual
branches, loops, writers and tree operations. This guide groups those sites
by the change they need. It covers the battle engine and the staged benchmark
path. The refactor preserves observable mechanics and event order.

## Evidence and priority

The [Phase 6H audit](experiments/phase-six-h.md#stage-attribution) measured these
packed-row selection times in two dense Phase 6G control iterations on an
RTX 4090. They predate the later cleanup. A fusion may also do other work.
The times identify stages to investigate and cannot be summed as expected
savings. At width 65,536 and capacity 32, packed rows occupy 48 MiB and
the three companion arrays another 24 MiB. Count and overflow are separate.

| Order | Stage and historical packed-row select time | First change to evaluate |
| --- | --- | --- |
| 1 | Damage, 140.91 ms | Isolate per-hit reactions, then remove history from continuation gather, scatter and lane selection. |
| 2 | Finish, 87.34 ms | Move commits out of holder loops one phase at a time. Start with self-contained item and ability callbacks. |
| 3 | Dispatch other, 46.58 ms and prepare, 42.61 ms | Keep switch records at the boundary. Isolate entry, exit and replacement callbacks. |
| 4 | Finalize hit, 39.84 ms and attempt route, 31.49 ms | Profile the current core rollback path before revisiting historical snapshot costs. Reduce nested move-use and accuracy branches. |
| 5 | Finalize move, 18.08 ms, retire action, 16.77 ms and setup, 7.88 ms | Separate post-move reactions and replace the announcement scan only after stored-row parity. |
| 6 | Status, zero at full width | Inspect the compact width separately. A 16,384-lane status route still showed 7.05 ms. |

Local donation removed one packed copy from gated finish and none from
the first-hit damage probe. Full A7 compilation exceeded the CPU memory
guard. See the [probe boundaries and results](experiments/phase-six-h.md#stage-donation).
Source inspection alone cannot assign any particular GPU copy to a helper.

## What can leave the state

* **Core only.** Use `BattleState.core()` or `EpisodeState.core()` for
  calculations, metadata and rollback snapshots. Restore the original writer
  after a pure branch. Never call a writer on a core with `events=None`.
  Preserve event context, hit results, damage and move history, knowledge,
  faint queues, active identities and keys. Mechanics read those independently.
* **Local rows.** For append-only operations, attach a bounded writer to
  core, capture fields at emission, select the accepted prefix and commit
  once. A gate must suppress both rows and overflow on rejected lanes.
  Resolve nested callbacks before claiming a bound. A local overflow needs
  a proven impossible condition or deterministic replay from the original
  state and key. A full destination still sets sticky overflow.
* **Keep outside.** A pure stage can return changed leaves while its caller
  retains history. Simply forwarding unchanged leaves through a compiled
  interface may still create copies. Inspect actual output buffers. A
  Python reference to state alone does not establish a device copy.

## Required boundaries

| Location | Minimal information and constraint |
| --- | --- |
| [Scheduler](../ninjax/battle/scheduler.py) `_action_snapshot`, `_complete_queued_action` | The snapshot retains core and the event cursor. Completion queries the writer’s sparse index of stored MOVE rows by cursor, source, actual slot and move ID. Gated writes and writes beyond capacity never enter the index. PP, used-move, called-move, Dancer, disguise and copied-slot checks remain in the scheduler. |
| [Observation](../ninjax/observations.py) `observe`, `_event_view` | Retain stored transition rows through projection for both players. Preserve apparent identities, switch destinations, hidden absolute HP, fractions and overflow. `_observe_core` already receives core. |
| [Environment](../ninjax/battle/environment.py) preview, `_advance_accepted_actions`, `_step_battle_action` and [staged prepare](../tools/staged/staged_prepare_gate_candidate.py) `_clear_events` | Clear once on accepted decisions. Preserve the prior transition exactly on rejection. A mixed batch may need a final select. A fresh empty writer cannot replace rejected history. |
| [Event storage](../ninjax/records/events.py) `gate_events`, `_append_event`, `_append_boost_changes` and [pending](../ninjax/records/pending.py) `commit_pending` | Keep the destination, capacity, cursor, gate, overflow and untouched padding at commit. Boost changes already use ranked writes. The pending helper preserves apparent switch destinations unless called with switch support, which writes that column only for accepted SWITCH rows. |
| [Switching](../ninjax/battle/switching.py) and [scheduler](../ninjax/battle/scheduler.py) replacement | The replacement loop uses a switch-aware commit that writes both apparent slots for SWITCH rows. Direct switches still write to their caller’s writer. Capture identity before each relevant mutation. |
| [Multi-hit](../ninjax/moves/multi_hit.py) and [staged damage](../tools/phase_six_damage.py) | Local overflow controls replay. Preserve the original key, pre-attempt state and writer for fallback. Never append the speculative prefix and replay it again. |

## Damage, status and move execution

Paths in this section are relative to the [move engine](../ninjax/moves).
The change applies to the enclosing branch or loop, including callees
that receive the state implicitly.

| File and functions | Where history can leave |
| --- | --- |
| `routing.py` · `move_hits`, `_move_hits`, `_resolve_and_hit`, `_prepare_normal_hit`, accuracy and Magic Bounce helpers | Use core for target, immunity, gate, accuracy and routing decisions. Separate announcements, failed attempts, reflected effects, type changes and damage/status writers. Keep branch-specific keys and acceptance. |
| `execution.py` · `move_used`, `_prepare_move_use`, `_prepare_explosion`, `dispatch_selected_move`, `_execute_selected_or_called_move`, `_finish_called_move` | Separate bank installation, caller restoration, continuation and charge metadata. Bound PP, failure, charge, explosion, Sleep Talk, Dancer and called-move events independently. Leppa still needs a writer during cleanup. |
| `multi_hit.py` · hit attempts and continuation loop | The scalar hit loop retains its destination outside the loop and uses a local prefix sized to the destination. The smaller diagnostic block can replay overflow. A7 owns the writer around the whole compact route when enabled. |
| `hit_resolution.py` · `resolve_damaging_hit`, `_damage_substitute`, `_early_item_effects` | The hit-recipient branch and Illusion reveal share a five-row block. Commit before contact, status and other later hit reactions. Damage arithmetic and hit results remain independent of event history. |
| `effects.py` · `after_every_hit`, `after_damage`, `_apply_secondary_slot`, `secondary_effects` | The staged damage route keeps the accumulated history outside secondary and reaction callbacks. Scalar secondary effects carry a bounded prefix through the ordered slot loop. Post-hit cleanup keeps Jaw Lock on core and buffers Clear Smog or spin effects. Cotton Down and contact use their own bounded writers. |
| `finalization.py` · `finish_damaging_move`, `finish_attempt`, `after_move`, `after_move_finished` | The damaging aftermath uses one bounded prefix across recoil, self stages, target threshold and berry reactions, both ability theft callbacks, post-move effects and self-KO. Failed attempts buffer Stockpile reversal, recoil and the two item updates. Dispatch cleanup retains the destination across lock expiry and Charge consumption. |
| `status.py` · `do_status_move`, `_status_move_effects`, `_special_status`, `_generic_status_move`, `direct_status_move` | Scalar and staged dispatchers operate on local rows. Forced switching stays outside the status dispatcher. Rest and HP-cost boosts discard speculative rows and overflow on failure. Pain Split keeps both HP assignments ahead of either Sitrus reaction in one eight-row block. Substitute keeps its HP cost and berry reactions before the creation row in a five-row block. |
| `delayed.py` · `resolve_delayed_attacks`, `_advance_one`, `_resolve_due`, `_apply_hit` | Carry timers and source metadata separately. Emit only due impacts and their reactions, preserving side order and source attribution. |
| `locked.py`, `heal_bell.py`, `theft.py` | Clear or advance lock metadata on core. Rampage confusion still needs a writer. Collect Heal Bell cures in six-slot order and retain its failure path. Keep item transfer and ability hooks ordered. |
| `catalogue.py`, `properties.py`, `protection.py`, `support.py`, model and calculation helpers | Pass the actual move, field, slot and scalar inputs for pure lookups. A move-bank tree map alone does not select battle history. Check callers before changing these helpers. |

## Turn scheduling, switching and finish

These are the [battle modules](../ninjax/battle). Distinguish the live
writer crossing a phase boundary from unnecessary copies inside the phase.

| File and functions | Where history can leave |
| --- | --- |
| `environment.py`, `ordering.py`, `types.py` | Preview checks, legal masks, action validation, ordering and decision metadata need core or smaller inputs. Keep the accepted reset and public result separate. Some paths already call `core()`. |
| `scheduler.py` · `_queue_actions`, `_resolve_teras`, `_tera_player`, `_weather_form_update` and `terastallization.py` | Keep sorting, choice and transformation predicates on core. Collect Custap, Tera, form, ability and condition changes in actual player order. The second player must see the first player's new state. |
| `scheduler.py` · `_prepare_queued_action`, `_execute_queued_action`, `_resolve_queued_action`, `_complete_queued_action`, `advance_turn` | Carry core and a separate writer through queued actions. Preserve Tera, instructed actions, Dancer and move-announcement boundaries. Move pivot, revival, cursor and mask bookkeeping off history. |
| `actions.py`, `interruptions.py` · `step_action`, `_move_before_checkpoint`, `before_move` | Branch on selected, continued, charge, recharge and interruption flags with core. Return only accepted failure, confusion self-hit, attraction, HP and status rows. Preserve each key draw. |
| `switching.py` · `prepare_forced_switch`, `execute_forced_switch`, `reset_switch_effects`, `swap_out`, `swap_is_alive` and scheduler `replace_player`, `replace_active` | Forced-switch preparation has a two-row prevention writer. Switch appearance and passed Power Trick use core state. The live SWITCH row precedes bounded departure and hazard blocks, and hazards commit before the surviving-entry check. Revival updates its party slot on core. The surviving-entry callbacks use a bounded block. The replacement loop carries a fresh destination-sized prefix and commits it once, retaining the original per-holder condition capture. |
| `scheduler.py` · `_finish_turn` and `field.py` · `step_field`, `_late_residuals`, `_perish_residual` | Keep speed order, duration ticks and phase gates off history. Accumulate within each phase, preserving delayed impacts, side updates, HP groups, status, perish, item and faint checkpoints. |
| `residuals.py` · `_run_two_holder_hp_phase`, `_run_binding_and_salt_hp_phase`, `_run_hp_phase`, `run_hp_residuals`, static and dynamic group loops | The scheduled groups and phase-list scan retain the destination outside their loops and commit one ordered local block. Faint resolution still runs after each phase and appends its rows to the same block. Set `NINJAX_PENDING_HP_GROUPS=0` to replay the older holder or phase commit controls. |
| `residuals.py` · `leftovers`, `residual_abilities` | With `NINJAX_PENDING_RESIDUAL_CALLBACKS=1`, the holder loops commit once per callback. Leftovers uses eight rows including reactive Sitrus and Cheek Pouch. The ability callback uses two rows for cure, Slow Start expiry or Speed Boost. |
| `residuals.py` · `step_moody` | With `NINJAX_PENDING_RESIDUAL_CALLBACKS=1`, commit up to four rows after both holders. Keep the raise before the drop and consume keys even for inactive holders. |
| `residuals.py` · `step_side_conditions`, `residual_orbs` | Separate timer updates and holder order from orb events. Account for reactions triggered by orb status before choosing a bound. |
| `rollback.py` · `snapshot`, `choose_core`, `finalize_hit` | Already isolates core selection and a one-row Fling block. Preserve the gate before each speculative write. A later core rollback cannot undo an append. |

## Shared callbacks and event storage

These [side helpers](../ninjax/side) run from multiple stages. Changing one
can reduce work in several callers. Count its cost once per actual invocation.

| Location | Where history can leave |
| --- | --- |
| `hp_effects.py` · `take_damage_percent`, `_commit_indirect_hp_change`, `_apply_attack_hp_change` and `faint_effects.py` · `commit_hp_change`, `record_faint` | Compute amounts, guards and HP deltas on core. Bundle HP, berry, healing and faint rows only after accounting for nested triggers. Preserve source, cause and slot at the point of damage. |
| `faint_effects.py` · `resolve_faints`, `_resolve_next_faint`, `_resolve_faint` | Carry the actual faint queue and outcome data. Separate event output for retaliation, Soul-Heart, Destiny Bond and KO boosts. Preserve the second faint's dependence on the first. |
| `item_effects.py` · `update_items`, `custap_priorities`, `run_berry_abilities` | Carry active item, order, priority, RNG and core through two-holder loops. Capture activation, consumption, Harvest, Cud Chew and recovery rows per holder. Respect suppression and the updated item state. |
| `item_effects.py` · `status_berry`, `white_herb`, `leppa_berry`, `apply_eaten_berry`, `apply_flung_item`, removal, assignment, swap, steal and recycle | Branch on core eligibility. Emit assignment, reveal, cures, PP and stat changes in order. Recheck downstream ability and HP hooks. `after_hit` already isolates Weakness Policy and Absorb Bulb in three rows. |
| `stat_effects.py` · `stat_changes`, `_apply_stat_change`, `_valid_stage` and `updates.py` · boost setters | The stat scan retains the destination outside its carry. Self-stage entries can emit one row each; an opposing entry can emit up to three including reflection and the drop response. The scan preserves sequential stage values and reactions. |
| `stat_healing.py`, `status_effects.py` · `_after_status`, `_status_reaction_step` | Separate healing amounts, costs and status predicates from Belly Drum, Stockpile, Swallow, Strength Sap, cure and status writes. Keep Synchronize and Poison Puppeteer reaction order and tie-breaking keys. |
| `residual_conditions.py` · `tick_syrup_bomb`, `tick_yawn` and [restrictions](../ninjax/restrictions.py) · `tick_hit_restrictions` | Tick durations on core. Isolate the ordered stat drops, sleep and post-Heal Block HP/item checks. Keep restriction application events at the accepted move boundary. |
| [Ability effects](../ninjax/ability_effects.py) · `update_ability_cures`, `start_ability`, `install_ability`, `swap_abilities`, `resume_ability`, `refresh_trace_player`, suppression and ability moves | Use core for ability lookup, eligibility and mutation. Bound cure, reveal, install and start hooks separately. Compact contact already uses blocks of 1, 2, 2, 8 and 8 rows. Both Wandering Spirit installs precede either start. |
| `form_effects.py`, `property_effects.py`, `illusion.py` | Separate form, ability, type and copied-property calculations. Capture public identity and reveal rows before changing the identity used to render them. |
| `field_conditions.py`, `electric_charge.py`, `infatuation.py`, `trapping.py`, `updates.py` | Pass only changed condition, charge, target, volatile or slot data through pure branches. Attach output rows to their enclosing move or field block. Preserve failure and release events. |
| `state.py`, `queries.py`, [knowledge](../ninjax/knowledge.py), ability and item rules | Prefer core or individual fields for queries, public knowledge and team updates. Target the enclosing state selection. A helper reading a single field may already compile without history. |
| [Condition capture](../ninjax/records/events.py) · `condition_values`, `capture_conditions_from_values`, `_record_condition` | Save only old condition values. The current scan carries the destination through candidate rows. Rank changed rows in existing order and append together. Compare the [grouped prototype](../tools/staged/staged_condition_event_candidate.py) against gates, apparent slots, padding and saturation. |

## Compiled stage boundaries

Changes to the scalar engine do not automatically remove the same traffic
from the benchmark. Inspect the active stage adapter and its fallback.

| Location | Where history can leave |
| --- | --- |
| [Staged step](../tools/benchmark_staged_step.py) · `validate`, `prepare`, `setup_action`, `attempt`, `select_move`, `route_hit` | Keep unchanged history outside validation, context and metadata. Setup already uses core metadata. Keep one gated live writer for accepted work. Generated helpers inherit the scalar code's boundaries. |
| [Staged step](../tools/benchmark_staged_step.py) · `_choose_pair`, `_select_hit_history`, `finalize_hit`, `finalize_move`, `retire_action` | Historical variants still select full snapshots. The core path bypasses many of these. Review the active flags before counting them. Reattach exactly one live writer on rejection and preserve the action cursor. |
| [Damage runner](../tools/phase_six_runner.py) · `device_continuation` | With `NINJAX_BENCH_PENDING_ROUTES=1`, A7 and A7-narrow carry at most 16 local rows through the first hit, continuation gather/scatter, finalization and bucket fallback. Historical host-split variants still carry history across their compiled interfaces. |
| [Compact routes](../tools/staged/staged_route_experiments.py) · `compact_status`, `_gated_compact` | The same option isolates history for compact and full-width status and for full-width damage. The original writer stays at full width while eligible lanes gather and scatter local rows. |
| [Pending route](../tools/staged/staged_pending_events.py) | Append the accepted prefix by original lane. If a local overflow can hide rows the destination would retain, or a storable switch row needs apparent destination metadata, replay only those lanes from original keys and history. |
| [Setup](../tools/staged/staged_setup_mask_candidate.py), [route forwarding](../tools/staged/staged_route_commit.py), [compact adapters](../tools/staged/staged_compact_candidates.py) | Distinguish unchanged leaves already restored by the adapter from materialized outputs. Avoid duplicating history in the retained prefix and live arguments. Verify ownership before donation. |
| [Rare gates](../tools/staged/staged_rare_gates.py), [forced switch](../tools/staged/staged_forced_switch_gate_candidate.py), [finish](../tools/staged/staged_field_gate_candidate.py) | Batch predicates need counts, masks and timers. Route unchanged history around idle, recharge, no-switch, no-due and no-field arms where those arms really emit nothing. Keep the scheduler tail on every required path. |
| [Rollout](../tools/event_rollout.py), [shared rollout](../tools/event_rollout_common.py) and [donation](../tools/staged/staged_event_donation.py) | Do not move old rows through policy-only selection. Preserve validation, refill, diagnostics and replay inputs while they are live. Private payload copies protect caller ownership. Donation alone cannot eliminate nested selects. |

## How to verify a removal

1. Trace both sides of the branch and every nested writer. Prove a maximum
   row count or retain exact replay. Keep switch destinations on the normal
   writer. Preserve PRNG consumption and per-player order.
2. Compare every leaf against the original with empty, near-full, full,
   stale and already-overflowed queues, disabled gates, mixed lanes, both
   player orders and inactive lanes. Include public views, rejected actions,
   faint chains, called moves and partial compact batches.
3. Check JIT, vmap and scan. Inspect optimized HLO at the actual widths
   for packed and companion copies, selects, scatters, aliases and temporary
   bytes. Separate setup, compile/cache load, warmup and steady timings.
4. Before adoption, use matched full 98,304-game runs at width 65,536,
   reuse unchanged stages and measure dynamic copy traffic, execution,
   memory and replay frequency. Keep the historical controls reproducible.

See [existing regression coverage](../unit_tests/batched), the
[observation contract](components/observations.md) and the
[Runpod procedure](runpod-test-preparation.md).
