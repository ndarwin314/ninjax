# Shared move catalogue audit

The shared catalogue is an opt-in representation. The default remains a
complete move bank. The implementation converts live and saved moves together
so that copies and temporary installations never need a reverse lookup on
device. A saved-only variant is still a possible experiment.

## Using the implementation

Build once outside JIT, after preparing all custom definitions. This example
uses two team pairs that will share one compiled runner.

```python
from ninjax.battle.environment import Battle
from ninjax.teams.catalogue_state import compact_team, compact_battle, expand_battle
from ninjax.teams.move_catalogue import build_catalogue

catalogue = build_catalogue(first.moves, second.moves)
env = Battle(compact_team(first, catalogue))
replacement = compact_team(second, catalogue)
episode, timestep = env.reset(key)
full_state = expand_battle(episode.battle)
```

For a single existing battle or batch, use `compact_battle(battle)` to
include all historical definitions. For multiple snapshots, collect
`move_records(battle)` from each and pass the flattened sequence to
`build_catalogue(*records)` before converting with that same object.
The converter expects the active packed codec. Use the Phase 6C legacy
converter first for captures recorded with different storage flags.

[MoveSlots](../../ninjax/moves/catalogue.py) has four array leaves. Its
catalogue is fingerprinted static PyTree metadata containing read-only
host arrays. Tracing captures the requested columns as constants. This
keeps the table out of mapped axes, loop carries and refill copies, but
separate executables can embed their own constants. Reuse one instance
across resets, lane replacements and a compiled session. Do not mix raw
row indices from independent builds. The fingerprint covers schema version,
column data and row mappings. Existing mechanics still receive resolved
Move values. Use `active_move_slots` when copying stored records and
`active_move_field` when only one column is needed.

The Phase 6A runner and Phase 6C replay accept
`NINJAX_SHARED_MOVE_CATALOGUE=1` and record the fingerprint. Capture
legacy inputs with the flag unset. Set it only for the candidate replay or
performance process. Keep compact routing matched across comparisons.
The [bank adapter](../../tools/event_team_bank.py) converts unique templates
before gathering any lanes. The [replay adapter](../../tools/phase_six_c_replay.py)
builds one table across captures. The [semantic comparator](../../tools/phase_six_c_parity.py)
expands rows and history before comparison. The [GPU comparison](gpu-baselines.md#phase-6c-and-catalogue-comparison)
passed sampled parity and measured 16,001 vs 11,504 complete A7 decisions/s
with and without catalogue on the same 4090. Sampled GPU memory fell from
17.05 to 2.87 GiB. Exact live allocation and compiler constant duplication
still need profiling.

## Measurements and scope

For the Phase 6C inputs (128 lanes at each of batches 0, 80 and 250),
expanding the catalogue representation preserved every compared input leaf
across all 384 lanes. With packed 32-event storage, the compact BattleState
array leaves totalled 6,311 bytes per lane. This excludes the shared table.
All three captures together needed 689 rows, including the two historical
and empty sentinels and two crowned variants. A CPU public step on lane zero
of each capture matched the full CPU representation exactly. Compared with
the recorded GPU outputs, the only discrepancy was the observed HP fraction
(maximum absolute difference 5.96e-8). This sample does not establish
full GPU trajectory parity.

A local CPU check projected all 685 names in [moves.json](../../ninjax/data/moves.json)
through [make_move](../../ninjax/teams/construction.py). All numeric IDs were unique,
ranging from 1 to 919 with holes. All projected IDs matched the source, 643
were implemented and 42 were unsupported. All had the same shapes and dtypes.
A throwaway lookup check stacked these rows plus `make_move('')`, reversed
the row indices, and gathered two batches of 343 with `jit`, `lax.scan` and
`vmap(in_axes=(None, 0))`. All 58 leaves matched the original rows byte for
byte. This checks lookup feasibility on CPU. It does not exercise a battle,
measure GPU speed or demonstrate end-to-end parity.

### Storage accounting

The default schema has 172 scalar elements across 58 leaves. A live record
uses 610 bytes (26 booleans and 146 four-byte values). The default saved
codec widens all elements to four bytes, or 688 bytes per record. Both
sizes were checked on the projected Iron Head record. The eight stat arrays
hold 112 elements, hence the 336-byte saving per live record with compact
stats. Byte packing alone saves only 78 bytes per saved record.

| Phase 6C layout | 48 live slots | 11 snapshots | Total move bytes per lane |
| --- | ---: | ---: | ---: |
| Control or routing | 29,280 | 7,568 | 36,848 |
| Compact stats | 13,152 | 7,568 | 20,720 |
| Compact saved | 29,280 | 6,710 | 35,990 |
| Both storage changes | 13,152 | 3,014 | 16,166 |
| Proposed four-field records | 624 | 143 | 767 |

The proposal assumes three int32s (row, current PP, max PP) and one bool
(disabled) in separate arrays with sentinel rows encoding validity. It
excludes alignment, additional overrides, the shared table and resolved
temporaries. The projected 686-row full table costs 418,460 logical bytes
before extra variants. Replicating that table per lane would defeat the design.

Using the approximately 42,400-byte control damage output per lane as a
proxy, the 36,848 bytes of moves account for 86.9%. Substituting the proposed
records gives approximately 6,319 bytes per lane, or 98.7 MiB at width
16,384 versus 662.5 MiB. These are logical array sizes, not peak VRAM or
predicted throughput. Saved records alone account for 7,568 bytes per lane.
Moving just those to references would save about 116 MiB at this width.

## Field inventory

[Move and MoveSecondaries](../../ninjax/moves/model.py) define 49 top-level
fields, one of which contains ten leaves. Every leaf is listed once below.
The classification describes production writes. Arbitrary fixture or API
records must also round-trip. Native defaults may be in the catalogue even
when the selected value is later changed.

| Lifetime or responsibility | Fields | Handling |
| --- | --- | --- |
| Persistent slot | `current_pp`, `max_pp`, `disabled` | Preserve each independently. Disable and Encore restrictions also have separate volatile state. |
| Row identity | `identifier` | Expose the public move ID from the selected row. Change the row on replacement. |
| Definition and support | `implemented`, `native_pp`, `power_rule`, `effectiveness_rule`, `damage_rule`, `hp_cost` | Include builder rules and support status. Crowned forms need their own native PP. |
| Checks and hit policy | `accuracy`, `crit_stage`, `hit_rule`, `per_hit_accuracy`, `escalating_power`, `always_crit`, `ignore_defensive`, `always_hit`, `protectable` | Store native parameters. Derived checks remain in mechanics. |
| Targeting and eligibility | `pressure_target`, `encore_eligible`, `sleep_talk_eligible` | Gather only requested columns for masks. |
| Definition effects | `recoil_percent`, `drain_fraction`, `self_ko`, `perish_effect`, `switch_out`, `primary_confusion`, `status_effect`, `weather_effect`, `terrain_effect`, `hazard_effect`, `boost_stat`, `self_chance` | Shared values, including padded stat indices. |
| Resolved category | `move_type`, `offensive_stat`, `defensive_stat`, `move_flags` | Resolve category, contact, caller flags, ability bypass and per-hit changes in the original order. |
| Resolved properties | `type`, `priority`, `base_power`, `target_self`, `type_power_boost` | Apply form, ability, terrain, weather, Curse, Rollout and hit-specific rules locally. |
| Resolved effects | `boost_stages`, `self_stat`, `self_stages`, `healing_fraction`, `flung_item` | Preserve sunny Growth, Stellar Tera Blast, Present's roll and the item at Fling preparation. |
| Shared secondary effects | `secondaries.mode`, `secondaries.stats`, `secondaries.stages`, `secondaries.user_stats`, `secondaries.user_stages`, `secondaries.confusion`, `secondaries.restriction` | Preserve three effect slots and seven stat changes per effect, including padding and sampling order. |
| Resolved secondary effects | `secondaries.probabilities`, `secondaries.status`, `secondaries.flinch` | Fling patches the first effect. Crowned form conversion also changes stored probabilities. |

Scalar columns have trailing shape (1,), primary stat arrays (7,), secondary
vectors (3,) and secondary stat arrays (3, 7). Keep the existing dtype mode
and floating-point bits. Computed properties such as powder and healing
remain derived. See [properties](../../ninjax/moves/properties.py),
[routing](../../ninjax/moves/routing.py), [hit resolution](../../ninjax/moves/hit_resolution.py)
and [multi-hit](../../ninjax/moves/multi_hit.py).

## Why a private row key is required

[Crowned form conversion](../../ninjax/side/form_effects.py) patches Iron Head
(442) to 781 or 782, sets power to 100, current/max PP to 8, native PP to 5
and zeros the secondary probabilities. I compared the resulting fields with
fresh builder rows. Both conversions retain flags 1 and first-slot flinch
true. Fresh Behemoth Blade has flags 2360321 and Behemoth Bash 2359297,
both with flinch false. Even though the flinch probability is zero, a fresh
row fails exact field parity and flags can affect mechanics. Keep two derived
rows for canonical Iron Head. Review any mechanic correction independently.
For custom Iron Head records, derive the corresponding variants at build time
or keep the legacy path. Switch by source row, preserving the public ID.

Build deterministically from `make_move`, including rule overlays. Reserve a
distinct all-zero snapshot row for untouched history. An empty team slot
from `make_move('')` has nonzero defaults. Known unsupported moves retain
their IDs and metadata. Never gather with a negative sentinel, silently
clip unknown IDs or assume sparse IDs are dense indices. Keep synthetic
[Struggle](../../ninjax/moves/routing.py) and [delayed attacks](../../ninjax/moves/delayed.py)
as local constructors. They do not need ordinary team slots.

For imports, compare all immutable fields, including dtypes and padding,
against the proposed row. Intern distinct noncanonical definitions once
per fixed workload, or explicitly use legacy storage for those inputs.
Freeze row order before compilation and refill. Include a schema version,
dtype mode and table content hash with banks, captures and checkpoints.
Never reinterpret an old row number under a new table. Keep the Metronome
candidate order sorted by the existing numeric IDs and eligibility.

## Save and restore boundaries

| Record | Current semantics to preserve |
| --- | --- |
| Live slots (2, 6, 4) | PP use, Pressure, Leppa Berry and switch healing update the correct owner. Preserve separate used-move IDs. |
| Original slots (2, 4) | Mimic and Transform preserve the first original per copied slot, including used IDs. Restore only copied slots. Keep PP spent elsewhere. Sketch persists. Transform caps base PP at five and clears disabled. |
| Last attempted move (1) | Snapshot the selected or installed record after Pressure and before dispatch at the existing call site. Preserve the readiness fallback and event ID −1 clear. Dancer and Copycat must see the historical record even after a switch or slot rewrite. |
| Called continuations (2) | Save the called candidate for a bound charge or lock, independent of the caller slot. Retain continuation slot, caller identity, implementation status, post-Pressure PP, Leppa changes and announcement rules. |

Use value snapshots of the four fields, never pointers back to mutable
party positions. [Execution](../../ninjax/moves/execution.py) remembers the
slot before resolving ordinary per-action overrides. The audit found no
need to serialize an entire resolved hit for that path. Preserve the
caller if its temporary installation is unchanged, and retain a replacement
made during dispatch. Preserve Sleep Talk and Instruct selection, and
[Dancer's temporary installation](../../ninjax/battle/scheduler.py).
[Property effects](../../ninjax/side/property_effects.py) owns copy and restore.

## Original migration plan and remaining acceptance gates

This is historical design context. The implementation above uses static
catalogue metadata and converts live and saved slots together. The sampled
GPU comparison and matched rollouts are complete. A saved-only catalogue,
exhaustive rare-mechanic coverage and kernel-level attribution remain open.

1. Add a host builder and typed lookup helpers beside the move model.
   Keep the full Move API for standalone mechanics. Pass the immutable
   array tree as an unbatched argument into stage builders, close over it
   inside scan, and keep it outside BattleState, lane selection, rollback,
   donation and refill. Do not mark JAX arrays as static Python arguments.
   Test every row, all-zero history, custom rows, ID holes and both stat modes.
2. Introduce a fixed-shape slot tree and legacy converters. First replace
   saved buffers in [state](../../ninjax/side/state.py), copy/restore, execution
   and scheduler. Carry the row key from selection and installation, never
   search the table by comparing 58 leaves on device. For a saved-only
   experiment with legacy live moves, maintain parallel live keys through
   all writes or restrict to verified canonical inputs and explicit variants.
   Account for those extra keys in the measurement.
3. Replace team storage in Pokémon, construction and the bank loader.
   Adapt active_move_field, active_moves, direct team reads, combat_active
   in [environment](../../ninjax/battle/environment.py), legality, scheduler,
   form changes, switching, item effects and [observations](../../ninjax/observations.py).
   Preserve masked public IDs. Gather one column for bank queries, resolve
   one selected move for dispatch and avoid expanding all 48 moves. Migrate
   whole-tree slot updates and ensure both branches of every cond agree.
4. Extend [Phase 6C canonicalization](../../tools/phase_six_c_parity.py) to
   expand live and saved records before exact comparison. Add focused cases
   for repeated Transform/Mimic, Sketch, crowned forms, Dancer, Copycat,
   Metronome, Pressure plus Leppa, bound releases, empty history, unsupported
   and custom moves. Start with test_property_overrides, test_called_moves,
   test_dancer, test_pressure, test_leppa_berry and test_phase_six_c_semantic.
   Check jit, vmap and scan, then compare captured batches 0, 80 and 250,
   events, observations, acceptance, masks and PRNG state. Require matching
   full trajectories. Sampled lanes alone cannot certify rare mechanics.
5. Benchmark routing-only control, saved references and full references
   with matched A0/A7, width 16,384, steady and complete windows, persistent
   cache and shared runner. Record setup, compilation/cache loading, warm
   wall time, refill, accepted decisions/s, peak VRAM, host RSS and stage
   memory. Inspect gather kernels and HLO for accidental table replication
   or full-bank materialization. Try a wider batch only after parity and
   measured memory headroom. Retain narrow hot columns locally only if
   profiling shows a benefit.
