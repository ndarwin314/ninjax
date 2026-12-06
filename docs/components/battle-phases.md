# Switching and residual phases

`ninjax.battle.switching` owns switch requests and switch execution.
`ninjax.battle.residuals` owns end-of-turn effects. Both depend on concrete `side`
submodules rather than the move dispatcher or the environment.

| Owner | Public entry points |
| --- | --- |
| `switching` | `ForcedSwitchRequest`, `prepare_forced_switch`, `execute_forced_switch`, `force_switch_target`, `swap_out`, `swap_is_alive` |
| `residuals` | `end_turn_damage`, `step_side_conditions`, `step_moody`, `bad_dreams`, `residual_abilities`, `leftovers`, `residual_orbs` |

Switch preparation resolves represented prevention and samples a legal slot.
Only successful preparation advances the key for selection and entry effects.
Commitment performs departure, resets, entry hazards and surviving entry hooks.
The request is an action-local PyTree; it is not stored in battle state. The
move dispatcher still commits a forced switch before the next actor proceeds.

After move and switch actions, `battle.actions` resolves pending faints and
runs the represented ability cures. Move and entry item updates run first,
so an eligible berry or Mental Herb can consume before an ability cures the
same condition. Cure checks read the holder's effective ability after the move.
Instruct and Dancer share the scheduler's immediate-action path. An external
dance binds the actor's party slot, runs move execution without PP payment,
and returns to the original action queue. Source-linked infatuation clears
when the source leaves the active position or faints.

The scheduler resolves Custap Berry at queue construction. Fractional
priority breaks ties within the integer priority bracket before Speed.
Ordering reads the Speed effects of any item consumption, including Unburden.
The queue retains that order while the turn pauses for a replacement.

`battle.field.step_field` resolves Future Sight and Doom Desire early in the
residual phase, using the current occupant and the original caster's party
slot. Later phases cover side-condition updates, status cures, weather,
terrain and status HP effects,
Leftovers, Moody, Speed Boost, Harvest, Cud Chew, status orbs, item updates, Perish Song, timer
updates and deferred faint resolution. The remaining residual-order checks are
tracked in [Tasks](../tasks.md).

The scheduler selects HP groups with concrete phase bounds. An ordinary phase
updates both holders in Speed order before resolving faints. The grouped
binding and Salt Cure phase applies both effects to each holder before
advancing to the next holder. Traced group inputs support selecting different
groups across batch lanes.

The residual module does not import switching, ability/item facades, move
execution or the environment. Switching uses the shared Frisk ability handler;
ability handlers may re-export residual functions, so dependencies must continue
to point toward the residual module rather than back from it.

Repository callers use direct imports:

```python
from ninjax.battle.switching import prepare_forced_switch, execute_forced_switch
from ninjax.battle.residuals import end_turn_damage, residual_abilities
```

The obsolete `game_logic.py` and `held_effects.py` compatibility files have been
removed, along with residual re-exports from `ability_effects`.
`moves.finalization.after_move` owns the Life Orb/Throat Spray move-completion hook. Profiling
components import switching from its owner after configuring benchmark cache
policy; historical benchmark logs keep their original source locations.
