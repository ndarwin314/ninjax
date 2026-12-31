# Structured observations and transition events

`TimeStep.observation` is an immutable `Observation` PyTree. Leaves retain integer,
boolean, or floating-point types. Each leaf starts with the observer axis `(2,)`;
`vmap` over battles adds an outer batch axis. Side axes are always self, opponent.

- `team`: arrays `(2, 2, 6, ...)` for species, form, types, HP, status, stats,
  nature, ability, item, move IDs, PP, disabled flags, and participation.
  `species_known`, `hp_known`, `ability_known`, `item_known`, `sheet_known`, and `moves_known` mark visibility.
  Own information is available in full. Hidden opponents reveal species, HP,
  form, status, types, and used moves through the existing reveal tracking. Form
  follows species visibility; zero means no represented special form. Species
  preview reveals all species; open sheets additionally reveal ability, item,
  nature, and moves. Opponent exact HP, stats, PP, and participation are zeroed.
- `active`: active team slots `(2, 2)`, normal stages `(2, 2, 6)`, accuracy/evasion
  stages `(2, 2, 2)`, Flash Fire flags, Perish Song counters and confusion
  flags and Substitute presence `(2, 2)`. Confusion duration and remaining
  Substitute HP are hidden from observations. Charging move IDs and recharge
  flags are public `(2, 2)` leaves; their lifecycle events use details 14 and 15.
  Destiny Bond is a public boolean leaf with condition detail 16. Its direct
  retaliation uses `Cause.DESTINY_BOND`. Pending faint records remain internal.
  The `roost` boolean reports the temporary Flying-type removal; stored team
  types are unchanged and the flag clears at the end of the turn.
  `active_move_actions` counts attempts since entry and `previous_move_result`
  uses the `MoveResult` enum. Queued move categories remain private.
- `sides`: public hazards and screen/tailwind counters, each `(2, 2)`.
- `sides` also includes Safeguard and Mist timers.
- `field`: turn, weather, terrain, durations, Trick Room, Gravity, Magic Room
  and Wonder Room, each `(2,)`.
- `decision`: phase, acting flag, legacy legal-action mask `(2, 15)` and team
  selection eligibility `(2, 6)`. Selection must still be nonempty per player.
  The original `extras` entries remain available.
  `tera_actions` uses the same `(2, 15)` columns for legal Tera declarations.

Team views expose the owner's Tera types. Open sheets show an opponent's Tera
type before activation, and activation reveals it in other information modes.

Opponent HP is rounded up to percentage points. Unrevealed values use zero plus
a false known mask. Team and move slots currently retain the engine's ordering;
there is no reveal-order remapping or inferred ability knowledge tracker. Frisk
retains public item knowledge by owner/team slot. Public consumption and removal
update that knowledge to no item; Trick and Switcheroo update knowledge of both
exchanged items. Sleep Talk reveals the called move independently of PP usage.
While Illusion is active, the opponent's active slot points to the apparent
teammate. Public HP, status, Tera state, item reveals and observed moves follow
that appearance.
Breaking Illusion associates observed moves with the actual Pokémon. Switch and
other transition events retain the apparent slot seen when each event occurred.

## Transition events

`observation.transitions` is a `TransitionEvents` PyTree. Event arrays have shape
`(2, 128)`; `count` and `overflow` have shape `(2,)`. Read entries with `valid=True`.
Reset initializes a buffer that can contain initial entry events. Each accepted
step starts a fresh buffer. Rejected actions and calls on a terminal state
preserve the previous buffer. A turn suspended for a pivot therefore produces one
segment before replacement and another segment when resolution resumes. The
field turn counter and decision phase distinguish these segments. It is not a
rolling history of earlier turns.

Events carry `kind`, initiating `source`, `target`, active team `slot`, `detail`,
`cause`, initiating `move`, `before`, `after`, signed `hp_change`, and signed
`hp_fraction_change`. Player indices are relative to the observer; -1 means no
player. Positive HP changes heal; negative changes damage. `HP` detail is 1 for
attack damage and 0 for indirect damage/healing. The move ID can be zero for
synthetic moves or data without an assigned ID. Source identifies the initiating
action's player, not necessarily the holder of a triggered ability.

HP, fainting, status and normal stat stages are captured in their mutation
helpers, preserving separate damage, recoil, contact, healing and status effects.
HP amounts reflect clipping, Sturdy and Multiscale. Exact HP values and deltas
are only visible to the target's owner. Public HP fraction changes are differences
between rounded public endpoints, matching the observation's HP display.
Weather/terrain and other represented public condition changes are recorded at
action/replacement/field boundaries, after that boundary's primitive events.
Their before/after values describe the net change at that boundary, not every
internal callback. Conditions include hazards, screens, tailwind, Perish Song,
Flash Fire, Trick Room and gravity; confusion start/end uses condition detail
12 without exposing its duration; Substitute uses detail 13 without exposing
remaining HP. Other detail IDs are documented in `events.py`.
Move use, misses, immunities, interrupted moves and explicit Fake Out/Sucker
Punch failures also generate events. An
unsupported move follows the existing no-effect path, with MISS detail 0;
an ordinary miss has detail 1. The log does not imply additional mechanics exist.

The buffer never wraps. If capacity is exceeded it preserves the first 128 events
and sets `overflow=True`. Callers should check overflow when consuming traces.

`env.observation_spec` describes the nested PyTree using Jumanji specs. The API
replaces the former 22-feature float array; use named blocks rather than offsets.

Example access (the first axis selects the observing player):

```python
state, timestep = env.reset(key)
state, timestep = env.step(state, actions)
obs = timestep.observation
own_move_pp = obs.team.move_pp[0, 0]       # (6, 4)
legal = obs.decision.legal_actions[0]       # (15,)
events = obs.transitions
valid = events.valid[0]                    # (128,)
hp_changes = events.hp_change[0]           # exact changes for player 0 only
public_changes = events.hp_fraction_change[0]
```

`BOOST` detail indices 0..5 match normal stat indices; 6 and 7 represent accuracy
and evasion. `CRITICAL` records critical hits. Synthetic Struggle move events use
move/detail ID -1. The internal `EventBuffer` packs integer columns to keep
compiled append operations small; observers receive the unpacked named fields.

### Internal event ownership

Public episodes retain their complete transition log in
`EpisodeState.transition_events`, accessible as `state.event_history`.
`BattleState` has no event field. `EpisodeState.core()` drops the
outer history as well and retains the episode key. Attribution context,
damage history, hit results and visibility knowledge remain mechanic state.

Scalar scheduler phases use local writers and return their accepted rows
to the outer transition. Standalone action, switch and field helpers accept separate core and
writer operands through their `*_with_writer` entry points. Other emitting
callbacks use `BattleWithWriter`, an explicit PyTree pair created with
`battle.with_writer(writer)` and unpacked with `split()`.
Decision masks use the core. Observation projects each player's events from
the committed log separately from building the current-state view.

Queue preparation saves the post-transformation core and the scalar count
before Dancer or action writes. Completion compares old and new core fields
and checks stored move announcements after that cursor, including when
Leppa restores PP. Local action rows are rebased and checked against the
destination capacity before the announcement lookup. Called-move slot and context restoration run on core
state with the writer restored for the intervening Leppa check.

The staged runner saves a core-only fallback when preparing an actor.
Inactive lanes suppress Tera and Dancer writes during setup. Staged
mechanic executables carry the explicit core and writer pair between setup and retirement.
Retirement stores the resulting history on the episode. The staged runner also omits
history from attempt, use, dispatch, effects,
accuracy and hit snapshots. A speculative writer carries the cumulative
acceptance predicate for its current region. Rejected rows leave payload,
count and overflow unchanged. Restore the selected key and core together,
retaining the live history. Drop the predicate at public stage boundaries.
The historical full-snapshot comparison remains available with
`NINJAX_BENCH_CORE_ROLLBACK=0`. The Phase 6G plan pins its own controls.

Cotton Down uses three pending rows by default. Contact reactions use one
row for shield checks, two per install and eight per start hook. Both
installs precede either start for Wandering Spirit. Pending blocks use
the original storage layout with a local static capacity.
A producer captures the apparent slot and event context at emission. Commit
ordered prefixes before a reader that depends on the accepted queue. A
faint checkpoint can run within a local writer when all dependent phases see
the updated mechanic state. The
pending commit API preserves the destination's apparent switch slots
unless its caller enables switch support. A switch-aware commit writes
that column only for accepted SWITCH rows. Changes to an ability start or indirect HP callback must
recheck the corresponding local row budget.

Each residual HP holder now emits into eight local rows. Leech Seed can
update both holders and each update can emit four rows including a berry
and healing. Cure and Speed Boost branches use one row apiece. A successful
post-hit Weakness Policy or Absorb Bulb activation uses up to three rows
for consumption followed by stat changes. Each callback commits before the
next one, preserving the outer gate and sticky overflow. For historical
comparisons set `NINJAX_RESIDUAL_EVENT_DELTAS=0` or
`NINJAX_ITEM_EVENT_DELTAS=0` before import.
