# Architecture

A caller builds teams, passes them to `Battle(teams, params)`, and calls
`reset(key)` followed by `step(state, actions)`. The environment returns
`EpisodeState` and a Jumanji time step. `EpisodeState` owns the PRNG key,
decision phase, pending turn, and committed `transition_events`. Its
`BattleState` owns the team arrays, active slots, conditions, and mechanic
state. `BattleState` has no event field. Emitting callbacks take a core and a writer, paired as `BattleWithWriter` where a stage needs one PyTree. The player dimension
is internal to one battle. Batching adds a separate outer axis.

The optional [shared move catalogue](experiments/shared-move-catalogue.md) keeps immutable
move definitions in static metadata. The teams package builds and interns
definitions before tracing. The moves package resolves stored rows, and the
battle state retains per-slot PP, disabled status and independent snapshots.

The [staged GPU validation runner](runpod-test-preparation.md#operating-defaults-after-phase-6a)
compacts eligible status lanes in the routing adapter. It preserves the
scalar callback, original lane order and full-width overflow path. Staged
decision boundaries use the same episode-owned history as `Battle.step`.

Use `BattleState.core()` or `EpisodeState.core()` for snapshots and
queries that do not read or write transition rows. The scheduler saves
the pre-action core and event count. The scalar scheduler opens local writers
for emitting phases and commits their prefixes to the outer transition.
The public step keeps its nested JAX branches. The staged step uses [core rollback](../ninjax/battle/rollback.py)
by default for six speculative move snapshots. Both paths share queue
preparation, action completion and called-move cleanup. See the
[event ownership rules](components/observations.md#internal-event-ownership)
and [remaining history cleanup](experiments/phase-six-h.md#remaining-history-cleanup).

## Decision flow

1. The environment validates both players' choices against the current phase
   and legal-action masks.
2. The scheduler orders committed choices by integer priority, same-bracket
   modifiers such as Mycelium Might, and effective Speed,
   binding each action to its original active slot. Actors that faint or leave
   their slots lose their queued actions. Instruct inserts a slot-bound repeat
   before the next committed choice.
3. Actions run switch or move mechanics. A pivot or revival request pauses the
   queue for a separate decision. Resolution resumes from the saved cursor.
4. The field phase resolves position-owned delayed hits and other end-of-turn
   effects once the queued actions finish.
   The environment exposes any required replacements, then builds the next
   player-relative observation and determines the episode outcome.

## Component ownership

| Component | Owns | Details |
| --- | --- | --- |
| Battle environment | Jumanji API, phase-specific legal actions, outcomes | [Environment contract](components/environment.md) |
| Turn scheduler and field | Queued actions, switch requests, end-of-turn effects | [Battle phases](components/battle-phases.md) |
| Moves | Metadata, move selection, hit routing, execution, per-hit and per-move effects | [Move mechanics](components/moves-package.md), [dispatch flow](components/move-dispatch-flow.md) |
| Side state | State reads and writes, HP and status reactions, item and form changes | [Side state and mechanics](components/side-package.md) |
| Teams | Caller team construction, catalogue projection, curated set loading | [Team construction](components/teams.md), [move metadata](components/move-construction.md) |
| Observations and records | Relative views, reveal tracking, per-step public events, per-hit records | [Observations and events](components/observations.md) |
| Calculations and enums | Numerical rules and stable, traceable identifiers | [Package ownership](components/package-organization.md) |

Dependencies flow from the environment through the scheduler and concrete
mechanics into state helpers, records, calculations, and enums. Keep reusable
calculations independent of scheduling. Keep host-side catalogue parsing and
team setup outside the traced battle step. See
[compilation results](compilation/README.md) for measured effects of past
changes to those boundaries.
