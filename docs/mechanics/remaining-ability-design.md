# Ability implementation coverage and remaining design

## Current coverage

The [Gen 9 coverage report](gen9-random-coverage.json) inventories 203 distinct
ability candidates across 879 roles in the [pinned Random Battle
reference](showdown-reference.md). Of these, 170 are projected and 33 are
unprojected. At least one unprojected ability occurs in 135 roles. The opt-in
`make_ability_pool` projects 180 names, including all 30 distinct abilities
in the bundled curated sets.
Projection establishes that the supplied name resolves to an engine ID.
Engine hooks and behavior tests describe what happens with that ID.
[Team projection](../../ninjax/teams/curated.py)

Some projected names share IDs. Friend Guard and Power Spot have no active
ally to affect in singles. The prior [ability audit](ability-audit.md),
[curated validation matrix](remaining-ability-validation.md), and
[passive mechanics batch](random-battle-passives.md) record earlier focused
checks. Use the current inventory and code paths below for implementation
planning.

## Singles ability implementation

The sections below cover every unprojected name in the role inventory and
record completed work for recently projected groups. The mechanics and
timing expectations are based on the pinned Showdown `data/abilities.ts`,
`sim/battle.ts`, `sim/battle-actions.ts`, `sim/battle-queue.ts` and
`sim/pokemon.ts`. The hook notes propose integration points in the current
singles engine.

- [Queue, move preparation and PP](#queue-move-preparation-and-pp-hook-sites)
- [Targeting, status and stat changes](#targeting-status-and-stat-hook-sites)
- [Per-hit and post-hit effects](#per-hit-and-post-hit-hook-sites)
- [HP, faint and item lifecycle](#hp-faint-and-item-hook-sites)

### Move preparation, ordering and execution

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Mold Breaker, Teravolt, Turboblaze | Distinct IDs share the transient bypass rule and reveal their own names on ability start. Hit routing, restrictions, confusion, major-status and stat application, forced switches, and damaging moves that remove items consult the scoped opposing ability. Explosion setup honors bypass against opposing Damp. Full Metal Body, Shadow Shield and Prism Armor keep their effects during bypass. | Finish the [bypass audit](#remaining-bypass-gaps) and general reflection checks before enabling the names in team construction. |
| Mycelium Might | Effective Mycelium Might marks Status moves for bypass and delays their ordering by one tenth within their integer priority bracket. It keeps queued integer priority available for Psychic Terrain and Upper Hand. Called moves can inherit the bypass from the caller. | Finish reflection coverage. Validate interaction with Encore-overridden choices and the planned [Custap Berry](remaining-item-design.md#missing-singles-items). |
| Analytic, Stakeout, Supreme Overlord | The queue tracks pending actions and actor slots, switch state stores `entry_turn`, and damage history counts fainting by side. The abilities do not consume these inputs. | For Analytic, carry whether an opposing move is still pending into the BasePower modifier. Check a foe that switches, already moved, was interrupted or has no pending move. For Stakeout, apply the appropriate Attack or Special Attack factor against a target on its first active turn. Check initial leads, hard switches and pivots against the pinned active-turn lifecycle. For Supreme Overlord, capture the side's faint count on ability start, cap it at five, and apply the pinned fixed-point BasePower table. Check later faints, re-entry, revival and ability suppression. |
| Pressure | Ordinary PP deduction, charge release and called moves have distinct bookkeeping. | Charge the extra PP in the existing PP-use path based on the resolved target and the move's target policy. Preserve zero as the lower bound. Test a targeted miss, field and self moves, moves that call other moves, charge release, a last PP, and Leppa Berry. Reveal the ability at entry. |
| Slow Start, Truant | Worry Seed checks the Truant identity for a target exclusion. The engine does not apply loafing or Slow Start penalties. | Add an active ability timer for Slow Start and chain the Attack and Speed factors while it runs. Verify its five active turns, entry, switch-out and suppression/reacquisition. For Truant, use a switch-cleared latch in the before-move phase and match the priority of that check against sleep, flinch and other interruptions. Exercise called moves and ability reacquisition. |
| Dancer | Called moves and Instruct already carry an executed move or slot through existing execution boundaries. | Project the dance flag and run a successful dance copy at its post-move boundary with the dancer's identity, target and failure checks. No additional PP or committed choice should be consumed. Bound recursion and keep actor/slot and continuation semantics when the copied move triggers another effect. Test successful and failed dances, two Dancers, suppression and a fainted dancer. |

#### Queue, move preparation and PP hook sites

- **Mold Breaker, Teravolt, Turboblaze and Mycelium Might.**
  `moves.routing.prepare_hit_move` is the common boundary for adding
  `MoveFlags.IGNORE_ABILITY` to the transient move before absorption,
  accuracy and hit routing read it. This covers the ordinary and prechecked
  hit paths, with called moves already resolved by
  `_execute_selected_or_called_move`. Mycelium Might sets the flag on Status
  moves. A called execution inherits the caller's setting before applying
  its own source ability hook. Keep `ability_against_move` as the shared target query
  for breakable identities and Ability Shield.
  `moves.execution._prepare_explosion` uses the same flag helper before
  ordinary hit preparation. Keep the target's ordinary ability available to
  independently scheduled reactions. `ability_effects.start_ability` reveals
  each of the three Mold Breaker variants using its distinct identity.
  [Move routing](../../ninjax/moves/routing.py) ·
  [Ability queries](../../ninjax/side/queries.py)
- **Mycelium Might ordering.** `battle.scheduler._queue_actions` uses the
  selected or continued move and effective ability to compute a separate
  same-bracket order value. `battle.ordering.order_by_speed` compares integer
  priority, the signed modifier in tenths, and then Speed. Trick Room
  reverses only the Speed comparison. `queued_priority` stores the integer
  priority. Encore overrides and replacement pauses preserve the queue's
  existing order.
  [Scheduler](../../ninjax/battle/scheduler.py) ·
  [Ordering](../../ninjax/battle/ordering.py)
- **Analytic, Stakeout and Supreme Overlord.** Read
  `QueuedMove.pending_move` and `pending_actor_slot` at
  `resolve_damaging_hit`. Recheck the target's active slot and HP for
  Analytic, since a prior hit or forced switch can invalidate the stored
  queue context. Showdown's `willMove` tests a live queued move even if the
  actor is currently statused. Use a neutral default for call sites that lack
  queue context and check the delayed path explicitly. Feed the resulting
  predicate into `compute_base_power` at BasePower priority 21. For
  Stakeout, pass the defender's first-active-turn predicate into the
  Attack/Special Attack modifier chain at `compute_base_damage`. Check
  the selected offensive stat and its owner for Body Press and Foul Play.
  Compare `entry_turn` against
  Showdown's `activeTurns` for leads, voluntary switches and replacements
  before deciding whether a dedicated counter is needed. For Supreme
  Overlord, snapshot `DamageHistory.total_fainted` at `start_ability` in
  a switch-cleared `(2, 1)` leaf and use the cached count in the same
  priority-21 BasePower group. Refresh it on actual ability-start events
  rather than on each faint.
  [Hit resolution](../../ninjax/moves/hit_resolution.py) ·
  [Damage modifiers](../../ninjax/calculations/damage.py)
- **Pressure.** `_prepare_move_use` owns the ordinary one-PP payment.
  Add the extra deduction where the final execution move and target
  policy are known, after a caller selects its payload and before hit
  gates. Carry the paying party and move slot through
  `_execute_selected_or_called_move` so a qualifying called move can charge
  its caller. Preserve the caller's updated PP when restoring an
  overwritten move slot. Derive the affected opponents from the pinned
  `Pokemon.getMoveTargets` rules, including the exceptions for field and
  side targets. Check forced releases, locked moves, and Dancer or
  reflected executions against Showdown's `sourceEffect` rules.
  The scheduler currently uses a PP decrease as one signal for revealing a
  move. Preserve reveal behavior when a Leppa Berry can restore PP before
  the action returns.
  [Move execution](../../ninjax/moves/execution.py) ·
  [Scheduler](../../ninjax/battle/scheduler.py)
- **Slow Start and Truant.** Initialize switch-cleared `(2, 1)` effects
  in `start_ability` and handle acquisition and suppression through
  `_clear_ability_activation` and `resume_ability`. Put Slow Start's tick in
  `battle.residuals` at the late residual checkpoint selected by
  `step_field`. Match the reference's `activeTurns` guard. Feed its
  Attack factor through `stat_modifier_from_fields` and its Speed factor
  through `modify_speed`, which is shared by queue ordering and hit-time
  speed formulas. For Truant, place the priority-9 check in
  `battle.interruptions.before_move` after sleep/freeze and before
  flinch, move restrictions, confusion and paralysis. Toggle the latch
  when the check itself runs, using the queue and current move result to
  initialize it when the ability is gained mid-turn. Return an ordinary
  interruption so PP and move-use effects are skipped on a loafing turn.
  [Ability lifecycle](../../ninjax/ability_effects.py) ·
  [Stat and Speed queries](../../ninjax/side/queries.py) ·
  [Interruptions](../../ninjax/battle/interruptions.py)
- **Dancer.** Project Showdown's `dance` flag in
  `teams.construction.make_move`. Capture the move that actually ran and
  its success at the end of `_execute_selected_or_called_move`, before
  temporary caller context is restored. Run at most one external
  execution in singles, after the original move finishes and pending
  faints have been checked, before the scheduler advances its cursor
  or exposes a pivot. Bind the dancer's party slot and resolve the copy's
  target from the dancer's perspective. Reuse pre-move checks and shared
  dispatch with an external-execution flag that skips selection PP and
  prevents Dancer from chaining. Let the shared dispatch accept the
  resolved move payload, since the dancer may lack it in its move bank.
  Use Instruct's slot validation as a model.
  Instruct pays its own PP and therefore uses a different execution mode.
  Avoid re-entering the same JAX dispatch callback recursively.
  [Move construction](../../ninjax/teams/construction.py) ·
  [Move execution](../../ninjax/moves/execution.py) ·
  [Scheduler](../../ninjax/battle/scheduler.py)

#### Remaining bypass gaps

| Path | Audit finding and follow-up |
| --- | --- |
| Restrictions and confusion | Timed restrictions, Torment and both primary and secondary confusion use the move-scoped ability. Held-item reactions come before the ordinary ability update. Ability Shield preserves Aroma Veil, Oblivious and Own Tempo at application. |
| Stat changes | Primary and secondary stat changes use the scoped ability for Clear Body, Contrary, Simple, Big Pecks and Keen Eye. Full Metal Body has its own unbreakable identity. Defiant and Competitive read the effective ability for their separate reaction to an actual drop. The shared Mirror Armor reflection path remains open. |
| Drag and item removal | Move-driven drag passes the scoped ability into `prepare_forced_switch`, retaining Ingrain and replacement eligibility. The item-removal callbacks for Knock Off, Thief, Covet, Incinerate and Bug Bite/Pluck use the scoped Sticky Hold check. Trick and Switcheroo check Sticky Hold directly in the pinned `onTryImmunity` before attempting either item transfer. |
| Yawn, reflection and delayed hits | Drowsiness application checks the move-scoped ability. Expiry uses the holder's ordinary sleep eligibility. Yawn reflected by a shielded Magic Bounce holder starts a fresh application on the original user. General Magic Bounce and Mirror Armor routing still need shared eligibility and source handling. The pin builds Future Sight and Doom Desire impact moves without the cast's bypass flag. Future Sight regression cases cover Filter with the Mold Breaker caster active and benched. |
| Terrain and field targeting | Misty Terrain, Electric Terrain and Psychic Terrain use move-scoped grounding for the affected opposing Pokémon. Perish Song checks opposing Soundproof and Good as Gold per target. The singer can hear its own Perish Song. |
| Called moves | Sleep Talk, Copycat and Metronome inherit the caller's bypass setting for the called execution. This replaces intrinsic bypass on the called move before the current source ability runs its modifier. The called setting is action-local. The pin uses a fresh move on the release of a charge started by a caller. |
| Ability lifecycle and projection | Lead, replacement and suppression-recovery checks cover the three distinct reveals. After move and switch resolution, represented ability cures read the current effective ability after item updates. Keep the four names pending projection until the remaining reflection and ordering checks are covered. |

The pinned contact callbacks for Rough Skin, Static, Flame Body, Effect Spore
and Gooey are unbreakable. Preserve their reactions and validate them
independently of the breakable target checks.

### Hit, status and stat reactions

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Scrappy, Mind's Eye | Both use the Normal and Fighting Ghost exception in immunity and damage, including the type matchup used by Weakness Policy. Scrappy blocks Intimidate. Mind's Eye ignores target evasion and protects against opposing accuracy drops. | Projected after dual-type damage, Soundproof, Neutralizing Gas, Ability Shield, accuracy, and Intimidate checks. |
| Magic Bounce, Mirror Armor | Magic Bounce is consulted by forced-switch and selected Status routes. Mirror Armor has a Parting Shot-specific path. | Move reflection into shared reflectable-move routing. Track a reflected execution once, clear inherited Prankster priority provenance, and preserve side-target routing, failure, protection and source attribution. Implement Mirror Armor in the source-aware stat-drop path with a recursion guard and handling for capped stages and absent or fainted sources. Test hazards, ordinary Status moves, Parting Shot, secondaries and two reflectors. |
| Corrosion, Flower Veil | Corrosion bypasses Poison and Steel status immunity for an explicit source, including the holder's own Toxic Orb. Flower Veil protects an effective Grass-type holder from external statuses, Yawn and opposing stat drops. | Projected after poison damage and status immunity, Fling, self-inflicted status, Tera Grass, and normal and forced hazard entry checks. |
| Synchronize, Poison Puppeteer | Synchronize replies with a qualifying status after a successful application and excludes Toxic Spikes. Poison Puppeteer adds confusion after an effective Pecharunt inflicts poison through a move. Both run before the original recipient's item update. | Projected after checks for two Synchronize holders, reply immunity, suppression, move and hazard attribution, Speed order and Lum Berry. General reflected move routing remains open. |
| Comatose | The holder reveals Comatose on entry and can act with an empty major-status slot. Sleep-like effects use a shared query. Yawn applies drowsiness and Comatose prevents sleep at expiry. | Projected after Rest, Hex, Dream Eater, Bad Dreams, Sleep Talk, ability change and suppression checks. |
| Sheer Force | King's Rock has a local Sheer Force eligibility check. There is no complete power and suppression path. | Identify eligible effects at move preparation, retain the power-boost marker, and skip suppressed secondaries and the correct after-move reactions. Chain 5325/4096 at the pinned BasePower priority. Test both eligible and ineligible moves, self secondaries, Life Orb recoil, King's Rock, berry updates, and multi-hit finalization. |
| Toxic Debris | A qualifying physical hit on the Pokémon places one layer of Toxic Spikes on the attacking side, up to two layers. | Projected after non-contact, multi-hit, Substitute, lethal hit and False Swipe at one HP checks. |
| Toxic Chain, Cursed Body | Toxic Chain has a status roll in the contact-reaction helper. Cursed Body has an identity and reusable restriction code. | Run Toxic Chain from a damaging-hit hook independent of contact, subject to Shield Dust and equivalent secondary protection. Roll Cursed Body at the damaging-hit boundary and apply Disable to the attacker's recorded last move, using the hitting move for the Struggle and delayed-hit exclusions. Probe non-contact and multi-hit cases, Substitute, a lethal hit and failed rolls. |
| Electromorphosis | The mechanic has an identity. The two-turn move charge state models a different effect. | Apply the charge condition on a damaging hit and share the condition with the Charge move and Wind Power when those mechanics are added. Use it in the Electric BasePower event and consume it at the pinned move boundary. Test repeated activation, switch clearing, failed or immune Electric attacks, and hits on a Substitute. |
| Cute Charm | Contact dispatch exists. The boolean gender field and curated parser cannot represent all three battle eligibility cases. | Project male, female and genderless identity, and implement a source-linked infatuation condition shared with Attract. Attempt application after a qualifying contact hit with an explicit PRNG key. Validate gender eligibility, contact protection, before-action failure, and cleanup on switch or faint. |

Focused singles cases cover the newly projected
[hit and status abilities](../../unit_tests/test_hit_status_abilities.py) and
[status reactions](../../unit_tests/test_status_reactions.py).

#### Targeting, status and stat hook sites

- **Scrappy and Mind's Eye.** `prepare_hit_move` sets a transient immunity
  policy after type conversion. Both the early
  `move_immune_from_fields` query and the hit-time
  `hit_type_effectiveness` calculation use the policy in the shared per-type
  lookup, preserving the other type's factor. `move_accuracy_from_fields`
  treats Mind's Eye like Keen Eye for evasion and
  `stat_effects._eligible_delta` recognizes its accuracy-drop protection.
  `start_ability` checks Scrappy for the separate Intimidate immunity.
  [Type effectiveness](../../ninjax/calculations/type_effectiveness.py) ·
  [Accuracy](../../ninjax/moves/properties.py) ·
  [Stat effects](../../ninjax/side/stat_effects.py)
- **Magic Bounce.** Add an explicit target scope to move metadata where
  self, field, opposing Pokémon and opposing side need different
  routing. At `_apply_immediate_move`, factor a one-pass pre-accuracy
  TryHit gate after move prerequisites and semi-invulnerability. Reuse
  the gate in the prechecked `_resolve_and_hit` path. Match the pinned
  ordering against Protect, immunities and absorption. A bounce
  dispatches at most one fresh hit attempt using the reflector as the
  actor and the original user or their side as the target. Carry a
  bounce marker and explicit Prankster provenance. Give the reflected
  attempt its own effective properties, accuracy and source attribution,
  then restore the outer attempt's bookkeeping. Fold in
  `reflected_switching_source`, `_parting_shot` and `_status_residual`
  so a single gate owns reflection and the reflected move can still
  request the correct pivot or drag.
  [Immediate and prechecked routing](../../ninjax/moves/routing.py) ·
  [Status dispatch](../../ninjax/moves/status.py) ·
  [Forced switching](../../ninjax/battle/switching.py)
- **Mirror Armor and Flower Veil stat protection.** Use
  `stat_effects.stat_changes` and `reduce_boosts` as the stage mutation
  boundary. Carry the actual source and effect, plus any move-scoped
  target ability, through the vector scan. Filter each opposing drop
  before mutating stages, including accuracy/evasion. For Mirror Armor,
  apply eligible reflected drops to the source through a bounded
  second application, with a reflection marker and separate result for
  the original target. Parting Shot needs that result to distinguish
  reflection from an ordinary no-change failure. For Flower Veil, check
  the target's current Grass typing. `opposing_drop_response` should
  still see only stage reductions that were actually committed.
  Supply explicit source context from callers such as `start_ability`
  for Intimidate and the entry-hazard path for Sticky Web.
  [Stage mutation](../../ninjax/side/stat_effects.py) ·
  [Entry abilities](../../ninjax/ability_effects.py)
- **Corrosion and Flower Veil.** `status_effects.status_blocked` shares
  eligibility between `set_status` and `_generic_status_move`. The explicit
  source supplies Corrosion or distinguishes external status for Flower Veil.
  Corrosion changes only the Poison/Steel status immunity component.
  Flower Veil also has an opposing-stage check and a drowsiness check at
  `side.residual_conditions._opposing_condition`. A forced switch passes the
  move's bypass into entry hazards and checks the entrant's Ability Shield.
  Toxic Spikes applies ordinary poison at one layer and toxic poison at two.
  [Status mutation](../../ninjax/side/status_effects.py) ·
  [Status immunity](../../ninjax/side/state.py) ·
  [Yawn](../../ninjax/side/residual_conditions.py)
- **Synchronize and Poison Puppeteer.** `set_status` runs reactions on a
  successful status write from the explicit active source and effect cause.
  Synchronize uses the shared status write for a bounded reply. Poison
  Puppeteer uses the source slot's stored species and `apply_confusion`.
  When both trigger, they use Speed order with Trick Room and a keyed tie.
  The reply's berry can react inside Synchronize, while the original
  recipient's berry follows both callbacks. Toxic Spikes passes its own
  switch cause and Rest retains its delayed item update.
  [Status mutation](../../ninjax/side/status_effects.py)
- **Comatose.** `ability_rules.counts_as_asleep` takes status and effective
  ability for `_property_move_failed`, `_prepare_sleep_talk` and Bad Dreams.
  `damage.status_base_power` also recognizes Comatose because Hex accepts
  any major status. Rest checks the ordinary status immunity gate.
  `before_move` and observations continue reading the actual major status.
  [Move prerequisites](../../ninjax/moves/routing.py) ·
  [Sleep Talk](../../ninjax/moves/execution.py) ·
  [Residual effects](../../ninjax/battle/residuals.py)

#### Per-hit and post-hit hook sites

- **Sheer Force.** In `prepare_hit_move`, derive a per-execution
  eligibility marker from the original move metadata before clearing or
  masking its secondary payload. Use that marker in
  `chain_attacker_power_modifiers` at BasePower priority 21. Gate both
  recipients' secondary payloads in `effects.secondary_effects` and
  remove the separate King's Rock eligibility inference. Gate the
  appropriate after-move secondary callbacks and Life Orb recoil in
  `moves.finalization`, using the same marker after the multi-hit scan.
  Keep hit-time reactions such as `onDamagingHit`, primary effects,
  and the Life Orb damage modifier on their own paths. Audit data
  projection for eligible moves whose Showdown secondary effects use
  callback metadata.
  [Hit effects](../../ninjax/moves/effects.py) ·
  [Power modifiers](../../ninjax/calculations/damage.py) ·
  [Move finalization](../../ninjax/moves/finalization.py)
- **Toxic Debris.** `after_every_hit` applies the shared capped Toxic Spikes
  change to the attacking side on a physical hit that reaches the Pokémon.
  The callback also runs on lethal hits and a zero-loss False Swipe at one HP.
  [Hit reactions](../../ninjax/moves/effects.py)
- **Toxic Chain and Cursed Body.** Use the
  `HitRecipient.POKEMON` path in `resolve_damaging_hit`, which calls
  `after_every_hit` with actual HP loss. Place the hooks outside
  `do_contact` and use a separate survival predicate for each effect.
  Toxic Chain should attempt major status through `set_status` and
  share secondary-protection rules with Poison Touch. For Cursed Body,
  extract target-oriented Disable application from
  `restrictions.apply_restriction`, carrying the last move, its remaining
  PP, queued or currently executing action context and restriction source.
  Avoid using the hit move as the Disable target when a caller move and
  its payload differ. Keep the exclusion for delayed hits and test
  lethal hits against the pinned `onDamagingHit` callbacks.
  [Damage-hit dispatch](../../ninjax/moves/hit_resolution.py) ·
  [Restrictions](../../ninjax/restrictions.py)
- **Electromorphosis and Cute Charm.** Electromorphosis can set a
  switch-cleared Electric charge flag in `after_every_hit`. Share its
  setter with the Charge move and future Wind Power support. Read it
  in the priority-9 BasePower chain and clear it once at move completion
  or abortion using the pinned Electric-move rule. Account for both
  `finish_attempt` and `move_interrupted`, and check paths that bypass
  ordinary attempt finalization. Cute Charm belongs in `do_contact`,
  using the effective item/ability contact gate. Give the shared
  Attract application a real gender ID and an opposing source party
  slot in switch-cleared state. Use `before_move` for the priority-2
  infatuation check after confusion and before paralysis. Reuse
  `side.trapping.clear_source_linked` as the model for departure
  cleanup and extend the Mental Herb condition clear path. An
  infatuation started by Attract or Cute Charm cannot transfer with
  Baton Pass.
  [Contact effects](../../ninjax/moves/effects.py) ·
  [Move execution](../../ninjax/moves/execution.py) ·
  [Source-linked cleanup](../../ninjax/side/trapping.py)

### HP, faint and item lifecycle

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Magic Guard | Scattered checks cover several hazard, residual, recoil, contact and drain paths. | Audit all HP-loss producers against a cause table and use a common eligibility check where their semantics match. Verify direct damage, indirect damage, recoil and crash exceptions, hazard effects, Substitute and Belly Drum costs, and direct faint or HP assignment. Include Struggle and indirect damage from held items or delayed-hit side effects. |
| Moxie, Chilling Neigh, Grim Neigh, As One (Glastrier), As One (Spectrier), Battle Bond, Soul-Heart | The pending-faint queue can attribute an opposing move KO to its source slot. It grants Moxie (including the current Chilling Neigh alias) and Beast Boost for some attributed KOs. Both As One IDs participate in the berry-block check. Battle Bond has ability-change exclusions. | Extend the ordered faint hooks with the correct Attack or Special Attack gain and As One entry behavior. Award Battle Bond once per party slot for eligible Greninja, using a species/form check and the qualifying KO to boost Attack, Special Attack and Speed. Route Soul-Heart through any-faint handling. Test move, self, indirect and delayed-source faints, a changed or fainted source, final-KO ordering, and switch/re-entry or revival of the holder. |
| Berserk, Anger Shell | A Berserk finalizer compares against the saved defender's own HP snapshot. Anger Shell has no reaction. | Track damage crossing from above half HP to at or below half with a surviving holder. Resolve once in the pinned after-move secondary phase. Berserk raises Special Attack. Anger Shell raises Attack, Special Attack and Speed and lowers both defenses. Preserve the reference's different healing-item checkpoints for single and multi-hit moves and the Sheer Force interaction. Test exact half HP, healing between hits and lethal damage. |
| Harvest, Cud Chew | Recycle has a per-party-slot recoverable item ID and the berry payload is reusable. There is no way to schedule an ability-specific second eating. | Harvest restores an eligible consumed berry to an empty slot, with effective sun or an explicit half-chance roll at its residual checkpoint. Cud Chew remembers the eaten berry and its own residual deadline, then reruns the payload without overwriting the held item. Check eating during residuals, switch/re-entry or loss of the ability, already held items, Bug Bite/Pluck, Unnerve and immediate berry updates. |
| Magician, Pickpocket | The shared `steal_item` helper handles atomic item assignment, recipient binding and the received-item update. | Invoke it at the move-level attacker or defender reaction boundary, respectively. Use actual hit recipients for Magician and contact eligibility for Pickpocket. Apply the pinned pivot/forced-switch and Fling exclusions where applicable. Test Substitute, Sticky Hold, itemless recipients, item loss during the move, and item effects on receipt. |
| Unburden | Item removal, consumption and swapping update the stored item and Choice state. None marks the Unburden activation. | Latch eligible use or loss of an item for the active holder and apply the Speed factor while the item slot is empty and the ability is effective. Reuse the mutation hooks to capture item loss. Check a Pokémon that starts empty-handed, items lost and regained in the same turn, suppression, acquisition, switch reset and effects on the next ordering calculation. |

#### HP, faint and item hook sites

- **Magic Guard.** Put a pure damage-eligibility predicate in
  `side.queries` and call it where the effect's cause is still known.
  `side.hp_effects._commit_indirect_hp_change` is a shared commit point
  for signed HP changes, but its existing cause fallback collapses
  several different effects. Pass an explicit damage policy into any
  common gate or keep the decision at the effect site. Review hazard HP
  loss in `battle.switching.swap_out`, residual fractions in
  `battle.residuals`, and recoil, crash and Life Orb in
  `moves.finalization`. Keep status and non-damaging hazard effects,
  healing, confusion damage, Struggle recoil, direct HP assignment,
  and explicit costs or faints separate. For example, Steel Beam's HP
  loss is preventable while the Substitute cost is paid. Assert HP,
  faint attribution and events together when replacing a local check.
  [HP mutation](../../ninjax/side/hp_effects.py) ·
  [Residual damage](../../ninjax/battle/residuals.py) ·
  [Recoil and item damage](../../ninjax/moves/finalization.py)
- **Moxie, Chilling Neigh, Grim Neigh, As One, Battle Bond and
  Soul-Heart.** Extend `side.faint_effects._apply_ko_ability` using
  the queued cause, source player and source slot from `PendingFaints`.
  Keep the source-alive and original-slot checks, since a delayed hit
  can land while a different Pokémon is active. Use a separate
  `Faint` hook within `_resolve_faint` for Soul-Heart, which listens
  to any faint and runs before the win check. The source boosts use the
  later `AfterFaint` phase. Check that phase against the pinned
  `resolveFaints` when one faint queues another, such as Destiny
  Bond. Add a Battle Bond form check and a named party-slot flag,
  following the existing `ability_once_used` pattern for Intrepid
  Sword and Dauntless Shield. Add As One's entry and end semantics
  through `start_ability` and the switch/faint lifecycle. Its
  berry block already has a query in `berry_allowed`. Keep distinct
  identities and a shared predicate for the relevant boost.
  [Faint resolution](../../ninjax/side/faint_effects.py) ·
  [Ability activation](../../ninjax/ability_effects.py) ·
  [Berry eligibility](../../ninjax/side/queries.py)
- **Berserk and Anger Shell.** Replace
  `moves.finalization.after_move_finished` with a target-side
  after-secondary checkpoint. Collect last real hit loss and total
  real target loss in `resolve_multi_hit` or derive them from the
  current `HitResults` using the hit recipient. Use the pinned
  single-hit versus multi-hit damage input together with current
  target HP at the callback. The threshold includes exactly half HP
  and requires a surviving target. Extend `resolve_damaging_hit`'s
  existing `activate_items` deferral to keep eligible single-hit
  healing berries pending until this checkpoint, then run
  `after_hp_change` at the appropriate update. Keep multi-hit berry
  checks between hits and skip this reaction when Sheer Force
  suppresses after-move secondaries. Verify the delayed attack path
  separately because it does not use the normal hit scan.
  [Multi-hit aggregation](../../ninjax/moves/multi_hit.py) ·
  [Hit-time item deferral](../../ninjax/moves/hit_resolution.py) ·
  [Finalization](../../ninjax/moves/finalization.py)
- **Harvest and Cud Chew.** Schedule both through
  `battle.field._late_residuals` and `battle.residuals` at the
  pinned order-28, suborder-2 checkpoint, using the existing
  residual order and explicit key carry. For Harvest, read the
  active party slot's `consumed_items`, require a recoverable berry
  and an empty held slot, then reuse `side.item_effects._recover_item`
  or its assignment core. Verify when the received item can first
  enter the item-update phase. For Cud Chew, record the actual EatItem
  payload and effect source from the consumption paths, including
  `_consume_held_item` and forced eating. Store the pending berry and
  countdown as switch-cleared `(2, 1)` leaves. Distinguish eating
  during action resolution from eating during residuals so the
  countdown matches the pinned callback. At expiry, clear the payload
  and replay it through `apply_eaten_berry` without any held-item
  assignment or rescheduling of the same replay.
  [Residual schedule](../../ninjax/battle/field.py) ·
  [Item consumption and recovery](../../ninjax/side/item_effects.py)
- **Pickpocket and Magician.** Split defender and attacker
  after-secondary checkpoints in `finish_damaging_move`, using
  the hit recipients and source/target party slots from the current
  execution. Place Pickpocket in the defender checkpoint and
  Magician in the attacker checkpoint, where the final move outcome
  and relevant pivot or drag intent are known. Use the pinned
  order against the other effects in those checkpoints, including
  Life Orb. Keep per-hit Knock Off and other item changes in
  `resolve_damaging_hit` so theft reads the resulting items.
  Reuse the atomic `steal_item` path for transfer validation,
  receipt effects, Choice cleanup and reveals. Share the
  after-secondary suppression decision with Sheer Force.
  [Move finalization](../../ninjax/moves/finalization.py) ·
  [Item transfer](../../ninjax/side/item_effects.py)
- **Unburden.** Set a switch-cleared flag from successful use and
  take events in `_consume_held_item` and the validated mutation
  paths that call `_assign_item`. Use an explicit mutation reason
  where a raw item ID change is ambiguous. Add the factor to
  `side.queries._speed_modifier` and use it through both
  `BattleState.effective_speeds` and `side.queries.effective_speed`.
  Check the stored item slot for emptiness. Suppression of a held
  item still leaves something in that slot. Receiving an item
  suspends the speed effect while it is held. Clear the flag
  at the pinned ability-end and departure transitions.
  [Item mutation](../../ninjax/side/item_effects.py) ·
  [Speed queries](../../ninjax/side/queries.py) ·
  [Switch reset](../../ninjax/battle/switching.py)

## Projected abilities with follow-up validation

| Area | Represented path and work to validate |
| --- | --- |
| Ability changes and field suppression | `ability_effects` implements represented move overrides/swaps, contact changes and Trace. `BattleState.ability` resolves temporary identity, Gastro Acid, Neutralizing Gas and Transform suppression. Audit lifecycle order, acquisition/termination effects, reveals and Ability Shield when the holder or Gas source switches, faints or changes ability. Extend the focused effective-ability and Worry Seed tests. |
| Form and identity | Illusion, Imposter, Multitype, Disguise, Ice Face, Shields Down, Hunger Switch, Zero to Hero, Gulp Missile, Tera Shift and Tera Shell are projected. Form effects, Transform move-bank backup and Illusion-aware presentation have dedicated paths. Exercise eligibility and reversibility, including Substitute or Illusion blocking Transform, copied PP, switch restoration, delayed hits, suppression and public versus private identities. Reuse the Illusion, Tera and move-property fixtures for surrounding interactions. |
| Once-per-battle and form entry | Intrepid Sword and Dauntless Shield use party-slot flags, and the Rusted-item forms can supply those abilities on entry. Verify entry, suppression/restart, replacement and revival, and resets for a new battle. Coordinate form identity with the [held-item design](remaining-item-design.md#projected-items-that-still-need-interaction-work). |
| Defensive and reactive passives | Existing probes cover absorption, stage protections, contact effects and residual ordering. Sturdy has both a full-HP survival check and separate OHKO immunity. Audit all early, hit-time and delayed paths for the same effective ability and cause, including Clear Body/Full Metal Body identity and bypass, Sturdy under suppression, and Protect or Substitute interactions with damaging and Status moves. |

For projected abilities, start lifecycle checks at
`ability_effects.install_ability`, `suppress_ability` and `resume_ability`.
Compare their callers in `battle.scheduler._refresh_action_abilities` and
`battle.switching.swap_is_alive` for who starts or resumes the ability
after simultaneous changes. Form and identity probes should trace
`side.property_effects.transform`, `side.form_effects.reactive_form_update`
and `side.illusion.apparent_slot` through `reset_switch_effects` and
`observations.observe` so private state restoration and public
presentation are both covered.
[Ability lifecycle](../../ninjax/ability_effects.py) ·
[Form effects](../../ninjax/side/form_effects.py) ·
[Observations](../../ninjax/observations.py)

## Implementation order and evidence

1. Finish attack-scoped identity and share source/effect context across hit,
   stat and status paths. Keep `ability_against_move` local to that execution.
   Persistent ability changes belong in
   [ability effects](../../ninjax/ability_effects.py) and
   [ability rules](../../ninjax/ability_rules.py).
2. Reuse existing pending-faint attribution, move and item history, and
   slot-bound scheduling. Add fixed-shape state for new lifetimes only as
   needed. Use switch-cleared active fields for temporary effects and party
   slots for once-per-battle state. Keep public ability knowledge separate
   from the effective ability read.
3. Extend focused tests for each event boundary, including failing and
   suppressed cases. Current examples include
   [passive mechanics](../../unit_tests/test_passive_mechanics.py),
   [move ability bypass](../../unit_tests/test_ability_bypassing_moves.py),
   [effective abilities](../../unit_tests/test_effective_ability.py), and
   [curated ability cases](../../unit_tests/test_remaining_abilities.py).
   Verify relevant interactions with the pinned simulator and exercise public
   `reset`/`step`, both player orientations, and compiled `jit`, `vmap`
   and `scan` paths where scheduling or state changes.
4. Enable reviewed names through `CURATED_ABILITIES` and regenerate the
   [coverage report](gen9-random-coverage.json). Keep doubles effects, such as
   other-active-ally damage modifiers, redirection and multi-target ability
   ordering, with the doubles milestone. Additional caller-provided abilities
   outside the pinned role inventory need their own projection and behavior
   review. Enum membership alone gives no project-wide completeness count.
