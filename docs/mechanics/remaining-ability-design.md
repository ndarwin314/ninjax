# Singles ability coverage and design

## Current coverage

The [Gen 9 coverage report](gen9-random-coverage.json) inventories 203 distinct
ability candidates across 879 roles in the [pinned Random Battle
reference](showdown-reference.md). All 203 resolve to engine IDs through
`make_ability_pool`, which projects 213 names in total. Projection measures team
construction. Behavior checks cover the represented singles interactions.

Friend Guard and Power Spot require another active ally and have no effect in
singles. The [ability audit](ability-audit.md),
[validation matrix](remaining-ability-validation.md), and
[passive mechanics batch](random-battle-passives.md) record earlier reviews.
[Team projection](../../ninjax/teams/curated.py)

- [Queue, move preparation and PP](#queue-move-preparation-and-pp-hook-sites)
- [Targeting, status and stat changes](#targeting-status-and-stat-hook-sites)
- [Per-hit and post-hit effects](#per-hit-and-post-hit-hook-sites)
- [HP, faint and item lifecycle](#hp-faint-and-item-hook-sites)

## Singles ability implementation

The engine follows the event boundaries represented in the pinned
`data/abilities.ts`, `sim/battle.ts`, `sim/battle-actions.ts`,
`sim/battle-queue.ts` and `sim/pokemon.ts`. The sections below describe the
mechanics completed in the coverage backlog and where to verify them.

### Queue, move preparation and PP hook sites

| Abilities | Engine behavior and evidence |
| --- | --- |
| Mold Breaker, Teravolt, Turboblaze | Distinct entry reveals share a transient bypass flag. Move-scoped ability checks honor Ability Shield and retain unbreakable effects such as Full Metal Body, Shadow Shield, and Prism Armor. [Bypass checks](../../unit_tests/abilities/test_ability_bypassing_moves.py) |
| Mycelium Might | Status moves get the bypass flag and a one-tenth delay within their priority bracket. Integer priority remains available for Psychic Terrain and Upper Hand. Encore retains queued ordering and called moves inherit the caller's bypass setting. [Bypass checks](../../unit_tests/abilities/test_ability_bypassing_moves.py) |
| Analytic, Stakeout, Supreme Overlord | Analytic checks whether a move remains queued for the current living foe. Stakeout doubles the applicable offensive factor against a first-turn entrant, including with Foul Play and Body Press. Supreme Overlord snapshots the side's faint count on ability start and caps it at five for the fixed-point power modifier. [Damage context checks](../../unit_tests/damage/test_damage_ability_context.py) |
| Pressure | The qualifying final target policy charges the paying move or its caller one extra PP, including a miss. PP clamps at zero and Leppa Berry can restore it at the item checkpoint. Reflected, dancer, and scheduled release executions follow their own PP rules. [Pressure checks](../../unit_tests/abilities/test_pressure.py) · [Leppa Berry checks](../../unit_tests/items/test_leppa_berry.py) |
| Slow Start, Truant | Slow Start applies the Attack and Speed factors for five active turns and restarts at an eligible ability start. Truant alternates at its before-move checkpoint, after sleep and freeze and before flinch and later interruptions. [Timing and suppression checks](../../unit_tests/abilities/test_slow_start_truant.py) |
| Dancer | A successful dance can schedule one immediate external action for the living opposing holder. The copy uses the holder's move gates and keeps the committed selection and PP intact. [Public scheduler checks](../../unit_tests/battle/test_dancer.py) |

`moves.routing.prepare_hit_move` sets the attack-local bypass.
`side.queries.ability_against_move` resolves the scoped target ability for
immunity, effects, and damage. Explosion setup uses the same flag before
the ordinary hit boundary. The queue keeps Mycelium Might's fractional
modifier separate from the selected move's integer priority.
[Move routing](../../ninjax/moves/routing.py) ·
[Scheduler](../../ninjax/battle/scheduler.py)

The hit path reads pending actor slots and first-active-turn context.
A replacement after the field phase is already one turn old when its first
action starts. Ability start stores Supreme Overlord's capped snapshot, and
damage modifiers apply the fixed-point factors. Delayed attacks supply
their own source and hit-time context.
[Hit resolution](../../ninjax/moves/hit_resolution.py) ·
[Damage modifiers](../../ninjax/calculations/damage.py) ·
[Ability activation](../../ninjax/ability_effects.py)

The ordinary PP payment happens at move use. Pressure uses native target
metadata, including field targets and side targets with `mustpressure`,
after any caller selects its payload. Temporary slot overlays retain the
committed move's PP and identity while executing or restoring it. Dancer
reuses the scheduler's bounded immediate-action path and binds its request
to the holder's active slot.
[Move construction](../../ninjax/teams/construction.py) ·
[Move execution](../../ninjax/moves/execution.py)

#### Remaining bypass gaps

The projected variants cover scoped restrictions, confusion, status,
opposing stat changes, forced-entry grounding and hazards, item removal,
Perish Song targeting, and delay or caller-specific boundaries. Full Metal
Body retains its distinct immunity. Defiant and Competitive use the
effective ability for their independent actual-drop reactions. Trick and
Switcheroo check Sticky Hold at their own immunity boundary. Yawn expiry
and Future Sight or Doom Desire impact use fresh effect contexts. Rough
Skin, Static, Flame Body, Effect Spore and Gooey retain their ordinary
unbreakable contact callbacks.

Magic Bounce and Mirror Armor now use shared reflection. Mycelium Might's
Status moves skip the [Custap Berry check](remaining-item-design.md#completed-singles-items).
Future coverage work should exercise combined effects across ability changes,
called moves and fixture-specific ordering.
[Bypass tests](../../unit_tests/abilities/test_ability_bypassing_moves.py) ·
[Reflection tests](../../unit_tests/abilities/test_reflection_abilities.py)

### Targeting, status and stat hook sites

| Abilities | Engine behavior and evidence |
| --- | --- |
| Scrappy, Mind's Eye | The Normal/Fighting exception preserves the other type's matchup and Weakness Policy's effectiveness. Scrappy blocks Intimidate. Mind's Eye ignores evasion and protects against opposing accuracy drops. [Hit and status checks](../../unit_tests/abilities/test_hit_status_abilities.py) |
| Magic Bounce | A reflectable move can pick a fresh source before accuracy. One reflection clears inherited Prankster and bypass provenance and preserves the reflector's target checks. Covers ordinary status, hazards, Yawn, phazing and Parting Shot. [Reflection checks](../../unit_tests/abilities/test_reflection_abilities.py) |
| Mirror Armor | The source-aware stage write routes an eligible drop to its original source once. It checks the holder's capped stage, a source's presence and HP, and the reply's ordinary stage protections. Sticky Web uses the opposing active as its source. [Reflection checks](../../unit_tests/abilities/test_reflection_abilities.py) |
| Corrosion, Flower Veil | Corrosion bypasses Poison and Steel status immunity with an explicit source, including the holder's own Toxic Orb. Flower Veil protects an effective Grass-type holder from external status, Yawn, and opposing drops. [Hit and status checks](../../unit_tests/abilities/test_hit_status_abilities.py) |
| Synchronize, Poison Puppeteer | Synchronize replies to qualifying status and excludes Toxic Spikes. Pecharunt's Poison Puppeteer adds confusion after its move poisons an opponent. Reactions use Speed order, including Trick Room, ahead of the original recipient's Lum Berry. [Status reaction checks](../../unit_tests/battle/test_status_reactions.py) |
| Comatose | The holder can act with an empty major-status slot, while shared sleep queries serve Sleep Talk, Hex, Dream Eater, and Bad Dreams. Yawn can apply drowsiness and Comatose prevents sleep at expiry. [Hit and status checks](../../unit_tests/abilities/test_hit_status_abilities.py) |
| Cute Charm | Eligible contact can attempt the same source-linked infatuation as Attract. Genderless, matching gender, blocking abilities and the contact gate prevent application. Departure and faint clear the original source link, and Mental Herb or Oblivious can remove the condition. [Infatuation checks](../../unit_tests/battle/test_infatuation.py) |

`moves.routing` selects the source before ordinary hit routing.
`side.stat_effects` applies reflected stat changes without recursive
callbacks. `side.status_effects.set_status` tracks the actual source and cause
through eligibility, the status write, ability reactions, and item updates.
The reflected recipient's berry can run before the original recipient's
berry. `side.infatuation` stores a source party slot for the switch-cleared
condition and its before-move roll.
Curated sets retain an explicit gender when supplied. Fixed-gender and
genderless species use their Dex value. Variable-gender species without a
set value default to male so team construction remains deterministic.
[Move routing](../../ninjax/moves/routing.py) ·
[Stat reactions](../../ninjax/side/stat_effects.py) ·
[Status reactions](../../ninjax/side/status_effects.py) ·
[Infatuation](../../ninjax/side/infatuation.py)

### Per-hit and post-hit hook sites

| Abilities | Engine behavior and evidence |
| --- | --- |
| Sheer Force | A transient eligibility flag feeds the fixed-point power factor and suppresses the applicable secondaries and after-secondary callbacks, including Life Orb recoil. Hit-time primary effects and Life Orb's damage modifier retain their own gates. [Threshold and suppression checks](../../unit_tests/damage/test_sheer_force_thresholds.py) |
| Toxic Debris | Physical hits reaching the Pokémon add up to two Toxic Spikes layers to the attacking side. Hits can be non-contact or lethal, including a zero-loss False Swipe at one HP. [Status reaction checks](../../unit_tests/battle/test_status_reactions.py) |
| Toxic Chain, Cursed Body | Toxic Chain independently rolls toxic poison after a qualifying real damaging hit and honors secondary protection. Cursed Body rolls for Disable of the attacker's last committed move, with delayed-hit, Struggle and external-execution rules. [Damaging-hit checks](../../unit_tests/abilities/test_damaging_hit_abilities.py) |
| Electromorphosis | A real hit starts the same Electric charge used by Charge. The modifier doubles Electric BasePower and the selected Electric attempt consumes it at completion or interruption. An ordinary switch clears it and Baton Pass transfers it. [Charge checks](../../unit_tests/moves/test_electric_charge.py) |
| Berserk, Anger Shell | The after-secondary checkpoint compares current HP with the real hit loss against the half-HP threshold. A single hit can trigger before its healing item. Multi-hit moves retain berry updates between hits. The holder must survive, and Sheer Force suppresses the checkpoint. [Threshold checks](../../unit_tests/damage/test_sheer_force_thresholds.py) |

`moves.hit_resolution` keeps Substitute interception and actual loss in the
hit record. `moves.effects` runs per-hit callbacks from the real target path.
The after-secondary checkpoint uses move-local suppression and the correct
single or multi-hit inputs. Delayed impacts have a separate entry point and
supply the same threshold callback context.
[Hit resolution](../../ninjax/moves/hit_resolution.py) ·
[Hit effects](../../ninjax/moves/effects.py) ·
[Move finalization](../../ninjax/moves/finalization.py) ·
[Delayed attacks](../../ninjax/moves/delayed.py)

### HP, faint and item hook sites

| Abilities | Engine behavior and evidence |
| --- | --- |
| Magic Guard | Indirect HP-loss commits check Magic Guard. Direct hits, confusion, Struggle, explicit HP costs and explicit fainting retain their own paths. [HP and item checks](../../unit_tests/items/test_ability_items_and_hp.py) |
| Moxie, Chilling Neigh, Grim Neigh, As One | Ordered faint processing uses the attacking side, cause, and source slot. Attack or Special Attack rises for the qualifying original living holder. As One reveals both abilities on entry and retains its berry block. [Faint checks](../../unit_tests/abilities/test_faint_abilities.py) |
| Battle Bond, Soul-Heart | Battle Bond checks Greninja-Bond and records its one use on the party slot before granting Attack, Special Attack and Speed. Soul-Heart listens to any faint and resolves ahead of the win check. [Faint checks](../../unit_tests/abilities/test_faint_abilities.py) |
| Harvest, Cud Chew | Harvest restores a remembered consumed berry to an empty slot, guaranteed in effective sun and otherwise rolled. Cud Chew retains the eaten payload and runs its own order-28 countdown, which pauses during suppression. Replaying a berry leaves the held slot intact. [HP and item checks](../../unit_tests/items/test_ability_items_and_hp.py) |
| Magician, Pickpocket | At the attacker and defender after-secondary checkpoints, theft uses the atomic item transfer helper. It follows each ability's hit-recipient and contact rules, including their different Substitute interactions. [Theft checks](../../unit_tests/abilities/test_theft_abilities.py) |
| Unburden | Successful item use or taking sets a switch-cleared flag for the effective holder. Both order and hit-time Speed double only while the stored item slot is empty and the ability is effective. [HP and item checks](../../unit_tests/items/test_ability_items_and_hp.py) |

`side.hp_effects` distinguishes damage eligibility from healing and explicit
costs. `side.faint_effects` records source slots and resolves the two faint
ability phases. `side.item_effects` carries consumption and receipt
history, berry payloads, item taking, and the order-28 berry callbacks.
`moves.theft` selects the appropriate move-completion request and reuses those
same item mutations.
[HP effects](../../ninjax/side/hp_effects.py) ·
[Faint effects](../../ninjax/side/faint_effects.py) ·
[Item effects](../../ninjax/side/item_effects.py) ·
[Theft](../../ninjax/moves/theft.py)

## Continuing interaction validation

| Area | Checks to retain and extend |
| --- | --- |
| Ability changes and suppression | Verify acquisition, termination, and reveals through Trace, move overrides, contact changes, Gastro Acid, Neutralizing Gas, Transform, and Ability Shield. Include the order of effects when a suppressor switches or faints. |
| Form and identity | Exercise reversible form changes, slot ownership and public disclosure, including Substitute or Illusion blocking Transform, copied PP and switch restoration. |
| Once-per-battle and form entry | Exercise re-entry and revival for party-slot activation flags, including Battle Bond, Intrepid Sword, and Dauntless Shield, and reset them for a new battle. |
| Singles and other formats | Extend public `reset`/ `step`, JIT, `vmap`, `scan`, and both player orientations where scheduling or state changes. The [requirements](../requirements.md) and [tasks](../tasks.md) track compatibility and later rulesets. |

The pinned inventory determines the reported coverage count. Caller-provided
abilities outside that inventory and effects that require multiple active
allies have separate scope.
