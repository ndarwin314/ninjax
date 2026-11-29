# Ability implementation coverage and remaining design

## Current coverage

The [Gen 9 coverage report](gen9-random-coverage.json) inventories 203 distinct
ability candidates across 879 roles in the [pinned Random Battle
reference](showdown-reference.md). Of these, 162 are projected and 41 are
unprojected. At least one unprojected ability occurs in 153 roles. The opt-in
`make_ability_pool` projects 172 names, including all 30 distinct abilities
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

## Unprojected singles abilities

Every unprojected name in the role inventory appears below. The mechanics and
timing expectations are based on the pinned Showdown `data/abilities.ts`,
`sim/battle.ts`, `sim/battle-actions.ts` and `sim/pokemon.ts`.

### Move preparation, ordering and execution

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Mold Breaker, Teravolt, Turboblaze | `ability_against_move` honors the move's existing bypass flag, a list of breakable abilities, and an active Ability Shield. Move-defined bypass is already exercised by Sunsteel Strike and Moongeist Beam. The three abilities share an enum value and never set the flag. | Set the flag on the transient move from the effective source ability, including called moves, and emit the correct entry reveal. Split identities where reveals or flags differ. Split breakable Multiscale and Filter/Solid Rock from unbreakable Shadow Shield and Prism Armor before relying on the same bypass list. Verify ability immunities, ordinary type immunities, defensive stat/damage modifiers, contact reactions, Ability Shield and inactive items. |
| Mycelium Might | The same move-level bypass can be reused. The queue stores integer move priority. | Apply bypass only to Status moves and add the pinned negative fractional order within the same priority bracket, using the [Custap Berry design](remaining-item-design.md#missing-singles-items). Keep integer priority available to checks such as Psychic Terrain and Upper Hand. Exercise Trick Room, a higher/lower integer bracket, Ability Shield, and fast and slow holders. |
| Analytic, Stakeout, Supreme Overlord | The queue tracks pending actions and actor slots, switch state stores `entry_turn`, and damage history counts fainting by side. The abilities do not consume these inputs. | For Analytic, carry whether an opposing move is still pending into the BasePower modifier. Check a foe that switches, already moved, was interrupted or has no pending move. For Stakeout, apply the appropriate Attack or Special Attack factor against a target on its first active turn. Check initial leads, hard switches and pivots against the pinned active-turn lifecycle. For Supreme Overlord, capture the side's faint count on ability start, cap it at five, and apply the pinned fixed-point BasePower table. Check later faints, re-entry, revival and ability suppression. |
| Pressure | Ordinary PP deduction, charge release and called moves have distinct bookkeeping. | Charge the extra PP in the existing PP-use path based on the resolved target and the move's target policy. Preserve zero as the lower bound. Test a targeted miss, field and self moves, moves that call other moves, charge release, a last PP, and Leppa Berry. Reveal the ability at entry. |
| Slow Start, Truant | Worry Seed checks the Truant identity for a target exclusion. The engine does not apply loafing or Slow Start penalties. | Add an active ability timer for Slow Start and chain the Attack and Speed factors while it runs. Verify its five active turns, entry, switch-out and suppression/reacquisition. For Truant, use a switch-cleared latch in the before-move phase and match the priority of that check against sleep, flinch and other interruptions. Exercise called moves and ability reacquisition. |
| Dancer | Called moves and Instruct already carry an executed move or slot through existing execution boundaries. | Project the dance flag and run a successful dance copy at its post-move boundary with the dancer's identity, target and failure checks. No additional PP or committed choice should be consumed. Bound recursion and keep actor/slot and continuation semantics when the copied move triggers another effect. Test successful and failed dances, two Dancers, suppression and a fainted dancer. |

### Hit, status and stat reactions

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Scrappy, Mind's Eye | Intimidate special-cases Scrappy. The shared type and accuracy paths lack the other effects. | Feed the same Normal/Fighting-versus-Ghost exception to immunity routing and damage effectiveness. Preserve the other type component and independent ability/item immunities. Mind's Eye also ignores target evasion and prevents opposing accuracy drops. Test dual types, including a resisted component, self drops, and the relevant bypass interactions. |
| Magic Bounce, Mirror Armor | Magic Bounce is consulted by forced-switch and selected Status routes. Mirror Armor has a Parting Shot-specific path. | Move reflection into shared reflectable-move routing. Track a reflected execution once, clear inherited Prankster priority provenance, and preserve side-target routing, failure, protection and source attribution. Implement Mirror Armor in the source-aware stat-drop path with a recursion guard and handling for capped stages and absent or fainted sources. Test hazards, ordinary Status moves, Parting Shot, secondaries and two reflectors. |
| Corrosion, Flower Veil, Synchronize, Poison Puppeteer | The major-status path checks target type, ability and field, with support for some move-scoped target ability reads. The shared stat code distinguishes opposing changes. | Pass source and effect through status and stat mutation. For Corrosion, bypass the relevant poison type immunity while preserving ability, terrain and damaging-hit immunities. Flower Veil protects an effective Grass-type holder in singles, including Yawn prevention and external stat drops. Synchronize attempts an eligible status on the original source after a successful application and excludes Toxic Spikes. Poison Puppeteer checks Pecharunt's qualifying move-inflicted poison before adding confusion. Test self-inflicted changes, reflected moves, immune sources, hazards, Tera typing and recursion. |
| Comatose | Used by status immunity, several sleep-dependent move checks, status-dependent damage, Sleep Talk and Bad Dreams. | Share a sleep-like query for consumers that accept Comatose. Audit status application and curing, Rest, Hex, Dream Eater and other sleep-dependent moves. An awake action and a clear public major-status slot must coexist with the ability's sleep-like behavior. Check acquisition and suppression restrictions. |
| Sheer Force | King's Rock has a local Sheer Force eligibility check. There is no complete power and suppression path. | Identify eligible effects at move preparation, retain the power-boost marker, and skip suppressed secondaries and the correct after-move reactions. Chain 5325/4096 at the pinned BasePower priority. Test both eligible and ineligible moves, self secondaries, Life Orb recoil, King's Rock, berry updates, and multi-hit finalization. |
| Toxic Chain, Toxic Debris, Cursed Body | Toxic Chain has a status roll in the contact-reaction helper. Toxic Debris and Cursed Body have identities and reusable hazard and restriction code. | Run Toxic Chain from a damaging-hit hook independent of contact, subject to Shield Dust and equivalent secondary protection. Add one layer of Toxic Spikes from a qualifying physical hit for Toxic Debris, up to the existing cap. Roll Cursed Body at the damaging-hit boundary and reuse Disable eligibility and application with the correct executed move, excluding Struggle and delayed hits. Probe non-contact and multi-hit cases, Substitute, a lethal hit, hazard caps and failed rolls. |
| Electromorphosis | The mechanic has an identity. The two-turn move charge state models a different effect. | Apply the charge condition on a damaging hit and share the condition with the Charge move and Wind Power when those mechanics are added. Use it in the Electric BasePower event and consume it at the pinned move boundary. Test repeated activation, switch clearing, failed or immune Electric attacks, and hits on a Substitute. |
| Cute Charm | Contact dispatch exists. The boolean gender field and curated parser cannot represent all three battle eligibility cases. | Project male, female and genderless identity, and implement a source-linked infatuation condition shared with Attract. Attempt application after a qualifying contact hit with an explicit PRNG key. Validate gender eligibility, contact protection, before-action failure, and cleanup on switch or faint. |

### HP, faint and item lifecycle

| Abilities | Current engine behavior | Remaining implementation and acceptance |
| --- | --- | --- |
| Magic Guard | Scattered checks cover several hazard, residual, recoil, contact and drain paths. | Audit all HP-loss producers against a cause table and use a common eligibility check where their semantics match. Verify direct damage, indirect damage, recoil and crash exceptions, hazard effects, Substitute and Belly Drum costs, and direct faint or HP assignment. Include Struggle and indirect damage from held items or delayed-hit side effects. |
| Moxie, Chilling Neigh, Grim Neigh, As One (Glastrier), As One (Spectrier), Battle Bond, Soul-Heart | The pending-faint queue can attribute an opposing move KO to its source slot. It grants Moxie (including the current Chilling Neigh alias) and Beast Boost for some attributed KOs. Both As One IDs participate in the berry-block check. Battle Bond has ability-change exclusions. | Extend the ordered faint hooks with the correct Attack or Special Attack gain and As One entry behavior. Award Battle Bond once per party slot for eligible Greninja, using a species/form check and the qualifying KO to boost Attack, Special Attack and Speed. Route Soul-Heart through any-faint handling. Test move, self, indirect and delayed-source faints, a changed or fainted source, final-KO ordering, and switch/re-entry or revival of the holder. |
| Berserk, Anger Shell | A Berserk finalizer compares against the saved defender's own HP snapshot. Anger Shell has no reaction. | Track damage crossing from above half HP to at or below half with a surviving holder. Resolve once in the pinned after-move secondary phase. Berserk raises Special Attack. Anger Shell raises Attack, Special Attack and Speed and lowers both defenses. Preserve the reference's different healing-item checkpoints for single and multi-hit moves and the Sheer Force interaction. Test exact half HP, healing between hits and lethal damage. |
| Harvest, Cud Chew | Recycle has a per-party-slot recoverable item ID and the berry payload is reusable. There is no way to schedule an ability-specific second eating. | Harvest restores an eligible consumed berry to an empty slot, with effective sun or an explicit half-chance roll at its residual checkpoint. Cud Chew remembers the eaten berry and its own residual deadline, then reruns the payload without overwriting the held item. Check eating during residuals, switch/re-entry or loss of the ability, already held items, Bug Bite/Pluck, Unnerve and immediate berry updates. |
| Magician, Pickpocket | The shared `steal_item` helper handles atomic item assignment, recipient binding and the received-item update. | Invoke it at the move-level attacker or defender reaction boundary, respectively. Use actual hit recipients for Magician and contact eligibility for Pickpocket. Apply the pinned pivot/forced-switch and Fling exclusions where applicable. Test Substitute, Sticky Hold, itemless recipients, item loss during the move, and item effects on receipt. |
| Unburden | Item removal, consumption and swapping update the stored item and Choice state. None marks the Unburden activation. | Latch eligible use or loss of an item for the active holder and apply the Speed factor while the item slot is empty and the ability is effective. Reuse the mutation hooks to capture item loss. Check a Pokémon that starts empty-handed, items lost and regained in the same turn, suppression, acquisition, switch reset and effects on the next ordering calculation. |

## Projected abilities with follow-up validation

| Area | Represented path and work to validate |
| --- | --- |
| Ability changes and field suppression | `ability_effects` implements represented move overrides/swaps, contact changes and Trace. `BattleState.ability` resolves temporary identity, Gastro Acid, Neutralizing Gas and Transform suppression. Audit lifecycle order, acquisition/termination effects, reveals and Ability Shield when the holder or Gas source switches, faints or changes ability. Extend the focused effective-ability and Worry Seed tests. |
| Form and identity | Illusion, Imposter, Multitype, Disguise, Ice Face, Shields Down, Hunger Switch, Zero to Hero, Gulp Missile, Tera Shift and Tera Shell are projected. Form effects, Transform move-bank backup and Illusion-aware presentation have dedicated paths. Exercise eligibility and reversibility, including Substitute or Illusion blocking Transform, copied PP, switch restoration, delayed hits, suppression and public versus private identities. Reuse the Illusion, Tera and move-property fixtures for surrounding interactions. |
| Once-per-battle and form entry | Intrepid Sword and Dauntless Shield use party-slot flags, and the Rusted-item forms can supply those abilities on entry. Verify entry, suppression/restart, replacement and revival, and resets for a new battle. Coordinate form identity with the [held-item design](remaining-item-design.md#projected-items-that-still-need-interaction-work). |
| Defensive and reactive passives | Existing probes cover absorption, stage protections, contact effects and residual ordering. Sturdy has both a full-HP survival check and separate OHKO immunity. Audit all early, hit-time and delayed paths for the same effective ability and cause, including Clear Body/Full Metal Body identity and bypass, Sturdy under suppression, and Protect or Substitute interactions with damaging and Status moves. |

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
