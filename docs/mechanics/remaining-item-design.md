# Held-item implementation coverage and remaining design

## Current coverage

This audit targets Scarlet/Violet singles using the [pinned Gen 9 Random Battle
generator](showdown-reference.md). It also tracks shared interactions that
affect caller-provided teams. The opt-in `make_item_pool` maps 63 named items
and the empty slot through `CURATED_ITEMS`, including all 19 named items in
the bundled curated sets. Unknown names are reported as
omissions and use the neutral item ID. Projection establishes that the engine
receives the item ID. The behavior and interaction checks below establish
support for individual effects. [Team projection](../../ninjax/teams/curated.py)

| Inventory | Named items | Projected | Missing |
| --- | ---: | ---: | --- |
| Checked-in sample of 100 teams | 34 | 33 | Eviolite |
| Pinned singles generator audit | 59 | 54 | Custap Berry, Eviolite, Leppa Berry, Scope Lens, Silver Powder |

The [coverage report](gen9-random-coverage.json) counts the empty string as a
35th sampled item. For the wider audit, inspect `randomSet`, `getPriorityItem`
and `getItem` in Showdown's `data/random-battles/gen9/teams.ts`, and resolve
`requiredItems` from each species in the singles `sets.json`. Arceus picks
its first required item, a Plate. The flavor-berry branch requires Gluttony,
which the pinned singles roles and ability selector do not supply. Doubles
uses a separate item selector. A sweep of seeds `[7, 8, 9, n]` for
`1 <= n <= 10000` generated all 59 named choices identified in the singles
branches, plus empty slots. This inventory covers the pinned generator's
starting items. Other caller-provided Gen 9 items have separate scope.

To reproduce the four gaps outside the 100-team fixture, run this from the
project root with the built checkout named in the reference guide.

```sh
node <<'NODE'
const {Teams} = require('/home/mathy/pokemon-showdown/dist/sim');
const examples = {174: 'Lokix', 225: 'Pawmot', 295: 'Golem', 317: 'Klawf'};
for (const [seed, species] of Object.entries(examples)) {
  const team = Teams.generate('gen9randombattle', {seed: [7, 8, 9, Number(seed)]});
  const set = team.find(member => member.species === species);
  console.log(seed, set.species, set.item);
}
NODE
```

## Missing singles items

| Item and generator example | Required implementation | Acceptance cases |
| --- | --- | --- |
| **Eviolite** · Scyther or other eligible species in the checked-in sample | Project a form-aware eligibility value from the pinned Dex's `baseSpecies.nfe` at construction. National Pokédex number alone conflates forms such as White-Striped and other Basculin. Preserve the caller-supplied eligibility or species-form metadata through battle form changes according to Showdown's base-species rule, including Transform. Apply 6144/4096 to Defense and Special Defense in the appropriate stat event chain through `side.queries`. Record 40-power Fling. | Eligible and ineligible forms sharing a number, both stats and an unaffected stat, Body Press and Psyshock stat selection, Transform, suppression, removal, and modifier rounding alongside another effect. |
| **Silver Powder** · Lokix, seed suffix 174 | Add the 4915/4096 Bug BasePower modifier at priority 15 in `calculations.damage`. Reuse the type-item group and feed it the effective move type and held item. Record 10-power Fling. | Bug and non-Bug attacks, converted type, suppression and Knock Off, plus a stacked modifier case. |
| **Scope Lens** · Klawf, seed suffix 317 | Add one critical-hit stage before clamping and rolling in `moves.hit_resolution`. Share the critical-ratio calculation with any delayed attack that uses it, following its source-slot and hit-time rules. Record 30-power Fling. | Ordinary versus elevated critical ratios, stacking with Focus Energy and a high-crit move, suppression, forced critical hits and Battle Armor/Shell Armor. |
| **Leppa Berry** · Pawmot with Nuzzle and Revival Blessing, seed suffix 225 | Recognize it in berry metadata. An update on a living holder with a zero-PP move can eat it. Restore the first zero-PP slot, or the first below maximum on forced eating, by up to 10 PP using the active bank's `max_pp`. Check the eligible target after PP is deducted and before a new request is exposed. Apply the shared rules for Unnerve, forced eating, Fling, Recycle and temporary move banks. | Depletion to zero, forced eating before depletion, ties by slot, caps, PP exhaustion and action masks, Revival Blessing, Transform or Mimic restoration, and an empty or unsupported move slot. |
| **Custap Berry** · Golem, seed suffix 295 | Add a fractional ordering component at queue construction. At or below one quarter HP the item can be eaten to add 0.1 within the selected move's integer priority bracket. Resolve the pending choice once, honor berry eligibility and existing fractional priority, and preserve the queued order through continuations. Reuse the same fractional-ordering component for Mycelium Might. Follow the pinned priority callback's Gluttony adjustment when that ability is represented. | Exact HP boundary, suppressed or blocked berries, two Custap users, a faster same-bracket foe, a higher-priority move, Trick Room, and forced berry eating without a queued priority bonus. |

Add stable item IDs and update `CURATED_ITEMS` once the effects are represented.
The existing mutation and observation paths carry item IDs, so the new items
can reuse the same reveal, removal and transfer contracts. The pinned effect
definitions live in Showdown's `data/items.ts`.

## Projected items that still need interaction work

| Area | Current behavior and follow-up |
| --- | --- |
| **Effective versus stored item** | `BattleState.effective_item` handles Klutz, Magic Room and Embargo for several consumers, including damage snapshots and Speed. Loaded Dice hit-count selection and the Leftovers and Flame/Toxic Orb residual hooks still read the raw item without that gate. Audit remaining consumers against the pin, including charge preparation, held reactions, consumption, grounding and hazard entry. Use effective reads for effects and raw identity for ownership, transfers and mechanics such as Poltergeist that ask whether an item exists. Preserve Ability Shield's Klutz exception. Magic Room already starts, toggles and expires. Verify effect updates at those transitions. Embargo has stored timer support and is a historical move outside Scarlet/Violet singles. |
| **Berries, forced eating and recovery** | `consume` records recoverable item identity in `consumed_items` by party slot and tracks `ate_berry` for Belch. Recycle restores an item into an empty slot. Fling, Incinerate, Bug Bite, Pluck, Stuff Cheeks and Teatime have represented hooks. Consolidate berry identity and the payload dispatch as more berries are added. Match forced-eat and flung effects, Unnerve, Heal Block, Cheek Pouch, and the order of berry checks around multi-hit damage and fainting. An eaten berry, a recoverable used item, and an item destroyed or taken by a move carry different history. Harvest and Cud Chew need their own residual timing. |
| **Form-bound items** | The 17 typed Plates have type-power and Judgment hooks, and Multitype supplies Arceus typing. Ogerpon masks have matching-form power and transfer checks, and the Origin items and Rusted Sword/Shield have form-entry hooks. Verify that caller-provided base and named forms enter with consistent typing, stats, ability, signature moves and public identity. Exercise suppression, Tera, Transform, legal transfer to an unrelated species, and illegal transfer to or from a bound species. Test their damage effects with the correct form and matching move type. |
| **Items that react to damage or successful use** | Focus Sash, Rocky Helmet, Weakness Policy, Absorb Bulb, Air Balloon, King's Rock, Protective Pads, Life Orb, Throat Spray and Booster Energy have existing hooks. Verify the event boundary per item, including per-hit versus once per move, Substitute, failed and protected moves, delayed hits, lethal hits, and pivot and replacement timing. The item-loss event needs enough information for Unburden, while Ability Shield needs effective, attack-scoped checks for Mold Breaker and related abilities. |

The project can extend caller-provided Gen 9 singles coverage outside the
generator inventory by reusing these phases. Examples include Black Sludge in
residual HP, Safety Goggles in powder and sand eligibility, Clear Amulet in
source-aware stat changes, Covert Cloak in secondary-effect routing, and
Eject Button and Red Card at the hit-to-switch boundary. Each needs a scoped
inventory and the corresponding behavior checks before projection. The pinned
Random Battle results do not give a completeness count for those formats.

## Integration and validation

1. Put identity, suppression and static item metadata in
   [item rules](../../ninjax/item_rules.py). Keep item mutation, consumption
   and receipt in [side item effects](../../ninjax/side/item_effects.py).
   Reuse the fixed-shape party-slot arrays for persistent history. A successful
   transfer commits ownership, Choice cleanup and public events together.
2. Put ordering effects in the [scheduler](../../ninjax/battle/scheduler.py)
   and numerical effects in the existing stat, power or critical-ratio hook.
   Keep item and move ownership stable across pivots and continuations. Verify
   both player orientations and use explicit PRNG keys for random effects.
3. Record focused pinned simulator cases with the existing
   [passive fixture recorder](../../tools/record_passive_mechanics.cjs) or
   equivalent controlled probes. Existing
   [passive mechanics](../../unit_tests/test_passive_mechanics.py),
   [item mutation](../../unit_tests/test_item_mutation.py),
   [held effects](../../unit_tests/test_held_effects.py) and
   [item reactions](../../unit_tests/test_remaining_items.py) tests cover
   individual represented hooks. Add public `reset`/`step` cases for queue,
   PP, form and replacement behavior that crosses a decision boundary. Check
   public reveal and action-mask changes and run compiled `jit`, `vmap` and
   `scan` coverage for the new paths.
4. Regenerate the [projection report](gen9-random-coverage.json) when a name
   becomes enabled. Keep the report's historical 100-team sample distinct
   from the generator inventory above. Coordinate item-triggered ability
   work with the [ability design](remaining-ability-design.md).
