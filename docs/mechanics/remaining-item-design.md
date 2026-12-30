# Held-item implementation coverage and remaining design

## Current coverage

This audit targets Scarlet/Violet singles using the [pinned Gen 9 Random Battle
generator](showdown-reference.md). It also tracks shared interactions that
affect caller-provided teams. The opt-in `make_item_pool` maps 69 named items
and the empty slot through `CURATED_ITEMS`, including all 19 named items in
the bundled curated sets. Unknown names are reported as
omissions and use the neutral item ID. Projection establishes that the engine
receives the item ID. The behavior and interaction checks below establish
support for individual effects. [Team projection](../../ninjax/teams/curated.py)

| Inventory | Named items | Projected | Missing |
| --- | ---: | ---: | --- |
| Checked-in sample of 100 teams | 34 | 34 | 0 |
| Pinned singles generator audit | 59 | 59 | 0 |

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

To reproduce generator examples for the final four implemented items, run
this from the project root with the built checkout in the reference guide.

```sh
node <<'NODE'
const {Teams} = require('/home/mathy/pokemon-showdown/dist/sim');
const examples = {3: 'Vigoroth', 174: 'Lokix', 295: 'Golem', 317: 'Klawf'};
for (const [seed, species] of Object.entries(examples)) {
  const team = Teams.generate('gen9randombattle', {seed: [7, 8, 9, Number(seed)]});
  const set = team.find(member => member.species === species);
  console.log(seed, set.species, set.item);
}
NODE
```

## Completed singles items

| Item and generator example | Singles behavior |
| --- | --- |
| **Eviolite** · Vigoroth, seed suffix 3 | Eligibility uses the party slot's original species form through Transform and form changes. Eligible holders get the 6144/4096 Defense and Special Defense modifier. Psyshock checks the selected defense. Body Press uses Defense as its offensive stat and follows the Attack modifier event. Fling has 40 power. [Eviolite checks](../../unit_tests/items/test_eviolite.py) |
| **Silver Powder** · Lokix, seed suffix 174 | The priority-15 type-item chain applies 4915/4096 to the effective Bug move type. Fling has 10 power. [Power and critical-hit checks](../../unit_tests/items/test_scope_lens_silver_powder.py) |
| **Scope Lens** · Klawf, seed suffix 317 | The shared critical-hit calculation adds one stage for an effective holder. Future Sight and Doom Desire use the original source's active identity and hit-time item. Fling has 30 power. [Power and critical-hit checks](../../unit_tests/items/test_scope_lens_silver_powder.py) |
| **Custap Berry** · Golem, seed suffix 295 | At the HP threshold, the scheduler can consume the berry and add 0.1 within the selected move's integer priority bracket. The check respects item and berry suppression, Mycelium Might, and Gluttony. It includes charge releases, forced Struggle and recharge. Forced eating outside queue construction gives no ordering bonus. Fling has 10 power. [Custap checks](../../unit_tests/items/test_custap_berry.py) |

Eviolite projection uses the exact form's evolution eligibility in the pinned
Dex. Caller-provided Pokémon can supply `eviolite_eligible`. If the field is
unspecified, the engine uses the default form for the National Pokédex number.
Custap's Gluttony threshold waits for a damage event after the opposing
Neutralizing Gas ends. The battle's numerical modifiers read effective item
identity. The shared item rules own stable IDs and Fling powers. The pinned
definitions live in Showdown's `data/items.ts`.
[Team construction](../../ninjax/teams/construction.py) ·
[Stat queries](../../ninjax/side/queries.py) ·
[Item rules](../../ninjax/item_rules.py)

## Projected items that still need interaction work

| Area | Current behavior and follow-up |
| --- | --- |
| **Effective versus stored item** | `BattleState.effective_item` handles Klutz, Magic Room and Embargo for several consumers, including damage snapshots and Speed. Loaded Dice hit-count selection and the Leftovers and Flame/Toxic Orb residual hooks still read the raw item without that gate. Audit remaining consumers against the pin, including charge preparation, held reactions, consumption, grounding and hazard entry. Use effective reads for effects and raw identity for ownership, transfers and mechanics such as Poltergeist that ask whether an item exists. Preserve Ability Shield's Klutz exception. Magic Room already starts, toggles and expires. Verify effect updates at those transitions. Embargo has stored timer support and is a historical move outside Scarlet/Violet singles. |
| **Berries, forced eating and recovery** | `consume` records recoverable item identity in `consumed_items` by party slot and tracks `ate_berry` for Belch. Recycle and Harvest restore a consumed item into an empty slot. Cud Chew replays an eaten berry at its own residual checkpoint. Leppa Berry restores the first eligible exhausted slot and respects the temporary caller's move identity and PP. Extend checks around forced eating, Fling, suppression and multi-hit damage. [Berry ability tests](../../unit_tests/items/test_ability_items_and_hp.py) · [Leppa Berry tests](../../unit_tests/items/test_leppa_berry.py) |
| **Form-bound items** | The 17 typed Plates have type-power and Judgment hooks, and Multitype supplies Arceus typing. Ogerpon masks have matching-form power and transfer checks, and the Origin items and Rusted Sword/Shield have form-entry hooks. Verify that caller-provided base and named forms enter with consistent typing, stats, ability, signature moves and public identity. Exercise suppression, Tera, Transform, legal transfer to an unrelated species, and illegal transfer to or from a bound species. Test their damage effects with the correct form and matching move type. |
| **Items that react to damage or successful use** | Focus Sash, Rocky Helmet, Weakness Policy, Absorb Bulb, Air Balloon, King's Rock, Protective Pads, Life Orb, Throat Spray and Booster Energy have existing hooks. Item use and take events activate Unburden. Covert Cloak checks effective item suppression in the move-secondary, Poison Touch, Toxic Chain and King's Rock paths. Verify ordering around Substitute, delayed hits, and pivot and replacement timing. |

The project can extend caller-provided Gen 9 singles coverage outside the
generator inventory by reusing these phases. Examples include Black Sludge in
residual HP, Safety Goggles in powder and sand eligibility, Clear Amulet in
source-aware stat changes, and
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
   [passive fixture recorder](../../tools/showdown/record_passive_mechanics.cjs) or
   equivalent controlled probes. Existing
   [passive mechanics](../../unit_tests/reference/test_passive_mechanics.py),
   [item mutation](../../unit_tests/items/test_item_mutation.py),
   [held effects](../../unit_tests/items/test_held_effects.py) and
   [item reactions](../../unit_tests/items/test_remaining_items.py) tests cover
   individual represented hooks. Add public `reset`/`step` cases for queue,
   PP, form and replacement behavior that crosses a decision boundary. Check
   public reveal and action-mask changes and run compiled `jit`, `vmap` and
   `scan` coverage for the new paths.
4. Regenerate the [projection report](gen9-random-coverage.json) when a name
   becomes enabled. Keep the report's historical 100-team sample distinct
   from the generator inventory above. Coordinate item-triggered ability
   work with the [ability design](remaining-ability-design.md).
