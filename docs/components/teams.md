# Team construction

Pass a [`Pokemon` PyTree](../../ninjax/pokemon.py) representing both teams to
`Battle(teams, params)`. The leading axes are `(2, 6)` in player and slot
order. Singles keeps one active slot per player. Each Pokémon contains four
move slots. Supply numeric species, item, ability, and move IDs that match the
engine vocabulary when using catalogue mechanics.
[Environment actions and selection](environment.md#team-selection-and-actions) ·
[Move fields and shapes](move-construction.md)

## Loaders

- [Shared catalogue construction](../../ninjax/teams/move_catalogue.py)
  interns canonical and synthetic definitions. [State conversion](../../ninjax/teams/catalogue_state.py)
  converts teams before reset or complete battles including their history.
  See [catalogue usage](../experiments/shared-move-catalogue.md#using-the-implementation).
- [`teams.construction`](../../ninjax/teams/construction.py) builds individual
  moves with `make_move(name)` and projects trace-derived teams with
  `make_sandbox_teams(reference)`. Named moves outside the
  [supported-move list](../../ninjax/data/supported-moves.json) project to
  unavailable slots with zero PP.
- [`teams.curated`](../../ninjax/teams/curated.py) parses Showdown exports with
  `load_sets` and builds banks with `make_sandbox_pool`, `make_ability_pool`, or
  `make_item_pool`. The pool builders retain an omissions report. The sandbox
  uses neutral abilities and items, and the other pools enable supported
  mechanics by name. Both loaders accept one to four moves per Pokémon. Empty
  move slots have zero PP, so a Random Battle Ditto can bring only Transform.
- `sample_teams(key, pool)` returns the team PyTree and selected set indices.
  Each side samples six distinct entries. The two sides may sample the same
  entry. Callers supply the key and manage independent samples.

Team projection and omissions measure available engine features. The loaders
resolve names listed as cosmetic forms in the bundled Dex to their base species'
battle attributes. Their projected species and form IDs match the base species.
Showdown exports may include `Shiny: Yes` or `Shiny: No`, which has no battle
effect. Exports may also use nickname and species headers such as
`Florges (Florges-Blue) (F)`. The loaders do not validate team legality. See the [curated team example](../../README.md#curated-random-teams)
and [coverage report](../mechanics/gen9-random-coverage.json).
