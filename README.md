# Ninjax

A Pokémon battle environment using JAX, Flax PyTrees, and Jumanji.

[Requirements](docs/requirements.md) · [Architecture](docs/architecture.md) ·
[Tasks](docs/tasks.md) · [Documentation index](docs/README.md)

## Prototype status

The initial singles environment is implemented: caller-provided teams, optional
team selection, typed actions, legal-action masks, switching and replacements,
hidden/species/open-sheet observations, transition events, and terminal rewards.
The current curated collection has 30 sets and 120 move slots, with no unavailable
moves. Enabled mechanics cover the represented singles effects, with incomplete
interaction parity. All 30 curated abilities and all 19 curated item names can be
enabled through the opt-in modes below. Unsupported items in custom collections
remain omissions.

Focused mechanics and environment checks have passed during implementation.
Three compiled singles rollouts with abilities and items enabled have passed;
the latest engine still needs full-environment `vmap`/`scan` acceptance. Remaining work includes interaction
audits against the pinned Showdown reference, additional item interactions, and complete
curated rollouts with enabled abilities/items. Eligible singles Pokémon can
Terastallize into an ordinary type. Doubles, Stellar, and special Tera forms
remain future work. See [mechanics progress](docs/mechanics/curated-mechanics-progress.md)
for the current scope and validation gaps, and [remaining mechanics](docs/tasks.md)
for a prioritized inventory.

## Minimal trace-derived sandbox

From the project root, using the existing environment:

```bash
.venv/bin/python -m ninjax.prototype \
  --reference unit_tests/fixtures/showdown/battle-1.json \
  --seed 0 --output /tmp/ninjax-battle.json
```

This runs a complete singles battle through the public Jumanji interface with
the recorded Pokémon's stats and types. The policy selects a uniformly random
legal move 90% of the time and a uniformly random legal switch 10%, falling back
when one action class is unavailable. Replacements and pivots are handled as
separate decisions. A decision cap catches nonterminating runs.

This is explicitly a sandbox projection, not a replay of the original Showdown
game: items and abilities are neutralized, and unsupported move slots are
unavailable (zero PP). The output lists every omission. If no usable move remains,
Struggle is available. Move reference parameters are loaded from [moves.json](ninjax/data/moves.json).
The catalogue contains moves with effects beyond the subset implemented by the engine.
Supported families include plain damage, priority, pivots, single-stat boosts,
status, healing, weather, terrain, and entry hazards. Generic move effects are
described in [the design guide](docs/components/move-construction.md).

The first JIT compilation can take substantial time; subsequent decisions reuse
the compiled function. No running Showdown server is needed for this example.

## Validation

```bash
.venv/bin/python -m pytest unit_tests/reference/test_showdown_reference.py unit_tests/reference/test_prototype.py
```

The [reference corpus](unit_tests/fixtures/showdown/README.md) includes ten completed
Showdown games, full traces, controlled probes, and a reproduction command.
Prototype checks cover an end-to-end battle, policy sampling, explicit omissions,
and boost-stage handling. Broad move/ability/item parity and full trace replay
remain future work. See the [requirements](docs/requirements.md) for the
environment contract and the [task backlog](docs/tasks.md) for remaining work.

## Curated random teams

The Showdown exports in [curated-sets.txt](ninjax/data/curated-sets.txt) can seed
reproducible sandbox battles:

```bash
.venv/bin/python -m ninjax.prototype --curated --seed 17 --output /tmp/ninjax-curated.json
```

Pass a path after `--curated` to use another export file. Missing levels default
to 100, missing IVs to 31, missing EV stats to zero, and a missing nature to
neutral Serious. Headers may omit an item and include a gender marker. Set legality is not
validated. Each player receives six distinct set entries sampled without
replacement; opponents can share entries. The output records seed, selected set
indices, species, decisions, and every omitted move/item/ability.

This uses the existing **neutral ability/item sandbox projection**. Unsupported
moves have zero PP, and Struggle is available when needed. These battles test
team construction and environment integration, not full mechanics coverage of
the curated sets. The original parsed item and ability names remain available
for implementing and testing their mechanics later.

For Python callers, `ninjax.teams.curated.load_sets` reads the exports,
`make_sandbox_pool` builds a Pokémon bank with an omissions report, and
`sample_teams(key, pool)` returns `(teams, set_indices)`. Sampling supports `jit`
and `vmap` and leaves the key management to the caller.

```bash
.venv/bin/python -m pytest unit_tests/reference/test_curated.py unit_tests/reference/test_prototype.py
```

The curated acceptance cases run complete seeded battles for seeds 0, 17 and
42. The runner shares its compiled step across generated teams.

## Routine tests and compiled validation

Find suites by subject in the [test guide](unit_tests/README.md).
The [tools guide](tools/README.md) lists benchmark runners and analysis utilities.

Routine mechanics checks run with JIT enabled, so calls wrapped in `jax.jit`
compile and use the persistent compilation cache:

```bash
.venv/bin/python -m pytest -q
```

Pytest uses the testing compilation mode by default. On CPU it applies a 64 KiB
small-while hoisting threshold to reduce cold compilation time. Rollouts and
other standalone runs use the compiler's production defaults, which favor
warmed execution for the profiled multi-hit workload. Select those settings in
pytest with:

```bash
.venv/bin/python -m pytest --jax-compile-mode production -q
```

More expensive compiled episode and integration checks carry the `jit` marker
and are opt-in:

```bash
.venv/bin/python -m pytest --run-jit -m jit -q
```

Use `--run-jit` without a marker filter to include these checks alongside the
ordinary tests. Tests of `vmap` and `scan` live in `unit_tests/batched` and are
excluded from both routine runs and `--run-jit`. Run them at major checkpoints:

```bash
.venv/bin/python -m pytest --run-batched unit_tests/batched
```

JIT-enabled tests still execute ordinary Python calls normally; only functions
wrapped in `jax.jit` are compiled as a whole. Some explicit parity tests also
temporarily disable JIT to compare against an eager result.

Measure engine compilation independently from test-suite scheduling in a fresh
process:

```bash
.venv/bin/python tools/benchmark_compile.py
```

The benchmark reports tracing/lowering and backend compilation separately, plus
synchronized warmed latency for a neutral single-battle step. Warmed iterations
reuse the same input state; this is a microbenchmark, not full training throughput.

For phase-by-phase graph and memory profiling, use `tools/profile_compile.py`.
It can stop after tracing or lowering and supports an explicit RSS watchdog.
See [compilation memory measurements](docs/compilation/README.md)
for bounded commands, measured improvements and the remaining backend limit.

## Curated ability mode

Enable the supported singles ability group while keeping item and move omissions
explicit:

```bash
.venv/bin/python -m ninjax.prototype --curated --abilities --seed 42 --output /tmp/ninjax-abilities.json
```

This mode recognizes all 30 named abilities in the current curated file, with
initial, incomplete protection support for Unseen Fist. Friend Guard is enabled
as a no-effect ability in singles; its doubles reduction is not validated.
See the [remaining-ability validation matrix](docs/mechanics/remaining-ability-validation.md)
for scope and limitations. Unsupported abilities are listed in `omissions`;
an enabled ability has `ability: null` in that report. Items are still neutral.
Python callers can build these teams with `ninjax.teams.curated.make_ability_pool`.

Add `--items` to enable the curated items with existing engine hooks, alone or
alongside `--abilities`. Unsupported items remain listed in `omissions`; an
enabled item has `item: null`. Python callers can use
`ninjax.teams.curated.make_item_pool(sets, abilities=True)`. These hooks do not yet
cover every interaction; see the curated mechanics progress document.

Frisk stores revealed items by owner/team slot. Observations expose this through
`team.item_known`, independently of `sheet_known`; knowing an opponent's item
does not reveal its ability, nature or stats. Public consumption updates the
remembered item to none. Initial abilities also activate after team selection
when team preview is enabled. These features cover the supported engine subset,
not every move/item interaction in the complete curated collection.
