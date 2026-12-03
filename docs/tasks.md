# Tasks

## Singles priorities

1. **Validate the current engine.** Re-run public singles rollouts with curated
   abilities and items enabled. At a major checkpoint, exercise `reset` and
   `step` under full-environment `vmap` and `scan`. Review residual ordering,
   damage rounding, protection, ability suppression, item reactions, switch and
   faint timing, and information visibility against the pinned reference.
   [Implementation and validation history](mechanics/curated-mechanics-progress.md)
2. **Expand and verify singles move coverage.** Check delayed attack and
   called-move interactions against the pinned reference. Use the coverage
   inventory to select remaining Gen 9 move effects.
   [Move coverage and design](mechanics/remaining-move-design.md)
3. **Complete ability and item interactions.** Validate existing hooks and
   close the 33 ability and five held-item projection gaps in the pinned
   singles format. Prioritize attack-scoped ability bypass, item suppression,
   and the shared ordering and item-history hooks.
   [Ability design](mechanics/remaining-ability-design.md) ·
   [Held-item design](mechanics/remaining-item-design.md)
4. **Verify Terastallization interactions.** Exercise ordinary and Stellar
   eligibility, switching, damage and type disclosure, including Illusion,
   Ogerpon and Terapagos.
   [Transformation design notes](mechanics/remaining-move-design.md#transformations)

## Later milestones

- **Doubles.** Keep doubles move families deferred. Add two active positions per
  side, paired actions, target coordinates, spread effects, ally interactions,
  and doubles-specific abilities.
- **Additional rulesets.** Make format-dependent mechanics explicit where their
  lifecycle or behavior differs from Gen 9. Keep self-play training and
  opponent selection outside the battle engine.

## Coverage and performance evidence

Use the [Gen 9 coverage report](mechanics/gen9-random-coverage.json) for exact
projection counts and missing names. Projection measures availability through
team construction. Interaction parity requires separate behavior checks.
Random-battle candidate movepools and sampled held items cover the pinned
format within the limits of the [reference corpus](../unit_tests/fixtures/showdown/README.md).
The [held-item design](mechanics/remaining-item-design.md#current-coverage)
also inventories choices across the pinned singles generator's item branches.
See [compilation results](compilation/README.md) for historical benchmark
conditions and reproduction commands.
