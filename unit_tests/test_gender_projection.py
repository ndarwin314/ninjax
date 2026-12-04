"""Gender identity from curated and reference team construction."""
from dataclasses import replace

import jax.numpy as jnp

from ninjax.teams.curated import load_sets, make_sandbox_pool, parse_sets


def test_curated_gender_projection():
    """Explicit identity and species defaults survive ordinary pool construction."""
    template = load_sets()[0]
    configured = [replace(template, species=name, gender=gender) for name, gender in (
        ('Pikachu', 'M'), ('Pikachu', 'F'), ('Mew', 'N'),
        ('Ogerpon-Wellspring', None), ('Mew', None), ('Pikachu', None),
    )]
    pool, _ = make_sandbox_pool(configured)
    assert pool.gender.dtype == jnp.int32
    assert jnp.array_equal(pool.gender[:, 0], jnp.array([1, 2, 0, 2, 0, 1]))


def test_parse_explicit_genderless():
    """An explicit genderless set has the same identity as reference records."""
    text = '''Mew (N)
Ability: Synchronize
- Tackle
- Tackle
- Tackle
- Tackle
'''
    result = parse_sets(text)[0]
    assert result.species == 'Mew' and result.gender == 'N'
