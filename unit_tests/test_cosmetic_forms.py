"""Projection of cosmetic forms supplied by the pinned random team generator."""
from dataclasses import replace

import jax.numpy as jnp
import pytest

from ninjax.data.load_json import dex
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import FormEnum
from ninjax.teams.curated import load_sets, make_item_pool, make_sandbox_pool, parse_sets


def test_random_battle_cosmetic_forms_project_base_attributes():
    """All cosmetic choices share their base species' battle attributes."""
    template = load_sets()[0]
    bases = ('gastrodon', 'sawsbuck', 'vivillon', 'florges', 'minior', 'alcremie')
    names = [(base, name) for base in bases for name in dex[base]['cosmeticFormes']]
    assert len(names) == 39
    sets = [replace(template, species=name, gender=None) for _, name in names]
    pool, reports = make_sandbox_pool(sets)
    for index, (base, name) in enumerate(names):
        species = dex[base]
        assert pool.species[index, 0] == species['num']
        assert pool.form[index, 0] == FormEnum.DEFAULT
        assert pool.weight_hg[index, 0] == round(species['weightkg'] * 10)
        assert list(pool.stat_table.base_stats[index]) == [
            species['baseStats'][stat] for stat in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
        ]
        assert reports[index]['species'] == name
    assert pool.gender.dtype == jnp.int32
    assert all(pool.gender[index, 0] == 0 for index, (base, _) in enumerate(names) if base == 'minior')
    assert all(pool.gender[index, 0] == 2 for index, (base, _) in enumerate(names) if base in ('florges', 'alcremie'))


def test_cosmetic_aliases_preserve_existing_battle_forms():
    """A distinct form such as Minior-Meteor retains its own battle data."""
    assert dex['miniormeteor']['baseStats']['def'] == 100
    assert dex['miniormeteor']['weightkg'] == 40
    assert dex['miniorblue']['baseStats']['def'] == 60
    assert dex['miniorblue']['weightkg'] == 0.3


def test_showdown_projection_accepts_ditto_with_one_move():
    """Preserve Ditto's Transform and leave the remaining engine slots empty."""
    (ditto,) = parse_sets('Ditto @ Choice Scarf\nAbility: Imposter\n- Transform\n')
    pool, reports = make_item_pool((ditto, *load_sets()[:5]), abilities=True)
    assert pool.ability[0, 0] == AbilityEnum.IMPOSTER
    assert list(pool.moves.identifier[0, :, 0]) == [144, 0, 0, 0]
    assert list(pool.moves.current_pp[0, :, 0]) == [16, 0, 0, 0]
    assert not reports[0]['moves']


def test_generator_export_header_selects_the_species_after_the_nickname():
    """Showdown can export the base name as the nickname for a generated form."""
    (florges,) = parse_sets('Florges (Florges-Blue) (F) @ Leftovers\nAbility: Flower Veil\n- Moonblast\n')
    pool, reports = make_item_pool((florges, *load_sets()[:5]), abilities=True)
    assert florges.species == 'Florges-Blue' and florges.gender == 'F'
    assert pool.species[0, 0] == dex['florges']['num']
    assert reports[0]['moves'] == [] and reports[0]['ability'] is None and reports[0]['item'] is None


@pytest.mark.parametrize('shiny', ['Yes', 'No'])
def test_showdown_export_accepts_shiny_metadata(shiny):
    """Showdown's cosmetic shiny setting can appear in an exported set."""
    text = f'''Mew
Ability: Synchronize
Shiny: {shiny}
- Tackle
- Tackle
- Tackle
- Tackle
'''
    assert parse_sets(text)[0].species == 'Mew'


def test_showdown_export_rejects_invalid_shiny_metadata():
    """Malformed shiny values continue to fail closed during parsing."""
    text = '''Mew
Ability: Synchronize
Shiny: sometimes
- Tackle
- Tackle
- Tackle
- Tackle
'''
    with pytest.raises(ValueError, match='unknown shiny value'):
        parse_sets(text)
