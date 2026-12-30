"""Move-level item theft by Magician and Pickpocket."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.moves.finalization import finish_damaging_move
from ninjax.moves.theft import magician_after_move, pickpocket_after_move
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


magician = jax.jit(magician_after_move)
pickpocket = jax.jit(pickpocket_after_move)


@pytest.mark.parametrize('player', [0, 1])
@pytest.mark.parametrize('recipient', [HitRecipient.POKEMON, HitRecipient.SUBSTITUTE])
def test_magician_takes_target_item_after_hit(neutral_type, player, recipient):
    """Both Pokémon and Substitute hits give Magician a hit target."""
    _, state = neutral_type
    state = update_active_fields(state, player, ability=jnp.array([A.MAGICIAN]))
    state = update_active_fields(state, 1-player, item=jnp.array([I.LEFTOVERS]))
    state = record_hit(state, 0, 1-player, HitOutcome.HIT, recipient, 0)
    out = magician(state, jnp.int32(player), make_move('Tackle'))
    assert out.active_field('item', player)[0] == I.LEFTOVERS
    assert out.active_field('item', 1-player)[0] == I.NONE
    assert out.known_abilities[player, 0] == A.MAGICIAN


@pytest.mark.parametrize('attacker_ability,item,recipient,expected', [
    (A.NONE, I.LEFTOVERS, HitRecipient.POKEMON, True),
    (A.LONG_REACH, I.LEFTOVERS, HitRecipient.POKEMON, False),
    (A.NONE, I.PROTECTIVE_PADS, HitRecipient.POKEMON, True),
    (A.NONE, I.LEFTOVERS, HitRecipient.SUBSTITUTE, False),
    (A.STICKY_HOLD, I.LEFTOVERS, HitRecipient.POKEMON, False),
])
def test_pickpocket_contact_and_transfer_gates(neutral_type, attacker_ability, item, recipient, expected):
    """Pickpocket respects actual hit recipient, Long Reach and item removal."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([attacker_ability]), item=jnp.array([item]))
    state = update_active_fields(state, 1, ability=jnp.array([A.PICKPOCKET]))
    state = record_hit(state, 0, 1, HitOutcome.HIT, recipient, 0)
    out = pickpocket(state, jnp.int32(0), make_move('Tackle'))
    assert bool(out.active_field('item', 1)[0] != I.NONE) == expected
    assert out.known_abilities[1, 0] == (A.PICKPOCKET if expected else -1)


def test_pickpocket_skips_a_successful_drag(neutral_type):
    """A target about to be dragged cannot steal before it leaves."""
    _, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([I.LEFTOVERS]))
    state = update_active_fields(state, 1, ability=jnp.array([A.PICKPOCKET]))
    state = record_hit(state, 0, 1, HitOutcome.HIT, HitRecipient.POKEMON, 1)
    out = pickpocket(state, jnp.int32(0), make_move('Dragon Tail'))
    assert out.active_field('item', 0)[0] == I.LEFTOVERS


def test_theft_precedes_attacker_item_callbacks(neutral_type):
    """A stolen Life Orb neither recoils on receipt nor after Pickpocket takes it."""
    _, state = neutral_type
    move = make_move('Tackle')
    state = record_hit(state, 0, 1, HitOutcome.HIT, HitRecipient.POKEMON, 10)
    magician_state = update_active_fields(state, 0, ability=jnp.array([A.MAGICIAN]))
    magician_state = update_active_fields(magician_state, 1, item=jnp.array([I.LIFE_ORB]))
    pickpocket_state = update_active_fields(state, 0, item=jnp.array([I.LIFE_ORB]))
    pickpocket_state = update_active_fields(pickpocket_state, 1, ability=jnp.array([A.PICKPOCKET]))
    for candidate in (magician_state, pickpocket_state):
        hp = candidate.active_field('current_hp', 0)[0]
        out = finish_damaging_move(candidate, 0, move, 10, candidate.active[1])
        assert out.active_field('current_hp', 0)[0] == hp
