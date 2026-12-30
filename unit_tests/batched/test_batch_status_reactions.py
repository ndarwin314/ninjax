"""Compiled status reaction checks for batched and scanned battles."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import Status
from ninjax.records.events import Cause, EventKind
from ninjax.side.status_effects import set_status
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type


def inflict_toxic(key, state):
    """Apply the same external move status to either battle state."""
    return set_status(key, state, 1, jnp.array([Status.TOXIC]), source=0, cause=Cause.MOVE)


def repeat_toxic(carry, _):
    """Carry the battle through a status attempt in a scan."""
    return inflict_toxic(*carry), None


@pytest.mark.jit
def test_vmap_and_scan_status_reactions(neutral_type):
    """Different ability callbacks batch and an already-applied status skips the reply."""
    key, state = neutral_type
    sync = update_active_fields(state, 1, ability=jnp.array([A.SYNCHRONIZE]))
    puppeteer = update_active_fields(state, 0, species=jnp.array([1025]), ability=jnp.array([A.POISON_PUPPETEER]))
    batch = jax.tree.map(lambda first, second: jnp.stack((first, second)), sync, puppeteer)
    _, out = jax.jit(jax.vmap(inflict_toxic))(jax.random.split(key, 2), batch)
    assert jnp.array_equal(out.team.status[:, :, 0, 0], jnp.array([
        [Status.TOXIC, Status.TOXIC], [Status.NONE, Status.TOXIC],
    ]))
    assert jnp.array_equal(out.volatile_status.confusion_turns[:, 1, 0] > 0, jnp.array([False, True]))

    (_, repeated), _ = jax.jit(
        lambda carry: jax.lax.scan(repeat_toxic, carry, None, length=2))((key, sync))
    abilities = repeated.events.valid & (repeated.events.kind == EventKind.ABILITY)
    assert jnp.count_nonzero(abilities) == 1
