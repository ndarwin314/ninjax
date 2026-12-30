"""Check queue and damage candidates against the original calculations."""
import jax.numpy as jnp
from ninjax.calculations.damage import compute_base_damage
from ninjax.enums.pokemon import Status
from ninjax.teams.construction import make_move

import pytest

from tools.staged import staged_queue_gates as gates


@pytest.mark.parametrize("actions", [0, 1, 2, 3, 6])
@pytest.mark.parametrize("setup_mask", [False, True])
def test_hybrid_queue_matches_ungated_schedule(monkeypatch, actions, setup_mask):
    """Keep lane results and fallback passes equal across queue depths."""
    monkeypatch.setattr(gates.moves, "setup_branch_index", lambda tree: 0)
    monkeypatch.setattr(gates.jax, "device_get", lambda value: value)
    monkeypatch.setattr(gates.moves, "_has_move", lambda branch: branch > 0)
    monkeypatch.setattr(gates, "split_move_flag", lambda values: (values[:-1], values[-1]))

    def invoke_flat(values, stages, annotation=None):
        """Apply synthetic setup, move and retire stages to a queue count."""
        for name, _ in stages:
            count, processed = values
            if name == "setup_action" and setup_mask:
                values = (count, processed, 3 if count else 0)
                continue
            if name == "move":
                processed += int(count > 0)
            if name == "retire_action":
                count = max(0, count - 1)
            values = (count, processed)
        return values

    monkeypatch.setattr(gates.optim, "invoke_flat", invoke_flat)
    stages = ((), (("setup_action", None), ("move", None),
                   ("dispatch_other", None), ("retire_action", None)), ())
    def continuation(count, processed):
        """Request another pass when actions remain."""
        return count > 0
    # The ungated baseline never carries the setup-mask extra result.
    requested_mask = setup_mask
    setup_mask = False
    expected = gates.invoke((actions, 0), stages, None, continuation,
                            variant="tail", move_gate=False)
    setup_mask = requested_mask
    actual = gates.invoke((actions, 0), stages, None, continuation,
                          variant="hybrid", move_gate=True, setup_mask=setup_mask)
    assert actual == expected == (0, actions)


@pytest.mark.parametrize("name", ["Tackle", "Shadow Ball", "Body Press", "Foul Play"])
@pytest.mark.parametrize("attacker_ability,defender_ability", [(0, 0), (1, 0)])
def test_scalar_damage_stat_selection_matches_vector(name, attacker_ability, defender_ability):
    """Scalar stat inputs preserve damage modifiers for alternate move stats."""

    move = make_move(name)
    attack = jnp.array([101, 113, 127, 139, 151, 163])
    defense = jnp.array([167, 179, 191, 211, 223, 227])
    args = (jnp.array([attacker_ability]), jnp.array([defender_ability]), 1.,
            jnp.array([100]))
    tail = (move, jnp.array([80]), jnp.array([Status.NONE]), jnp.array([Status.NONE]))
    expected = compute_base_damage(*args, attack, defense, *tail)
    actual = compute_base_damage(*args, attack[move.offensive_stat],
                                 defense[move.defensive_stat], *tail, scalar_stats=True)
    assert jnp.array_equal(actual, expected)
