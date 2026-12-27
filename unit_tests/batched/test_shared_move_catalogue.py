"""One catalogue for all lanes and scan iterations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.teams.construction import CATALOGUE, make_move
from ninjax.teams.move_catalogue import build_catalogue
from ninjax.tree import stack


def _read_slot(slots):
    """Gather the selected definition and retain the caller's PP."""
    return slots.resolve()


def _read_batch(carry, slots):
    """Read each lane independently of the scan axis."""
    return carry, jax.vmap(_read_slot)(slots)


@pytest.mark.jit
def test_shared_rows_under_scan_and_vmap():
    """Round-trip every builder row without putting definitions in the carry."""
    catalogue = build_catalogue()
    moves = stack([make_move(name) for name in ('', *CATALOGUE)])
    slots = catalogue.encode(moves)
    assert len(jax.tree.leaves(slots)) == 4
    assert sum(x.nbytes for x in jax.tree.leaves(slots)) == 13 * len(slots.row)
    batch = jax.tree.map(lambda x: x.reshape((-1, 2, 1)), slots)
    _, resolved = jax.jit(jax.lax.scan, static_argnums=0)(_read_batch, jnp.int32(0), batch)
    for expected, actual in zip(jax.tree.leaves(moves), jax.tree.leaves(resolved), strict=True):
        assert expected.dtype == actual.dtype
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
