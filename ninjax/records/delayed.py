"""Position-owned pending delayed attacks."""
from dataclasses import field
from functools import partial

import jax
import jax.numpy as jnp
from flax import struct


class DelayedAttacks(struct.PyTreeNode):
    """Pending hits indexed by target side, with singleton position axis.

    A countdown of zero denotes an empty position. Source slots are party
    indices and remain valid after either Pokémon switches.
    """
    turns: jax.Array = field(default_factory=partial(jnp.zeros, (2, 1), dtype=jnp.int32))
    source_slot: jax.Array = field(default_factory=partial(jnp.full, (2, 1), -1, dtype=jnp.int32))
    move_id: jax.Array = field(default_factory=partial(jnp.zeros, (2, 1), dtype=jnp.int32))
