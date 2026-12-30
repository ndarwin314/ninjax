"""Untimed Phase 6F measurements of A7 continuation lanes."""

import jax.numpy as jnp

from tools import phase_six_damage as damage
from tools import phase_six_runner as runner


def flat_diagnostics(*values, tree):
    """Replay all eligible lanes and summarize continuation attempts.

    Inputs use the flattened damage-stage ABI. This intentionally executes a
    full-width continuation for diagnostics and must be scheduled outside
    timed runs. The results describe logical lane counts, including misses,
    rather than measured GPU warp occupancy.
    """
    route, eligible = runner.operands(tree.unflatten(values))
    first, continuation_mask = runner.first_hit(route, eligible)
    completed = runner.continue_group((first, *route[2:]), eligible)
    summary = damage.continuation_lane_summary(first, completed, continuation_mask, capacity=1024)
    summary['overflow_512'] = summary['initial_continuation_count'] > 512
    summary['overflow_1024'] = summary.pop('overflow')
    summary['eligible_lanes'] = jnp.count_nonzero(eligible)
    summary['total_lanes'] = jnp.asarray(eligible.size, dtype=jnp.int32)
    return summary
