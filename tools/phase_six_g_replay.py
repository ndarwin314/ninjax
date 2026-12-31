"""Compare staged decision outputs on trusted local Phase 6C captures."""
from contextlib import ExitStack
from pathlib import Path
import pickle
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from ninjax import ability_effects
from ninjax.battle import residuals
from ninjax.battle.environment import Battle
from ninjax.moves import multi_hit
from ninjax.records import pending
from ninjax.records.events import CAPACITY, PACKED_EVENTS
from tools import benchmark_staged_step as staged


def decision(inputs, enabled):
    """Run requested stages eagerly, excluding any compiled-cache contamination."""
    with ExitStack() as stack:
        stack.enter_context(jax.disable_jit())
        for module, key in ((staged, 'CORE_ROLLBACK'), (pending, 'COTTON'),
                            (ability_effects, '_CONTACT_COMPACT'), (residuals, '_PENDING_FINISH'),
                            (multi_hit, '_PENDING_HITS')):
            stack.enter_context(patch.object(module, key, enabled))
        for module, key in ((staged, 'EVENT_ROLLBACK'), (pending, 'CONTACT'),
                            (residuals, '_PENDING_HP_GROUPS'),
                            (ability_effects, '_CONTACT_GROUPED')):
            stack.enter_context(patch.object(module, key, False))
        data = staged.prepare(staged.validate(inputs, env=Battle()))
        for _ in range(6):
            state = data[0]
            work = (state.cursor < 2) | (state.battle.instruct_request.player >= 0)
            if not bool(work & (state.battle.winner < 0) & ~jnp.any(state.acting_player_mask)):
                break
            data = staged.setup_action(data)
            if int(data[0][-2]) == 0:
                data = staged.route_hit(staged.select_move(staged.attempt(data)))
                context, route = data[0]
                for _, snapshot in (*context[1:4], *route[:3]):
                    assert (not hasattr(snapshot, "events")) == enabled
                for stage in (staged.damage, staged.status, staged.finalize_hit, staged.finalize_move):
                    data = stage(data)
            data = staged.retire_action(staged.dispatch_other(data))
        return staged.observe(staged.finish(data), env=Battle())


def array(value):
    """Expose typed PRNG key data for exact comparison."""
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(value)
    return value


def main():
    """Compare every current output leaf and check the archived public history separately."""
    if not PACKED_EVENTS or CAPACITY != 32:
        raise ValueError('Requires packed 32')
    root = Path('.profiling/phase-six-c-parity/results/results/parity')
    for batch, lane in [(250, 72), (80, 80), (0, 7), (0, 53), (80, 24), (250, 38)]:
        name = f'batch-{batch:05d}'
        with (root/'capture'/name/'parity-input.pickle').open('rb') as stream:
            state, actions = pickle.load(stream)
            inputs = jax.tree.map(lambda x: jnp.asarray(x[lane]), (state.separate_history(), actions))
        with (root/'control'/name/'output.pickle').open('rb') as stream:
            archive = pickle.load(stream)
        print('start', batch, lane, flush=True)
        control = decision(inputs, False)
        candidate = decision(inputs, True)
        assert jax.tree.structure(control) == jax.tree.structure(candidate)
        paths = jax.tree_util.tree_flatten_with_path(control)[0]
        differences = []
        for (path, x), y in zip(paths, jax.tree.leaves(candidate), strict=True):
            field = jax.tree_util.keystr(path)
            np.testing.assert_array_equal(array(x), array(y), err_msg=field)
            archived = field.replace('[0].transition_events.', '[0].battle.events.')
            key = field if field in archive else archived
            if key in archive and not np.allclose(array(x), archive[key][lane], rtol=1e-5, atol=1e-6):
                differences.append(field)
        events = candidate[0].event_history
        for path, value in jax.tree_util.tree_flatten_with_path(events)[0]:
            suffix = jax.tree_util.keystr(path)
            current = '[0].transition_events' + suffix
            old = '[0].battle.events' + suffix
            key = current if current in archive else old
            if key not in archive:
                # Older archives do not include the derived MOVE index.
                continue
            expected = archive[key][lane]
            if suffix == '.hp_fraction_change':
                np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-6)
            else:
                np.testing.assert_array_equal(value, expected)
        print('matched', batch, lane, len(paths), 'leaves, archive differences', differences, flush=True)


if __name__ == '__main__':
    main()
