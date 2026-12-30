"""Verify branch replay against known conditional and loop behavior."""
import jax
import jax.numpy as jnp
import numpy as np

from tools.benchmark_branches import BranchReplay, evaluate_branches, static_branch_report, summarize_steps


@jax.jit
def _choice(x):
    """Choose one of three paths inside a separately traced call."""
    return jax.lax.switch(x, (lambda n: n + 2, lambda n: n + 3, lambda n: n + 4), x)


def _program(x):
    """Exercise loop iterations, nested branches and a final while test."""
    initial = _choice(x)

    def body(carry, item):
        updated = jax.lax.cond(item % 2 == 0, lambda a: a + 1, lambda a: a - 1, carry)
        return updated, updated

    carry, values = jax.lax.scan(body, initial, jnp.arange(3))
    result = jax.lax.while_loop(lambda n: n < 6, lambda n: n + 1, carry)
    return result, values


def test_scalar_control_flow_replay_matches_jax():
    """Count actual selected branches and loop tests, including while exit."""
    trace = jax.make_jaxpr(_program)(jnp.int32(1))
    outputs, metrics = evaluate_branches(trace, jnp.int32(1))
    expected, expected_values = _program(jnp.int32(1))
    np.testing.assert_array_equal(outputs[0], expected)
    np.testing.assert_array_equal(outputs[1], expected_values)
    assert metrics['decisions_by_primitive'] == {'cond': 4, 'while': 2}
    assert metrics['decisions'] == 6
    assert metrics['loop_iterations'] == {'scan': 3, 'while': 1}
    assert metrics['unique_reached_sites'] == 3
    static = static_branch_report(trace)
    assert static['control_sites'] == {'cond': 2, 'scan': 1, 'while': 1}
    assert static['conditional_alternative_counts'] == {'2': 1, '3': 1}


def test_step_summary_uses_real_min_mean_and_max():
    """Report different concrete paths without discarding their counts."""
    trace = jax.make_jaxpr(_program)(jnp.int32(0))
    reports = [evaluate_branches(trace, jnp.int32(n))[1] for n in (0, 1, 2)]
    result = summarize_steps(reports)
    counts = [r['decisions'] for r in reports]
    assert result['per_step'] == counts
    assert result['min'] == min(counts)
    assert result['mean'] == sum(counts) / len(counts)
    assert result['max'] == max(counts)
    assert result['unique_reached_sites'] == {'min': 3, 'mean': 3, 'max': 3}
    assert result['loop_iterations_per_step']['scan'] == {'min': 3, 'mean': 3, 'max': 3}
    replay = BranchReplay(trace)
    assert [replay.evaluate(jnp.int32(n))[1]['decisions'] for n in (0, 1, 2)] == counts


def test_reverse_scan_preserves_output_order():
    """Reverse scans report their iterations while retaining JAX output order."""
    def function(items):
        def body(carry, item):
            return carry + item, carry
        return jax.lax.scan(body, jnp.int32(0), items, reverse=True)

    x = jnp.arange(4)
    trace = jax.make_jaxpr(function)(x)
    result, metrics = evaluate_branches(trace, x)
    expected = function(x)
    for actual, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, want)
    assert metrics['loop_iterations']['scan'] == 4
    assert metrics['decisions'] == 0
