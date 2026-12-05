"""Inspect scalar JAX control flow independently of timed benchmark execution.

Counts describe executed Jaxpr ``cond``/``switch`` sites and ``while`` tests.
They are source-level decisions, not GPU wavefront divergence or machine branch
instructions. In particular, batching a conditional can lower to selects that
execute both alternatives. A scalar replay must receive the same input leaves
as the traced Jaxpr and runs outside the throughput measurement.
"""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.extend import core
import numpy as np


_PROJECT = str(Path(__file__).resolve().parents[1] / 'ninjax') + '/'


def _nested_jaxprs(value):
    """Yield closed or open Jaxprs contained in a parameter value."""
    if isinstance(value, (core.ClosedJaxpr, core.Jaxpr)):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _nested_jaxprs(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _nested_jaxprs(item)


def _as_jaxpr(value):
    """Return an open Jaxpr and its captured constants."""
    if isinstance(value, core.ClosedJaxpr):
        return value.jaxpr, value.consts
    return value, ()


def _location(equation):
    """Pick the closest project source frame from a JAX traceback."""
    trace = equation.source_info.traceback
    if trace is not None:
        for line in str(trace).splitlines():
            if _PROJECT in line:
                return line.strip()
    name = str(equation.source_info.name_stack)
    return name or '<unknown>'


def static_branch_report(closed_jaxpr):
    """Summarize control sites once per shared graph and rank source locations.

    ``cond`` is JAX's representation of both if/else and integer switch.
    While loops have one predicate site. Scan iterations are reported
    separately and are not counted as branch decisions.
    """
    seen = set()
    site_counts = Counter()
    location_counts = Counter()
    widths = Counter()
    edges = Counter()

    def visit(value):
        graph, _ = _as_jaxpr(value)
        if id(graph) in seen:
            return
        seen.add(id(graph))
        for eqn in graph.eqns:
            kind = eqn.primitive.name
            if kind in ('cond', 'while', 'scan'):
                site_counts[kind] += 1
                location_counts[(kind, _location(eqn))] += 1
                if kind == 'cond':
                    widths[len(eqn.params['branches'])] += 1
            for nested in _nested_jaxprs(eqn.params):
                edges[kind] += 1
                visit(nested)

    visit(closed_jaxpr)
    return {
        'definition': 'unique Jaxpr sites, with shared subgraphs visited once',
        'subgraphs': len(seen),
        'control_sites': dict(site_counts),
        'conditional_alternative_counts': {str(k): v for k, v in sorted(widths.items())},
        'nested_graph_edges_by_primitive': dict(edges),
        'top_locations': [dict(primitive=kind, location=location, sites=count)
                          for (kind, location), count in location_counts.most_common(30)],
    }


@dataclass
class _Recorder:
    """Accumulate dynamic scalar decisions and loop iterations by source site."""
    decisions: int = 0
    kinds: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)
    site_outcomes: Counter = field(default_factory=Counter)
    locations: Counter = field(default_factory=Counter)
    loop_iterations: Counter = field(default_factory=Counter)
    site_locations: dict = field(default_factory=dict)
    max_while_iterations: int = 10000

    def record(self, eqn, value):
        """Record a conditional alternative or a while predicate outcome."""
        kind = eqn.primitive.name
        self.decisions += 1
        self.kinds[kind] += 1
        self.outcomes[(kind, int(value))] += 1
        identity = id(eqn)
        if identity not in self.site_locations:
            self.site_locations[identity] = _location(eqn)
        location = self.site_locations[identity]
        self.locations[(kind, location)] += 1
        self.site_outcomes[(kind, location, int(value))] += 1

    def report(self):
        """Convert counters to JSON-compatible values."""
        return {
            'decisions': self.decisions,
            'unique_reached_sites': len(self.site_locations),
            'decisions_by_primitive': dict(self.kinds),
            'outcomes': [dict(primitive=kind, outcome=value, count=count)
                         for (kind, value), count in self.outcomes.most_common()],
            'loop_iterations': dict(self.loop_iterations),
            'locations': [dict(primitive=kind, location=location, decisions=count)
                          for (kind, location), count in self.locations.most_common()],
            'site_outcomes': [dict(primitive=kind, location=location, outcome=value, count=count)
                              for (kind, location, value), count in self.site_outcomes.most_common()],
        }


class _Evaluator:
    """Interpret JAX control flow, retaining compiled calls with no control flow."""

    def __init__(self, recorder):
        """Create per-replay control-flow and recursion caches."""
        self.recorder = recorder
        self._contains_control = {}

    def contains_control(self, value):
        """Determine whether a subgraph contains any reachable control site."""
        graph, _ = _as_jaxpr(value)
        identity = id(graph)
        if identity not in self._contains_control:
            self._contains_control[identity] = False
            self._contains_control[identity] = any(
                eqn.primitive.name in ('cond', 'while', 'scan') or
                any(self.contains_control(child) for child in _nested_jaxprs(eqn.params))
                for eqn in graph.eqns)
        return self._contains_control[identity]

    def evaluate(self, closed, inputs):
        """Evaluate a graph with concrete leaves and traverse its executed paths."""
        graph, consts = _as_jaxpr(closed)
        if len(graph.invars) != len(inputs) or len(graph.constvars) != len(consts):
            raise ValueError('Jaxpr input or constant count does not match the supplied values')
        env = dict(zip(graph.constvars, consts, strict=True))
        env.update(zip(graph.invars, inputs, strict=True))

        def read(atom):
            """Read a literal or a previously produced variable."""
            return atom.val if isinstance(atom, core.Literal) else env[atom]

        for eqn in graph.eqns:
            args = [read(v) for v in eqn.invars]
            values = self.equation(eqn, args)
            for var, value in zip(eqn.outvars, values, strict=True):
                if not isinstance(var, core.DropVar):
                    env[var] = value
        return [read(var) for var in graph.outvars]

    def equation(self, eqn, args):
        """Execute one equation and record its dynamic control decisions."""
        kind = eqn.primitive.name
        if kind == 'cond':
            choices = eqn.params['branches']
            selected = int(np.asarray(args[0]))
            selected = min(max(selected, 0), len(choices) - 1)
            self.recorder.record(eqn, selected)
            return self.evaluate(choices[selected], args[1:])
        if kind == 'while':
            params = eqn.params
            nc, nb = params['cond_nconsts'], params['body_nconsts']
            cond_const, body_const, carry = args[:nc], args[nc:nc + nb], args[nc + nb:]
            count = 0
            while True:
                predicate = bool(np.asarray(self.evaluate(params['cond_jaxpr'], cond_const + carry)[0]))
                self.recorder.record(eqn, predicate)
                if not predicate:
                    break
                count += 1
                if count > self.recorder.max_while_iterations:
                    raise RuntimeError('Scalar branch replay exceeded its while-loop iteration limit')
                carry = self.evaluate(params['body_jaxpr'], body_const + carry)
            self.recorder.loop_iterations['while'] += count
            return carry
        if kind == 'scan':
            params = eqn.params
            if 'ft_in' in params:
                nconst, ncarry = (len(part.vals) for part in params['ft_in'].elts[:2])
            else:
                nconst, ncarry = params['num_consts'], params['num_carry']
            consts, carry, xs = args[:nconst], args[nconst:nconst + ncarry], args[nconst + ncarry:]
            length = params['length']
            indexes = range(length - 1, -1, -1) if params['reverse'] else range(length)
            outputs = []
            for index in indexes:
                result = self.evaluate(params['jaxpr'], consts + carry + [x[index] for x in xs])
                carry = result[:ncarry]
                outputs.append(result[ncarry:])
            self.recorder.loop_iterations['scan'] += length
            if not outputs:
                raise NotImplementedError('Zero-length scans are not supported by the branch replay')
            if params['reverse']:
                outputs.reverse()
            stacked = [jnp.stack(values) for values in zip(*outputs, strict=True)]
            return carry + stacked
        nested = list(_nested_jaxprs(eqn.params))
        if nested and any(self.contains_control(child) for child in nested):
            if kind == 'jit' and len(nested) == 1:
                return self.evaluate(nested[0], args)
            raise NotImplementedError(f'Branch replay does not support control flow nested under {kind}')
        result = eqn.primitive.bind(*args, **eqn.params)
        return list(result) if eqn.primitive.multiple_results else [result]


class BranchReplay:
    """Reuse one scalar Jaxpr's control-flow analysis across multiple steps."""

    def __init__(self, closed_jaxpr, *, max_while_iterations=10000):
        """Store the captured graph and a reusable control-flow cache."""
        self.closed_jaxpr = closed_jaxpr
        self.max_while_iterations = max_while_iterations
        self.evaluator = _Evaluator(None)

    def evaluate(self, *flat_inputs):
        """Return flattened outputs and a fresh report for one execution."""
        recorder = _Recorder(max_while_iterations=self.max_while_iterations)
        self.evaluator.recorder = recorder
        outputs = self.evaluator.evaluate(self.closed_jaxpr, flat_inputs)
        return outputs, recorder.report()


def evaluate_branches(closed_jaxpr, *flat_inputs, max_while_iterations=10000):
    """Return scalar outputs and dynamic Jaxpr decisions for one execution.

    Inputs are already flattened according to the trace. Every reached cond or
    switch counts once. Each while predicate counts once, including the final
    false test. Fixed scan loop iterations are reported separately. The replay
    evaluates individual JAX primitives and can be substantially slower than
    a compiled step. Unsupported enclosing primitives raise an error instead of
    silently reporting partial counts.
    """
    return BranchReplay(closed_jaxpr, max_while_iterations=max_while_iterations).evaluate(*flat_inputs)


def summarize_steps(reports):
    """Summarize per-step decisions and aggregate source hotspots."""
    if not reports:
        raise ValueError('At least one step report is required')
    counts = [report['decisions'] for report in reports]
    locations = Counter()
    kinds = Counter()
    outcomes = Counter()
    for report in reports:
        kinds.update(report['decisions_by_primitive'])
        for outcome in report['site_outcomes']:
            outcomes[(outcome['primitive'], outcome['location'], outcome['outcome'])] += outcome['count']
        for site in report['locations']:
            locations[(site['primitive'], site['location'])] += site['decisions']
    return {
        'steps': len(counts),
        'min': min(counts),
        'mean': sum(counts) / len(counts),
        'max': max(counts),
        'per_step': counts,
        'unique_reached_sites': {
            'min': min(report['unique_reached_sites'] for report in reports),
            'mean': sum(report['unique_reached_sites'] for report in reports) / len(reports),
            'max': max(report['unique_reached_sites'] for report in reports),
        },
        'loop_iterations_per_step': {
            kind: {
                'min': min(report['loop_iterations'].get(kind, 0) for report in reports),
                'mean': sum(report['loop_iterations'].get(kind, 0) for report in reports) / len(reports),
                'max': max(report['loop_iterations'].get(kind, 0) for report in reports),
            }
            for kind in ('scan', 'while')
        },
        'decisions_by_primitive': dict(kinds),
        'top_site_outcomes': [dict(primitive=kind, location=location, outcome=outcome, count=count)
                              for (kind, location, outcome), count in outcomes.most_common(30)],
        'top_locations': [dict(primitive=kind, location=location, decisions=count)
                          for (kind, location), count in locations.most_common(30)],
    }
