"""Check the Gen 9 event study's sampling and overflow accounting."""
from collections import Counter

import numpy as np
import pytest

from tools.event_study import POLICIES, SCHEDULE, choose, summarize


@pytest.mark.parametrize('policy', POLICIES)
def test_forced_actions(policy):
    """Honor Struggle, continuation, replacements and inactive players."""
    rng = np.random.default_rng(71)
    for column in (4, 5, 8, 13, 14):
        assert choose(rng, policy, np.arange(15) == column, None, None) == column


def test_action_preferences():
    """Check the five distributions against the same legal choices."""
    mask = np.isin(np.arange(15), [0, 1, 2, 8, 9])
    status = np.array([False, False, True, True])
    power = np.array([30, 100, 0, 0])
    frequencies = {}
    for policy in POLICIES:
        rng = np.random.default_rng(13)
        choices = Counter(choose(rng, policy, mask, status, power) for _ in range(1000))
        assert set(choices) <= set(np.flatnonzero(mask))
        frequencies[policy] = choices
    assert frequencies['damage'][1] > 800
    assert frequencies['status'][2] > 800
    assert frequencies['switch'][8] + frequencies['switch'][9] > 600
    assert all(140 < n < 260 for n in frequencies['uniform'].values())
    assert frequencies['mixed'][1] > frequencies['mixed'][2] > 150


def test_allocation_and_counts():
    """Exactly filling a buffer is safe."""
    assert Counter(SCHEDULE) == dict(zip(POLICIES, [6, 5, 3, 3, 3]))
    report = summarize(Counter([16, 32, 48, 49, 64, 65]))
    assert report['exceeding'] == {16: 5, 24: 5, 32: 4, 40: 4, 48: 3, 64: 1}
