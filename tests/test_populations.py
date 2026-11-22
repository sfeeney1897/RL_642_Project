"""Checks for population sampling in fishery/populations.py (Task 3 of the plan).

Scaffolded by Claude Code; Ahad writes the assertions. The composition rule is the random
draw (decided 2026-11-21, see sample_population's docstring): each harvester's type is drawn
independently, so test_sample_composition checks shares and variety, not fixed counts.

Run: .venv/bin/python -m pytest tests/test_populations.py -q
"""

import numpy as np
import pytest

from fishery import AGGRESSIVE, AGGRESSIVE_HEAVY, ORDINARY, TRAINING, sample_population


@pytest.mark.parametrize("n", [8, 5])
def test_sample_shapes_and_ranges(n):
    """
    Sampling TRAINING with n harvesters (8, the default, and 5) returns a, b and
    type_names, each of length n, and every a_i and b_i lies inside the ranges of
    harvester i's type.

    Suggested input: rng = np.random.default_rng(0). Match each name in
    type_names against ORDINARY.name and AGGRESSIVE.name to find its ranges.
    """
    rng = np.random.default_rng(0)

    a, b, type_names = sample_population(TRAINING, n, rng)

    assert a.shape == (n,)
    assert b.shape == (n,)
    assert len(type_names) == n

    types = {ORDINARY.name: ORDINARY, AGGRESSIVE.name: AGGRESSIVE}
    for a_i, b_i, name in zip(a, b, type_names):
        t = types[name]                           # KeyError if the name isn't a known type
        assert t.a_range[0] <= a_i <= t.a_range[1]
        assert t.b_range[0] <= b_i <= t.b_range[1]


@pytest.mark.parametrize(
    "spec, expected_share",
    [
        (TRAINING, 0.25),
        (AGGRESSIVE_HEAVY, 0.75),
    ],
    ids=["training", "aggressive_heavy"],
)
def test_sample_composition(spec, expected_share):
    """
    Types are drawn independently, so the aggressive share matches the spec's
    proportion while the composition varies between populations:
      - over 2,000 populations of n = 8 (16,000 harvesters), the aggressive
        share is the spec's proportion +/- 0.02;
      - the number of aggressive harvesters is not the same in every population.
        Exact proportions would give the same count every time (2 for TRAINING),
        and the share check alone can't tell that apart from a random draw.

    Suggested input: one rng = np.random.default_rng(0), reused for all 2,000
    draws. With 16,000 harvesters the share's standard deviation is about 0.003,
    so +/- 0.02 is about 6 standard deviations and the test can't fail by chance
    (a single population of 2,000 would give only about 2).
    """
    rng = np.random.default_rng(0)

    counts = np.array([
        sum(name == AGGRESSIVE.name for name in sample_population(spec, 8, rng)[2])
        for _ in range(2000)
    ])

    share = counts.sum() / (2000 * 8)
    assert share == pytest.approx(expected_share, abs=0.02)   # matches the spec's proportion
    assert counts.min() != counts.max()             # composition varies; exact proportions give one fixed count


def test_sample_is_seeded():
    """
    Two generators with the same seed give identical a, b and type_names, and
    a different seed gives different values.
    """
    a1, b1, names1 = sample_population(TRAINING, 8, np.random.default_rng(42))
    a2, b2, names2 = sample_population(TRAINING, 8, np.random.default_rng(42))
    a3, b3, names3 = sample_population(TRAINING, 8, np.random.default_rng(43))

    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)
    assert names1 == names2

    assert not np.array_equal(a1, a3)   # a is continuous, so a different seed differs
    assert not np.array_equal(b1, b3)


def test_fixed_population(fixed_ordinary):
    """
    The zero-width test population from tests/conftest.py (the fixed_ordinary
    fixture) gives a = 0.03 and b = 0.05 for every harvester.
    """
    a, b, _ = sample_population(fixed_ordinary, 8, np.random.default_rng(0))

    np.testing.assert_allclose(a, np.full(8, 0.03))
    np.testing.assert_allclose(b, np.full(8, 0.05))
