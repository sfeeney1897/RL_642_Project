"""Checks for population sampling in fishery/populations.py (Task 3 of the plan).

Scaffolded by Claude Code; Ahad writes the assertions. First decide the composition rule
described in sample_population's docstring (exact proportions or a random draw), because
test_sample_composition checks whichever one you choose.

Run: .venv/bin/python -m pytest tests/test_populations.py -q
"""

import numpy as np
import pytest

from fishery import AGGRESSIVE, ORDINARY, TRAINING, sample_population


def test_sample_shapes_and_ranges():
    """
    Sampling TRAINING with n = 8 returns a, b and type_names, each of length 8,
    and every a_i and b_i lies inside the ranges of harvester i's type.

    Suggested input: rng = np.random.default_rng(0). Match each name in
    type_names against ORDINARY.name and AGGRESSIVE.name to find its ranges.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_sample_composition():
    """
    The composition follows the rule you chose:
      - exact proportions: TRAINING with n = 8 gives 6 ordinary and 2 aggressive
        for every seed (try 20 seeds);
      - random draw: over 2,000 sampled harvesters, the aggressive share is
        0.25 +/- 0.02.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_sample_is_seeded():
    """
    Two generators with the same seed give identical a, b and type_names, and
    a different seed gives different values.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_fixed_population(fixed_ordinary):
    """
    The zero-width test population from tests/conftest.py (the fixed_ordinary
    fixture) gives a = 0.03 and b = 0.05 for every harvester.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")
