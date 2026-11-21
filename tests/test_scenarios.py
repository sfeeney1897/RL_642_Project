"""Validation scenarios from the spec (Task 5 of the plan).

The default population must deplete the stock with no charge and recover under a
feasible charge, and the catch bookkeeping must hold at every step of an episode.

Scaffolded by Claude Code; Ahad writes the assertions. The fixtures make_env, rollout
and fixed_ordinary come from tests/conftest.py; take them as test arguments.

Run: .venv/bin/python -m pytest tests/test_scenarios.py -q
"""

import numpy as np
import pytest


def test_depletes_without_charge(make_env, rollout, fixed_ordinary):
    """
    With no charge (u = -1, so tau = 0), the fixed population drives a full
    stock (S_0 = K) below S_crit within 50 steps.

    Check by hand first that total demand at tau = 0 (8 * 0.03) exceeds the
    most growth can replace, r K / 4. Then use make_env(population=fixed_ordinary)
    and rollout(env, u=-1.0, steps=50, initial_stock=1.0); each step's info
    has "next_stock".
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_recovers_under_feasible_charge(make_env, rollout, fixed_ordinary):
    """
    At the full charge (u = +1, so tau = tau_max), the fixed population lets a
    depleted stock (S_0 = 0.2 K) recover by the spec's definition: within 50
    steps, the stock is at or above K/2 for 10 consecutive steps.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_bookkeeping_every_step(make_env, rollout):
    """
    Over a whole noisy episode (TRAINING, noise_sigma = 0.01, 200 random steps),
    every step's info is internally consistent:
        sum(harvests) == total_harvest <= total_request
        total_harvest <= (1 - epsilon) * stock
        escapement == stock - total_harvest
        0 <= next_stock <= K
    Compare floats with a tolerance.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")
