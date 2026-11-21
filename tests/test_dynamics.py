"""Physics checks for fishery/dynamics.py (Task 2 of the plan).

Scaffolded by Claude Code; Ahad writes the assertions. For each function, in order:
write its tests, run them and watch them fail, then write the function and watch them pass.
Each docstring says what the test must establish and suggests inputs that hit one branch.
Work out the expected values by hand from the formulas.

Tips: compare floats with pytest.approx(...) or np.testing.assert_allclose(...).
pytest.ini turns NumPy RuntimeWarnings (such as dividing 0 by 0) into errors.

Run: .venv/bin/python -m pytest tests/test_dynamics.py -q
"""

import numpy as np
import pytest

from fishery import FisheryConfig
from fishery.dynamics import catch_and_allocate, regrowth, requests, reward_terms


# --- requests: q_i = max(0, a_i - b_i * tau + eta_i) -------------------------------------


def test_requests_clip_at_zero():
    """
    A harvester priced out by the charge requests exactly 0, never a negative
    amount, while a responsive one requests a - b * tau.

    Suggested input: a = [0.03, 0.03], b = [0.05, 0.01], tau = 1.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_requests_with_noise():
    """
    The noise goes inside the max: it can lift a request above 0 or push it
    down to 0, but never below 0.

    Suggested input: the same a, b and tau, with noise = [0.03, -0.03].
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


# --- catch_and_allocate: H = min(Q, (1 - epsilon) S), h_i = H q_i / Q ------------------


def test_catch_unconstrained():
    """
    When total demand fits (Q <= 0.95 S), everyone gets what they asked for:
    H = Q and h = q.

    Suggested input: q = [0.1, 0.1], S = 1, epsilon = 0.05.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_catch_constrained():
    """
    When demand exceeds what can be caught (Q > 0.95 S), the total is capped at
    H = 0.95 S, the catches add up to H, and each h_i is in proportion to q_i.

    Suggested input: q = [0.6, 0.3], S = 0.5, epsilon = 0.05.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_catch_zero_requests():
    """
    When nobody requests anything (Q = 0), H = 0 and every h_i is 0, with no
    division by zero (a divide warning fails the test, see pytest.ini).

    Suggested input: q = [0, 0], S = 1, epsilon = 0.05.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


# --- regrowth: S' = X + r X (1 - X / K) -------------------------------------------------


def test_growth_peaks_at_half_K():
    """
    The growth increment regrowth(X) - X is largest at X = K/2, where it equals
    r K / 4. This is the spec's analytical check on the resource model.

    Suggested input: r = 0.5, K = 1, X = np.linspace(0, 1, 101).
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_regrowth_stays_in_bounds():
    """
    With 0 < r <= 1, the next stock stays in [0, K] for every escapement in
    [0, K]. This invariant is what keeps the observation inside its Box.

    Suggested input: r in {0.1, 0.5, 1.0}, K = 1, X = np.linspace(0, 1, 101).
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


# --- reward_terms: (benefit, intervention_cost, depletion_penalty) ----------------------


def test_reward_log_benefit_and_cost():
    """
    With the default config (h0 = K/N = 0.125, c = 0.05, tau_max = 2), the
    benefit is the mean of log(1 + h_i / h0), the cost is c * tau / tau_max,
    and there is no penalty while S' >= S_crit.

    Suggested input: h = one harvester at h0 and seven at 0, tau = 1, S' = 0.5.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_reward_depletion_penalty():
    """
    When the next stock falls below S_crit = 0.1 K, the penalty is lambda
    (1.0 by default). Exactly at S_crit it is 0, because the spec's indicator
    is 1{S' < S_crit}.

    Suggested input: the same h and tau, with S' = 0.05 and then S' = 0.1.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")


def test_reward_linear_benefit():
    """
    With benefit="linear", the benefit is the mean of h_i / h0. The spec names
    this variant without a formula; this is the linear counterpart of the log
    benefit (log(1 + x) is close to x for small x), and the report should say so.

    Suggested input: FisheryConfig(benefit="linear"), with the same h and tau.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pytest.fail("TODO: write this test")
