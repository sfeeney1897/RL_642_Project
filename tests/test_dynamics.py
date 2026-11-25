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


@pytest.mark.parametrize(
    "tau, expected_q1",
    [
        (1.0, 0.02),   # 0.03 - 0.01*1
        (2.0, 0.01),   # 0.03 - 0.01*2
    ],
)
def test_requests_clip_at_zero(tau, expected_q1):
    """
    A harvester priced out by the charge requests exactly 0, never a negative
    amount, while a responsive one requests a - b * tau.

    Suggested input: a = [0.03, 0.03], b = [0.05, 0.01], tau = 1.
    """

    a = np.array([0.03, 0.03])
    b = np.array([0.05, 0.01])

    q = requests(a, b, tau)

    assert q[0] == 0.0                         # priced out (a0 - b0*tau < 0 for tau > 0.6)
    assert np.all(q >= 0)                      # never negative
    assert q[1] == pytest.approx(expected_q1)  # responsive harvester


def test_requests_with_noise():
    """
    The noise goes inside the max: it can lift a request above 0 or push it
    down to 0, but never below 0.

    Suggested input: the same a, b and tau, with noise = [0.03, -0.03].
    """

    a = np.array([0.03, 0.03])
    b = np.array([0.05, 0.01])
    tau = 1.0
    noise = np.array([0.03, -0.03])

    q = requests(a, b, tau, noise)

    assert q[0] == pytest.approx(0.01)   # 0.03 - 0.05 + 0.03: noise lifts it above 0
    assert q[1] == 0.0                   # 0.03 - 0.01 - 0.03 = -0.01: noise pushes it down to 0
    assert np.all(q >= 0)                # never negative


# --- catch_and_allocate: H = min(Q, (1 - epsilon) S), h_i = H q_i / Q ------------------


@pytest.mark.parametrize(
    "q, expected_H",
    [
        ([0.1, 0.1], 0.2),
        ([0.01, 0.28], 0.29),
    ],
    ids=["equal", "uneven"],
)
def test_catch_unconstrained(q, expected_H):
    """
    When total demand fits (Q <= 0.95 S), everyone gets what they asked for:
    H = Q and h = q.

    Suggested input: q = [0.1, 0.1], S = 1, epsilon = 0.05.
    """

    q = np.array(q)
    S = 1
    epsilon = 0.05

    H, h = catch_and_allocate(q, S, epsilon)

    assert H == pytest.approx(expected_H)   # H = Q, cap (0.95) doesn't bind
    np.testing.assert_array_equal(h, q)     # exact: H == Q gives fill rate 1.0, so h == q bitwise


@pytest.mark.parametrize(
    "q, expected_H, expected_h",
    [
        ([0.6, 0.3], 0.475, [19 / 60, 19 / 120]),   # fill rate 0.475 / 0.9
    ],
    ids=["capped"],
)
def test_catch_constrained(q, expected_H, expected_h):
    """
    When demand exceeds what can be caught (Q > 0.95 S), the total is capped at
    H = 0.95 S, the catches add up to H, and each h_i is in proportion to q_i.

    Suggested input: q = [0.6, 0.3], S = 0.5, epsilon = 0.05.
    """

    q = np.array(q)
    S = 0.5
    epsilon = 0.05

    H, h = catch_and_allocate(q, S, epsilon)

    assert H == pytest.approx(expected_H)        # capped at 0.95 * S, not Q = 0.9
    assert h.sum() == pytest.approx(H)           # catches add up to H
    assert h == pytest.approx(expected_h)        # proportional shares, hand-worked
    assert np.all(h <= q)                        # nobody gets more than requested


def test_catch_zero_requests():
    """
    When nobody requests anything (Q = 0), H = 0 and every h_i is 0, with no
    division by zero (a divide warning fails the test, see pytest.ini).

    Suggested input: q = [0, 0], S = 1, epsilon = 0.05.
    """
    q = np.array([0.0, 0.0])

    H, h = catch_and_allocate(q, 1, 0.05)

    assert H == 0.0
    np.testing.assert_array_equal(h, np.array([0.0, 0.0]), strict=True)   # an array of N, not a scalar 0.0


# --- regrowth: S' = X + r X (1 - X / K) -------------------------------------------------


@pytest.mark.parametrize(
    "r, K, expected_peak_X, expected_peak",
    [
        (0.5, 1.0, 0.5, 0.125),   # r K / 4 = 0.5 * 1 / 4
        (0.8, 2.0, 1.0, 0.4),     # r K / 4 = 0.8 * 2 / 4, peak at K/2 = 1
    ],
)
def test_growth_peaks_at_half_K(r, K, expected_peak_X, expected_peak):
    """
    The growth increment regrowth(X) - X is largest at X = K/2, where it equals
    r K / 4. This is the spec's analytical check on the resource model.

    Suggested input: r = 0.5, K = 1, X = np.linspace(0, 1, 101).
    """
    X = np.linspace(0, K, 101)

    increment = regrowth(X, r, K) - X

    assert X[np.argmax(increment)] == pytest.approx(expected_peak_X)   # peak at K/2
    assert increment.max() == pytest.approx(expected_peak)             # r K / 4


@pytest.mark.parametrize("r", [0.1, 0.5, 1.0])
def test_regrowth_stays_in_bounds(r):
    """
    With 0 < r <= 1, the next stock stays in [0, K] for every escapement in
    [0, K]. This invariant is what keeps the observation inside its Box.

    Suggested input: r in {0.1, 0.5, 1.0}, K = 1, X = np.linspace(0, 1, 101).
    """
    K = 1.0
    X = np.linspace(0, 1, 101)

    S_next = regrowth(X, r, K)

    assert np.all(S_next >= 0.0)
    assert np.all(S_next <= K)


# --- reward_terms: (benefit, intervention_cost, depletion_penalty) ----------------------


@pytest.mark.parametrize(
    "tau, expected_cost",
    [
        (1.0, 0.025),    # 0.05 * 1.0 / 2
        (0.5, 0.0125),   # 0.05 * 0.5 / 2
    ],
)
def test_reward_log_benefit_and_cost(tau, expected_cost):
    """
    With h0 = K/N = 0.125, c = 0.05 and tau_max = 2, the benefit is the mean of
    log(1 + h_i / h0), the cost is c * tau / tau_max, and there is no penalty while
    S' >= S_crit. tau_max is pinned at 2 because the pilots raised the default to 3
    (2026-11-25), and the expected costs below are worked out for 2.

    Suggested input: h = one harvester at h0 and seven at 0, tau = 1, S' = 0.5.
    """
    config = FisheryConfig(tau_max=2.0)
    h = np.array([0.125] + [0.0] * 7)

    benefit, cost, penalty = reward_terms(h, tau, 0.5, config)

    assert benefit == pytest.approx(np.log(2) / 8)   # (1/8) * (log 2 + 7 * log 1) = 0.0866; same at both taus
    assert cost == pytest.approx(expected_cost)
    assert penalty == 0.0                            # S' = 0.5 >= S_crit


@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_reward_depletion_penalty(lam):
    """
    When the next stock falls below S_crit = 0.1 K, the penalty is lambda
    (1.0 by default). Exactly at S_crit it is 0, because the spec's indicator
    is 1{S' < S_crit}.

    Suggested input: the same h and tau, with S' = 0.05 and then S' = 0.1.
    """
    config = FisheryConfig(depletion_penalty=lam)
    h = np.array([0.125] + [0.0] * 7)

    _, _, below = reward_terms(h, 1.0, 0.05, config)
    _, _, at = reward_terms(h, 1.0, config.s_crit, config)   # exactly S_crit, avoids 0.1 rounding

    assert config.s_crit == pytest.approx(0.1)   # sanity: S_crit = 0.1 K with K = 1
    assert below == pytest.approx(lam)           # penalty = lambda (1.0 or 2.0)
    assert at == 0.0                             # strict <: no penalty at the threshold


def test_reward_linear_benefit():
    """
    With benefit="linear", the benefit is the mean of h_i / h0. The spec names
    this variant without a formula; this is the linear counterpart of the log
    benefit (log(1 + x) is close to x for small x), and the report should say so.

    Suggested input: FisheryConfig(benefit="linear"), with the same h and tau.
    """
    config = FisheryConfig(benefit="linear", tau_max=2.0)  # pinned as in the log test
    h = np.array([0.125] + [0.0] * 7)

    benefit, cost, penalty = reward_terms(h, 1.0, 0.5, config)

    assert benefit == pytest.approx(0.125)   # (1/8) * (0.125 / 0.125) = 1/8
    assert cost == pytest.approx(0.025)      # the cost term doesn't depend on the benefit variant
    assert penalty == 0.0
