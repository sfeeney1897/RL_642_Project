"""The simulator's physics, as plain functions.

Spec: report/lit_survey.tex, "Transition Function" and "Reward Function". FisheryEnv calls
these in the spec's step order; the informed reference and the tests call them directly.
Nothing else in the project re-implements them.

One step, in order:
    1. tau = charge_from_action(u, tau_max)
    2. q = requests(a, b, tau, noise)
    3. H, h = catch_and_allocate(q, S, epsilon)
    4. X = S - H, then S_next = regrowth(X, r, K)
    5. benefit, cost, penalty = reward_terms(h, tau, S_next, config)
       and the reward is benefit - cost - penalty

Scaffolded by Claude Code. charge_from_action is Claude's; the four functions below it
are Ahad's (Task 2 of the plan).
"""

from __future__ import annotations

import numpy as np

from fishery.config import FisheryConfig


def charge_from_action(u, tau_max: float) -> float:
    """Map a normalized action u in [-1, 1] to a charge tau in [0, tau_max] (spec step 1):
    tau = (tau_max / 2) * (u + 1).

    Out-of-range actions are clipped first, so baselines may pass raw values. Accepts a
    Python float, a NumPy scalar, or an array holding exactly one value.
    """
    values = np.asarray(u, dtype=float).reshape(-1)
    if values.size != 1:
        raise ValueError(f"expected one action value, got {values.size}")
    if not np.isfinite(values[0]):
        raise ValueError(f"action must be finite, got {values[0]}")
    u_clipped = float(np.clip(values[0], -1.0, 1.0))
    return 0.5 * tau_max * (u_clipped + 1.0)


def requests(a: np.ndarray, b: np.ndarray, tau: float, noise: np.ndarray | None = None) -> np.ndarray:
    """
    Each harvester's requested catch at charge tau (spec step 2):

        q_i = max(0, a_i - b_i * tau + eta_i)

    where eta_i is the demand noise of the spec's robustness variant. With
    noise=None, every eta_i is 0.

    Use:
        a: array of N baseline demands a_i > 0.
        b: array of N responsiveness values b_i > 0.
        tau: this step's charge, in [0, tau_max].
        noise: array of N noise draws eta_i, or None.

    Returns:
        q: array of N requests, every entry >= 0.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    eta = 0.0 if noise is None else np.asarray(noise, dtype=float)
    return np.maximum(0.0, a - b * tau + eta)


def catch_and_allocate(q: np.ndarray, stock: float, epsilon: float) -> tuple[float, np.ndarray]:
    """
    Turn the requests into actual catches (spec step 3).

    The total catch is capped so a fraction epsilon of the stock always escapes:

        H = min(Q, (1 - epsilon) * S),   where Q = sum of q_i

    and H is shared in proportion to the requests:

        h_i = H * q_i / Q

    When nobody requests anything (Q == 0), every h_i is 0. Handle that case
    without dividing by zero: pytest.ini turns NumPy's divide warnings into errors.

    Use:
        q: array of N requests q_i >= 0, from requests().
        stock: the current stock S_t.
        epsilon: the uncatchable fraction (0.05 in the spec).

    Returns:
        (H, h): the total catch H as a float, and the array of N catches h_i.
    """

    q = np.asarray(q, dtype=float)
    Q = q.sum()
    H = float(min(Q, (1 - epsilon) * stock))

    if Q == 0:
        h = np.zeros_like(q)
    else:
        # Multiply by the fill rate H / Q (at most 1, and exactly 1.0 when the cap
        # doesn't bind) so rounding can't give anyone more than they requested.
        # (H * q) / Q and H * (q / Q) look equivalent but can overshoot q_i.
        h = (H/Q) * q

    return (H, h)


def regrowth(escapement, r: float, K: float):
    """
    The stock after one step of logistic regrowth (spec step 4):

        S_next = X + r * X * (1 - X / K)

    where X is the escapement S_t - H_t. With 0 < r <= 1 the result stays in
    [0, K] for every X in [0, K]. The tests check that, and that the growth
    increment S_next - X peaks at X = K/2 with value r K / 4.

    Use:
        escapement: X, a float or an array of floats (the tests pass a grid).
        r: the growth rate, 0 < r <= 1.
        K: the carrying capacity.

    Returns:
        S_next, the same shape as escapement.
    """

    X = np.asarray(escapement, dtype=float)
    return X + r * X * (1 - X/K)


def reward_terms(h: np.ndarray, tau: float, next_stock: float, config: FisheryConfig) -> tuple[float, float, float]:
    """
    The three terms of this step's reward (spec "Reward Function"), already weighted:

        benefit           = (1/N) * sum_i log(1 + h_i / h0)   if config.benefit == "log"
                          = (1/N) * sum_i h_i / h0            if config.benefit == "linear"
        intervention_cost = c * tau / tau_max
        depletion_penalty = lambda * 1{S_next < S_crit}

    The env's reward is benefit - intervention_cost - depletion_penalty. Charges are
    transfers within the modeled society, so tau appears only in the cost term, never
    in the benefit. The spec names the linear variant without giving a formula; the one
    above is its linear counterpart, since log(1 + x) is close to x for small x.

    Use:
        h: array of N actual catches h_i.
        tau: this step's charge.
        next_stock: S_{t+1}.
        config: config.h0, config.intervention_cost (c), config.tau_max,
            config.depletion_penalty (lambda), config.s_crit and config.benefit.

    Returns:
        (benefit, intervention_cost, depletion_penalty), three floats.
    """

    h = np.asarray(h, dtype=float)
    x = h / config.h0

    if config.benefit == "log":
        benefit = float(np.mean(np.log1p(x)))
    elif config.benefit == "linear":
        benefit = float(np.mean(x))
    else:
        raise ValueError(f"unknown benefit variant: {config.benefit!r}")

    intervention_cost = float(config.intervention_cost * tau / config.tau_max)
    depletion_penalty = float(config.depletion_penalty * (next_stock < config.s_crit))

    return benefit, intervention_cost, depletion_penalty
