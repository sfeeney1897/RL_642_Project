"""Validation scenarios from the spec (Task 5 of the plan).

A deterministic stand-in population (8 identical harvesters with a = 0.03 and b = 0.05,
the fixed_ordinary fixture) must deplete the stock with no charge and recover under a
feasible charge, and the catch bookkeeping must hold at every step of a noisy TRAINING
episode. The TRAINING mix itself is random, so the pilot runs check its depletion and
recovery across many episodes when they set the final parameters.

Scaffolded by Claude Code; the assertions are Ahad's. The first two tests use the make_env,
rollout and fixed_ordinary fixtures from tests/conftest.py.

Run: .venv/bin/python -m pytest tests/test_scenarios.py -q
"""

import numpy as np
import pytest

from fishery import TRAINING, FisheryConfig, FisheryEnv
from fishery.dynamics import regrowth


def test_depletes_without_charge(make_env, rollout, fixed_ordinary):
    """
    With no charge (u = -1, so tau = 0), the fixed population drives a full
    stock (S_0 = K) below S_crit within 50 steps.

    The test first checks that depletion is expected rather than luck: total
    demand at tau = 0 (8 harvesters * 0.03 = 0.24) exceeds the most growth can
    replace, r K / 4 (0.125 with the defaults). If the pilot runs change r or K so
    that this no longer holds, that first assert fails and says why.
    """
    env = make_env(population=fixed_ordinary, fleet_change_prob=0.0)  # a fixed fleet
    cfg = env.config

    # By hand: at tau = 0 each of the 8 harvesters requests a_i = 0.03, so total
    # demand is 0.24, above the most growth can replace, r K / 4 = 0.125.
    a = fixed_ordinary.types[0].a_range[0]  # 0.03, read from the fixture so the two can't drift
    total_demand = cfg.n_harvesters * a
    max_growth = cfg.growth_rate * cfg.carrying_capacity / 4
    assert total_demand > max_growth

    infos = rollout(env, u=-1.0, steps=50, initial_stock=cfg.carrying_capacity)

    assert len(infos) == 50
    assert min(info["next_stock"] for info in infos) < cfg.s_crit


def test_recovers_under_feasible_charge(make_env, rollout, fixed_ordinary):
    """
    At the full charge (u = +1, so tau = tau_max), the fixed population lets a
    depleted stock (S_0 = 0.2 K) recover by the spec's definition: within 50
    steps, the stock is at or above K/2 for 10 consecutive steps. With the
    defaults, tau_max (2) is above every harvester's shut-off charge a / b = 0.6,
    so nobody fishes and the stock only regrows.
    """
    env = make_env(population=fixed_ordinary, fleet_change_prob=0.0)  # a fixed fleet
    cfg = env.config

    infos = rollout(env, u=1.0, steps=50, initial_stock=0.2 * cfg.carrying_capacity)

    # Longest run of consecutive steps with the stock at or above K/2.
    longest = run = 0
    for info in infos:
        run = run + 1 if info["next_stock"] >= 0.5 * cfg.carrying_capacity else 0
        longest = max(longest, run)

    assert longest >= 10


def test_bookkeeping_every_step():
    """
    Over a whole noisy episode (TRAINING, noise_sigma = 0.01, 200 random steps),
    every step's info is internally consistent:
        sum(harvests) == total_harvest <= total_request
        total_harvest <= (1 - epsilon) * stock
        escapement == stock - total_harvest
        0 <= next_stock <= K
        harvests <= requests, exactly (the fill-rate order guarantees it)
        next_stock == regrowth(escapement, r, K), with the config's r and K
        each step's stock == the previous step's next_stock (S_0 for the first step)
    Compare floats with a tolerance, except harvests <= requests.
    """
    cfg = FisheryConfig(noise_sigma=0.01, fleet_change_prob=1.0)
    env = FisheryEnv(config=cfg, population=TRAINING)
    _, reset_info = env.reset(seed=0)
    # Changes are off by default since 2026-11-25, so ask for one, so the bookkeeping is
    # also checked across a fleet change.
    assert reset_info["fleet_change_step"] is not None
    # A separate generator for the actions, so they never touch the env's own draws.
    rng = np.random.default_rng(0)
    tol = 1e-9
    previous_next_stock = reset_info["stock"]  # S_0, so the first step's start is checked too

    for t in range(cfg.max_steps):
        action = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        _, _, _, truncated, info = env.step(action)

        H = info["total_harvest"]
        assert np.sum(info["harvests"]) == pytest.approx(H, abs=tol), f"step {t}"
        assert H <= info["total_request"] + tol, f"step {t}"
        assert H <= (1 - cfg.epsilon) * info["stock"] + tol, f"step {t}"
        assert info["escapement"] == pytest.approx(info["stock"] - H, abs=tol), f"step {t}"
        assert -tol <= info["next_stock"] <= cfg.carrying_capacity + tol, f"step {t}"

        # Nobody gets more than they requested; exact, no tolerance (fill-rate fix).
        assert np.all(info["harvests"] <= info["requests"]), f"step {t}"

        # S' = regrowth(X, r, K) from the config's own r and K, so swapped arguments are caught.
        expected_next = float(regrowth(info["escapement"], cfg.growth_rate, cfg.carrying_capacity))
        assert info["next_stock"] == pytest.approx(expected_next, abs=tol), f"step {t}"

        # Stock continuity: this step starts where the last one ended.
        assert info["stock"] == pytest.approx(previous_next_stock, abs=tol), f"step {t}"
        previous_next_stock = info["next_stock"]

    assert truncated  # the 200th step ends the episode
