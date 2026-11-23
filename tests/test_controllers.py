"""Tests for fishery/controllers.py: the informed escapement reference.

Claude wrote these tests (plan Task 3); Ahad writes the controller logic.
"""

from __future__ import annotations

import numpy as np
import pytest

from fishery import ORDINARY, FisheryConfig, FisheryEnv, PopulationSpec, dynamics
from fishery.controllers import InformedEscapement

# tau_max is pinned so that the pilot runs changing the defaults can't silently move
# these cases out of the regime they test.
CFG = FisheryConfig(tau_max=2.0, fleet_change_prob=0.0)
ALWAYS = FisheryConfig(
    tau_max=2.0, fleet_change_prob=1.0, fleet_turnover=1.0, fleet_change_window=(50, 51)
)
HOLD = np.array([0.0], dtype=np.float32)  # tau = tau_max / 2 on every step
START, MIDWAY = np.array([True]), np.array([False])  # episode_start flags, SB3-style
GRID = np.linspace(0.0, CFG.tau_max, 201)


def obs_with_stock(env, seed, stock_frac):
    """Reset env with seed and return its first observation, with obs[0] (S / K) replaced."""
    obs, _ = env.reset(seed=seed)
    obs = obs.copy()
    obs[0] = stock_frac
    return obs


def stock_of(obs, cfg=CFG):
    return float(obs[0]) * cfg.carrying_capacity


def charge_of(action, cfg=CFG):
    return dynamics.charge_from_action(action[0], cfg.tau_max)


def catch_at(env, tau, S):
    """The catch the env's current fleet would take at charge tau and stock S, without noise."""
    a, b = env.unwrapped.population_params
    q = dynamics.requests(a, b, tau)
    return dynamics.catch_and_allocate(q, S, env.unwrapped.config.epsilon)[0]


@pytest.mark.parametrize(
    "kwargs", [{"target_frac": -0.1}, {"target_frac": 1.1}, {"grid_size": 1}]
)
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        InformedEscapement(FisheryEnv(CFG), **kwargs)


def test_catch_on_grid_matches_the_dynamics():
    env = FisheryEnv(CFG)
    env.reset(seed=0)
    controller = InformedEscapement(env)
    a, b = env.population_params
    for S in (0.0, 0.1, 0.7, 1.0):
        H = controller._catch_on_grid(S, a, b)
        assert isinstance(H, np.ndarray) and H.shape == (201,)
        np.testing.assert_allclose(H, [catch_at(env, tau, S) for tau in GRID], rtol=0, atol=1e-12)


def test_predict_returns_a_valid_action():
    env = FisheryEnv(CFG)
    for controller in (InformedEscapement(env), InformedEscapement(env, frozen=True)):
        for seed in range(3):
            for stock_frac in (0.0, 0.3, 0.7, 1.0):
                obs = obs_with_stock(env, seed, stock_frac)
                action, state = controller.predict(obs, episode_start=START)
                assert isinstance(action, np.ndarray)
                assert action.shape == (1,) and action.dtype == np.float32
                assert env.action_space.contains(action)
                assert state is None


def test_empty_stock_charges_nothing():
    # At S = 0 every charge catches 0, so they all tie, and the cheapest (tau = 0) wins.
    env = FisheryEnv(CFG)
    action, _ = InformedEscapement(env).predict(obs_with_stock(env, 0, 0.0))
    assert action[0] == pytest.approx(-1.0)


def test_catch_hits_the_target_when_reachable():
    env = FisheryEnv(CFG)
    obs = obs_with_stock(env, 0, 0.7)
    S = stock_of(obs)
    target = S - 0.5 * CFG.carrying_capacity  # about 0.2
    assert catch_at(env, CFG.tau_max, S) < target < catch_at(env, 0.0, S)  # reachable
    action, _ = InformedEscapement(env).predict(obs)
    assert catch_at(env, charge_of(action), S) == pytest.approx(target, abs=0.005)


def test_target_follows_target_frac():
    # X* = 0.6 K, so at S = 0.8 the target catch is about 0.2, not the 0.3 that X* = K/2 gives.
    env = FisheryEnv(CFG)
    obs = obs_with_stock(env, 0, 0.8)
    action, _ = InformedEscapement(env, target_frac=0.6).predict(obs)
    S = stock_of(obs)
    assert catch_at(env, charge_of(action), S) == pytest.approx(S - 0.6, abs=0.005)


def test_below_the_target_picks_the_cheapest_charge_with_the_least_catch():
    # S = 0.4 is below X* = 0.5, so the target is 0 and the reference catches as little
    # as it can. Ordinary harvesters all stop requesting once tau > a_i / b_i (at most
    # 0.04 / 0.03 < 2), so many charges catch 0, and the cheapest of them must win.
    ordinary_only = PopulationSpec("ordinary_only", (ORDINARY,), (1.0,))
    env = FisheryEnv(CFG, population=ordinary_only)
    obs = obs_with_stock(env, 0, 0.4)
    H = np.array([catch_at(env, tau, stock_of(obs)) for tau in GRID])
    least = np.flatnonzero(H <= H.min() + 1e-12)
    assert len(least) > 1  # a real tie, so picking the wrong end of it would fail
    action, _ = InformedEscapement(env).predict(obs)
    assert charge_of(action) == pytest.approx(GRID[least[0]], abs=1e-5)


def test_reads_the_stock_from_the_observation():
    # Same seed, so the same fleet: only obs[0] differs between the two observations.
    env = FisheryEnv(CFG)
    controller = InformedEscapement(env)
    obs_low, obs_high = obs_with_stock(env, 0, 0.6), obs_with_stock(env, 0, 0.7)
    for obs in (obs_low, obs_high):
        target = stock_of(obs) - 0.5
        assert catch_at(env, CFG.tau_max, stock_of(obs)) < target < catch_at(env, 0.0, stock_of(obs))
    u_low = controller.predict(obs_low)[0][0]
    u_high = controller.predict(obs_high)[0][0]
    assert u_high < u_low  # more stock above X*, so a bigger target catch, so a lower charge


def test_informed_follows_a_fleet_change_and_frozen_does_not():
    on, off = FisheryEnv(ALWAYS), FisheryEnv(CFG)  # the same seed gives the same reset fleet
    informed, frozen = InformedEscapement(on), InformedEscapement(on, frozen=True)
    reset_fleet = InformedEscapement(off)  # off never changes, so this one knows only the reset fleet
    # Seed 4 because its new fleet's demand differs a lot from the old one (the right charge
    # at S = 0.7 goes from 0.53 to 0.27). At seed 0 the two fleets need the same charge.
    obs, _ = on.reset(seed=4)
    off.reset(seed=4)
    flag = START
    for t in range(50):  # steps 0-49 run on the reset fleet
        obs = obs.copy()
        obs[0] = 0.7
        np.testing.assert_array_equal(
            informed.predict(obs, episode_start=flag)[0],
            frozen.predict(obs, episode_start=flag)[0],
            err_msg=f"step {t}",
        )
        obs = on.step(HOLD)[0]
        flag = MIDWAY
    assert on.step(HOLD)[4]["fleet_changed"]  # step 50: every harvester is replaced
    obs = obs.copy()
    obs[0] = 0.7
    u_informed = informed.predict(obs, episode_start=MIDWAY)[0]
    u_frozen = frozen.predict(obs, episode_start=MIDWAY)[0]
    assert not np.array_equal(u_informed, u_frozen)
    np.testing.assert_array_equal(u_frozen, reset_fleet.predict(obs)[0])
    # The informed reference hits the target with the new fleet.
    S = stock_of(obs)
    assert catch_at(on, charge_of(u_informed), S) == pytest.approx(S - 0.5, abs=0.005)


def test_frozen_recaptures_the_fleet_at_each_episode_start():
    # One frozen controller reused across episodes, as in the pilot runs, must pick up
    # each new episode's fleet when episode_start is set (or on its very first call).
    env = FisheryEnv(CFG)
    frozen, informed = InformedEscapement(env, frozen=True), InformedEscapement(env)
    actions = []
    for i, seed in enumerate((0, 1, 2)):
        obs = obs_with_stock(env, seed, 0.7)
        flag = None if i == 0 else START  # the first call captures even without the flag
        u = frozen.predict(obs, episode_start=flag)[0]
        np.testing.assert_array_equal(u, informed.predict(obs)[0], err_msg=f"seed {seed}")
        actions.append(u[0])
    assert len(set(actions)) == 3  # different fleets, so keeping an old one would fail
