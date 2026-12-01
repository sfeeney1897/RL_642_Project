"""Tests for fishery/controllers.py: the informed escapement reference, the constant
charge and the fleet-blind rule.

Claude wrote these tests: the informed reference's in plan Task 3, and the others on
2026-11-25. Ahad wrote the informed reference's logic.
"""

from __future__ import annotations

import numpy as np
import pytest

from fishery import ORDINARY, FisheryConfig, FisheryEnv, PopulationSpec, dynamics
from fishery.controllers import AdaptiveFeedback, ConstantCharge, FleetBlindEscapement, InformedEscapement, StockRule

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


# --- ConstantCharge and FleetBlindEscapement (Claude, 2026-11-25) -----------------------------


@pytest.mark.parametrize("tau, u", [(0.0, -1.0), (0.5, -0.5), (1.0, 0.0), (2.0, 1.0)])
def test_constant_charge_sends_the_matching_action(tau, u):
    env = FisheryEnv(CFG)
    action, state = ConstantCharge(env, tau).predict(obs_with_stock(env, 0, 0.7), episode_start=START)
    assert action.shape == (1,) and action.dtype == np.float32 and state is None
    assert action[0] == pytest.approx(u)
    assert charge_of(action) == pytest.approx(tau, abs=1e-6)


@pytest.mark.parametrize("tau", [-0.01, 2.01])
def test_constant_charge_rejects_charges_outside_the_range(tau):
    with pytest.raises(ValueError):
        ConstantCharge(FisheryEnv(CFG), tau)


def test_constant_charge_returns_a_fresh_action_each_call():
    # A caller that changes a returned action in place must not change the next one.
    controller = ConstantCharge(FisheryEnv(CFG), 1.0)
    first = controller.predict(None)[0]
    first[0] = 0.9
    assert controller.predict(None)[0][0] == pytest.approx(0.0)


def test_fleet_blind_assumes_the_specs_average_fleet():
    # TRAINING with N = 8 expects 6 ordinary harvesters at their range midpoints (0.03, 0.045)
    # and 2 aggressive ones at (0.06, 0.03). Each type is one weighted entry.
    blind = FleetBlindEscapement(FisheryEnv(CFG))
    np.testing.assert_allclose(blind.assumed_a, [6 * 0.03, 2 * 0.06])
    np.testing.assert_allclose(blind.assumed_b, [6 * 0.045, 2 * 0.03])
    ordinary_only = PopulationSpec("ordinary_only", (ORDINARY,), (1.0,))
    only = FleetBlindEscapement(FisheryEnv(CFG), spec=ordinary_only)
    np.testing.assert_allclose(only.assumed_a, [8 * 0.03])
    np.testing.assert_allclose(only.assumed_b, [8 * 0.045])


def test_fleet_blind_returns_a_valid_action():
    env = FisheryEnv(CFG)
    blind = FleetBlindEscapement(env)
    for stock_frac in (0.0, 0.3, 0.7, 1.0):
        action, state = blind.predict(obs_with_stock(env, 0, stock_frac), episode_start=START)
        assert action.shape == (1,) and action.dtype == np.float32 and state is None
        assert env.action_space.contains(action)


def test_fleet_blind_ignores_the_episodes_fleet():
    env = FisheryEnv(CFG)
    blind, informed = FleetBlindEscapement(env), InformedEscapement(env)
    blind_actions, informed_actions = set(), set()
    for seed in range(5):
        obs = obs_with_stock(env, seed, 0.7)  # each seed draws a different fleet
        blind_actions.add(float(blind.predict(obs)[0][0]))
        informed_actions.add(float(informed.predict(obs)[0][0]))
    assert len(informed_actions) > 1  # the fleets really differ ...
    assert len(blind_actions) == 1  # ... and the fleet-blind rule doesn't notice


def test_fleet_blind_matches_informed_when_the_fleet_is_the_average_one():
    # Give the env exactly the fleet the rule assumes. Knowing the fleet and assuming it are
    # then the same, so both rules see the same catch curve and pick the same charge.
    env = FisheryEnv(CFG)
    env.reset(seed=0)
    env.replace_harvesters(
        range(8), [0.03] * 6 + [0.06] * 2, [0.045] * 6 + [0.03] * 2, ["ordinary"] * 6 + ["aggressive"] * 2
    )
    blind, informed = FleetBlindEscapement(env), InformedEscapement(env)
    a, b = env.population_params
    obs = np.zeros(1 + 2 * env.history_len, dtype=np.float32)  # both rules read only obs[0]
    for S in np.linspace(0.0, 1.0, 41):
        np.testing.assert_allclose(
            blind._catch_on_grid(S, blind.assumed_a, blind.assumed_b),
            informed._catch_on_grid(S, a, b),
            rtol=0,
            atol=1e-12,
        )
        obs[0] = S
        assert charge_of(blind.predict(obs)[0]) == pytest.approx(charge_of(informed.predict(obs)[0]), abs=1e-6)


# --- Fixes from the PR #3 review (Claude, 2026-11-25) ----------------------------------------


def test_informed_uses_the_new_fleet_on_the_change_step_itself():
    # step() swaps the harvesters before computing step 50's requests, so the fleet that
    # fishes on step 50 is the new one. predict runs before step(), so the informed
    # reference must look ahead to a change that's due, not read the fleet that's leaving.
    env = FisheryEnv(ALWAYS)  # every harvester is replaced at the start of step 50
    informed = InformedEscapement(env)
    obs, _ = env.reset(seed=4)
    for _ in range(50):
        obs = env.step(HOLD)[0]  # steps 0-49 have run, so the next step() is the change step
    obs = obs.copy()
    obs[0] = 0.7
    u_at_change = informed.predict(obs, episode_start=MIDWAY)[0]
    old_a, old_b = env.population_params
    assert env.step(HOLD)[4]["fleet_changed"]
    new_a, new_b = env.population_params
    reference = InformedEscapement(env)
    expected_new = reference._choose_charge(0.7, new_a, new_b)
    assert expected_new != reference._choose_charge(0.7, old_a, old_b)  # the fleets need different charges
    assert charge_of(u_at_change) == pytest.approx(expected_new, abs=1e-6)


def test_frozen_recaptures_at_a_new_episode_even_without_the_flag():
    # A hand-written loop may never pass episode_start. The frozen reference must still
    # take each new episode's fleet, which it can tell from the env being at step 0.
    env = FisheryEnv(CFG)
    frozen, informed = InformedEscapement(env, frozen=True), InformedEscapement(env)
    for seed in (0, 1, 2):
        obs = obs_with_stock(env, seed, 0.7)  # a reset, so step 0 of a new fleet
        np.testing.assert_array_equal(frozen.predict(obs)[0], informed.predict(obs)[0], err_msg=f"seed {seed}")


# --- The stock-rule and adaptive-feedback baselines (Claude, 2026-11-25) ---------------------


def test_stock_rule_charges_tau_top_low_nothing_high_and_linear_between():
    rule = StockRule(FisheryEnv(CFG), s_lo=0.2, s_hi=0.6, tau_top=1.5)
    assert rule.charge(0.0) == rule.charge(0.2) == 1.5
    assert rule.charge(0.6) == rule.charge(1.0) == 0.0
    assert rule.charge(0.4) == pytest.approx(0.75)
    assert rule.charge(0.3) == pytest.approx(1.125)


def test_stock_rule_reads_only_the_stock():
    env = FisheryEnv(CFG)
    rule = StockRule(env, s_lo=0.2, s_hi=0.6, tau_top=1.5)
    a = obs_with_stock(env, 0, 0.3)
    b = a.copy()
    b[1:] = 0.5  # the same stock with a different history
    np.testing.assert_array_equal(rule.predict(a)[0], rule.predict(b)[0])
    assert charge_of(rule.predict(a)[0]) == pytest.approx(1.125, abs=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s_lo": 0.6, "s_hi": 0.6, "tau_top": 1.0},
        {"s_lo": -0.1, "s_hi": 0.5, "tau_top": 1.0},
        {"s_lo": 0.1, "s_hi": 1.1, "tau_top": 1.0},
        {"s_lo": 0.1, "s_hi": 0.5, "tau_top": 2.5},  # above CFG's tau_max = 2
    ],
)
def test_stock_rule_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        StockRule(FisheryEnv(CFG), **kwargs)


@pytest.mark.parametrize("history_len", [5, 1])
def test_adaptive_feedback_follows_the_spec_formula_on_a_real_episode(history_len):
    # Through Sean's harness. Step 0 charges tau_init. After that, each charge must be
    #   clip(tau_{t-1} + k (X* - X_{t-1}) / K, 0, tau_max), with X_{t-1} = S_{t-1} - H_{t-1}
    # computed from the logged stock and catch, for both observation layouts.
    from evaluation import run_episode

    env = FisheryEnv(CFG, history_len=history_len)
    k, x_target, tau_init = 4.0, 0.5, 1.0
    log = run_episode(env, AdaptiveFeedback(env, k=k, x_target=x_target, tau_init=tau_init), seed=3)
    assert log.charges[0] == pytest.approx(tau_init, abs=1e-6)
    clipped = 0
    for t in range(1, log.length):
        escapement = log.stocks[t - 1] - log.total_harvests[t - 1]
        raw = log.charges[t - 1] + k * (x_target - escapement) / CFG.carrying_capacity
        clipped += not 0.0 <= raw <= CFG.tau_max
        assert log.charges[t] == pytest.approx(np.clip(raw, 0.0, CFG.tau_max), abs=1e-5), f"step {t}"
    assert log.length == 200


def test_adaptive_feedback_restarts_at_each_episode_start():
    # One instance reused across episodes, as in the harness: every episode's first step
    # charges tau_init, not a charge left over from the last episode.
    from evaluation import evaluate

    env = FisheryEnv(CFG)
    for log in evaluate(env, AdaptiveFeedback(env, k=4.0, x_target=0.5, tau_init=0.5), seeds=[0, 1, 2]):
        assert log.charges[0] == pytest.approx(0.5, abs=1e-6)


def test_adaptive_feedback_restarts_on_a_zero_history_without_the_flag():
    # A loop that never passes episode_start: the all-zero history right after a reset
    # is enough to restart it.
    env = FisheryEnv(CFG)
    rule = AdaptiveFeedback(env, k=4.0, x_target=0.5, tau_init=0.5)
    for seed in (0, 1):
        obs, _ = env.reset(seed=seed)
        assert charge_of(rule.predict(obs)[0]) == pytest.approx(0.5, abs=1e-6)
        for _ in range(5):
            obs = env.step(rule.predict(obs)[0])[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": -1.0, "x_target": 0.5, "tau_init": 0.0},
        {"k": 1.0, "x_target": 1.2, "tau_init": 0.0},
        {"k": 1.0, "x_target": 0.5, "tau_init": 2.5},  # above CFG's tau_max = 2
    ],
)
def test_adaptive_feedback_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        AdaptiveFeedback(FisheryEnv(CFG), **kwargs)


def test_make_baselines_builds_the_four_tuned_baselines():
    from fishery.controllers import TUNED, make_baselines

    env = FisheryEnv()  # the defaults, which the baselines were tuned on
    b = make_baselines(env)
    assert list(b) == ["no_charge", "constant", "stock_rule", "adaptive"]
    assert b["no_charge"].tau == 0.0 and b["constant"].tau == TUNED["constant"]["tau"]
    assert (b["stock_rule"].s_lo, b["stock_rule"].s_hi, b["stock_rule"].tau_top) == tuple(TUNED["stock_rule"].values())
    assert (b["adaptive"].k, b["adaptive"].x_target, b["adaptive"].tau_init) == tuple(TUNED["adaptive"].values())
    assert make_baselines(env)["adaptive"] is not b["adaptive"]  # a new instance every call
