"""API checks for FisheryEnv: the "autograder" for the interface in docs/design/fishery-env.md.

Written with the scaffold (Claude Code). The configuration tests pass as soon as the
scaffold exists. The rest exercise Ahad's Tasks 2-4 (dynamics, population sampling,
the reset history, step), so they fail until those are done. When this whole file
passes, the interface is ready for Sean (Handoff 1).

Run: .venv/bin/python -m pytest tests/test_env.py -q

AI use: OpenAI Codex added the checks on values that aren't finite on 2026-12-02, at Ahad's
request, and Claude Code merged them into the tests that were here.
"""

from __future__ import annotations

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gymnasium_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from fishery import (
    AGGRESSIVE,
    AGGRESSIVE_HEAVY,
    ORDINARY,
    TRAINING,
    FisheryConfig,
    FisheryEnv,
    HarvesterType,
    PopulationSpec,
    sample_population,
)
from fishery.dynamics import charge_from_action

RESET_INFO_KEYS = {"stock", "a", "b", "types", "fleet_change_step"}
STEP_INFO_KEYS = {
    "stock",
    "charge",
    "requests",
    "total_request",
    "harvests",
    "total_harvest",
    "escapement",
    "next_stock",
    "benefit",
    "intervention_cost",
    "depletion_penalty",
    "depleted",
    "fleet_changed",
}


def random_action(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=1).astype(np.float32)


# --- Configuration objects (pass once the scaffold exists) --------------------------


def test_config_defaults_match_spec():
    cfg = FisheryConfig()
    assert cfg.n_harvesters == 8
    assert cfg.max_steps == 200
    assert cfg.epsilon == 0.05
    assert cfg.s_crit == pytest.approx(0.1 * cfg.carrying_capacity)
    assert cfg.h0 == pytest.approx(cfg.carrying_capacity / cfg.n_harvesters)
    assert cfg.initial_stock_range == (0.2, 1.0)
    assert cfg.benefit == "log"


@pytest.mark.parametrize(
    "field, value",
    [
        ("growth_rate", 0.0),
        ("growth_rate", 1.5),  # r > 1 would let the stock overshoot K
        ("epsilon", 1.0),
        ("tau_max", 0.0),
        ("tau_max", float("inf")),
        ("carrying_capacity", float("inf")),
        ("intervention_cost", float("inf")),
        ("depletion_penalty", float("inf")),
        ("noise_sigma", -0.1),
        ("noise_sigma", float("nan")),
        ("growth_noise_sigma", float("inf")),
        ("benefit", "quadratic"),
        ("n_harvesters", 8.5),
        ("max_steps", 0),
        ("max_steps", 200.5),
        ("initial_stock_range", (0.5, 0.2)),
    ],
)
def test_config_rejects_out_of_range_values(field, value):
    with pytest.raises(ValueError, match=field):
        FisheryConfig(**{field: value})


def test_fleet_change_defaults():
    # Set by the pilots (pilots/results/chosen.json). Training has no changes (2026-11-25).
    cfg = FisheryConfig()
    assert cfg.fleet_change_prob == 0.0
    assert cfg.fleet_change_window == (50, 150)
    assert cfg.fleet_turnover == 0.5


@pytest.mark.parametrize(
    "field, value",
    [
        ("fleet_change_prob", -0.1),
        ("fleet_change_prob", 1.1),
        ("fleet_turnover", -0.1),
        ("fleet_turnover", 1.1),
        ("fleet_change_window", (150, 50)),  # lo must be below hi
        ("fleet_change_window", (-1, 10)),  # no step before 0
        ("fleet_change_window", (0, 201)),  # no step at or after max_steps = 200
        ("fleet_change_window", (50.5, 100)),  # steps are integers
    ],
)
def test_config_rejects_bad_fleet_change_settings(field, value):
    # Changes on, so the window must also fit in the episode (training's default is off).
    with pytest.raises(ValueError):
        FisheryConfig(**{"fleet_change_prob": 0.5, field: value})


def test_population_specs_validate():
    assert sum(TRAINING.proportions) == pytest.approx(1.0)
    assert sum(AGGRESSIVE_HEAVY.proportions) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PopulationSpec("bad", (ORDINARY, AGGRESSIVE), (0.5, 0.4))  # shares don't sum to 1
    with pytest.raises(ValueError):
        PopulationSpec("bad", (ORDINARY,), (0.5, 0.5))  # one share per type
    with pytest.raises(ValueError):
        HarvesterType("bad", a_range=(0.04, 0.02), b_range=(0.03, 0.06))  # low > high


def test_population_spec_accepts_only_what_sampling_accepts():
    # rng.choice rejects probabilities whose sum is off by more than about 1.5e-8, so a spec
    # that slightly misses 1 must fail when it is created, not at the first reset. Sums that
    # miss 1 only by float rounding (0.1 + 0.2 + 0.7) must still be accepted and sampled.
    third = HarvesterType("third", a_range=(0.03, 0.05), b_range=(0.01, 0.02))
    with pytest.raises(ValueError):
        PopulationSpec("bad", (ORDINARY, AGGRESSIVE, third), (0.33333, 0.33333, 0.33333))
    for proportions in [(0.1, 0.2, 0.7), (1 / 3, 1 / 3, 1 / 3)]:
        spec = PopulationSpec("ok", (ORDINARY, AGGRESSIVE, third), proportions)
        sample_population(spec, 8, np.random.default_rng(0))


@pytest.mark.parametrize(
    "u, fraction_of_tau_max", [(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0), (5.0, 1.0), (-3.0, 0.0)]
)
def test_charge_from_action_maps_and_clips(u, fraction_of_tau_max):
    assert charge_from_action(u, tau_max=2.0) == pytest.approx(2.0 * fraction_of_tau_max)


def test_charge_from_action_accepts_one_value_in_any_shape():
    for u in (0.5, np.float32(0.5), np.array(0.5), np.array([0.5], dtype=np.float32)):
        assert charge_from_action(u, tau_max=2.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        charge_from_action(np.array([0.1, 0.2]), tau_max=2.0)
    with pytest.raises(ValueError):
        charge_from_action(float("nan"), tau_max=2.0)


@pytest.mark.parametrize("history_len, obs_size", [(5, 11), (1, 3)])
def test_spaces_match_design(history_len, obs_size):
    env = FisheryEnv(history_len=history_len)
    assert env.action_space == gymnasium.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    assert env.observation_space == gymnasium.spaces.Box(
        0.0, 1.0, shape=(obs_size,), dtype=np.float32
    )


def test_registered_as_fishery_v0():
    env = gymnasium.make("Fishery-v0", history_len=1)
    assert env.observation_space.shape == (3,)
    env.close()


# --- The Gymnasium API (pass after Tasks 2-4) --------------------------------------------


@pytest.mark.parametrize("history_len", [5, 1])
def test_gymnasium_env_checker(history_len):
    gymnasium_check_env(FisheryEnv(history_len=history_len), skip_render_check=True)


@pytest.mark.parametrize("history_len", [5, 1])
def test_sb3_env_checker(history_len):
    sb3_check_env(FisheryEnv(history_len=history_len), warn=True)


def test_reset_info_and_initial_stock_option():
    env = FisheryEnv()
    obs, info = env.reset(seed=0, options={"initial_stock": 0.2})
    assert set(info) == RESET_INFO_KEYS
    assert info["stock"] == pytest.approx(0.2)
    assert obs[0] == pytest.approx(0.2)
    assert len(info["a"]) == len(info["b"]) == len(info["types"]) == 8
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"initial_stock": 1.5})


def test_initial_stock_is_drawn_from_the_training_range():
    env = FisheryEnv()
    stocks = [env.reset(seed=seed)[1]["stock"] for seed in range(200)]
    assert min(stocks) >= 0.2 and max(stocks) <= 1.0
    assert max(stocks) - min(stocks) > 0.6  # spread across the range, not stuck at one value


def test_population_does_not_depend_on_the_initial_stock_option():
    # The same seed gives the same harvesters whether S_0 is drawn or set, so evaluation
    # scenarios that change only S_0 (healthy vs depleted) compare the same fisheries.
    env = FisheryEnv()
    _, drawn = env.reset(seed=7)
    _, given = env.reset(seed=7, options={"initial_stock": 0.5})
    np.testing.assert_array_equal(drawn["a"], given["a"])
    np.testing.assert_array_equal(drawn["b"], given["b"])
    assert drawn["types"] == given["types"]


def test_bad_initial_stock_leaves_the_episode_unchanged():
    env = FisheryEnv()
    _, before = env.reset(seed=3)
    with pytest.raises(ValueError):
        env.reset(options={"initial_stock": 1.5})
    a, b = env.population_params
    np.testing.assert_array_equal(a, before["a"])
    np.testing.assert_array_equal(b, before["b"])


def test_step_info_keys_and_reward_decomposition():
    env = FisheryEnv(config=FisheryConfig(noise_sigma=0.01))
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(50):
        _, reward, _, _, info = env.step(random_action(rng))
        assert set(info) == STEP_INFO_KEYS
        assert isinstance(reward, float)
        assert reward == pytest.approx(
            info["benefit"] - info["intervention_cost"] - info["depletion_penalty"]
        )
        assert info["depleted"] == (info["next_stock"] < env.config.s_crit)


def test_never_terminates_and_truncates_exactly_at_max_steps():
    env = FisheryEnv()
    env.reset(seed=0)
    for t in range(1, env.config.max_steps + 1):
        # u = -1 means tau = 0: the stock collapses, and the episode still must not terminate.
        _, _, terminated, truncated, _ = env.step(np.array([-1.0], dtype=np.float32))
        assert not terminated
        assert bool(truncated) == (t == env.config.max_steps)


# --- The plan's Review Focus (pass after Tasks 2-4) -----------------------------------


@pytest.mark.parametrize(
    "action", [5.0, np.float32(-3.0), np.array([0.25]), np.array([2.0], dtype=np.float32)]
)
def test_action_is_clipped_and_shape_tolerant(action):
    env = FisheryEnv()
    env.reset(seed=0)
    _, _, _, _, info = env.step(action)
    assert info["charge"] == pytest.approx(charge_from_action(action, env.config.tau_max))
    assert 0.0 <= info["charge"] <= env.config.tau_max


@pytest.mark.parametrize("k", [5, 1])
def test_history_is_most_recent_first(k):
    env = FisheryEnv(history_len=k)
    cfg = env.config
    env.reset(seed=0)
    _, _, _, _, first = env.step(np.array([-0.5], dtype=np.float32))
    obs, _, _, _, second = env.step(np.array([0.5], dtype=np.float32))
    assert obs[0] == pytest.approx(second["next_stock"] / cfg.carrying_capacity)
    assert obs[1] == pytest.approx(second["total_harvest"] / cfg.carrying_capacity)  # H[t-1]
    assert obs[1 + k] == pytest.approx(second["charge"] / cfg.tau_max)  # tau[t-1]
    if k >= 2:
        assert obs[2] == pytest.approx(first["total_harvest"] / cfg.carrying_capacity)  # H[t-2]
        assert obs[2 + k] == pytest.approx(first["charge"] / cfg.tau_max)  # tau[t-2]


@pytest.mark.parametrize("k", [5, 1])
def test_history_starts_as_zeros_every_episode(k):
    # Modeling choice 1 (docs/design/fishery-env.md): before the first step the history is all
    # zeros, so the first observation is [S_0/K, 0, ..., 0]. A later reset must clear the
    # history the previous episode left behind, or information would leak across episodes.
    env = FisheryEnv(history_len=k)
    zeros = np.zeros(2 * k, dtype=np.float32)
    obs, info = env.reset(seed=0)
    assert obs[0] == pytest.approx(info["stock"] / env.config.carrying_capacity)
    np.testing.assert_array_equal(obs[1:], zeros)
    for _ in range(3):
        obs, *_ = env.step(np.array([0.0], dtype=np.float32))  # tau = tau_max / 2
    assert np.any(obs[1:] != 0)  # the history filled up, so the next reset has something to clear
    obs, _ = env.reset(seed=1)
    np.testing.assert_array_equal(obs[1:], zeros)


def test_observation_shows_the_actual_catch_not_the_requests():
    # Decided 2026-11-21 (CLAUDE.md, design doc): the history holds the actual catch H, not the
    # requested Q. They differ only when the cap binds, so start from a depleted stock at tau = 0.
    env = FisheryEnv()
    env.reset(seed=0, options={"initial_stock": 0.05})
    obs, _, _, _, info = env.step(np.array([-1.0], dtype=np.float32))
    assert info["total_harvest"] < info["total_request"]  # the cap binds
    assert obs[1] == pytest.approx(info["total_harvest"] / env.config.carrying_capacity)


def test_noise_is_drawn_per_harvester(fixed_ordinary):
    # The spec's eta_i is one draw per harvester. The harvesters here are identical and tau = 0
    # clips nobody, so any spread in the requests comes from the noise: one shared draw would
    # give eight equal requests.
    env = FisheryEnv(FisheryConfig(noise_sigma=0.01), population=fixed_ordinary)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([-1.0], dtype=np.float32))
    assert np.unique(info["requests"]).size == env.config.n_harvesters


def test_same_seed_same_episode(make_env, rollout):
    first = rollout(make_env(noise_sigma=0.01), steps=50, seed=7)
    again = rollout(make_env(noise_sigma=0.01), steps=50, seed=7)
    other = rollout(make_env(noise_sigma=0.01), steps=50, seed=8)
    for x, y in zip(first, again):
        assert x["next_stock"] == y["next_stock"]
        np.testing.assert_array_equal(x["harvests"], y["harvests"])
    assert any(x["next_stock"] != z["next_stock"] for x, z in zip(first, other))


@pytest.mark.parametrize("growth_rate", [0.5, 1.0])
def test_observations_stay_in_bounds(growth_rate):
    env = FisheryEnv(config=FisheryConfig(growth_rate=growth_rate, noise_sigma=0.01))
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs), obs
        rng = np.random.default_rng(seed)
        truncated = False
        while not truncated:
            obs, _, _, truncated, _ = env.step(random_action(rng))
            assert env.observation_space.contains(obs), obs


def test_info_arrays_are_copies():
    env = FisheryEnv()
    _, reset_info = env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    saved_a, saved_harvests = reset_info["a"].copy(), info["harvests"].copy()
    env.replace_harvesters([0], a=0.5, b=0.01)
    env.step(np.array([0.0], dtype=np.float32))
    np.testing.assert_array_equal(reset_info["a"], saved_a)
    np.testing.assert_array_equal(info["harvests"], saved_harvests)


def test_replace_harvesters_swaps_only_the_given_indices():
    env = FisheryEnv()
    env.reset(seed=0)
    a_before, b_before = env.population_params
    env.replace_harvesters([0, 1], a=0.5, b=0.01)
    a_after, b_after = env.population_params
    np.testing.assert_array_equal(a_after[:2], [0.5, 0.5])
    np.testing.assert_array_equal(b_after[:2], [0.01, 0.01])
    np.testing.assert_array_equal(a_after[2:], a_before[2:])
    np.testing.assert_array_equal(b_after[2:], b_before[2:])
    _, _, _, _, info = env.step(np.array([-1.0], dtype=np.float32))  # tau = 0, so request = a
    assert info["requests"][0] == pytest.approx(0.5)


def test_replace_harvesters_accepts_one_type_name_per_index():
    # Newcomers in a fleet change can be of different types, so each index gets its own name.
    env = FisheryEnv()
    env.reset(seed=0)
    env.replace_harvesters(
        [0, 1], a=[0.05, 0.06], b=[0.03, 0.03], type_name=["ordinary", "aggressive"]
    )
    assert env._types[:2] == ["ordinary", "aggressive"]
    with pytest.raises(ValueError):
        env.replace_harvesters([0, 1], a=0.05, b=0.03, type_name=["ordinary"])  # one name per index


@pytest.mark.parametrize("bad", [{"a": float("nan")}, {"a": 0.0}, {"b": float("inf")}])
def test_replace_harvesters_rejects_bad_parameters_before_changing_anything(bad):
    env = FisheryEnv()
    env.reset(seed=0)
    before = env.population_params
    with pytest.raises(ValueError, match="positive and finite"):
        env.replace_harvesters([0], **{"a": 0.05, "b": 0.03, **bad})
    for old, new in zip(before, env.population_params):
        np.testing.assert_array_equal(old, new)


# --- Fleet changes (fail until Task 2 of the fleet-changes plan) --------------------------
# docs/design/fleet-changes-and-pilots.md: at most one unannounced change per episode, drawn at
# reset after the population and before S_0, always with the same number of draws.

ALWAYS = FisheryConfig(fleet_change_prob=1.0, fleet_turnover=1.0, fleet_change_window=(50, 51))
HOLD = np.array([0.0], dtype=np.float32)  # tau = tau_max / 2 on every step


def test_fleet_change_happens_once_at_the_scheduled_step():
    env = FisheryEnv(ALWAYS)
    _, info = env.reset(seed=0)
    assert info["fleet_change_step"] == 50
    a0, b0 = env.population_params
    flags = []
    for t in range(200):
        if t == 50:
            a_before, b_before = env.population_params  # 50 steps done, step 50 not yet run
        flags.append(env.step(HOLD)[4]["fleet_changed"])
    assert True in flags and flags.index(True) == 50 and sum(flags) == 1
    np.testing.assert_array_equal(a_before, a0)
    np.testing.assert_array_equal(b_before, b0)
    a1, b1 = env.population_params
    assert np.all(a1 != a0) and np.all(b1 != b0)  # turnover 1: every harvester was replaced


@pytest.mark.parametrize(
    "cfg",
    [
        FisheryConfig(fleet_change_prob=0.0),
        FisheryConfig(fleet_change_prob=1.0, fleet_turnover=0.0),
    ],
    ids=["no_draw", "nobody_leaves"],
)
def test_no_change_without_a_draw_or_a_leaver(cfg):
    # Passes on the stubs by design: it guards the no-change path.
    env = FisheryEnv(cfg)
    _, info = env.reset(seed=0)
    assert info["fleet_change_step"] is None
    a0, b0 = env.population_params
    assert not any(env.step(HOLD)[4]["fleet_changed"] for _ in range(200))
    a1, b1 = env.population_params
    np.testing.assert_array_equal(a1, a0)
    np.testing.assert_array_equal(b1, b0)


def test_change_step_stays_in_the_window_and_reaches_both_ends():
    # p < 1 on purpose: the change step's draw must not depend on draw 1 (the yes/no
    # answer), and at p = 1 every u says yes, so reusing u would go unnoticed.
    env = FisheryEnv(FisheryConfig(fleet_change_prob=0.5, fleet_turnover=1.0))
    steps = {env.reset(seed=seed)[1]["fleet_change_step"] for seed in range(3000)} - {None}
    assert steps <= set(range(50, 150))  # never outside [lo, hi)
    assert {50, 149} <= steps  # both ends are reachable


def test_schedule_does_not_depend_on_the_initial_stock_option():
    cfg = FisheryConfig(fleet_change_prob=1.0, fleet_turnover=1.0)
    for seed in range(5):
        drawn, given = FisheryEnv(cfg), FisheryEnv(cfg)
        _, info_drawn = drawn.reset(seed=seed)
        _, info_given = given.reset(seed=seed, options={"initial_stock": 0.5})
        assert info_drawn["fleet_change_step"] is not None
        assert info_drawn["fleet_change_step"] == info_given["fleet_change_step"]
        for _ in range(200):
            drawn.step(HOLD)
            given.step(HOLD)
        for x, y in zip(drawn.population_params, given.population_params):
            np.testing.assert_array_equal(x, y)


def test_changes_on_or_off_keep_the_same_population_and_stock():
    # The "on" config also uses a one-step window, so this pins the rule that every window
    # costs the same number of draws.
    off, on = FisheryEnv(FisheryConfig(fleet_change_prob=0.0)), FisheryEnv(ALWAYS)
    for seed in range(5):
        _, info_off = off.reset(seed=seed)
        _, info_on = on.reset(seed=seed)
        assert info_on["fleet_change_step"] is not None
        assert info_off["stock"] == info_on["stock"]
        assert info_off["types"] == info_on["types"]
        np.testing.assert_array_equal(info_off["a"], info_on["a"])
        np.testing.assert_array_equal(info_off["b"], info_on["b"])


def test_reset_after_a_change_starts_from_the_seeds_fleet():
    env = FisheryEnv(ALWAYS)
    _, first = env.reset(seed=3)
    assert sum(env.step(HOLD)[4]["fleet_changed"] for _ in range(100)) == 1
    _, again = env.reset(seed=3)
    a, b = env.population_params
    np.testing.assert_array_equal(again["a"], first["a"])
    np.testing.assert_array_equal(a, first["a"])
    np.testing.assert_array_equal(b, first["b"])


def test_observations_match_until_the_change():
    # Nothing announces the change: the runs look identical until the change step itself.
    off, on = FisheryEnv(FisheryConfig(fleet_change_prob=0.0)), FisheryEnv(ALWAYS)
    obs_off, _ = off.reset(seed=0)
    obs_on, _ = on.reset(seed=0)
    np.testing.assert_array_equal(obs_off, obs_on)
    for t in range(51):
        obs_off, obs_on = off.step(HOLD)[0], on.step(HOLD)[0]
        if t < 50:
            np.testing.assert_array_equal(obs_off, obs_on, err_msg=f"step {t}")
    assert not np.array_equal(obs_off, obs_on)  # step 50's catch comes from the new fleet


def test_newcomers_come_from_the_change_population():
    aggressive_only = PopulationSpec("aggressive_only", (AGGRESSIVE,), (1.0,))
    env = FisheryEnv(ALWAYS, change_population=aggressive_only)
    env.reset(seed=0)
    for _ in range(51):
        env.step(HOLD)
    a, b = env.population_params
    assert np.all((a >= 0.04) & (a <= 0.08)) and np.all((b >= 0.02) & (b <= 0.04))
    assert env._types == ["aggressive"] * 8


def test_newcomers_names_match_their_parameters():
    # With partial turnover, each newcomer's type name has to come from the same slot as
    # its (a, b); a mismatch would mislabel every per-type result after the change.
    cfg = FisheryConfig(fleet_change_prob=1.0, fleet_turnover=0.5, fleet_change_window=(50, 51))
    ranges = {t.name: (t.a_range, t.b_range) for t in (ORDINARY, AGGRESSIVE)}
    env = FisheryEnv(cfg)
    for seed in range(20):
        env.reset(seed=seed)
        for _ in range(51):
            env.step(HOLD)
        a, b = env.population_params
        for name, a_i, b_i in zip(env._types, a, b):
            assert name in ranges, (seed, name)
            (a_lo, a_hi), (b_lo, b_hi) = ranges[name]
            assert a_lo <= a_i <= a_hi and b_lo <= b_i <= b_hi, (seed, name, a_i, b_i)


def test_episode_without_a_change_does_not_replay_the_last_one():
    # reset clears the schedule before drawing a new one, so an episode with no change
    # of its own never inherits the previous episode's change.
    cfg = FisheryConfig(fleet_change_prob=0.5)

    def change_step(seed):
        return FisheryEnv(cfg).reset(seed=seed)[1]["fleet_change_step"]

    with_change = next(s for s in range(100) if change_step(s) is not None)
    without = next(s for s in range(100) if change_step(s) is None)
    env = FisheryEnv(cfg)
    env.reset(seed=with_change)
    _, info = env.reset(seed=without)
    assert info["fleet_change_step"] is None
    assert not any(env.step(HOLD)[4]["fleet_changed"] for _ in range(200))


def test_random_stream_does_not_depend_on_actions_with_changes():
    # All schedule draws happen at reset, so the noise stays matched across controllers.
    cfg = FisheryConfig(
        noise_sigma=0.01, fleet_change_prob=1.0, fleet_turnover=1.0, fleet_change_window=(50, 51)
    )
    env_1, env_2 = FisheryEnv(cfg), FisheryEnv(cfg)
    env_1.reset(seed=5)
    env_2.reset(seed=5)
    low, high = np.array([-1.0], dtype=np.float32), np.array([0.7], dtype=np.float32)
    changed_1 = sum(env_1.step(low)[4]["fleet_changed"] for _ in range(100))
    changed_2 = sum(env_2.step(high)[4]["fleet_changed"] for _ in range(100))
    assert changed_1 == changed_2 == 1
    assert env_1.np_random.bit_generator.state == env_2.np_random.bit_generator.state


def test_short_episodes_are_valid_when_fleet_changes_are_off():
    # The change window has to fit in the episode only when a change can happen (PR #3 review).
    assert FisheryConfig(max_steps=100, fleet_change_prob=0.0).max_steps == 100
    with pytest.raises(ValueError, match="fleet_change_window"):
        FisheryConfig(max_steps=100, fleet_change_prob=0.5)  # changes on; the default window ends at 150
    with pytest.raises(ValueError, match="fleet_change_window"):
        FisheryConfig(fleet_change_prob=0.0, fleet_change_window=(150, 50))  # still malformed


# --- Recruitment shocks (Claude, 2026-11-25) --------------------------------------------------


def test_config_rejects_negative_recruitment_shocks():
    with pytest.raises(ValueError):
        FisheryConfig(growth_noise_sigma=-0.1)


def test_no_shock_means_no_random_draws_while_stepping(make_env):
    # Training keeps sigma = 0, and its random stream must not change: with no demand noise
    # and no shocks, step() never touches the env's generator.
    env = make_env()
    env.reset(seed=0)
    before = env.np_random.bit_generator.state
    for _ in range(20):
        env.step(np.array([0.0], dtype=np.float32))
    assert env.np_random.bit_generator.state == before


def test_shocks_scale_regrowth_exactly_and_ignore_the_action(make_env):
    # Replay the env's own generator: every step's next stock must be
    # min(K, regrowth(X) * exp(N(-sigma^2/2, sigma))), a mean-one lognormal shock, and the
    # draws must not depend on the action.
    import copy

    from fishery.dynamics import regrowth

    sigma, states = 0.2, []
    for u in (-0.5, 0.7):  # two different action sequences on the same seed
        env = make_env(growth_noise_sigma=sigma, fleet_change_prob=0.0)
        env.reset(seed=1)
        twin = copy.deepcopy(env.np_random)
        cfg, shocks = env.config, []
        for _ in range(200):
            info = env.step(np.array([u], dtype=np.float32))[4]
            shocks.append(float(np.exp(twin.normal(-0.5 * sigma**2, sigma))))
            grown = float(regrowth(info["escapement"], cfg.growth_rate, cfg.carrying_capacity))
            assert info["next_stock"] == pytest.approx(min(cfg.carrying_capacity, grown * shocks[-1]), rel=1e-12)
            assert 0.0 <= info["next_stock"] <= cfg.carrying_capacity
        assert len(set(shocks)) == 200  # a fresh shock every step
        states.append(env.np_random.bit_generator.state)
    assert states[0] == states[1]  # one draw a step, whatever the action
