"""Tests for evaluation/harness.py: bookkeeping, recurrent-state threading, matched
episodes across controllers, and real SB3 / sb3-contrib models.

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-24 at Sean's request.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from evaluation import HELD_OUT_SEED_START, evaluate, held_out_seeds, metrics_table, run_episode
from fishery import FisheryConfig, FisheryEnv

_HAS_FLEET_CHANGES = "fleet_change_window" in FisheryConfig.__dataclass_fields__


def short_env(make_env, max_steps, **kwargs):
    """A short episode with no fleet change. On ahad-dev the change window must fit in
    max_steps, and the noise test needs a fleet fixed for the episode; on main these
    fields don't exist, so nothing is added."""
    if _HAS_FLEET_CHANGES:
        kwargs.setdefault("fleet_change_prob", 0.0)
        kwargs.setdefault("fleet_change_window", (0, max_steps))
    return make_env(max_steps=max_steps, **kwargs)


class Constant:
    """Always returns action u (a stand-in for the real baselines)."""

    def __init__(self, u: float):
        self.u = u

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        return np.array([self.u], dtype=np.float32), state


class Recorder:
    """Records what the harness passes in; its state is a step counter."""

    def __init__(self):
        self.calls = []

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        self.calls.append((state, None if episode_start is None else episode_start.copy()))
        next_state = 0 if state is None else state + 1
        return np.array([0.0], dtype=np.float32), next_state


def test_lengths_and_truncation(make_env):
    log = run_episode(make_env(history_len=5), Constant(0.0), seed=1)
    assert log.length == 200
    assert log.truncated
    assert log.stocks.shape == (201,)
    assert log.observations.shape == (201, 11)
    assert log.harvests.shape == (200, 8)


def test_logged_arrays_agree_with_the_step_infos(make_env):
    log = run_episode(make_env(), Constant(-0.5), seed=2)
    for t, info in enumerate(log.infos):
        assert log.stocks[t] == info["stock"]
        assert log.stocks[t + 1] == info["next_stock"]
        assert log.total_harvests[t] == info["total_harvest"]
    assert log.stocks[0] == log.reset_info["stock"]
    np.testing.assert_allclose(log.rewards, log.benefits - log.intervention_costs - log.depletion_penalties)
    np.testing.assert_allclose(log.harvests.sum(axis=1), log.total_harvests)
    # The first observation is [S_0/K, 0, ...] (zeros history).
    assert log.observations[0, 0] == pytest.approx(log.stocks[0], rel=1e-6)
    assert not log.observations[0, 1:].any()


def test_state_and_episode_start_are_threaded_and_reset_between_episodes(make_env):
    rec = Recorder()
    env = short_env(make_env, 4, history_len=1)
    evaluate(env, rec, seeds=[0, 1])
    assert len(rec.calls) == 8
    for episode in (rec.calls[:4], rec.calls[4:]):
        states = [s for s, _ in episode]
        starts = [bool(e[0]) for _, e in episode]
        assert states == [None, 0, 1, 2]  # fresh state each episode, then threaded
        assert starts == [True, False, False, False]


def test_same_seed_gives_every_controller_the_same_fishery(make_env, fixed_ordinary):
    # Two different charges, same seed, demand noise on. Recover each harvester's noise
    # draw eta = q - (a - b tau) and check both controllers faced the same draws.
    env = short_env(make_env, 50, population=fixed_ordinary, noise_sigma=0.005)
    low, slightly_higher = run_episode(env, Constant(-1.0), seed=3), run_episode(env, Constant(-0.9), seed=3)
    assert low.stocks[0] == slightly_higher.stocks[0]
    np.testing.assert_array_equal(low.reset_info["a"], slightly_higher.reset_info["a"])

    def etas(log):
        a, b = log.reset_info["a"], log.reset_info["b"]
        q = np.stack([info["requests"] for info in log.infos])
        assert (q > 0).all()  # no clipping at 0, so q - (a - b tau) is exactly eta
        return q - (a[None, :] - b[None, :] * log.charges[:, None])

    np.testing.assert_allclose(etas(low), etas(slightly_higher), atol=1e-12)
    assert not np.allclose(low.charges, slightly_higher.charges)


def test_reproducible_for_a_seed(make_env):
    env = make_env(noise_sigma=0.01)
    first, second = run_episode(env, Constant(0.2), seed=11), run_episode(env, Constant(0.2), seed=11)
    np.testing.assert_array_equal(first.stocks, second.stocks)
    np.testing.assert_array_equal(first.rewards, second.rewards)


def test_longer_rollouts_via_max_steps(make_env):
    env = make_env()
    long_env = FisheryEnv(config=replace(env.config, max_steps=300), history_len=5)
    assert run_episode(long_env, Constant(0.0), seed=0).length == 300


def test_options_pass_through_to_reset(make_env):
    log = run_episode(make_env(), Constant(1.0), seed=0, options={"initial_stock": 0.2})
    assert log.stocks[0] == pytest.approx(0.2)


def test_controller_returning_several_actions_is_an_error(make_env):
    class Bad:
        def predict(self, obs, state=None, episode_start=None, deterministic=True):
            return np.zeros(2, dtype=np.float32), None

    with pytest.raises(ValueError):
        run_episode(make_env(), Bad(), seed=0)


def test_held_out_seeds():
    seeds = held_out_seeds(3)
    assert list(seeds) == [HELD_OUT_SEED_START, HELD_OUT_SEED_START + 1, HELD_OUT_SEED_START + 2]
    with pytest.raises(ValueError):
        held_out_seeds(3, start=0)


# --- real SB3 models (untrained; this checks the plumbing, not learning) -------------------


def test_ppo_model_runs_through_the_harness(make_env):
    from stable_baselines3 import PPO

    env = short_env(make_env, 20, history_len=5)
    model = PPO("MlpPolicy", env, seed=0, device="cpu")
    logs = evaluate(env, model, seeds=[0, 1])
    assert [log.length for log in logs] == [20, 20]
    df = metrics_table(logs, controller="ppo")
    assert len(df) == 2


def test_recurrent_ppo_matches_the_sb3_contrib_documented_loop(make_env):
    """The harness must give the same actions as sb3-contrib's own evaluation recipe
    (README / docs "RecurrentPPO" example), which threads lstm_states and episode_starts."""
    from sb3_contrib import RecurrentPPO

    env = short_env(make_env, 30, history_len=1)
    model = RecurrentPPO("MlpLstmPolicy", env, seed=0, device="cpu")
    log = run_episode(env, model, seed=5)

    obs, _ = env.reset(seed=5)
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    manual = []
    for _ in range(30):
        action, lstm_states = model.predict(
            obs, state=lstm_states, episode_start=episode_starts, deterministic=True
        )
        obs, _, _, _, _ = env.step(action)
        episode_starts = np.zeros((1,), dtype=bool)
        manual.append(float(np.asarray(action).reshape(-1)[0]))

    np.testing.assert_allclose(log.actions, manual, rtol=0, atol=1e-6)
