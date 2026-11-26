"""Tests for fishery/scenarios.py: every scenario builds, and each one differs from
training only in the factor it names.

Claude Code wrote these on 2026-11-25.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fishery import AGGRESSIVE_HEAVY, AGGRESSIVE_ONLY, MIXED_50, TRAINING, FisheryConfig
from fishery.config import NOISE_SIGMA
from fishery.scenarios import ENTRY_STEP, SCENARIOS, make_env


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_builds_and_steps(name):
    for history_len in (5, 1):
        env = make_env(name, history_len=history_len)
        obs, info = env.reset(seed=0)
        assert obs.shape == (1 + 2 * history_len,)
        env.step(np.array([0.0], dtype=np.float32))


def test_each_scenario_changes_only_its_own_factor():
    defaults = dataclasses.asdict(FisheryConfig())

    def changed(name):
        cfg = dataclasses.asdict(SCENARIOS[name].config())
        return {k for k in cfg if cfg[k] != defaults[k]}

    assert changed("training") == set() and SCENARIOS["training"].population is TRAINING
    for name, spec in (("mixed_50", MIXED_50), ("aggressive_heavy", AGGRESSIVE_HEAVY), ("aggressive_only", AGGRESSIVE_ONLY)):
        assert changed(name) == set() and SCENARIOS[name].population is spec
    assert changed("healthy_start") == changed("depleted_start") == {"initial_stock_range"}
    assert changed("noise") == {"noise_sigma"} and SCENARIOS["noise"].config().noise_sigma == NOISE_SIGMA
    assert changed("recruitment_shocks") == {"growth_noise_sigma"}
    entry = SCENARIOS["aggressive_entry"].config()
    assert changed("aggressive_entry") <= set(SCENARIOS["aggressive_entry"].overrides)  # turnover 0.5 is also the default
    assert (entry.fleet_change_prob, entry.fleet_change_window, entry.fleet_turnover) == (1.0, (ENTRY_STEP, ENTRY_STEP + 1), 0.5)
    assert all(s.change_population is None for n, s in SCENARIOS.items() if n != "aggressive_entry")


@pytest.mark.parametrize("name, low, high", [("healthy_start", 0.8, 1.0), ("depleted_start", 0.1, 0.2)])
def test_starting_stock_scenarios_draw_s0_from_their_range(name, low, high):
    env = make_env(name)
    stocks = [env.reset(seed=s)[1]["stock"] for s in range(50)]
    assert low <= min(stocks) and max(stocks) <= high


def test_aggressive_entry_replaces_harvesters_with_aggressive_ones_at_step_100():
    env = make_env("aggressive_entry")
    _, info = env.reset(seed=0)
    assert info["fleet_change_step"] == ENTRY_STEP
    for t in range(ENTRY_STEP + 1):
        step_info = env.step(np.array([0.0], dtype=np.float32))[4]
        assert step_info["fleet_changed"] == (t == ENTRY_STEP)
    changed = [i for i, (old, new) in enumerate(zip(info["types"], env._types)) if old != new or env._a[i] != info["a"][i]]
    assert changed and all(env._types[i] == "aggressive" for i in changed)


def test_make_env_passes_other_config_changes_through():
    assert make_env("aggressive_heavy", max_steps=400).config.max_steps == 400
