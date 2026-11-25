"""Smoke tests for pilots/run_pilots.py: the summary's keys and internal consistency,
and a tiny end-to-end sweep with its output files.

Claude Code wrote these on 2026-11-25.
"""

from __future__ import annotations

import csv
import json
import math

import pytest

import pilots.run_pilots as run_pilots
from fishery import FisheryConfig
from pilots import criteria
from pilots.run_pilots import RETURN_NAMES, constant_grid, main, mean_se, summarize, sweep, write_outputs

# Pinned to the placeholder values, so the pilots changing the defaults can't move these
# tests out of the regime they check (no charge depletes; full charge recovers).
CFG = FisheryConfig(
    tau_max=2.0, growth_rate=0.5, intervention_cost=0.05, depletion_penalty=1.0,
    fleet_change_prob=0.5, fleet_turnover=0.5,
)


@pytest.fixture(scope="module")
def summary():
    return summarize(CFG, episodes=3)


def test_the_summary_has_every_key_the_criteria_and_csvs_read(summary):
    criteria.evaluate(summary)  # a KeyError here means a missing key
    for name in RETURN_NAMES:
        assert f"return_mean_{name}" in summary and f"return_se_{name}" in summary
    for key in ("best_constant_tau", "change_episodes", "jump_share", "frozen_gap", "frozen_gap_se",
                "movement_early", "movement_late", "settled_spread"):
        assert key in summary


def test_the_summary_is_internally_consistent(summary):
    s = summary
    assert s["best_constant_tau"] in constant_grid(CFG.tau_max)
    # The best constant is the grid's best on average, and the hindsight constant is each
    # episode's best, so it can only do better.
    assert s["return_mean_best_constant"] >= max(s["return_mean_no_charge"], s["return_mean_full_charge"]) - 1e-12
    assert s["return_mean_hindsight_constant"] >= s["return_mean_best_constant"] - 1e-12
    # The gaps are paired differences, so their means are differences of means.
    assert s["adapt_gap"] == pytest.approx(s["return_mean_informed"] - s["return_mean_best_constant"])
    assert s["fleet_gap"] == pytest.approx(s["return_mean_informed"] - s["return_mean_fleet_blind"])
    assert s["fleet_gap_shift"] == pytest.approx(s["return_mean_informed_shift"] - s["return_mean_fleet_blind_shift"])
    for key in ("depletion_no_charge", "recovery_full_charge", "recovery_aggressive_heavy", "depletion_informed"):
        assert 0.0 <= s[key] <= 1.0
    assert 0 <= s["change_episodes"] <= s["episodes"] == 3


def test_the_validation_runs_deplete_with_no_charge_and_recover_at_full_charge(summary):
    # At the placeholder values every one of these 3 episodes does (checked 2026-11-25), so
    # mixing up the no-charge and full-charge runs, or their starting stock, shows here.
    assert summary["depletion_no_charge"] == 1.0
    assert summary["recovery_full_charge"] == 1.0


def test_mean_se_handles_too_few_values():
    assert all(math.isnan(v) for v in mean_se([]))
    m, se = mean_se([2.0])
    assert m == 2.0 and math.isnan(se)
    assert mean_se([1.0, 3.0]) == pytest.approx((2.0, 1.0))  # std sqrt(2), over sqrt(2)


def test_a_tiny_sweep_runs_end_to_end_and_writes_its_outputs(tmp_path):
    search = {"tau_max": (2.0, 3.0), "growth_rate": (0.5, 0.8)}
    result = sweep(
        episodes=2, workers=1, search=search, stage_1=("tau_max",), stage_2=("growth_rate",),
        sigmas=(0.0, 0.01), overrides={}, log=lambda msg: None,
    )
    final = result["final"]
    assert set(result["decisions"]) == {"tau_max", "growth_rate"}
    assert final.tau_max == result["decisions"]["tau_max"].value
    assert final.growth_rate == result["decisions"]["growth_rate"].value
    # Stage 2 varies growth_rate around the stage-1 choice.
    assert {r["config"].tau_max for r in result["rows"] if r["stage"] == 2} == {final.tau_max}
    # Configurations run once each: tau_max 2 and 3; growth_rate 0.8 (0.5 is the stage-1
    # choice, already run); sigma 0.01 (sigma 0 is the final config, already run).
    assert len(result["summaries"]) == 4

    write_outputs(result, tmp_path, episodes=2, seconds=1.0)
    chosen = json.loads((tmp_path / "chosen.json").read_text())
    assert chosen["search_space"] == {"tau_max": [2.0, 3.0], "growth_rate": [0.5, 0.8], "noise_sigma": [0.0, 0.01]}
    assert chosen["decisions"]["tau_max"]["today"] == 2.0
    assert chosen["trials"]["configurations_run"] == 4
    assert chosen["final_config"]["tau_max"] == final.tau_max
    with open(tmp_path / "criteria.csv") as f:
        assert len(list(csv.DictReader(f))) == len(result["rows"]) == 6
    with open(tmp_path / "sweep.csv") as f:
        assert len(list(csv.DictReader(f))) == 6 * len(RETURN_NAMES)


def test_main_needs_at_least_two_episodes():
    with pytest.raises(SystemExit):
        main(["--episodes", "1"])


def fake_summary(config: FisheryConfig, episodes: int) -> dict:
    """Stands in for summarize, so the search logic can be checked without random data:
    criterion 5 fails at tau_max = 2; the fleet gap grows with tau_max and growth_rate;
    noise lowers the best constant's return by 100 * sigma."""
    return {
        "depletion_no_charge": 1.0,
        "recovery_full_charge": 1.0,
        "adapt_gap": 10.0,
        "adapt_gap_se": 0.5,
        "fleet_gap": config.growth_rate + config.tau_max / 100,
        "fleet_gap_se": 0.01,
        "fleet_gap_shift": 2.0,
        "fleet_gap_shift_se": 0.5,
        "informed_benefit": 20.0,
        "informed_cost": 2.0,
        "recovery_aggressive_heavy": 0.5 if config.tau_max == 2.0 else 0.9,
        "return_mean_best_constant": -2.0 - 100 * config.noise_sigma,
    }


def test_the_search_centers_stage_2_on_stage_1s_choice_and_combines_the_choices(monkeypatch):
    calls = []

    def counting_summary(config, episodes):
        calls.append(config)
        return fake_summary(config, episodes)

    monkeypatch.setattr(run_pilots, "summarize", counting_summary)  # workers=1 runs in this process
    result = sweep(
        episodes=2, workers=1, search={"tau_max": (2.0, 3.0, 4.0), "growth_rate": (0.3, 0.5, 0.8)},
        stage_1=("tau_max",), stage_2=("growth_rate",), sigmas=(0.0, 0.005, 0.01, 0.02), overrides={},
        log=lambda msg: None,
    )
    tau_max, growth = result["decisions"]["tau_max"], result["decisions"]["growth_rate"]
    # Today's tau_max (2) fails criterion 5, so the passing value with the larger gap wins.
    assert tau_max.value == 4.0 and tau_max.passed == (3.0, 4.0)
    # Stage 2 runs around tau_max = 4, where today's growth_rate passes, so it stays.
    assert {r["config"].tau_max for r in result["rows"] if r["stage"] == 2} == {4.0}
    assert growth.value == 0.5 and growth.passed == (0.3, 0.5, 0.8)
    assert (result["final"].tau_max, result["final"].growth_rate) == (4.0, 0.5)
    # sigma = 0.005 lowers the best constant by 0.5, and 0.01 by 1: the first to qualify.
    assert result["sigma"].value == 0.01
    # 3 tau_max values, 2 new growth rates (0.5 is the stage-1 choice), 3 new sigmas,
    # and each configuration runs exactly once.
    assert len(result["summaries"]) == 8
    assert len(calls) == len(set(calls)) == 8


def test_summarize_skips_change_episodes_whose_jump_windows_dont_fit():
    # A change at step 5 leaves no room for the 20 steps before it, so its jump can't be
    # measured. The summary must skip it and count it, not crash (PR #3 review).
    import dataclasses

    cfg = dataclasses.replace(CFG, fleet_change_prob=1.0, fleet_turnover=1.0, fleet_change_window=(5, 6))
    s = summarize(cfg, episodes=2)
    assert s["change_episodes"] == 2 and s["jump_skipped"] == 2
    assert math.isnan(s["jump_share"])


def test_the_sweep_falls_back_when_no_sigma_qualifies(monkeypatch):
    # Noise that never lowers the best constant: criterion 7 finds nothing, so the sweep
    # uses the largest sigma at which criterion 2 holds, and records both.
    def no_noise_effect(config, episodes):
        s = fake_summary(config, episodes)
        s["return_mean_best_constant"] = -2.0
        if config.noise_sigma == 0.02:
            s["fleet_gap"] = 0.0  # criterion 2b fails at the largest sigma
        return s

    monkeypatch.setattr(run_pilots, "summarize", no_noise_effect)
    result = sweep(
        episodes=2, workers=1, search={"tau_max": (3.0,), "growth_rate": (0.5,)},
        stage_1=("tau_max",), stage_2=("growth_rate",), sigmas=(0.0, 0.005, 0.01, 0.02), overrides={},
        log=lambda msg: None,
    )
    assert result["sigma"].value is None and not result["sigma"].ok
    assert result["sigma_fallback"].value == 0.01
    assert result["sigma_used"] == 0.01


def test_overrides_replace_the_rules_value_before_stage_3_and_are_recorded(monkeypatch, tmp_path):
    seen = []

    def recording(config, episodes):
        seen.append(config)
        s = fake_summary(config, episodes)
        for name in RETURN_NAMES:  # write_outputs reads every controller's return
            s.setdefault(f"return_mean_{name}", 0.0)
            s.setdefault(f"return_se_{name}", 0.0)
        return s

    monkeypatch.setattr(run_pilots, "summarize", recording)
    result = sweep(
        episodes=2, workers=1, search={"tau_max": (3.0,), "fleet_change_prob": (0.5, 1.0)},
        stage_1=("tau_max",), stage_2=("fleet_change_prob",), sigmas=(0.0, 0.01),
        overrides={"fleet_change_prob": (0.0, "a reason")}, log=lambda msg: None,
    )
    assert result["final_by_rule"].fleet_change_prob == 0.5  # today's value passes, so the rule keeps it
    assert result["final"].fleet_change_prob == 0.0  # the override
    # The confirmation and the sigma runs use the overridden config.
    stage_3 = [r["config"] for r in result["rows"] if r["stage"] == 3]
    assert {c.fleet_change_prob for c in stage_3} == {0.0}
    write_outputs(result, tmp_path, episodes=2, seconds=1.0, git={"commit": None, "dirty": None})
    chosen = json.loads((tmp_path / "chosen.json").read_text())
    assert chosen["overrides"]["fleet_change_prob"] == {"value": 0.0, "rule_value": 0.5, "reason": "a reason"}
    assert chosen["final_config"]["fleet_change_prob"] == 0.0
    assert chosen["final_config_by_rule"]["fleet_change_prob"] == 0.5
