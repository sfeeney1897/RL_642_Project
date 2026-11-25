"""Smoke test for pilots/ppo_check.py: a tiny PPO run, which checks the plumbing, not learning.

Claude Code wrote this on 2026-11-25.
"""

from __future__ import annotations

import dataclasses
import json

from fishery import FisheryConfig
from pilots.ppo_check import check

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}


def test_check_trains_evaluates_and_reports_each_seed(tmp_path):
    config = FisheryConfig(tau_max=3.0)
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps({
        "final_config": dataclasses.asdict(config),
        "confirmation": {"summary": {"best_constant_tau": 1.5}},
    }))
    result = check(64, seeds=[0], chosen_path=chosen, runs_root=tmp_path / "runs",
                   eval_seeds=range(10_000, 10_002), hparams=TINY_PPO)
    assert result["best_constant_tau"] == 1.5
    assert result["config"]["tau_max"] == 3.0  # PPO trained on chosen.json's config, not the defaults
    (seed,) = result["ppo"]
    assert seed["seed"] == 0 and isinstance(seed["beats_best_constant"], bool)
    assert result["criterion_6_passes"] == seed["beats_best_constant"]
    json.dumps(result)  # the report must be serializable as JSON
