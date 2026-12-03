"""Tests for pilots/ppo_check.py. The first is a tiny PPO run, which checks the plumbing, not
learning.

Claude Code wrote the first on 2026-11-25 and the second on 2026-12-02.
"""

from __future__ import annotations

import dataclasses
import json

from fishery import FisheryConfig
from pilots import ppo_check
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


def test_the_jump_share_is_printed_only_if_training_has_fleet_changes(tmp_path, monkeypatch, capsys):
    seed = {"seed": 0, "return_mean": 8.74, "return_se": 0.06, "minus_best_constant": 10.28, "minus_best_constant_se": 0.2}
    for jump_share, printed in ((float("nan"), ""), (0.23, ", jump share 23%")):
        result = {"ppo": [{**seed, "jump_share": jump_share}], "best_constant": {"return_mean": -1.55},
                  "informed": {"return_mean": 8.89}, "criterion_6_passes": True}
        monkeypatch.setattr(ppo_check, "check", lambda *args, **kwargs: result)
        ppo_check.main(["--out", str(tmp_path / "ppo_check.json")])
        assert f"minus best constant 10.28 ± 0.20{printed}\n" in capsys.readouterr().out
