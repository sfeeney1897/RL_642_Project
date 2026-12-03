"""models/ holds the ten governors the report evaluates, laid out like runs/main/.

AI use: Claude Code (Opus 5.5) wrote this test on 2026-12-03 at Sean's request.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.evaluate import GOVERNORS, check_run_env
from experiments.main_runs import MAIN_SEEDS, RESULTS_DIR
from experiments.select_checkpoints import load_picks
from training.train import read_run_config

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.parametrize("algo", GOVERNORS)
def test_models_hold_every_chosen_and_final_policy(algo):
    picks = load_picks(algo, RESULTS_DIR)
    assert sorted(picks) == list(MAIN_SEEDS)
    for seed, checkpoint in picks.items():
        run_dir = MODELS / algo / f"seed{seed}"
        assert (run_dir / "model.zip").is_file()
        if checkpoint is not None:
            assert (run_dir / "checkpoints" / f"{checkpoint}.zip").is_file()
        cfg = read_run_config(run_dir)
        assert cfg["algo"] == algo and cfg["seed"] == seed
        check_run_env(str(run_dir))  # trained on today's default env and the training mix
