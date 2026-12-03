"""Tests for quickstart.py with a tiny step budget (the plumbing, not learning).

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-12-02.
"""

from __future__ import annotations

import pandas as pd
import pytest

import quickstart
from evaluation import evaluate, held_out_seeds, metrics_table
from fishery.controllers import make_baselines
from fishery.scenarios import make_env

CONTROLLERS = ["ppo", "no_charge", "constant", "stock_rule", "adaptive", "informed"]


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    args = ["--timesteps", "64", "--episodes", "2", "--scenarios", "training", "aggressive_only",
            "--out-root", str(tmp_path_factory.mktemp("quickstart"))]
    return args, quickstart.main(args)


def test_every_controller_plays_every_scenario(first_run):
    _, table = first_run
    assert list(table["scenario"].unique()) == ["training", "aggressive_only"]
    for _, rows in table.groupby("scenario"):
        assert list(rows["controller"]) == CONTROLLERS


def test_the_numbers_are_the_evaluation_codes(first_run):
    _, table = first_run
    env = make_env("aggressive_only")
    episodes = metrics_table(evaluate(env, make_baselines(env)["constant"], held_out_seeds(2)))
    row = table[(table["scenario"] == "aggressive_only") & (table["controller"] == "constant")].iloc[0]
    assert row["return"] == pytest.approx(episodes["discounted_return"].mean())
    assert row["depleted"] == pytest.approx(episodes["depleted"].mean())


def test_a_second_run_reuses_the_trained_governor(first_run, monkeypatch):
    args, table = first_run
    monkeypatch.setattr(quickstart, "train", lambda *a, **k: pytest.fail("it trained again"))
    pd.testing.assert_frame_equal(quickstart.main(args), table)


@pytest.mark.parametrize("option", ["--timesteps", "--episodes"])
@pytest.mark.parametrize("value", ["0", "-5"])
def test_steps_and_episodes_must_be_positive(tmp_path, capsys, option, value):
    args = {"--timesteps": "64", "--episodes": "1", "--out-root": str(tmp_path), option: value}
    with pytest.raises(SystemExit):
        quickstart.main([word for pair in args.items() for word in pair])
    assert "must be at least 1" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())  # it trained nothing


def test_an_unfinished_run_is_reported_not_used(tmp_path):
    (tmp_path / "ppo" / "quickstart_64").mkdir(parents=True)  # a training run that was interrupted
    with pytest.raises(SystemExit, match="unfinished"):
        quickstart.main(["--timesteps", "64", "--episodes", "1", "--out-root", str(tmp_path)])
