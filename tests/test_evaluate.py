"""Tests for experiments/evaluate.py with tiny runs (plumbing and bookkeeping, not learning).

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-29 at Sean's request.
OpenAI Codex added a regression test for protecting existing results during the December 2 audit.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.evaluate import BASELINES, REFERENCES, evaluate_all, make_jobs, summarize
from experiments.main_runs import main_runs
from experiments.select_checkpoints import select_checkpoints

TINY = {"ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 1},
        "recurrent_ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1}}


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    for algo, hp in TINY.items():
        main_runs(algo, hp, seeds=[0, 1], timesteps=128, workers=1, out_root=root / "runs",
                  results_dir=root / "results", checkpoint_freq=64)
        select_checkpoints(algo, runs_root=root / "runs", results_dir=root / "results",
                           val_seeds=range(10_100, 10_102), workers=1)
    return root


def test_jobs_cover_every_controller(tiny_runs):
    jobs = make_jobs([100_000], 20, ["training"], train_seeds=[0, 1], runs_root=tiny_runs / "runs",
                     results_dir=tiny_runs / "results")
    names = [j["controller"] for j in jobs]
    for algo in ("ppo", "recurrent_ppo"):
        assert names.count(algo) == 2 and names.count(f"{algo}_final") == 2
    assert all(names.count(n) == 1 for n in BASELINES + REFERENCES)
    finals = [j for j in jobs if j["controller"].endswith("_final")]
    assert all(j["checkpoint"] is None for j in finals)


def test_tiny_evaluation_writes_paired_results(tiny_runs):
    res = tiny_runs / "results"
    record = evaluate_all(episodes=3, max_steps=20, scenarios=["training", "noise"], train_seeds=[0, 1],
                          workers=1, runs_root=tiny_runs / "runs", results_dir=res, command="test")
    episodes = pd.read_csv(res / "eval_h20_episodes.csv.gz")
    n_controllers = 2 * 2 * 2 + len(BASELINES) + len(REFERENCES)  # 2 algos x (best, final) x 2 seeds
    assert len(episodes) == 2 * n_controllers * 3
    assert set(episodes["episode_seed"]) == {100_000, 100_001, 100_002}
    assert (episodes["length"] == 20).all()
    assert record["governors"]["recurrent_ppo"]["history_len"] == 1
    assert json.loads((res / "eval_h20.json").read_text())["n_rows"] == len(episodes)

    summary = pd.read_csv(res / "eval_h20_summary.csv").set_index(["scenario", "controller"])
    assert len(summary) == 2 * (4 + len(BASELINES) + len(REFERENCES))
    row = summary.loc[("training", "ppo")]
    assert row["n_train_seeds"] == 2 and row["n_episodes"] == 3 and not np.isnan(row["seed_sd"])
    assert np.isnan(summary.loc[("training", "stock_rule"), "seed_sd"])
    assert summary.loc[("training", "informed"), "diff_vs_informed"] == 0.0
    # the governor's mean is the mean over its seeds
    g = episodes[(episodes["scenario"] == "training") & (episodes["controller"] == "ppo")]
    assert row["return_mean"] == pytest.approx(g.groupby("train_seed")["discounted_return"].mean().mean())


def test_aggressive_entry_runs_to_its_change(tiny_runs):
    res = tiny_runs / "results_entry"
    res.mkdir()
    for f in (tiny_runs / "results").glob("checkpoints_*.json"):
        (res / f.name).write_text(f.read_text())
    evaluate_all(episodes=2, max_steps=120, scenarios=["aggressive_entry"], train_seeds=[0], workers=1,
                 runs_root=tiny_runs / "runs", results_dir=res)
    summary = pd.read_csv(res / "eval_h120_summary.csv")
    assert set(summary["scenario"]) == {"aggressive_entry"}


def test_summary_pairs_differences_by_episode():
    rows = []
    for ep_seed, base in [(1, 5.0), (2, 9.0)]:
        rows.append(dict(scenario="s", controller="informed", train_seed=None, episode_seed=ep_seed,
                         discounted_return=base))
        rows.append(dict(scenario="s", controller="stock_rule", train_seed=None, episode_seed=ep_seed,
                         discounted_return=base - 1.0))
        for ts, off in [(0, -0.5), (1, -1.5)]:
            rows.append(dict(scenario="s", controller="ppo", train_seed=ts, episode_seed=ep_seed,
                             discounted_return=base + off))
    ep = pd.DataFrame(rows).assign(depleted=False, recovered=True, recovery_time=3.0, intervention_cost=0.0,
                                   total_harvest=1.0, gini_harvest=np.nan, zero_harvest=False, min_stock=0.5)
    s = summarize(ep).set_index("controller")
    assert s.loc["ppo", "diff_vs_informed"] == pytest.approx(-1.0)
    assert s.loc["ppo", "diff_vs_informed_se"] == pytest.approx(0.0)  # same gap in both episodes
    assert s.loc["ppo", "diff_vs_stock_rule"] == pytest.approx(0.0)
    assert s.loc["ppo", "seed_sd"] == pytest.approx(np.std([6.5, 5.5], ddof=1))
    assert np.isnan(s.loc["ppo", "gini_harvest"])

def test_different_design_preserves_an_existing_evaluation(tiny_runs, tmp_path):
    picks = tiny_runs / "results"
    args = dict(max_steps=12, scenarios=["training"], train_seeds=[0], workers=1,
                runs_root=tiny_runs / "runs", results_dir=tmp_path, checkpoints_dir=picks)
    result = evaluate_all(episodes=2, **args)
    assert set(result["governors"]["ppo"]["best_checkpoints"]) == {"0"}
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="different evaluation"):
        evaluate_all(episodes=1, **args)
    assert files == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
