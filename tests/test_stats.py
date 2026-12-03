"""Tests for experiments/stats.py and a smoke test of experiments/figures.py.

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex added the last one, and Claude Code added the one about
half steps.
OpenAI Codex added a figure-range and final-policy regression test during the December 2 audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments import figures
from experiments.evaluate import summarize
from experiments.stats import compute_stats, crossed_stats, matrices
from fishery.scenarios import SCENARIOS


def test_unseeded_mean_has_no_seed_component():
    y = np.random.default_rng(0).normal(5.0, 1.0, (1, 400))
    r = crossed_stats(y, n_boot=2000)
    assert r["seed_se"] == 0.0
    assert r["episode_se"] == pytest.approx(y.std(ddof=1) / 20)
    assert r["ci_lo"] < r["mean"] < r["ci_hi"]
    assert r["ci_hi"] - r["ci_lo"] == pytest.approx(2 * 1.96 * r["episode_se"], rel=0.15)


def test_seed_and_episode_components_are_separate():
    rng = np.random.default_rng(1)
    S, E = 5, 2000
    seed_effect = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])[:, None]  # sd of the seed means = 1.58
    y = 8.0 + seed_effect + rng.normal(0, 0.1, (S, E))
    r = crossed_stats(y, n_boot=4000)
    assert r["seed_se"] == pytest.approx(np.std([-2, -1, 0, 1, 2], ddof=1) / np.sqrt(5), rel=0.02)
    assert r["episode_se"] < 0.01  # the seeds' effects cancel when averaged per episode
    assert r["total_se"] == pytest.approx(np.hypot(r["seed_se"], r["episode_se"]))
    assert r["ci_hi"] - r["ci_lo"] > 2.0  # the bootstrap sees the seed spread


def test_pairing_removes_shared_episode_variation():
    rng = np.random.default_rng(2)
    episode = rng.normal(0, 3.0, 500)  # shared by both controllers
    a = (episode + 0.5 + rng.normal(0, 0.05, (5, 500)))
    b = (episode + rng.normal(0, 0.05, 500))[None, :]
    r = crossed_stats(a, b, n_boot=2000)
    assert r["mean"] == pytest.approx(0.5, abs=0.01)
    assert r["episode_se"] < 0.01 and r["ci_lo"] > 0.45


def test_matrices_need_every_seed_on_every_episode():
    ep = pd.DataFrame({"scenario": "s", "controller": "ppo", "train_seed": [0, 0, 1],
                       "episode_seed": [10, 11, 10], "discounted_return": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="every episode"):
        matrices(ep)


def _fake_episodes(n_ep=6):
    rng = np.random.default_rng(3)
    rows = []
    controllers = {"ppo": [0, 1], "recurrent_ppo": [0, 1], "ppo_final": [0, 1], "recurrent_ppo_final": [0, 1],
                   **{c: [None] for c in ("stock_rule", "adaptive", "constant", "no_charge", "informed",
                                          "informed_frozen", "fleet_blind")}}
    for s in SCENARIOS:
        for c, seeds in controllers.items():
            for ts in seeds:
                for e in range(n_ep):
                    rows.append(dict(scenario=s, controller=c, train_seed=ts, episode_seed=100_000 + e,
                                     discounted_return=8 + rng.normal(), depleted=bool(rng.random() < 0.1),
                                     recovered=True, recovery_time=12.0, intervention_cost=1.0, total_harvest=20.0,
                                     gini_harvest=0.1, zero_harvest=False, min_stock=0.4))
    return pd.DataFrame(rows)


def test_figures_and_tables_build(tmp_path):
    ep = _fake_episodes()
    stats = compute_stats(ep, n_boot=200)
    assert {"recurrent_ppo - stock_rule", "ppo - informed", "informed"} <= set(stats["quantity"])
    summary = summarize(ep)
    seed_means = ep[ep["train_seed"].notna()].groupby(["scenario", "controller", "train_seed"]).agg(
        ret=("discounted_return", "mean"), depleted=("depleted", "mean")).reset_index()
    figures._style()
    figures.fleet_shift_figure(stats, summary, seed_means, tmp_path)
    figures.other_scenarios_figure(stats, seed_means, tmp_path)
    for f in (figures.results_main_table, figures.results_diffs_table, figures.best_vs_final_table):
        f(stats, tmp_path, "test")
    for f in (figures.results_depletion_table, figures.results_secondary_table):
        f(summary, tmp_path, "test")
    figures.learning_curves_figure(figures.RESULTS_DIR, tmp_path)  # the committed checkpoint scores
    figures.rl_tuning_table(tmp_path)  # the committed tuning results
    for name in ("fleet_shift.pdf", "other_scenarios.pdf", "learning_curves.pdf", "results_main.tex",
                 "results_diffs.tex", "results_depletion.tex", "best_vs_final.tex", "results_secondary.tex",
                 "rl_tuning.tex"):
        assert (tmp_path / name).stat().st_size > 0
    main = (tmp_path / "results_main.tex").read_text()
    assert main.count(r"\\") == 1 + len(SCENARIOS) and r"\bottomrule" in main


def test_the_secondary_table_keeps_half_steps(tmp_path):
    summary = summarize(_fake_episodes())  # every recovery takes 12 steps
    for scenario, median in (("training", 1.5), ("aggressive_heavy", 54.5), ("aggressive_entry", np.nan)):
        row = (summary["scenario"] == scenario) & (summary["controller"] == "adaptive")
        summary.loc[row, "recovery_time_median"] = median
    figures.results_secondary_table(summary, tmp_path, "test")
    rows = [line.split(" & ") for line in (tmp_path / "results_secondary.tex").read_text().splitlines()]
    assert [r[4] for r in rows if r[1:2] == ["Adaptive feedback"]] == ["1.5", "54.5", "--"]
    assert [r[4] for r in rows if r[1:2] == ["Stock rule"]] == ["12", "12", "12"]


def test_selected_and_final_are_paired_by_training_seed():
    rows = [{"scenario": "training", "controller": controller, "train_seed": seed,
             "episode_seed": episode, "discounted_return": 10 * seed + episode + offset}
            for controller, offset in [("ppo", 2), ("ppo_final", 0), ("recurrent_ppo", 2)]
            for seed in [3, 0, 8] for episode in range(8)]
    data = pd.DataFrame(rows).sample(frac=1, random_state=2)
    stats = compute_stats(data, n_boot=300).set_index("quantity")
    paired = stats.loc["ppo - ppo_final"]
    assert paired["mean"] == pytest.approx(2)
    assert paired["seed_se"] == pytest.approx(0)
    assert (paired["ci_lo"], paired["ci_hi"]) == pytest.approx((2, 2))
    assert paired["n_train_seeds_a"] == paired["n_train_seeds_b"] == 3
    assert stats.loc["recurrent_ppo - ppo", "seed_se"] > 0
    missing_seed = (data["controller"] == "ppo_final") & (data["train_seed"] == 8)
    with pytest.raises(ValueError, match="different training seeds"):
        compute_stats(data[~missing_seed], n_boot=20)

def test_figures_include_full_intervals_and_final_policies(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    from experiments import figures

    stats, summary, _ = figures.load(figures.RESULTS_DIR, 400)
    captured = {}
    monkeypatch.setattr(figures, "_save", lambda fig, out, name: captured.setdefault(name, fig))
    figures.fleet_shift_figure(stats, summary, None, tmp_path)
    figure = captured["fleet_shift"]
    lo, hi = figure.axes[0].get_ylim()
    rows = stats[stats.scenario.isin(figures.FLEET_SHIFT)
                 & stats.quantity.isin(["ppo", "recurrent_ppo", "stock_rule", "adaptive"])]
    assert lo <= rows.ci_lo.min() and hi >= rows.ci_hi.max()
    plt.close(figure)
    figures.learning_curves_figure(figures.RESULTS_DIR, tmp_path)
    figure = captured["learning_curves"]
    for ax in figure.axes:
        # Ten periodic checkpoints and the distinct final model are joined for each of the five seeds.
        assert sum(len(line.get_xdata()) == 11 for line in ax.lines) == 5
    plt.close(figure)
