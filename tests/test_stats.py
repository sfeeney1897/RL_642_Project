"""Tests for experiments/stats.py and experiments/figures.py.

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex added the one that pairs selected and final policies and
the first versions of the two about the figures' contents, and Claude Code added the others
about the figures, the tables and the seed means.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments import figures
from experiments.evaluate import summarize
from experiments.stats import compute_stats, crossed_stats, matrices, seed_means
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
    figures.fleet_shift_figure(stats, summary, seed_means(ep), tmp_path)
    figures.other_scenarios_figure(stats, seed_means(ep), tmp_path)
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


def test_drawing_a_figure_again_gives_the_same_file(tmp_path):
    """So rerunning `python -m experiments.figures` changes nothing in git unless a result changed."""
    for d in ("first", "second"):
        figures.learning_curves_figure(figures.RESULTS_DIR, tmp_path / d)
    first, second = ((tmp_path / d / "learning_curves.pdf").read_bytes() for d in ("first", "second"))
    assert b"CreationDate" not in first and first == second


def test_the_grouped_columns_hold_what_their_headers_say(tmp_path):
    """RecurrentPPO, then PPO, each with its chosen policies, then its final ones."""
    ep = _fake_episodes(n_ep=10)
    order = ["recurrent_ppo", "recurrent_ppo_final", "ppo", "ppo_final", "stock_rule", "adaptive", "constant",
             "informed_frozen"]
    for k, controller in enumerate(order):  # controller k depletes k of the 10 episodes and always returns k
        rows = ep["controller"] == controller
        ep.loc[rows, "depleted"] = ep.loc[rows, "episode_seed"] < 100_000 + k
        ep.loc[rows, "discounted_return"] = float(k)
    figures.results_depletion_table(summarize(ep), tmp_path, "test")
    figures.best_vs_final_table(compute_stats(ep, n_boot=20), tmp_path, "test")
    depletion, returns = ([line.removesuffix(r" \\").split(" & ") for line in (tmp_path / name).read_text().splitlines()]
                          for name in ("results_depletion.tex", "best_vs_final.tex"))
    for table in (depletion, returns):
        assert [r"", r"\multicolumn{2}{c}{RecurrentPPO}", r"\multicolumn{2}{c}{PPO}"] in [row[:3] for row in table]
        assert ["Scenario", "Chosen", "Final", "Chosen", "Final"] in [row[:5] for row in table]
    assert ["Training mix", "0.0", "10.0", "20.0", "30.0", "40.0", "50.0", "60.0", "70.0"] in depletion
    assert ["Training mix", *(rf"${k}.00 \pm 0.00$" for k in range(4))] in returns
    heads = [row[-4:] for row in depletion if row[0] in ("", "Scenario")]
    assert [" ".join(words) for words in zip(*heads)] == ["Stock rule", "Adaptive feedback", "Constant charge",
                                                          "Frozen reference"]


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


def test_seed_means_average_each_selected_policy_over_its_episodes():
    returns = {("ppo", 1): (4.0, 6.0), ("ppo", 0): (1.0, 2.0), ("ppo_final", 0): (9.0, 9.0),
               ("stock_rule", None): (7.0, 7.0)}
    ep = pd.DataFrame([dict(scenario="training", controller=c, train_seed=seed, episode_seed=e, discounted_return=r)
                       for (c, seed), rets in returns.items() for e, r in enumerate(rets)])
    assert seed_means(ep).to_dict("list") == {
        "scenario": ["training"] * 2, "controller": ["ppo"] * 2, "train_seed": [0, 1], "return_mean": [1.5, 5.0]}


@pytest.mark.parametrize("steps", [200, 400])
def test_the_saved_seed_means_agree_with_the_saved_summary(steps):
    """The dots in the figures are the seeds behind the means and standard deviations in the tables."""
    _, summary, seeds = figures.load(figures.RESULTS_DIR, steps)
    runs = seeds.groupby(["scenario", "controller"])["return_mean"].agg(["count", "mean", "std"])
    saved = summary.set_index(["scenario", "controller"]).loc[runs.index]
    assert len(runs) == 2 * len(SCENARIOS) and (runs["count"] == 5).all()
    np.testing.assert_allclose(runs["mean"], saved["return_mean"], atol=1e-6)
    np.testing.assert_allclose(runs["std"], saved["seed_sd"], atol=1e-6)


def _drawn(monkeypatch, draw, *args):
    """The figure that `draw` makes when it's called on its own, and how it would be cropped."""
    caught = []
    monkeypatch.setattr(figures, "_save", lambda fig, out, name: caught.append((fig, plt.rcParams["savefig.bbox"])))
    with plt.rc_context():
        plt.rcdefaults()
        draw(*args)
    return caught[0]


@pytest.mark.parametrize("steps", [200, 400])
def test_the_main_figure_shows_every_interval_and_every_seed(steps, monkeypatch, tmp_path):
    stats, summary, seeds = figures.load(figures.RESULTS_DIR, steps)
    fig, _ = _drawn(monkeypatch, figures.fleet_shift_figure, stats, summary, seeds, tmp_path)
    ax = fig.axes[0]
    lo, hi = ax.get_ylim()
    shown = stats[stats["scenario"].isin(figures.FLEET_SHIFT) & stats["quantity"].isin(figures.COLORS)]
    assert lo < shown["ci_lo"].min() and hi > shown["ci_hi"].max()

    means = seeds[seeds["scenario"].isin(figures.FLEET_SHIFT)]["return_mean"]
    dots = [y for c in ax.collections for _, y in c.get_offsets() if len(c.get_offsets()) > 1]
    np.testing.assert_allclose(sorted(dots), sorted(means[means >= lo]))
    below = means[means < lo]  # PPO's seed 1 with all-aggressive fleets: an arrow at the edge, with its value
    assert len(below) == 1
    assert [t.get_text() for t in ax.texts] == [f"seed at \N{MINUS SIGN}{-below.iloc[0]:.1f}"]
    plt.close(fig)


def test_the_learning_curves_end_at_the_final_policies(monkeypatch, tmp_path):
    fig, _ = _drawn(monkeypatch, figures.learning_curves_figure, figures.RESULTS_DIR, tmp_path)
    for ax, algo in zip(fig.axes, ("ppo", "recurrent_ppo")):
        table = pd.read_csv(figures.RESULTS_DIR / f"checkpoints_{algo}.csv")
        final = table[table["policy"] == "final"].sort_values("seed")["return_mean"]
        curves = [line for line in ax.lines if len(line.get_xdata()) == 11]  # ten checkpoints, then the final policy
        np.testing.assert_allclose([line.get_ydata()[-1] for line in curves], final)
    plt.close(fig)


def test_a_figure_drawn_on_its_own_has_the_reports_style(monkeypatch, tmp_path):
    stats, summary, seeds = figures.load(figures.RESULTS_DIR)
    for draw, args in ((figures.fleet_shift_figure, (stats, summary, seeds)),
                       (figures.other_scenarios_figure, (stats, seeds)),
                       (figures.learning_curves_figure, (figures.RESULTS_DIR,))):
        fig, crop = _drawn(monkeypatch, draw, *args, tmp_path)
        assert crop == "tight"  # otherwise the legend and the axis labels are cut off
        for ax in fig.axes:
            assert ax.xaxis.label.get_fontfamily() == ["serif"] and not ax.spines["top"].get_visible()
        plt.close(fig)
