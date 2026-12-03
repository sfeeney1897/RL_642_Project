"""The report's results figures and tables, from experiments/results.

Usage, from the repo root with the `fishery` conda env active, after experiments.evaluate
and experiments.stats:

    python -m experiments.figures

It writes (each figure also as .png, to look at):
    report/figures/fleet_shift.pdf      return and depletion as the fleet gets more aggressive
    report/figures/other_scenarios.pdf  return gap to the informed reference, other scenarios
    report/figures/learning_curves.pdf  validation return of every checkpoint, picks marked
    report/tables/results_main.tex      mean return per scenario and controller
    report/tables/results_diffs.tex     paired differences with seed and episode SEs, 95% CIs
    report/tables/results_depletion.tex share of episodes depleted
    report/tables/best_vs_final.tex     return of the chosen and the final policies
    report/tables/results_secondary.tex cost, recovery, Gini and harvest
    report/tables/rl_tuning.tex         the RL hyperparameter trials
The report needs \\usepackage{graphicx} and \\usepackage{booktabs}.

Every number is the 200-step held-out evaluation unless --max-steps says otherwise (then
the files get a _h<steps> suffix). Error bars are 95% two-way bootstrap intervals, and small
dots are individual training seeds (both from experiments/stats.py).

Style: Ahad's pilots/figures.py (the dataviz skill's reference palette, slots 1-4 in fixed
order), so every figure in the report matches. The informed reference is a neutral
dashed line, not a series color, because it's a reference, not a competitor.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex made the main figure show its full intervals and added the
final policies to the learning curves, and Claude Code made every figure set the style itself
and read the training seeds from a saved file, and grouped the columns of two tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.main_runs import RESULTS_DIR  # noqa: E402
from pilots.figures import GRID, RULE, SERIES, TEXT, TEXT_2, _save, _style  # noqa: E402
from training.train import REPO_ROOT  # noqa: E402

FIGURES = REPO_ROOT / "report" / "figures"
TABLES = REPO_ROOT / "report" / "tables"
TUNING = REPO_ROOT / "tuning" / "results"
BASELINES_JSON = REPO_ROOT / "pilots" / "results" / "baselines.json"

SCENARIO_LABELS = {
    "training": "Training mix",
    "mixed_50": r"50\% aggressive",
    "aggressive_heavy": r"75\% aggressive",
    "aggressive_only": r"100\% aggressive",
    "healthy_start": "Healthy start",
    "depleted_start": "Depleted start",
    "noise": "Demand noise",
    "recruitment_shocks": "Recruitment shocks",
    "aggressive_entry": "Aggressive entry",
}
FLEET_SHIFT = {"training": 25, "mixed_50": 50, "aggressive_heavy": 75, "aggressive_only": 100}
OTHER = ("training", "healthy_start", "depleted_start", "noise", "recruitment_shocks", "aggressive_entry")

LABELS = {
    "recurrent_ppo": "RecurrentPPO", "ppo": "PPO",
    "stock_rule": "Stock rule", "adaptive": "Adaptive feedback", "constant": "Constant charge",
    "informed": "Informed reference", "informed_frozen": "Frozen reference",
}
# Fixed slot order: the same controller keeps the same color in every figure.
COLORS = {"recurrent_ppo": SERIES[0], "ppo": SERIES[1], "stock_rule": SERIES[2], "adaptive": SERIES[3]}
REFERENCE_STYLE = {"color": TEXT_2, "linestyle": (0, (4, 2)), "linewidth": 1.0}


def _plain(s: str) -> str:
    return s.replace(r"\%", "%")


# --- loading ---------------------------------------------------------------------------------


def load(results_dir: Path, max_steps: int = 200) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(stats, summary, seed means) of one evaluation."""
    names = (f"stats_h{max_steps}", f"eval_h{max_steps}_summary", f"seed_means_h{max_steps}")
    return tuple(pd.read_csv(results_dir / f"{name}.csv") for name in names)


def _stat(stats: pd.DataFrame, scenario: str, quantity: str) -> pd.Series:
    row = stats[(stats["scenario"] == scenario) & (stats["quantity"] == quantity)]
    if len(row) != 1:
        raise KeyError(f"no single stats row for {scenario} / {quantity}")
    return row.iloc[0]


def _summ(summary: pd.DataFrame, scenario: str, controller: str) -> pd.Series:
    return summary[(summary["scenario"] == scenario) & (summary["controller"] == controller)].iloc[0]


# --- figures ---------------------------------------------------------------------------------


def _use_report_style() -> None:
    """Every figure calls this first, so one drawn on its own still matches the rest."""
    _style()
    plt.rcParams.update({"grid.color": GRID, "axes.edgecolor": RULE})


def fleet_shift_figure(stats, summary, seed_means, out: Path, suffix: str = "") -> None:
    """Return (left) and depletion (right) against the share of aggressive harvesters."""
    _use_report_style()
    x = np.array(list(FLEET_SHIFT.values()), dtype=float)
    scen = list(FLEET_SHIFT)
    fig, (ax_r, ax_d) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"wspace": 0.32})
    offsets = {"recurrent_ppo": -1.6, "ppo": 1.6, "stock_rule": 0.0, "adaptive": 0.0}

    ref = [_stat(stats, s, "informed")["mean"] for s in scen]
    shown = stats[stats["scenario"].isin(scen) & stats["quantity"].isin(COLORS)]
    lo, hi = shown["ci_lo"].min(), max(shown["ci_hi"].max(), *ref)
    pad = 0.06 * (hi - lo)
    floor = lo - pad  # the axis holds every interval; a seed below it gets an arrow and its value
    ax_r.plot(x, ref, label=LABELS["informed"], zorder=2, **REFERENCE_STYLE)
    ax_d.plot(x, [100 * _summ(summary, s, "informed")["depletion_rate"] for s in scen],
              label=LABELS["informed"], zorder=2, **REFERENCE_STYLE)
    for c in ("adaptive", "stock_rule", "ppo", "recurrent_ppo"):  # slot 1 drawn last, on top
        rows = [_stat(stats, s, c) for s in scen]
        m = np.array([r["mean"] for r in rows])
        err = np.array([[r["mean"] - r["ci_lo"] for r in rows], [r["ci_hi"] - r["mean"] for r in rows]])
        xs = x + offsets[c]
        ax_r.errorbar(xs, m, yerr=err, color=COLORS[c], label=LABELS[c], marker="o", markersize=4.5,
                      capsize=0, elinewidth=1.0, zorder=4, markeredgecolor="white", markeredgewidth=0.8)
        dep = [100 * _summ(summary, s, c)["depletion_rate"] for s in scen]
        ax_d.plot(xs, dep, color=COLORS[c], label=LABELS[c], marker="o", markersize=4.5, zorder=4,
                  markeredgecolor="white", markeredgewidth=0.8)
        if c in ("recurrent_ppo", "ppo"):
            for xi, s in zip(xs, scen):
                pts = seed_means[(seed_means["scenario"] == s) & (seed_means["controller"] == c)]["return_mean"]
                xd = xi + 1.2 * np.sign(offsets[c])
                inside = pts[pts >= floor]
                ax_r.scatter(np.full(len(inside), xd), inside, s=7, color=COLORS[c], alpha=0.55, linewidths=0,
                             zorder=3)
                for v in pts[pts < floor]:
                    label = f"seed at {v:.1f}".replace("-", "\N{MINUS SIGN}")  # as on the axis
                    ax_r.scatter([xd], [floor + 0.2 * pad], marker="v", s=14, color=COLORS[c], linewidths=0,
                                 zorder=5, clip_on=False)
                    ax_r.text(xd - 2.6, floor + 0.15 * pad, label, fontsize=6.5, color=TEXT_2, ha="right",
                              va="bottom")
    for ax in (ax_r, ax_d):
        ax.set_xticks(x, [f"{int(v)}%" for v in x])
        ax.set_xlim(17, 108)
        ax.set_xlabel("Aggressive harvesters (training: 25%)")
    ax_r.set_ylabel("Discounted return")
    ax_r.set_ylim(floor, hi + pad)
    ax_d.set_ylabel("Episodes depleted (%)")
    ax_d.set_ylim(bottom=-1)
    handles, labels = ax_r.get_legend_handles_labels()
    order = [labels.index(LABELS[c]) for c in ("recurrent_ppo", "ppo", "stock_rule", "adaptive", "informed")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.6, columnspacing=1.1)
    _save(fig, out, f"fleet_shift{suffix}")


def other_scenarios_figure(stats, seed_means, out: Path, suffix: str = "") -> None:
    """Return minus the informed reference's, per scenario, for the governors and the stock rule."""
    _use_report_style()
    controllers = ("recurrent_ppo", "ppo", "stock_rule")
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    y0 = np.arange(len(OTHER))[::-1].astype(float)
    dy = {"recurrent_ppo": 0.22, "ppo": 0.0, "stock_rule": -0.22}
    ax.axvline(0, zorder=1, **REFERENCE_STYLE)
    for c in controllers:
        rows = [_stat(stats, s, f"{c} - informed") for s in OTHER]
        m = np.array([r["mean"] for r in rows])
        err = np.array([[r["mean"] - r["ci_lo"] for r in rows], [r["ci_hi"] - r["mean"] for r in rows]])
        ax.errorbar(m, y0 + dy[c], xerr=err, color=COLORS[c], label=LABELS[c], marker="o", markersize=4.5,
                    linestyle="none", elinewidth=1.0, zorder=4, markeredgecolor="white", markeredgewidth=0.8)
        if c != "stock_rule":
            ref = {s: _stat(stats, s, "informed")["mean"] for s in OTHER}
            for yi, s in zip(y0 + dy[c], OTHER):
                pts = seed_means[(seed_means["scenario"] == s) & (seed_means["controller"] == c)]
                ax.scatter(pts["return_mean"] - ref[s], np.full(len(pts), yi), s=7, color=COLORS[c], alpha=0.55,
                           linewidths=0, zorder=3)
    ax.set_yticks(y0, [_plain(SCENARIO_LABELS[s]) for s in OTHER])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Return minus the informed reference's")
    ax.text(-0.03, len(OTHER) - 0.45, "informed reference", fontsize=7, color=TEXT_2, va="bottom", ha="right")
    ax.set_ylim(-0.6, len(OTHER) - 0.2)
    ax.legend(loc="upper left", handlelength=1.2)
    _save(fig, out, f"other_scenarios{suffix}")


def learning_curves_figure(results_dir: Path, out: Path) -> None:
    """Validation return of every saved policy of every seed, with the picked one marked by a dot
    and the final one by a cross."""
    _use_report_style()
    refs = json.loads(BASELINES_JSON.read_text())["baselines"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, algo in zip(axes, ("ppo", "recurrent_ppo")):
        table = pd.read_csv(results_dir / f"checkpoints_{algo}.csv")
        picks = json.loads((results_dir / f"checkpoints_{algo}.json").read_text())["picks"]
        for seed, g in table.groupby("seed"):
            g = g.sort_values("steps")
            ax.plot(g["steps"] / 1e6, g["return_mean"], color=COLORS[algo], linewidth=1.0, alpha=0.75, zorder=3)
            final = g[g["policy"] == "final"]
            ax.scatter(final["steps"] / 1e6, final["return_mean"], marker="x", color=COLORS[algo],
                       s=15, linewidths=0.8, zorder=4)
        for p in picks:
            ax.scatter(p["steps"] / 1e6, p["return_mean"], s=22, color=COLORS[algo], edgecolors="white",
                       linewidths=0.8, zorder=5)
        ax.axhline(refs["informed"]["return_mean"], zorder=2, label="Informed reference", **REFERENCE_STYLE)
        ax.axhline(refs["stock_rule"]["return_mean"], color=SERIES[2], linewidth=1.0, zorder=2, label="Stock rule")
        ax.set_title(LABELS[algo], fontsize=9, color=TEXT)
        ax.set_xlabel("Env steps (millions)")
        ax.set_xlim(0, 1.03 * table["steps"].max() / 1e6)
    axes[0].set_ylabel("Validation return")
    axes[0].legend(loc="lower right", handlelength=1.6, title="On the same validation seeds",
                   title_fontsize=7.5)
    _save(fig, out, "learning_curves")


# --- tables ----------------------------------------------------------------------------------


def _signed(x: float, digits: int = 2) -> str:
    """+0.41, -5.35; a value that rounds to zero prints as 0.00, never -0.00."""
    s = f"{x:+.{digits}f}"
    return f"{0:.{digits}f}" if float(s) == 0 else s


def _write(out: Path, name: str, header: str, lines: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(header + "\n".join(lines) + "\n")


HEADER = "% Generated by `python -m experiments.figures` from experiments/results ({tag}). Needs booktabs.\n"

# Two tables set each governor's chosen policies beside its final ones, under these headers.
POLICIES = ("recurrent_ppo", "recurrent_ppo_final", "ppo", "ppo_final")
POLICY_GROUPS = r" & \multicolumn{2}{c}{RecurrentPPO} & \multicolumn{2}{c}{PPO}"
POLICY_RULES = r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}"
POLICY_HEADS = "Scenario & Chosen & Final & Chosen & Final"


def results_main_table(stats, out: Path, tag: str, suffix: str = "") -> None:
    cols = ("recurrent_ppo", "ppo", "stock_rule", "adaptive", "informed")
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             "Scenario & " + " & ".join(LABELS[c] for c in cols) + r" \\", r"\midrule"]
    for s in SCENARIO_LABELS:
        cells = []
        for c in cols:
            r = _stat(stats, s, c)
            cells.append(f"${r['mean']:.2f} \\pm {r['total_se']:.2f}$")
        lines.append(f"{SCENARIO_LABELS[s]} & " + " & ".join(cells) + r" \\")
        if s == "aggressive_only":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, f"results_main{suffix}.tex", HEADER.format(tag=tag), lines)


def results_diffs_table(stats, out: Path, tag: str, suffix: str = "") -> None:
    comps = (("recurrent_ppo", "stock_rule"), ("ppo", "stock_rule"), ("recurrent_ppo", "ppo"))
    lines = [r"\begin{tabular}{l" + "rrr" * len(comps) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{LABELS[a]} $-$ {LABELS[b]}}}" for a, b in comps) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(comps))),
             "Scenario" + r" & $\Delta$ & SE seed / ep. & 95\% CI" * len(comps) + r" \\", r"\midrule"]
    for s in SCENARIO_LABELS:
        cells = []
        for a, b in comps:
            r = _stat(stats, s, f"{a} - {b}")
            cells += [f"${_signed(r['mean'])}$", f"${r['seed_se']:.2f}$ / ${r['episode_se']:.2f}$",
                      f"$[{_signed(r['ci_lo'])}, {_signed(r['ci_hi'])}]$"]
        lines.append(f"{SCENARIO_LABELS[s]} & " + " & ".join(cells) + r" \\")
        if s == "aggressive_only":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, f"results_diffs{suffix}.tex", HEADER.format(tag=tag), lines)


def results_depletion_table(summary, out: Path, tag: str, suffix: str = "") -> None:
    others = ("stock_rule", "adaptive", "constant", "informed_frozen")
    cols = POLICIES + others
    above, below = zip(*(LABELS[c].split() for c in others))  # each name on two lines, to keep the table narrow
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             " & ".join((POLICY_GROUPS, *above)) + r" \\", POLICY_RULES,
             " & ".join((POLICY_HEADS, *below)) + r" \\", r"\midrule"]
    for s in SCENARIO_LABELS:
        cells = [f"{100 * _summ(summary, s, c)['depletion_rate']:.1f}" for c in cols]
        lines.append(f"{SCENARIO_LABELS[s]} & " + " & ".join(cells) + r" \\")
        if s == "aggressive_only":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, f"results_depletion{suffix}.tex", HEADER.format(tag=tag), lines)


def best_vs_final_table(stats, out: Path, tag: str, suffix: str = "") -> None:
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", POLICY_GROUPS + r" \\", POLICY_RULES,
             POLICY_HEADS + r" \\", r"\midrule"]
    for s in SCENARIO_LABELS:
        cells = []
        for c in POLICIES:
            r = _stat(stats, s, c)
            cells.append(f"${r['mean']:.2f} \\pm {r['total_se']:.2f}$")
        lines.append(f"{SCENARIO_LABELS[s]} & " + " & ".join(cells) + r" \\")
        if s == "aggressive_only":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, f"best_vs_final{suffix}.tex", HEADER.format(tag=tag), lines)


def results_secondary_table(summary, out: Path, tag: str, suffix: str = "",
                            scenarios=("training", "aggressive_heavy", "aggressive_entry")) -> None:
    cols = ("recurrent_ppo", "ppo", "stock_rule", "adaptive", "informed")
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Scenario & Controller & Intervention cost & Recovered (\%) & Median recovery step & Gini & Total catch \\",
             r"\midrule"]
    for i, s in enumerate(scenarios):
        for j, c in enumerate(cols):
            r = _summ(summary, s, c)
            name = SCENARIO_LABELS[s] if j == 0 else ""
            median = r["recovery_time_median"]  # a half step if it falls between two episodes, so keep the .5
            lines.append(f"{name} & {LABELS[c]} & {r['intervention_cost']:.2f} & {100 * r['recovery_rate']:.1f} & "
                         f"{'--' if np.isnan(median) else format(median, 'g')} & "
                         f"{r['gini_harvest']:.3f} & {r['total_harvest']:.2f}" + r" \\")
        if i < len(scenarios) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, f"results_secondary{suffix}.tex", HEADER.format(tag=tag), lines)


def rl_tuning_table(out: Path, tuning_dir: Path = TUNING) -> None:
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Governor & Trial & Validation return & $\Delta$ vs.\ default \\", r"\midrule"]
    for k, algo in enumerate(("ppo", "recurrent_ppo")):
        chosen = json.loads((tuning_dir / f"{algo}_chosen.json").read_text())
        summary = pd.read_csv(tuning_dir / f"{algo}_summary.csv")
        steps = chosen["timesteps"]
        steps = f"{steps // 1_000_000}M" if steps % 1_000_000 == 0 else f"{steps // 1000}k"
        budget = f"{steps} steps, {len(chosen['train_seeds'])} seed" + \
                 ("s" if len(chosen["train_seeds"]) > 1 else "")
        for j, r in enumerate(summary.itertuples()):
            name = f"{LABELS[algo]} ({budget})" if j == 0 else ""
            trial = r.trial.replace("_", r"\_") + (r" $\star$" if r.trial == chosen["chosen_trial"] else "")
            diff = "--" if r.trial == "default" else f"${_signed(r.diff_vs_default)} \\pm {r.diff_se:.2f}$"
            lines.append(f"{name} & {trial} & ${r.return_mean:.2f}$ & {diff}" + r" \\")
        if k == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, "rl_tuning.tex",
           "% Generated by `python -m experiments.figures` from tuning/results. Needs booktabs.\n"
           "% $\\star$ marks the chosen trial; the +/- is the SE of the paired per-episode difference.\n", lines)


# --- driver ----------------------------------------------------------------------------------


def make_all(results_dir: Path = RESULTS_DIR, max_steps: int = 200, figures: Path = FIGURES,
             tables: Path = TABLES, tuning_dir: Path = TUNING) -> None:
    stats, summary, seed_means = load(results_dir, max_steps)
    tag = f"h{max_steps}"
    suffix = "" if max_steps == 200 else f"_{tag}"
    fleet_shift_figure(stats, summary, seed_means, figures, suffix)
    other_scenarios_figure(stats, seed_means, figures, suffix)
    results_main_table(stats, tables, tag, suffix)
    results_diffs_table(stats, tables, tag, suffix)
    results_depletion_table(summary, tables, tag, suffix)
    best_vs_final_table(stats, tables, tag, suffix)
    results_secondary_table(summary, tables, tag, suffix)
    if max_steps == 200:
        learning_curves_figure(results_dir, figures)
        rl_tuning_table(tables, tuning_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The report's results figures and tables.")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    make_all(args.results_dir, args.max_steps)
    print(f"wrote {FIGURES} and {TABLES}")


if __name__ == "__main__":
    main()
