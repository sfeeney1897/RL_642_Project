"""Figures and tables for the report, from the saved results in pilots/results and from
fresh runs of single episodes.

    python -m pilots.figures

It writes:
    report/figures/episode.pdf     one episode's stock and charge under four controllers
                                   (also as .png, to look at)
    report/figures/scenarios.pdf   return with 95% CI for the informed reference and two
                                   tuned baselines, across scenarios (pilots/results/scenarios.json)
    report/tables/parameters.tex   how each environment parameter was chosen (chosen.json)
    report/tables/baselines.tex    how each baseline was tuned (baselines.json)
    report/tables/change_effect.tex  random turnover vs aggressive entry (change_effect.json)
The final report needs \\usepackage{graphicx} and \\usepackage{booktabs}.

Style: the dataviz skill's reference palette. Its first four categorical slots, in fixed
order, pass its validator for lines (light mode). Three of those hues sit below 3:1
contrast on white, so every series also gets a legend entry and a direct label. Lines are
1.5 pt with round ends, and the gridlines are solid hairlines.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation import run_episode  # noqa: E402
from evaluation.metrics import discounted_return  # noqa: E402
from fishery import TRAINING, FisheryConfig, FisheryEnv  # noqa: E402
from fishery.controllers import InformedEscapement, make_baselines  # noqa: E402
from pilots.run_pilots import REPO_ROOT  # noqa: E402

RESULTS = REPO_ROOT / "pilots" / "results"
FIGURES = REPO_ROOT / "report" / "figures"
TABLES = REPO_ROOT / "report" / "tables"

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # categorical slots 1-4, fixed order
TEXT, TEXT_2, RULE, GRID = "#191919", "#666666", "#9c9c9c", "#e6e6e6"

EPISODE_SEED = 10_300  # from the scenario-preview range, not an evaluation seed
EPISODE_S0 = 0.3  # a depleted-ish start, so recovery is visible


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": RULE,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def episode_figure(out: Path = FIGURES) -> dict:
    """One episode from S_0 = 0.3 K under the informed reference, the tuned stock rule,
    the tuned constant charge and no charge: the stock (top) and the charge (bottom)."""
    env = FisheryEnv(config=FisheryConfig(), population=TRAINING)
    cfg = env.config
    b = make_baselines(env)
    runs = [
        ("Informed reference", InformedEscapement(env)),
        ("Stock rule (tuned)", b["stock_rule"]),
        ("Constant charge (tuned)", b["constant"]),
        ("No charge", b["no_charge"]),
    ]
    logs = [(name, run_episode(env, c, EPISODE_SEED, options={"initial_stock": EPISODE_S0 * cfg.carrying_capacity})) for name, c in runs]

    fig, (ax_s, ax_c) = plt.subplots(2, 1, figsize=(6.5, 4.0), sharex=True, gridspec_kw={"hspace": 0.12})
    for (name, log), color in zip(logs, SERIES):
        ax_s.plot(np.arange(log.length + 1), log.stocks / cfg.carrying_capacity, color=color, label=name)
        ax_c.plot(np.arange(log.length), log.charges, color=color, label=name, drawstyle="steps-post")
    for y, text in ((0.5, r"$X^* = K/2$"), (cfg.s_crit_frac, r"$S_{\mathrm{crit}} = 0.1K$")):
        ax_s.axhline(y, color=RULE, linewidth=0.8, zorder=1)
        ax_s.text(201, y, " " + text, va="center", ha="left", fontsize=8, color=TEXT_2)
    # Direct labels at the line ends, where they don't collide (the legend carries the rest).
    ends = sorted(((log.stocks[-1] / cfg.carrying_capacity, name) for name, log in logs), reverse=True)
    last_y = None
    for y, name in ends:
        if last_y is None or last_y - y > 0.07:
            ax_s.annotate(name, (200, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=TEXT)
            last_y = y
    ax_s.set_ylabel(r"Stock $S_t/K$")
    ax_s.set_ylim(0, 1.02)
    ax_c.set_ylabel(r"Charge $\tau_t$")
    ax_c.set_ylim(-0.08, cfg.tau_max + 0.08)
    ax_c.set_xlabel(r"Step $t$")
    ax_c.set_xlim(0, 200)
    handles, labels = ax_s.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.4)
    fig.subplots_adjust(top=0.9)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "episode.pdf")
    fig.savefig(out / "episode.png", dpi=200)
    plt.close(fig)
    return {name: discounted_return(log.rewards) for name, log in logs}


def scenarios_figure(out: Path = FIGURES, names=("training", "aggressive_heavy", "aggressive_entry", "depleted_start")) -> None:
    """Mean discounted return with 95% CI (1.96 SE over episodes) of the informed reference
    and the tuned stock rule and constant charge, across scenarios."""
    data = json.loads((RESULTS / "scenarios.json").read_text())["scenarios"]
    series = (("informed", "Informed reference"), ("stock_rule", "Stock rule (tuned)"), ("constant", "Constant charge (tuned)"))
    labels = {"training": "Training mix", "aggressive_heavy": "Aggressive-heavy\n(75% aggressive)",
              "aggressive_entry": "Aggressive entry\n(at step 100)", "depleted_start": "Depleted start\n($S_0 \\leq 0.2K$)"}
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    width, x = 0.26, np.arange(len(names))
    for i, ((key, label), color) in enumerate(zip(series, SERIES)):
        means = np.array([data[n][key]["return_mean"] for n in names])
        ci = 1.96 * np.array([data[n][key]["return_se"] for n in names])
        ax.bar(x + (i - 1) * width, means, width * 0.9, color=color, label=label, zorder=2)
        ax.errorbar(x + (i - 1) * width, means, yerr=ci, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2, zorder=3)
    ax.axhline(0, color=RULE, linewidth=0.8, zorder=1)
    ax.set_xticks(x, [labels[n] if n in labels else n for n in names])
    ax.set_ylabel("Discounted return")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), handlelength=1.2)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "scenarios.pdf")
    fig.savefig(out / "scenarios.png", dpi=200)
    plt.close(fig)


def _fmt(x, digits=2):
    return "--" if x is None else f"{x:.{digits}f}"


def tables(out: Path = TABLES) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((RESULTS / "chosen.json").read_text())
    tried = chosen["search_space"]
    rows = [
        (r"$\tau_{\max}$", "tau_max"), ("$c$", "intervention_cost"), (r"$\lambda$", "depletion_penalty"),
        ("$r$", "growth_rate"), ("turnover $\\rho$", "fleet_turnover"), ("change prob.\\ $p$", "fleet_change_prob"),
    ]
    lines = [
        "% Generated by `python -m pilots.figures` from pilots/results/chosen.json. Needs booktabs.",
        r"\begin{tabular}{llll}", r"\toprule", r"Parameter & Values tried & Chosen & How chosen \\", r"\midrule",
    ]
    for tex, key in rows:
        d = chosen["decisions"][key]
        value = chosen["final_config"][key]
        if key in chosen.get("overrides", {}):
            how = "overridden after the sweep (no effect on any stock-reading controller)"
        elif d["value"] == d["today"]:
            how = "first try passed every criterion"
        else:
            how = f"first try ({d['today']:g}) failed a criterion; best passing value"
        lines.append(f"{tex} & {', '.join(f'{v:g}' for v in tried[key])} & {value:g} & {how} \\\\")
    sigma = chosen["noise_sigma"]
    lines.append(f"$\\sigma$ (noise scenario) & {', '.join(f'{v:g}' for v in tried['noise_sigma'])} & {sigma['used']:g} & fallback rule (criterion 7 found none) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "parameters.tex").write_text("\n".join(lines) + "\n")

    base = json.loads((RESULTS / "baselines.json").read_text())["baselines"]
    names = (("No charge", "no_charge", None), ("Constant charge", "constant", r"$\tau$"),
             ("Stock rule", "stock_rule", r"$S_{lo}, S_{hi}, \tau_{top}$"), ("Adaptive feedback", "adaptive", r"$k, X^*, \tau_{\mathrm{init}}$"))
    lines = [
        "% Generated by `python -m pilots.figures` from pilots/results/baselines.json. Needs booktabs.",
        r"\begin{tabular}{llrr}", r"\toprule", r"Baseline & Tuned value & Trials & Validation return \\", r"\midrule",
    ]
    for label, key, params in names:
        b = base[key]
        value = "--" if params is None else params + " $=$ " + ", ".join(f"{v:g}" for v in b["chosen"].values())
        trials = b.get("trials", 0)
        lines.append(f"{label} & {value} & {trials if trials else '--'} & ${b['return_mean']:.2f} \\pm {b['return_se']:.2f}$ \\\\")
    lines += [r"\midrule"]
    for label, key in (("Informed reference", "informed"), ("Fleet-blind rule", "fleet_blind")):
        lines.append(f"{label} & -- & -- & ${base[key]['return_mean']:.2f} \\pm {base[key]['return_se']:.2f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "baselines.tex").write_text("\n".join(lines) + "\n")

    ce = json.loads((RESULTS / "change_effect.json").read_text())
    rt, ae = ce["random_turnover_by_fleet_change_prob"], ce["aggressive_entry"]
    lines = [
        "% Generated by `python -m pilots.figures` from pilots/results/change_effect.json. Needs booktabs.",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r" & \multicolumn{3}{c}{Random turnover, $p =$} & Aggressive \\",
        r" & 0 & 0.5 & 1 & entry \\", r"\midrule",
        f"Informed reference & {_fmt(rt['0']['return_mean_informed'])} & {_fmt(rt['0.5']['return_mean_informed'])} & {_fmt(rt['1']['return_mean_informed'])} & {_fmt(ae['return_mean_informed'])} \\\\",
        f"Fleet-blind rule & {_fmt(rt['0']['return_mean_fleet_blind'])} & {_fmt(rt['0.5']['return_mean_fleet_blind'])} & {_fmt(rt['1']['return_mean_fleet_blind'])} & {_fmt(ae['return_mean_fleet_blind'])} \\\\",
        f"Cost of ignoring the change & -- & {_fmt(rt['0.5']['frozen_gap'], 3)} & {_fmt(rt['1']['frozen_gap'], 3)} & {_fmt(ae['informed_minus_frozen'], 3)} \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (out / "change_effect.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    _style()
    returns = episode_figure()
    print("episode figure, discounted returns:", {k: round(v, 2) for k, v in returns.items()})
    if (RESULTS / "scenarios.json").exists():
        scenarios_figure()
    tables()
    print(f"wrote {FIGURES} and {TABLES}")


if __name__ == "__main__":
    main()
