"""Statistics for the held-out evaluation: error bars that keep seed and episode variation apart.

Usage, from the repo root with the `fishery` conda env active, after experiments.evaluate:

    python -m experiments.stats                 # the 200-step evaluation
    python -m experiments.stats --max-steps 400

The design is crossed. Every training seed of a governor plays the same held-out episodes,
and so does every baseline and reference. So the returns of one controller in one scenario
form a matrix Y (training seeds x episodes), with one row for a controller with no training
seeds. For its mean, or for a difference between two controllers:

- seed_se: the spread of the per-seed means over seeds, sd / sqrt(S). It's 0 for a
  difference between two unseeded controllers. For a difference between two governors,
  trained independently, the two seed variances add. Selected and final policies
  from one run share a training seed, so their differences are paired by seed.
- episode_se: the spread of the per-episode values (each first averaged over seeds) over
  episodes, sd / sqrt(E). Differences are paired by episode, which removes the variation
  every controller shares (the fleet and the starting stock).
- total_se: sqrt(seed_se^2 + episode_se^2).
- ci_lo, ci_hi: a 95% percentile interval from a two-way bootstrap. Each replicate
  resamples the training seeds (jointly for checkpoints of the same run) and the episodes (once,
  shared by every controller in the comparison). With 5 seeds the seed part of the
  interval is rough; the report should say so.

Outputs, in experiments/results/ (<tag> is h<max_steps>, e.g. h200):
    stats_<tag>.csv       one row per (scenario, quantity), where a quantity is a controller's
                          mean return ("ppo") or a difference ("recurrent_ppo - stock_rule")
    seed_means_<tag>.csv  each selected governor's mean return by training seed, which are the
                          small dots in the figures

The committed seed_means files come from the coordinates of those dots in the vector figures
that Sean's PC drew on 2026-11-29, because the per-episode tables are only on that PC.
tests/test_stats.py checks them against the saved means and standard deviations. Running this
module there should write the same files.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex paired the selected and final policies by training seed,
and Claude Code added the seed means.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.evaluate import GOVERNORS
from experiments.main_runs import RESULTS_DIR

N_BOOT = 10_000
BOOT_SEED = 0
METRIC = "discounted_return"

# The controllers whose mean gets a row, and the differences that do (a minus b).
MEANS = ("recurrent_ppo", "ppo", "recurrent_ppo_final", "ppo_final", "stock_rule", "adaptive",
         "fleet_blind", "constant", "no_charge", "informed", "informed_frozen")
DIFFS = (
    ("recurrent_ppo", "stock_rule"),
    ("ppo", "stock_rule"),
    ("recurrent_ppo", "ppo"),
    ("recurrent_ppo", "informed"),
    ("ppo", "informed"),
    ("stock_rule", "informed"),
    ("adaptive", "informed"),
    ("recurrent_ppo", "recurrent_ppo_final"),
    ("ppo", "ppo_final"),
)
# Added on 2026-12-03: the main comparison as it would have been without the checkpoint rule.
# These come after every row above, with their own random stream, so that adding them left
# every earlier interval exactly as it was.
LATE_DIFFS = (
    ("recurrent_ppo_final", "ppo_final"),
)


def matrices(episodes: pd.DataFrame, metric: str = METRIC) -> dict[tuple[str, str], pd.DataFrame]:
    """{(scenario, controller): Y}, with Y of shape (training seeds, episodes) and the
    episodes in the same (sorted) order for every controller."""
    ep = episodes.assign(train_seed=episodes["train_seed"].fillna(-1).astype(int))
    out = {}
    for (scenario, controller), g in ep.groupby(["scenario", "controller"], sort=False):
        y = g.pivot(index="train_seed", columns="episode_seed", values=metric).sort_index(axis=1)
        if y.isna().any().any():
            raise ValueError(f"{scenario}/{controller}: not every seed played every episode")
        out[(scenario, controller)] = y
    return out


def _seed_var(y: np.ndarray) -> float:
    """Variance of the mean over seeds of y's per-seed means; 0 with one seed (unseeded)."""
    s = y.shape[0]
    return float(y.mean(axis=1).var(ddof=1) / s) if s > 1 else 0.0


def crossed_stats(a: np.ndarray, b: np.ndarray | None = None, n_boot: int = N_BOOT,
                  rng: np.random.Generator | None = None, *, paired_seeds: bool = False) -> dict[str, float]:
    """Mean of a, or of a - b, with seed, episode and total SEs and a two-way bootstrap CI.
    When paired_seeds is true, corresponding rows must come from the same training run."""
    rng = np.random.default_rng(BOOT_SEED) if rng is None else rng
    a = np.asarray(a, dtype=float)
    b = None if b is None else np.asarray(b, dtype=float)
    E = a.shape[1]
    if b is not None and b.shape[1] != E:
        raise ValueError("a and b must cover the same episodes")
    n_seeds_b = 0 if b is None else b.shape[0]
    if paired_seeds:
        if b is None or a.shape != b.shape:
            raise ValueError("paired training seeds require matching matrices")
        a, b = a - b, None
    per_episode = a.mean(axis=0) - (0.0 if b is None else b.mean(axis=0))
    seed_var = _seed_var(a) + (0.0 if b is None else _seed_var(b))
    episode_se = float(per_episode.std(ddof=1) / np.sqrt(E))

    # Two-way bootstrap with multinomial weights: a replicate's mean is w_s @ Y @ w_e.
    w_e = rng.multinomial(E, np.full(E, 1.0 / E), size=n_boot) / E  # (B, E), shared

    def boot_mean(y):
        S = y.shape[0]
        w_s = rng.multinomial(S, np.full(S, 1.0 / S), size=n_boot) / S if S > 1 else np.ones((n_boot, 1))
        return ((w_s @ y) * w_e).sum(axis=1)

    reps = boot_mean(a) - (0.0 if b is None else boot_mean(b))
    if paired_seeds and n_seeds_b > 1:
        # Preserve the bootstrap stream used for all subsequent published comparisons.
        rng.multinomial(n_seeds_b, np.full(n_seeds_b, 1.0 / n_seeds_b), size=n_boot)
    seed_se = float(np.sqrt(seed_var))
    return {
        "mean": float(per_episode.mean()),
        "seed_se": seed_se,
        "episode_se": episode_se,
        "total_se": float(np.sqrt(seed_var + episode_se ** 2)),
        "ci_lo": float(np.quantile(reps, 0.025)),
        "ci_hi": float(np.quantile(reps, 0.975)),
        "n_train_seeds_a": int(a.shape[0]),
        "n_train_seeds_b": int(n_seeds_b),
        "n_episodes": int(E),
    }


def compute_stats(episodes: pd.DataFrame, n_boot: int = N_BOOT, metric: str = METRIC) -> pd.DataFrame:
    mats = matrices(episodes, metric)
    scenarios = list(dict.fromkeys(episodes["scenario"]))
    rng = np.random.default_rng(BOOT_SEED)
    rows = []

    def diff_row(scenario, a, b, rng):
        ya, yb = mats[(scenario, a)], mats[(scenario, b)]
        if list(ya.columns) != list(yb.columns):
            raise ValueError(f"{scenario}: {a} and {b} played different episodes")
        paired = b == f"{a}_final"
        if paired and not ya.index.equals(yb.index):
            raise ValueError(f"{scenario}: {a} and {b} have different training seeds")
        return {"scenario": scenario, "quantity": f"{a} - {b}", "a": a, "b": b,
                **crossed_stats(ya.to_numpy(), yb.to_numpy(), n_boot, rng, paired_seeds=paired)}

    for scenario in scenarios:
        for c in MEANS:
            if (scenario, c) in mats:
                rows.append({"scenario": scenario, "quantity": c, "a": c, "b": None,
                             **crossed_stats(mats[(scenario, c)].to_numpy(), None, n_boot, rng)})
        for a, b in DIFFS:
            if (scenario, a) in mats and (scenario, b) in mats:
                rows.append(diff_row(scenario, a, b, rng))
    late_rng = np.random.default_rng(BOOT_SEED + 1)
    for scenario in scenarios:
        for a, b in LATE_DIFFS:
            if (scenario, a) in mats and (scenario, b) in mats:
                rows.append(diff_row(scenario, a, b, late_rng))
    out = pd.DataFrame(rows)
    out.insert(2, "metric", metric)
    return out


def seed_means(episodes: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """Each training seed's mean over its episodes, for the two governors' selected policies."""
    ep = episodes[episodes["controller"].isin(GOVERNORS)].astype({"train_seed": int})
    return ep.groupby(["scenario", "controller", "train_seed"])[metric].mean().rename("return_mean").reset_index()


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Seed- and episode-level statistics of the evaluation.")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args(argv)
    tag = f"h{args.max_steps}"
    episodes = pd.read_csv(args.results_dir / f"eval_{tag}_episodes.csv.gz")
    stats = compute_stats(episodes, args.n_boot)
    stats.to_csv(args.results_dir / f"stats_{tag}.csv", index=False)
    seed_means(episodes).to_csv(args.results_dir / f"seed_means_{tag}.csv", index=False, float_format="%.6f")
    diffs = stats[stats["b"].notna()]
    print(diffs.pivot(index="quantity", columns="scenario", values="mean").round(3).to_string())
    return stats


if __name__ == "__main__":
    main()
