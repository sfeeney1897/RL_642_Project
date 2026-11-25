"""Per-episode evaluation metrics (lit_survey.tex, "Main Experiments and Evaluation").

Each metric is a plain function of arrays, so it can be unit-tested on hand-made
trajectories. episode_metrics() applies all of them to one EpisodeLog, and
metrics_table() turns a list of logs into one pandas row per episode.

Choices the report should state:
- Depletion: an episode counts as depleted if any S_{t+1} < S_crit, i.e. the same event
  the env penalizes (info["depleted"]). S_0 itself is not counted, so a scenario that
  starts below S_crit isn't depleted by definition.
- Recovery time: the first t at which S_t >= K/2 and the stock stays there for the next
  `hold` - 1 steps too (hold = 10 in the spec). The run of `hold` steps must fit inside
  the rollout; an episode that never manages it is a non-recovery (None), and is
  reported, not dropped.
- Intervention cost: the undiscounted sum of the env's weighted cost term, c * tau / tau_max.
- Gini of cumulative harvest across the N harvester slots. With a fleet change
  (ahad-dev), a slot holds a leaver and then a newcomer, so the Gini is over slots, not
  individuals. Episodes with zero total harvest get NaN and zero_harvest=True, to be
  reported separately.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-24 at Sean's request.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from evaluation.harness import EpisodeLog

GAMMA = 0.99  # gamma_G in the spec
RECOVERY_HOLD = 10
RECOVERY_THRESHOLD_FRAC = 0.5


def discounted_return(rewards, gamma: float = GAMMA) -> float:
    """sum_t gamma^t r_t."""
    r = np.asarray(rewards, dtype=float)
    return float(np.sum(r * gamma ** np.arange(len(r))))


def first_true(flags) -> int | None:
    """Index of the first True, or None."""
    idx = np.flatnonzero(np.asarray(flags, dtype=bool))
    return int(idx[0]) if idx.size else None


def recovery_time(
    stocks, K: float, threshold_frac: float = RECOVERY_THRESHOLD_FRAC, hold: int = RECOVERY_HOLD
) -> int | None:
    """First t with S_t, ..., S_{t+hold-1} all >= threshold_frac * K, or None if never."""
    if hold < 1:
        raise ValueError("hold must be at least 1")
    above = np.asarray(stocks, dtype=float) >= threshold_frac * K
    run = 0
    for t, ok in enumerate(above):
        run = run + 1 if ok else 0
        if run == hold:
            return t - hold + 1
    return None


def gini(values) -> float:
    """Gini coefficient of non-negative values: 0 when equal, (n-1)/n when one holds all.
    NaN when every value is 0."""
    x = np.sort(np.asarray(values, dtype=float))
    if x.size == 0:
        raise ValueError("gini needs at least one value")
    if np.any(x < 0):
        raise ValueError("gini needs non-negative values")
    total = x.sum()
    if total == 0:
        return float("nan")
    n = x.size
    ranks = np.arange(1, n + 1)
    return float(2.0 * np.sum(ranks * x) / (n * total) - (n + 1) / n)


def episode_metrics(log: EpisodeLog, gamma: float = GAMMA) -> dict:
    """Every metric for one episode, as a flat dict."""
    cfg = log.config
    K = cfg.carrying_capacity
    per_harvester = log.harvests.sum(axis=0)
    total_harvest = float(log.total_harvests.sum())
    rec = recovery_time(log.stocks, K)
    first_dep = first_true(log.depleted)
    return {
        "seed": log.seed,
        "length": log.length,
        "initial_stock": float(log.stocks[0]),
        "discounted_return": discounted_return(log.rewards, gamma),
        "undiscounted_return": float(log.rewards.sum()),
        "discounted_benefit": discounted_return(log.benefits, gamma),
        "depleted": first_dep is not None,
        "first_depletion_step": first_dep,
        "steps_depleted": int(log.depleted.sum()),
        "intervention_cost": float(log.intervention_costs.sum()),
        "mean_charge": float(log.charges.mean()),
        "total_harvest": total_harvest,
        "zero_harvest": total_harvest == 0.0,
        "gini_harvest": gini(per_harvester),
        "recovered": rec is not None,
        "recovery_time": rec,
        "min_stock": float(log.stocks.min()),
        "final_stock": float(log.stocks[-1]),
    }


def metrics_table(logs: Iterable[EpisodeLog], gamma: float = GAMMA, **labels) -> pd.DataFrame:
    """One row per episode. Keyword labels become constant columns, e.g.
    metrics_table(logs, controller="ppo", train_seed=3, scenario="training")."""
    rows = [{**labels, **episode_metrics(log, gamma)} for log in logs]
    return pd.DataFrame(rows)
