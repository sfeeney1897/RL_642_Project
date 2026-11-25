"""Tune the baselines on validation episodes (docs/design/baselines-and-scenarios.md).

    python -m pilots.tune_baselines --episodes 200

An exhaustive grid search on the training mix, on validation seeds 10,100 to
10,100 + episodes - 1, maximizing the mean discounted return (gamma = 0.99). Those seeds
don't overlap the pilots (0-10,099) or Sean's held-out evaluation (100,000 and up). It
writes pilots/results/baselines.json with each grid, the trial count, the winner and its
mean and SE, the runner-up, and any winning value that sits on the edge of its grid.
fishery.controllers.TUNED must match the winners (tests/test_chosen_values.py).

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from fishery import TRAINING, FisheryConfig, FisheryEnv
from fishery.controllers import AdaptiveFeedback, ConstantCharge, FleetBlindEscapement, InformedEscapement, StockRule
from pilots.run_pilots import REPO_ROOT, _git, mean_se, run

VALIDATION_START = 10_100
CLASSES = {"constant": ConstantCharge, "stock_rule": StockRule, "adaptive": AdaptiveFeedback}


def grids(tau_max: float) -> dict[str, list[dict]]:
    """Each baseline's grid. Charges scale with tau_max; stocks are fractions of K."""
    r = lambda x: round(float(x), 4)  # exact, readable grid values
    stock_steps = [r(x) for x in np.arange(0.0, 0.75, 0.1)]  # s_lo: 0, 0.1, ..., 0.7
    return {
        "constant": [{"tau": r(t)} for t in np.linspace(0.0, tau_max, 61)],
        "stock_rule": [
            {"s_lo": lo, "s_hi": hi, "tau_top": r(tau_max * f)}
            for lo in stock_steps
            for hi in [r(x) for x in np.arange(lo + 0.1, 1.0001, 0.1)]
            for f in (1 / 3, 1 / 2, 2 / 3, 5 / 6, 1.0)
        ],
        "adaptive": [
            {"k": k, "x_target": x, "tau_init": r(tau_max * f)}
            for k in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
            for x in (0.3, 0.4, 0.5, 0.6, 0.7)
            for f in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
    }


def _score(job: tuple[str, dict, int, int]) -> tuple[str, dict, float, float]:
    name, params, episodes, start = job
    env = FisheryEnv(config=FisheryConfig(), population=TRAINING)
    result = run(env, CLASSES[name](env, **params), range(start, start + episodes))
    mean, se = mean_se(result.returns)
    return name, params, mean, se


def on_grid_edge(params: dict, grid: list[dict]) -> list[str]:
    """The parameters whose winning value is the smallest or largest value in its grid."""
    return [k for k, v in params.items() if v in (min(g[k] for g in grid), max(g[k] for g in grid))]


def tune(episodes: int, workers: int = 1, start: int = VALIDATION_START, grid_override: dict | None = None) -> dict:
    tau_max = FisheryConfig().tau_max
    all_grids = grid_override or grids(tau_max)
    jobs = [(name, params, episodes, start) for name, grid in all_grids.items() for params in grid]
    if workers <= 1:
        scored = [_score(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_score, jobs, chunksize=4))

    out = {}
    for name, grid in all_grids.items():
        rows = sorted(((m, se, p) for n, p, m, se in scored if n == name), key=lambda row: row[0], reverse=True)
        (best_m, best_se, best_p), runner = rows[0], (rows[1] if len(rows) > 1 else None)
        out[name] = {
            "trials": len(rows),
            "grid": {k: sorted({g[k] for g in grid}) for k in grid[0]},
            "chosen": best_p,
            "return_mean": best_m,
            "return_se": best_se,
            "runner_up": None if runner is None else {"params": runner[2], "return_mean": runner[0], "gap": best_m - runner[0]},
            "on_grid_edge": on_grid_edge(best_p, grid),
        }

    env = FisheryEnv(config=FisheryConfig(), population=TRAINING)
    seeds = range(start, start + episodes)
    for name, controller in (
        ("no_charge", ConstantCharge(env, 0.0)),
        ("informed", InformedEscapement(env)),
        ("fleet_blind", FleetBlindEscapement(env)),
    ):
        m, se = mean_se(run(env, controller, seeds).returns)
        out[name] = {"return_mean": m, "return_se": se}
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Tune the baselines on validation episodes.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "pilots" / "results" / "baselines.json")
    args = parser.parse_args(argv)
    git = _git()
    t0 = time.perf_counter()
    results = tune(args.episodes, workers=args.workers)
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "command": f"python -m pilots.tune_baselines --episodes {args.episodes}",
        "design": "docs/design/baselines-and-scenarios.md",
        "scenario": "training (TRAINING mix, FisheryConfig defaults)",
        "seeds": f"{VALIDATION_START}-{VALIDATION_START + args.episodes - 1} (validation)",
        "objective": "mean discounted return, gamma = 0.99",
        "runtime_seconds": round(time.perf_counter() - t0, 1),
        "baselines": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for name, r in results.items():
        extra = f"  chosen {r['chosen']}  ({r['trials']} trials; edge: {r['on_grid_edge']})" if "chosen" in r else ""
        print(f"{name:12s} {r['return_mean']:7.3f} ± {r['return_se']:.3f}{extra}")
    return report


if __name__ == "__main__":
    main()
