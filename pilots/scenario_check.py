"""Preview every evaluation scenario (docs/design/baselines-and-scenarios.md): whether the
stock can recover there at all, and how the references and the tuned baselines do.

    python -m pilots.scenario_check --episodes 200

It uses seeds 10,300 to 10,300 + episodes - 1, which don't overlap the pilots, the
baseline tuning or Sean's held-out evaluation. For each scenario it records:
  - the no-charge depletion rate;
  - the recovery rate at full charge from 0.2 K. The scenario is flagged
    recovery_feasible = False below 80%, and flagged scenarios are kept, not dropped,
    as the protocol says;
  - the mean return, SE and depletion rate of the informed and fleet-blind references
    and of the four tuned baselines.
It writes pilots/results/scenarios.json. Sean's evaluation on held-out seeds gives the
official numbers.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from fishery.controllers import ConstantCharge, FleetBlindEscapement, InformedEscapement, make_baselines
from fishery.scenarios import SCENARIOS, make_env
from pilots.run_pilots import REPO_ROOT, RECOVERY_START, _git, mean_se, run

SEEDS_START = 10_300
FEASIBLE_MIN = 0.8  # the same bar as pilot criterion 5


def check(job: tuple[str, int]) -> tuple[str, dict]:
    name, episodes = job
    env = make_env(name)
    cfg = env.config
    seeds = range(SEEDS_START, SEEDS_START + episodes)
    recovery = run(env, ConstantCharge(env, cfg.tau_max), seeds, initial_stock=RECOVERY_START * cfg.carrying_capacity)
    out: dict = {
        "description": SCENARIOS[name].description,
        "depletion_no_charge": float(run(env, ConstantCharge(env, 0.0), seeds).depleted.mean()),
        "recovery_full_charge": float(recovery.recovered.mean()),
    }
    out["recovery_feasible"] = out["recovery_full_charge"] >= FEASIBLE_MIN
    controllers = {"informed": InformedEscapement(env), "fleet_blind": FleetBlindEscapement(env), **make_baselines(env)}
    for c_name, controller in controllers.items():
        r = run(env, controller, seeds)
        mean, se = mean_se(r.returns)
        out[c_name] = {"return_mean": mean, "return_se": se, "depletion": float(r.depleted.mean())}
    return name, out


def _strict(x):
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    return None if isinstance(x, float) and math.isnan(x) else x


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Preview every evaluation scenario.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "pilots" / "results" / "scenarios.json")
    args = parser.parse_args(argv)
    git = _git()
    jobs = [(name, args.episodes) for name in SCENARIOS]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        results = dict(pool.map(check, jobs))
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "command": f"python -m pilots.scenario_check --episodes {args.episodes}",
        "seeds": f"{SEEDS_START}-{SEEDS_START + args.episodes - 1}",
        "feasibility": f"recovery_feasible means at least {FEASIBLE_MIN:.0%} of episodes recover from 0.2K at full charge",
        "scenarios": results,
    }
    args.out.write_text(json.dumps(_strict(report), indent=2, allow_nan=False) + "\n")
    names = ("informed", "fleet_blind", "no_charge", "constant", "stock_rule", "adaptive")
    print(f"{'scenario':18s} {'feasible':>8s} " + " ".join(f"{n:>11s}" for n in names))
    for name, r in results.items():
        print(f"{name:18s} {str(r['recovery_feasible']):>8s} " + " ".join(f"{r[n]['return_mean']:11.2f}" for n in names))
    return report


if __name__ == "__main__":
    main()
