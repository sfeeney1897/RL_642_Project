"""Does a fleet change matter? This is the evidence for training on a fixed fleet
(pilots.run_pilots.OVERRIDES; docs/design/fleet-changes-and-pilots.md, "Decision after
the pilots").

    python -m pilots.change_effect --episodes 200

Two comparisons, both on seeds 0 .. episodes - 1, at the chosen values:
  1. Random turnover, the training design of Nov 22: fleet_change_prob 0, 0.5 and 1.
     Newcomers come from the episode's own mix.
  2. Aggressive entry, a systematic change: at step 100, each harvester leaves with
     probability 0.5, and every newcomer is aggressive.
It writes pilots/results/change_effect.json.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from fishery import AGGRESSIVE, TRAINING, FisheryConfig, FisheryEnv, PopulationSpec
from fishery.controllers import ConstantCharge, FleetBlindEscapement, InformedEscapement
from pilots.run_pilots import REPO_ROOT, mean_se, run, summarize

PROBS = (0.0, 0.5, 1.0)
TURNOVER_KEYS = (
    "return_mean_informed",
    "return_mean_fleet_blind",
    "return_mean_frozen",
    "return_mean_hindsight_constant",
    "return_mean_best_constant",
    "best_constant_tau",
    "adapt_gap",
    "fleet_gap",
    "fleet_gap_se",
    "movement_late",
    "jump_share",
    "frozen_gap",
    "frozen_gap_se",
)
AGGRESSIVE_ONLY = PopulationSpec("aggressive_only", (AGGRESSIVE,), (1.0,))
ENTRY_STEP = 100
ENTRY_TURNOVER = 0.5


def _strict(x):
    """NaN (e.g. the jump share when there are no changes) becomes null, so the file is strict JSON."""
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    return None if isinstance(x, float) and math.isnan(x) else x


def _summary_at(args: tuple[float, int]) -> tuple[float, dict]:
    p, episodes = args
    return p, summarize(dataclasses.replace(FisheryConfig(), fleet_change_prob=p), episodes)


def random_turnover(episodes: int, workers: int = 3) -> dict:
    jobs = [(p, episodes) for p in PROBS]
    if workers <= 1:
        rows = dict(map(_summary_at, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            rows = dict(pool.map(_summary_at, jobs))
    return {f"{p:g}": {k: rows[p][k] for k in TURNOVER_KEYS} for p in PROBS}


def aggressive_entry(episodes: int, best_constant_tau: float) -> dict:
    config = dataclasses.replace(
        FisheryConfig(), fleet_change_prob=1.0, fleet_turnover=ENTRY_TURNOVER,
        fleet_change_window=(ENTRY_STEP, ENTRY_STEP + 1),
    )
    env = FisheryEnv(config=config, population=TRAINING, change_population=AGGRESSIVE_ONLY)
    seeds = range(episodes)
    runs = {
        "informed": run(env, InformedEscapement(env), seeds),
        "frozen": run(env, InformedEscapement(env, frozen=True), seeds),
        "fleet_blind": run(env, FleetBlindEscapement(env), seeds),
        "best_constant": run(env, ConstantCharge(env, best_constant_tau), seeds),
    }
    out: dict = {"change": f"step {ENTRY_STEP}, turnover {ENTRY_TURNOVER}, all newcomers aggressive"}
    for name, r in runs.items():
        out[f"return_mean_{name}"], out[f"return_se_{name}"] = mean_se(r.returns)
        out[f"depletion_{name}"] = float(r.depleted.mean())
    for other in ("frozen", "fleet_blind"):
        out[f"informed_minus_{other}"], out[f"informed_minus_{other}_se"] = mean_se(
            runs["informed"].returns - runs[other].returns
        )
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Does a fleet change matter? Random turnover vs aggressive entry.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "pilots" / "results" / "change_effect.json")
    args = parser.parse_args(argv)
    turnover = random_turnover(args.episodes)
    entry = aggressive_entry(args.episodes, turnover["0"]["best_constant_tau"])
    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": f"python -m pilots.change_effect --episodes {args.episodes}",
        "seeds": f"0-{args.episodes - 1}",
        "random_turnover_by_fleet_change_prob": turnover,
        "aggressive_entry": entry,
    }
    args.out.write_text(json.dumps(_strict(result), indent=2, allow_nan=False) + "\n")
    for p, row in turnover.items():
        print(f"p = {p}: informed {row['return_mean_informed']:.3f}, fleet gap {row['fleet_gap']:.3f}, "
              f"frozen gap {row['frozen_gap']:.3f}, hindsight constant {row['return_mean_hindsight_constant']:.2f}")
    print(f"aggressive entry: informed - frozen {entry['informed_minus_frozen']:.3f} ± {entry['informed_minus_frozen_se']:.3f}, "
          f"informed - fleet-blind {entry['informed_minus_fleet_blind']:.3f} ± {entry['informed_minus_fleet_blind_se']:.3f}")
    return result


if __name__ == "__main__":
    main()
