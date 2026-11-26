"""Where the fleet gap comes from: its per-episode distribution at two growth rates.

    python -m pilots.gap_tails --episodes 400

At the chosen tau_max, this runs the informed reference and the fleet-blind rule on
seeds 0 .. episodes - 1, for r = 0.3 and r = 0.5. It writes pilots/results/gap_tails.json
with the mean gap and its SE, the quantiles of the per-episode gap, and each rule's
depletion rate.

The sweep's mean fleet gap at r = 0.3 was 15 times its value at r = 0.5, but the median
gap at r = 0.3 is smaller. The mean comes from a few episodes in which the fleet-blind
rule collapses the stock. That's why the pilots keep r = 0.5
(docs/design/fleet-changes-and-pilots.md, "Results").

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from fishery import TRAINING, FisheryConfig, FisheryEnv
from fishery.controllers import FleetBlindEscapement, InformedEscapement
from pilots.run_pilots import REPO_ROOT, mean_se, run

QUANTILES = (0.1, 0.5, 0.9, 0.99)


def gap_distribution(config: FisheryConfig, episodes: int) -> dict:
    env = FisheryEnv(config=config, population=TRAINING)
    seeds = range(episodes)
    informed = run(env, InformedEscapement(env), seeds)
    blind = run(env, FleetBlindEscapement(env), seeds)
    gap = informed.returns - blind.returns
    mean, se = mean_se(gap)
    return {
        "growth_rate": config.growth_rate,
        "return_mean_informed": float(informed.returns.mean()),
        "return_mean_fleet_blind": float(blind.returns.mean()),
        "gap_mean": mean,
        "gap_se": se,
        "gap_quantiles": {f"{q:g}": float(v) for q, v in zip(QUANTILES, np.quantile(gap, QUANTILES))},
        "gap_max": float(gap.max()),
        "share_gap_above_0.5": float((gap > 0.5).mean()),
        "depletion_informed": float(informed.depleted.mean()),
        "depletion_fleet_blind": float(blind.depleted.mean()),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Per-episode fleet-gap distribution at r = 0.3 and 0.5.")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "pilots" / "results" / "gap_tails.json")
    args = parser.parse_args(argv)
    base = FisheryConfig()  # the chosen defaults; only the growth rate varies
    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": f"python -m pilots.gap_tails --episodes {args.episodes}",
        "seeds": f"0-{args.episodes - 1}",
        "tau_max": base.tau_max,
        "rows": [gap_distribution(dataclasses.replace(base, growth_rate=r), args.episodes) for r in (0.3, 0.5)],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["rows"]:
        print(f"r = {row['growth_rate']}: gap {row['gap_mean']:.3f} ± {row['gap_se']:.3f}, median "
              f"{row['gap_quantiles']['0.5']:.3f}, fleet-blind depletes {row['depletion_fleet_blind']:.1%}")
    return result


if __name__ == "__main__":
    main()
