"""See the project work in about three minutes: train a small governor, then compare it
with the baselines.

    python quickstart.py

It trains PPO for 300,000 steps on the training mix, which takes about two minutes on a
laptop CPU. (Our main runs train each governor for 1,000,000 steps, with five seeds.) Then
it runs that governor, the four tuned baselines and the informed reference on the same 50
held-out episodes in two scenarios: the training mix, and fleets in which every harvester
is aggressive. It prints each controller's mean discounted return, and the share of
episodes in which it depleted the stock. Running it again reuses the trained governor.

AI use: Claude Code (Opus 5.5) wrote this script on 2026-12-02 for the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluation import evaluate, held_out_seeds, metrics_table
from fishery.controllers import InformedEscapement, make_baselines
from fishery.scenarios import SCENARIOS, make_env
from training.train import DEFAULT_OUT_ROOT, load_run, train


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def compare(run_dir: Path, scenarios: list[str], episodes: int) -> pd.DataFrame:
    """Each controller's mean return and share of depleted episodes, all on the same episodes."""
    rows = []
    for scenario in scenarios:
        env = make_env(scenario)  # the five-step history that PPO trained with
        controllers = {"ppo": load_run(run_dir), **make_baselines(env), "informed": InformedEscapement(env)}
        for name, controller in controllers.items():
            table = metrics_table(evaluate(env, controller, held_out_seeds(episodes)))
            rows.append({"scenario": scenario, "controller": name,
                         "return": table["discounted_return"].mean(), "depleted": table["depleted"].mean()})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Train a small PPO governor and compare it with the baselines.")
    parser.add_argument("--timesteps", type=positive_int, default=300_000)
    parser.add_argument("--episodes", type=positive_int, default=50, help="held-out episodes per scenario")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=["training", "aggressive_only"])
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args(argv)

    run_dir = args.out_root / "ppo" / f"quickstart_{args.timesteps}"
    if (run_dir / "model.zip").is_file():
        print(f"Using the governor already trained in {run_dir}")
    elif run_dir.exists():
        raise SystemExit(f"{run_dir} is an unfinished training run. Delete it, then run this again.")
    else:
        print(f"Training PPO for {args.timesteps:,} steps ...", flush=True)
        train("ppo", seed=0, total_timesteps=args.timesteps, out_root=args.out_root, run_name=run_dir.name)

    print(f"Running every controller on the same {args.episodes} held-out episodes per scenario ...", flush=True)
    table = compare(run_dir, args.scenarios, args.episodes)
    for scenario, rows in table.groupby("scenario", sort=False):
        print(f"\nscenario: {scenario}\n  {'controller':<12}{'mean return':>12}{'depleted':>10}")
        for _, row in rows.iterrows():
            print(f"  {row['controller']:<12}{row['return']:>12.2f}{row['depleted']:>10.0%}")
    return table


if __name__ == "__main__":
    main()
