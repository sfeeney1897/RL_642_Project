"""The held-out evaluation: every governor, baseline and reference in every scenario.

Usage, from the repo root with the `fishery` conda env active:

    python -m experiments.evaluate                    # 500 episodes, 200 steps
    python -m experiments.evaluate --max-steps 400    # longer rollouts, to catch delayed depletion
    python -m experiments.evaluate --dry-run          # list the jobs, run nothing
    python -m experiments.evaluate --episodes 10 --results-dir runs/eval_preview \\
        --checkpoints-dir experiments/results         # a quick look, away from the saved results

What runs:
- Scenarios: all of fishery.scenarios.SCENARIOS (Ahad's ahad-baselines branch), each one
  factor away from training.
- Controllers:
    ppo, recurrent_ppo               each main run (seeds 0-4) at its best validation
                                     checkpoint (experiments/select_checkpoints.py)
    ppo_final, recurrent_ppo_final   the same runs' final policies, the original plan
    no_charge, constant, stock_rule, adaptive
                                     the tuned baselines (fishery.controllers.make_baselines)
    informed, informed_frozen, fleet_blind
                                     the references (not baselines; informed knows the fleet)
- Episodes: held-out seeds 100,000 to 100,000 + episodes - 1, the same seeds for every
  scenario and controller, so every comparison is paired episode by episode. Each seed
  fixes the fleet, the starting stock and the noise, whatever the controller does.
- Observations: each learned governor gets its own training observation (history 5 for
  PPO, 1 for RecurrentPPO). The baselines and references get the feedforward
  observation (history 5), the one they were tuned with. Everything else about the env
  is the scenario's.
- Actions are deterministic.

Outputs, in experiments/results/ (<tag> is h<max_steps>, e.g. h200):
    eval_<tag>_episodes.csv.gz   one row per (scenario, controller, training seed, episode),
                                 every metric in evaluation.metrics.episode_metrics
    eval_<tag>_summary.csv       one row per (scenario, controller); see summarize()
    eval_<tag>.json              the command, git state, seeds, controllers and checkpoints
If that folder already has an evaluation with the same horizon but other episodes, scenarios or
training seeds, the command stops instead of replacing it.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex added that check and --checkpoints-dir.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation import evaluate, held_out_seeds
from evaluation.metrics import metrics_table
from experiments.main_runs import MAIN_SEEDS, RESULTS_DIR, RUNS_ROOT
from experiments.select_checkpoints import load_picks
from fishery.config import FisheryConfig
from fishery.controllers import FleetBlindEscapement, InformedEscapement, make_baselines
from fishery.scenarios import SCENARIOS, make_env
from training.parallel import run_jobs
from training.train import _git_commit, load_run, read_run_config

EPISODES = 500
BASELINE_HISTORY_LEN = 5  # the observation the baselines were tuned with
GOVERNORS = ("ppo", "recurrent_ppo")
BASELINES = ("no_charge", "constant", "stock_rule", "adaptive")
REFERENCES = ("informed", "informed_frozen", "fleet_blind")
PAIRED_AGAINST = ("informed", "stock_rule")  # summary columns: return differences vs these


# --- one (scenario, controller) job, run in a worker process ---------------------------------


def make_controller(name: str, env, run_dir: str | None = None, checkpoint: str | None = None):
    if run_dir is not None:
        return load_run(run_dir, checkpoint)
    if name in BASELINES:
        return make_baselines(env)[name]
    if name == "informed":
        return InformedEscapement(env)
    if name == "informed_frozen":
        return InformedEscapement(env, frozen=True)
    if name == "fleet_blind":
        return FleetBlindEscapement(env)
    raise ValueError(f"unknown controller {name!r}")


def check_run_env(run_dir: str) -> None:
    """The run must have trained on today's default env, which every scenario starts from."""
    trained = read_run_config(run_dir)["env_config"]
    defaults = dataclasses.asdict(FisheryConfig())
    diff = {k: (v, defaults[k]) for k, v in trained.items()
            if k in defaults and (list(defaults[k]) if isinstance(defaults[k], tuple) else defaults[k]) != v}
    if diff:
        raise ValueError(f"{run_dir} trained on a non-default env: {diff} (trained, default)")
    if read_run_config(run_dir)["population"] != "training":
        raise ValueError(f"{run_dir} didn't train on the training mix")


def run_job(scenario: str, controller: str, seeds: list[int], max_steps: int, train_seed: int | None = None,
            run_dir: str | None = None, checkpoint: str | None = None) -> pd.DataFrame:
    import torch

    torch.set_num_threads(1)
    if run_dir is not None:
        check_run_env(run_dir)
        history_len = read_run_config(run_dir)["history_len"]
    else:
        history_len = BASELINE_HISTORY_LEN
    env = make_env(scenario, history_len=history_len, max_steps=max_steps)
    logs = evaluate(env, make_controller(controller, env, run_dir, checkpoint), seeds)
    table = metrics_table(logs, scenario=scenario, controller=controller, train_seed=train_seed,
                          checkpoint=checkpoint or ("final" if run_dir else None))
    return table.rename(columns={"seed": "episode_seed"})


def make_jobs(seeds: list[int], max_steps: int, scenarios=None, train_seeds=MAIN_SEEDS,
              runs_root: Path | str = RUNS_ROOT, results_dir: Path | str = RESULTS_DIR) -> list[dict]:
    scenarios = list(SCENARIOS) if scenarios is None else list(scenarios)
    common = dict(seeds=[int(s) for s in seeds], max_steps=int(max_steps))
    jobs = []
    for scenario in scenarios:
        for algo in GOVERNORS:
            picks = load_picks(algo, results_dir)
            for s in train_seeds:
                run_dir = str(Path(runs_root) / algo / f"seed{s}")
                jobs.append(dict(scenario=scenario, controller=algo, train_seed=int(s), run_dir=run_dir,
                                 checkpoint=picks[int(s)], **common))
                jobs.append(dict(scenario=scenario, controller=f"{algo}_final", train_seed=int(s),
                                 run_dir=run_dir, checkpoint=None, **common))
        for name in BASELINES + REFERENCES:
            jobs.append(dict(scenario=scenario, controller=name, **common))
    return jobs


# --- summary ---------------------------------------------------------------------------------


def _se(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per (scenario, controller).

    For a learned governor every number is first taken per training seed, then averaged
    over the seeds; seed_sd is the spread of the per-seed means (seed variation) and
    episode_se the average within-seed standard error (episode variation). Controllers
    without training seeds have seed_sd = NaN.

    diff_vs_<ref>: the mean per-episode return difference (controller minus ref, the
    governor first averaged over its seeds) and its SE over episodes. Differences, not
    percentages, as the protocol asks, since some references' returns are near zero.
    """
    ep = episodes.copy()
    ep["train_seed"] = ep["train_seed"].fillna(-1).astype(int)
    rows = []
    for (scenario, controller), g in ep.groupby(["scenario", "controller"], sort=False):
        per_seed = g.groupby("train_seed").agg(
            ret=("discounted_return", "mean"),
            ret_se=("discounted_return", _se),
            depleted=("depleted", "mean"),
            recovered=("recovered", "mean"),
            cost=("intervention_cost", "mean"),
            harvest=("total_harvest", "mean"),
            gini=("gini_harvest", "mean"),  # pandas skips the NaNs of zero-harvest episodes
            zero_harvest=("zero_harvest", "sum"),
            min_stock=("min_stock", "mean"),
        )
        rec = g.loc[g["recovered"], "recovery_time"]
        seeded = (g["train_seed"] >= 0).any()
        rows.append({
            "scenario": scenario, "controller": controller,
            "n_train_seeds": len(per_seed) if seeded else 0,
            "n_episodes": int(g.groupby("train_seed").size().iloc[0]),
            "return_mean": per_seed["ret"].mean(),
            "seed_sd": per_seed["ret"].std(ddof=1) if len(per_seed) > 1 else np.nan,
            "episode_se": per_seed["ret_se"].mean(),
            "depletion_rate": per_seed["depleted"].mean(),
            "recovery_rate": per_seed["recovered"].mean(),
            "recovery_time_median": float(rec.median()) if len(rec) else np.nan,
            "intervention_cost": per_seed["cost"].mean(),
            "total_harvest": per_seed["harvest"].mean(),
            "gini_harvest": per_seed["gini"].mean(),
            "zero_harvest_episodes": int(per_seed["zero_harvest"].sum()),
            "min_stock": per_seed["min_stock"].mean(),
        })
    summary = pd.DataFrame(rows)

    # paired return differences against the references, per episode seed
    by_ep = ep.groupby(["scenario", "controller", "episode_seed"])["discounted_return"].mean()
    for ref in PAIRED_AGAINST:
        means, ses = [], []
        for _, row in summary.iterrows():
            try:
                a = by_ep.loc[(row["scenario"], row["controller"])]
                b = by_ep.loc[(row["scenario"], ref)]
            except KeyError:
                means.append(np.nan), ses.append(np.nan)
                continue
            d = (a - b.reindex(a.index)).to_numpy()
            means.append(float(d.mean())), ses.append(_se(d))
        summary[f"diff_vs_{ref}"] = means
        summary[f"diff_vs_{ref}_se"] = ses
    return summary


# --- driver ----------------------------------------------------------------------------------


def evaluate_all(
    episodes: int = EPISODES,
    max_steps: int = 200,
    scenarios=None,
    train_seeds=MAIN_SEEDS,
    workers: int = 10,
    runs_root: Path | str = RUNS_ROOT,
    results_dir: Path | str = RESULTS_DIR,
    command: str | None = None,
    checkpoints_dir: Path | str | None = None,
) -> dict[str, Any]:
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max_steps must be at least 1")
    scenarios = list(SCENARIOS) if scenarios is None else list(scenarios)
    train_seeds = list(train_seeds)
    for name, values in (("scenarios", scenarios), ("training seeds", train_seeds)):
        if not values or len(set(values)) < len(values):
            raise ValueError(f"{name} must be given, and only once each")
    results_dir = Path(results_dir)
    picks_dir = results_dir if checkpoints_dir is None else Path(checkpoints_dir)
    tag = f"h{max_steps}"
    manifest = results_dir / f"eval_{tag}.json"
    git = _git_commit()
    started = datetime.now().isoformat(timespec="seconds")
    seeds = held_out_seeds(episodes)
    seed_range = f"{seeds[0]}-{seeds[-1]} ({len(seeds)} episodes, the same in every scenario)"
    if manifest.is_file():
        previous = json.loads(manifest.read_text())
        same_design = (previous["episode_seeds"] == seed_range
                       and set(previous["scenarios"]) == set(scenarios)
                       and all(set(previous["governors"][a]["train_seeds"]) == set(train_seeds) for a in GOVERNORS))
        if not same_design:
            raise ValueError(f"{manifest} is from a different evaluation, which this one would replace. Use a separate "
                             "--results-dir, and point --checkpoints-dir to the folder with checkpoints_<algo>.json.")
    jobs = make_jobs(seeds, max_steps, scenarios, train_seeds, runs_root, picks_dir)

    def progress(job, result):
        status = f"FAILED: {result!r}" if isinstance(result, Exception) else \
            f"{result['discounted_return'].mean():.3f}"
        seed = "" if job.get("train_seed") is None else f" seed {job['train_seed']}"
        print(f"{job['scenario']} {job['controller']}{seed}: {status}", flush=True)

    results = run_jobs(run_job, jobs, workers=workers, on_done=progress)
    failed = [(j["scenario"], j["controller"], j.get("train_seed")) for j, r in zip(jobs, results)
              if isinstance(r, Exception)]
    if failed:
        raise RuntimeError(f"{len(failed)} jobs failed: {failed}")

    table = pd.concat(results, ignore_index=True)
    # Every controller must have seen the same episodes: same seeds, same starting stocks.
    starts = table.groupby(["scenario", "episode_seed"])["initial_stock"].nunique()
    if (starts > 1).any():
        raise RuntimeError(f"controllers saw different starting stocks: {starts[starts > 1].index.tolist()[:5]}")

    summary = summarize(table)
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / f"eval_{tag}_episodes.csv.gz", index=False)
    summary.to_csv(results_dir / f"eval_{tag}_summary.csv", index=False)
    record = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "started": started,
        "command": command,
        "git": git,
        "episode_seeds": seed_range,
        "max_steps": int(max_steps),
        "deterministic": True,
        "scenarios": {name: SCENARIOS[name].description for name in scenarios},
        "baseline_history_len": BASELINE_HISTORY_LEN,
        "governors": {
            algo: {"train_seeds": [int(s) for s in train_seeds],
                   "best_checkpoints": {str(k): v for k, v in load_picks(algo, picks_dir).items() if k in train_seeds},
                   "history_len": read_run_config(Path(runs_root) / algo / f"seed{train_seeds[0]}")["history_len"]}
            for algo in GOVERNORS
        },
        "baselines": list(BASELINES),
        "references": list(REFERENCES),
        "n_jobs": len(jobs),
        "n_rows": len(table),
    }
    manifest.write_text(json.dumps(record, indent=2))
    return record


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Held-out evaluation across every scenario.")
    parser.add_argument("--episodes", type=int, default=EPISODES, help="held-out seeds, from 100,000")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--checkpoints-dir", type=Path, help="read checkpoint selections here (default: --results-dir)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        jobs = make_jobs(held_out_seeds(args.episodes), args.max_steps, args.scenarios,
                         runs_root=args.runs_root, results_dir=args.checkpoints_dir or args.results_dir)
        for j in jobs:
            print(j["scenario"], j["controller"], j.get("train_seed", ""), j.get("checkpoint", ""))
        print(f"{len(jobs)} jobs x {args.episodes} episodes x {args.max_steps} steps")
        return {}
    record = evaluate_all(
        episodes=args.episodes, max_steps=args.max_steps, scenarios=args.scenarios, workers=args.workers,
        runs_root=args.runs_root, results_dir=args.results_dir, checkpoints_dir=args.checkpoints_dir,
        command=" ".join(["python -m experiments.evaluate", *(argv if argv is not None else sys.argv[1:])]),
    )
    summary = pd.read_csv(Path(args.results_dir) / f"eval_h{args.max_steps}_summary.csv")
    print(summary.pivot(index="controller", columns="scenario", values="return_mean").round(2).to_string())
    return record


if __name__ == "__main__":
    main()
