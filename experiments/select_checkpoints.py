"""Pick the policy each main run is evaluated with: its best checkpoint on validation.

Usage, from the repo root with the `fishery` conda env active:

    python -m experiments.select_checkpoints --algo ppo
    python -m experiments.select_checkpoints --algo recurrent_ppo

Rule (decided 2026-11-29, after the main runs; the report must say so): for every seed of
both governors, score each saved policy (the checkpoints every 100k env steps, plus the
final model) by its mean discounted return (gamma 0.99) on validation seeds
10,100-10,299, deterministic actions, on the training mix, and keep the best. Ties go to
the later policy. These are the seeds tuning used; held-out evaluation (100,000 and up)
never sees them.

Why: the plan was to evaluate the final policies. After 1M steps, PPO's final policies
were stable (8.52-8.68 on 100 validation episodes) but RecurrentPPO's weren't. Every
RecurrentPPO seed reached about 8.6-8.7 by 400k steps and then swung between
checkpoints, ending at 1.58-8.62 with collapsed episodes in 4 of 5 seeds. Evaluating
final policies would then measure where each run happened to stop. The same rule is
applied to PPO, and the final policies' scores are kept, so the report can show both.

Outputs, in experiments/results/:
    checkpoints_<algo>.csv    one row per (seed, policy): steps, mean return, SE, depletion
    checkpoints_<algo>.json   the rule, the seeds, and each seed's pick next to its final policy

If these were made on other validation episodes, or from policies that aren't all in runs/ now,
the command stops before it scores anything: give it its own --results-dir.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-29 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex made the final policy win a tie with a checkpoint from the
same step, and Claude Code added the check on the saved choice.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.main_runs import RESULTS_DIR, RUNS_ROOT
from training.parallel import run_jobs
from training.train import _git_commit, check_saved_record, load_run, make_env_for_run, read_run_config
from tuning.tune import VALIDATION_SEEDS, _checkpoint_steps, _returns

FINAL = "final"  # the run's model.zip


def policies(run_dir: Path) -> list[tuple[str, int]]:
    """(name, env steps) of every saved policy of a run, in training order."""
    ckpts = sorted((run_dir / "checkpoints").glob("model_*_steps.zip"), key=_checkpoint_steps)
    out = [(c.stem, _checkpoint_steps(c)) for c in ckpts]
    timing = json.loads((run_dir / "timing.json").read_text())
    return out + [(FINAL, int(timing["env_steps"]))]


def checkpoint_arg(name: str) -> str | None:
    """The `checkpoint` argument of training.train.load_run for a policy name."""
    return None if name == FINAL else name


def score_policy(run_dir: str, name: str, steps: int, val_seeds: list[int]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    returns, depleted = _returns(make_env_for_run(run_dir), load_run(run_dir, checkpoint_arg(name)), val_seeds)
    return {"policy": name, "steps": steps, "returns": returns, "depleted": depleted}


def pick(rows: pd.DataFrame) -> pd.Series:
    """The best row by mean return. Ties go to the later policy, and the final policy counts as
    later than a checkpoint from the same step."""
    ranked = rows.assign(is_final=rows["policy"].eq(FINAL))
    best = ranked.sort_values(["return_mean", "steps", "is_final"], ascending=False).iloc[0]
    return best[rows.columns]


def select_checkpoints(
    algo: str,
    runs_root: Path | str = RUNS_ROOT,
    results_dir: Path | str = RESULTS_DIR,
    val_seeds=VALIDATION_SEEDS,
    workers: int = 10,
    command: str | None = None,
) -> dict[str, Any]:
    # seed<S> only: a set-aside "seed<S>.incomplete-<time>" directory is skipped
    run_dirs = [d for d in (Path(runs_root) / algo).glob("seed*")
                if re.fullmatch(r"seed\d+", d.name) and (d / "model.zip").exists()]
    run_dirs.sort(key=lambda d: int(d.name[4:]))
    if not run_dirs:
        raise FileNotFoundError(f"no finished runs under {Path(runs_root) / algo}")
    val_seeds = [int(s) for s in val_seeds]
    n = len(val_seeds)
    val_range = f"{min(val_seeds)}-{max(val_seeds)} ({n} episodes)"
    jobs = [dict(run_dir=str(d), name=name, steps=steps, val_seeds=val_seeds)
            for d in run_dirs for name, steps in policies(d)]
    results_dir = Path(results_dir)
    table_path, record_path = results_dir / f"checkpoints_{algo}.csv", results_dir / f"checkpoints_{algo}.json"
    check_saved_record(
        record_path, {"val_seeds": val_range}, [(Path(j["run_dir"]).name, j["name"]) for j in jobs],
        lambda saved: pd.read_csv(table_path)[["run_dir", "policy"]].itertuples(index=False, name=None), "policies")

    def progress(job, result):
        status = f"FAILED: {result!r}" if isinstance(result, Exception) else f"{np.mean(result['returns']):.3f}"
        print(f"{Path(job['run_dir']).name} {job['name']}: {status}", flush=True)

    results = run_jobs(score_policy, jobs, workers=workers, on_done=progress)
    failed = [(Path(j["run_dir"]).name, j["name"]) for j, r in zip(jobs, results) if isinstance(r, Exception)]
    if failed:
        raise RuntimeError(f"scoring failed for {failed}")

    table = pd.DataFrame([{
        "seed": int(read_run_config(j["run_dir"])["seed"]), "run_dir": Path(j["run_dir"]).name,
        "policy": r["policy"], "steps": r["steps"],
        "return_mean": float(np.mean(r["returns"])),
        "return_se": float(np.std(r["returns"], ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "return_min": float(np.min(r["returns"])),
        "depletion_rate": float(np.mean(r["depleted"])),
    } for j, r in zip(jobs, results)])

    picks = []
    for seed, rows in table.groupby("seed", sort=True):
        best, final = pick(rows), rows[rows["policy"] == FINAL].iloc[0]
        picks.append({
            "seed": int(seed), "run_dir": best["run_dir"], "checkpoint": best["policy"],
            "load_run_checkpoint": checkpoint_arg(best["policy"]), "steps": int(best["steps"]),
            "return_mean": best["return_mean"], "return_se": best["return_se"],
            "depletion_rate": best["depletion_rate"],
            "final_return_mean": final["return_mean"], "final_depletion_rate": final["depletion_rate"],
        })

    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    record = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "git": _git_commit(),
        "algo": algo,
        "rule": "for each seed, the saved policy (checkpoints every 100k env steps, plus the final "
                "model) with the best mean discounted return (gamma 0.99) on the validation seeds, "
                "deterministic, training mix; ties go to the later policy",
        "decided": "2026-11-29, after the main runs; the plan had been to evaluate the final policies",
        "val_seeds": val_range,
        "n_policies_scored": len(table),
        "picks": picks,
    }
    record_path.write_text(json.dumps(record, indent=2))
    return record


def load_picks(algo: str, results_dir: Path | str = RESULTS_DIR) -> dict[int, str | None]:
    """{seed: load_run checkpoint argument} for the evaluation script."""
    record = json.loads((Path(results_dir) / f"checkpoints_{algo}.json").read_text())
    return {p["seed"]: p["load_run_checkpoint"] for p in record["picks"]}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Pick each main run's best validation checkpoint.")
    parser.add_argument("--algo", required=True, choices=["ppo", "recurrent_ppo"])
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--episodes", type=int, default=len(VALIDATION_SEEDS),
                        help="validation episodes, from seed 10,100")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    record = select_checkpoints(
        args.algo, runs_root=args.runs_root, results_dir=args.results_dir,
        val_seeds=range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.episodes), workers=args.workers,
        command=" ".join(["python -m experiments.select_checkpoints", *(argv if argv is not None else sys.argv[1:])]),
    )
    for p in record["picks"]:
        print(f"seed {p['seed']}: {p['checkpoint']} ({p['return_mean']:.3f}; final {p['final_return_mean']:.3f})")
    return record


if __name__ == "__main__":
    main()
