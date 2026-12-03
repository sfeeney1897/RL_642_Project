"""Launch the main training runs: 5 seeds of one governor, in parallel, at one step budget.

Usage, from the repo root with the `fishery` conda env active:

    python -m experiments.main_runs --algo ppo --hparams tuning/results/ppo_hparams.json
    python -m experiments.main_runs --algo recurrent_ppo --hparams tuning/results/recurrent_ppo_hparams.json

Defaults: seeds 0-4, 1,000,000 env steps (matched between the two algorithms), one torch
thread per process. Runs go to runs/main/<algo>/seed<S>/. A completed seed matching the requested
configuration is skipped, so rerunning after an interruption only trains what's missing (an
unfinished run directory is set aside, not deleted).

The manifest experiments/results/main_runs_<algo>.json records the command, budget, seeds,
hyperparameters (and the file they came from), git state, and each run's directory and
wall-clock time, for the report and for the evaluation script.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-27 at Sean's request. OpenAI
Codex added the check on finished runs on 2026-12-02 at Ahad's.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from training.parallel import run_jobs
from training.train import ALGOS, DEFAULT_HPARAMS, REPO_ROOT, _git_commit, make_config, read_run_config, train

MAIN_SEEDS = (0, 1, 2, 3, 4)
MAIN_TIMESTEPS = 1_000_000
RUNS_ROOT = REPO_ROOT / "runs" / "main"
RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def run_seed(algo: str, seed: int, timesteps: int, hparams: dict[str, Any], out_root: str,
             checkpoint_freq: int = 100_000, torch_threads: int = 1) -> dict[str, Any]:
    run_dir = Path(out_root) / algo / f"seed{seed}"
    if (run_dir / "model.zip").is_file() and (run_dir / "timing.json").is_file():
        saved = read_run_config(run_dir)
        timing = json.loads((run_dir / "timing.json").read_text())
        _, policy, history = ALGOS[algo]
        expected = {"algo": algo, "seed": seed, "total_timesteps": timesteps, "policy": policy,
                    "hparams": {**DEFAULT_HPARAMS, **hparams}, "env_config": dataclasses.asdict(make_config()),
                    "population": "training", "history_len": history, "n_envs": 1, "device": "cpu",
                    "torch_threads": torch_threads}
        # Historical runs recorded the checkpoint files but omitted the interval.
        if "checkpoint_freq" in saved:
            expected["checkpoint_freq"] = checkpoint_freq
        mismatches = [k for k, v in json.loads(json.dumps(expected)).items() if saved.get(k) != v]
        steps = timing["env_steps"]
        if steps < timesteps:
            mismatches.append("completed steps")
        interval = max(1, checkpoint_freq)
        checkpoints = {f"model_{n}_steps.zip" for n in range(interval, steps + 1, interval)}
        if {p.name for p in (run_dir / "checkpoints").glob("model_*_steps.zip")} != checkpoints:
            mismatches.append("checkpoint files")
        if mismatches:
            raise ValueError(f"{run_dir} differs in {', '.join(mismatches)}. "
                             "Use a separate --out-root and --results-dir for a different run.")
    else:
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(f"{run_dir.name}.incomplete-{datetime.now():%Y%m%d-%H%M%S-%f}"))
        train(algo, seed=seed, total_timesteps=timesteps, hparams=hparams, out_root=out_root,
              run_name=run_dir.name, checkpoint_freq=checkpoint_freq, torch_threads=torch_threads)
        timing = json.loads((run_dir / "timing.json").read_text())
    return {"seed": seed, "run_dir": str(run_dir), **timing}


def main_runs(
    algo: str,
    hparams: dict[str, Any],
    hparams_source: str | None = None,
    seeds=MAIN_SEEDS,
    timesteps: int = MAIN_TIMESTEPS,
    workers: int | None = None,
    out_root: Path | str = RUNS_ROOT,
    results_dir: Path | str = RESULTS_DIR,
    checkpoint_freq: int = 100_000,
    command: str | None = None,
) -> dict[str, Any]:
    seeds = [int(s) for s in seeds]
    jobs = [dict(algo=algo, seed=s, timesteps=int(timesteps), hparams=hparams, out_root=str(out_root),
                 checkpoint_freq=checkpoint_freq) for s in seeds]
    started = datetime.now().isoformat(timespec="seconds")
    git = _git_commit()  # the code the runs train with, read before training starts

    def progress(job, result):
        status = f"FAILED: {result!r}" if isinstance(result, Exception) else \
            f"{result['env_steps']} steps in {result['wall_clock_seconds'] / 3600:.2f} h"
        print(f"{algo} seed {job['seed']}: {status}", flush=True)

    results = run_jobs(run_seed, jobs, workers=workers or len(seeds), on_done=progress)
    failed = [j["seed"] for j, r in zip(jobs, results) if isinstance(r, Exception)]

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "started": started,
        "command": command,
        "git": git,
        "algo": algo,
        "timesteps": int(timesteps),
        "seeds": seeds,
        "hparams": hparams,
        "hparams_source": hparams_source,
        "runs": [r for r in results if not isinstance(r, Exception)],
        "failed_seeds": failed,
    }
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    path = Path(results_dir) / f"main_runs_{algo}.json"
    if failed:
        if not path.exists():
            path.write_text(json.dumps(manifest, indent=2))
        errors = "; ".join(str(r) for r in results if isinstance(r, Exception))
        raise RuntimeError(f"seeds {failed} failed: {errors}")
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Train the main runs of one governor.")
    parser.add_argument("--algo", required=True, choices=["ppo", "recurrent_ppo"])
    parser.add_argument("--hparams", type=Path, required=True,
                        help="JSON hyperparameters, normally tuning/results/<algo>_hparams.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(MAIN_SEEDS))
    parser.add_argument("--timesteps", type=int, default=MAIN_TIMESTEPS)
    parser.add_argument("--workers", type=int, help="default: one process per seed")
    parser.add_argument("--out-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    hparams = json.loads(args.hparams.read_text())
    return main_runs(
        args.algo, hparams, hparams_source=str(args.hparams), seeds=args.seeds, timesteps=args.timesteps,
        workers=args.workers, out_root=args.out_root, results_dir=args.results_dir,
        command=" ".join(["python -m experiments.main_runs", *(argv if argv is not None else sys.argv[1:])]),
    )


if __name__ == "__main__":
    main()
