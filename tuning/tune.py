"""Tune the RL hyperparameters of the PPO and RecurrentPPO governors.

Usage, from the repo root with the `fishery` conda env active:

    python -m tuning.tune --algo ppo                  # 8 trials x 2 seeds at 1M steps
    python -m tuning.tune --algo recurrent_ppo        # 8 trials x 1 seed at 300k steps
    python -m tuning.tune --algo ppo --dry-run        # list the trials, train nothing
    python -m tuning.tune --algo ppo --select-only    # re-pick from finished trials

Method (agreed 2026-11-27; the report must state it):
- One factor at a time around the library defaults (SB3 for PPO, sb3-contrib for
  RecurrentPPO): the default, plus one trial for each non-default value in SEARCH_SPACE,
  changing only that value. That's the same method as Ahad's pilot sweep.
- Each trial trains with TRAIN_SEEDS (separate from the main runs' 0-4) on the training
  mix, which is the only population tuning ever sees, so every shifted scenario stays
  zero-shot. PPO uses seeds 1000 and 1001 at 1M steps. RecurrentPPO uses seed 1000 only,
  at 300k steps (Sean's call, 2026-11-28): on this laptop RecurrentPPO tops out near
  245 env steps/s in total however many processes run, so the planned 2 seeds at 500k
  would have taken about 9 hours. The 2 SE rule still works with one seed, since its
  standard error is over validation episodes, but it can't see seed variation.
- Score: the mean discounted return (gamma 0.99) of the final deterministic policy on
  validation seeds 10,100-10,299, the seeds Ahad tuned the baselines on, averaged over
  the training seeds. They're disjoint from the pilots (0-10,099) and from held-out
  evaluation (100,000 and up).
- Choice: the trial with the best score, unless its lead over the default is within
  2 standard errors, in which case the default stays. The standard error is of the
  per-episode paired difference (trial minus default, each averaged over the training
  seeds), so it measures episode variation; the two seeds' scores are saved as well.
  Only single-factor trials are compared: an untried combination of winners isn't picked.
- Learning curves: every checkpoint (every 100k steps) is also scored on the first 100
  validation seeds, to check whether the main runs' budget is enough.

Outputs, in tuning/results/:
    <algo>_trials.csv     one row per trial and training seed, with the commit that trained it
    <algo>_curves.csv     one row per checkpoint
    <algo>_summary.csv    one row per trial, ranked
    <algo>_chosen.json    search space, budget, seeds, trial count, rule, ranking, choice, reason
    <algo>_hparams.json   the chosen hyperparameters, for training.train --hparams

Training runs go to runs/tuning/<algo>/<trial>_seed<S>/ (git-ignored). A finished run
keeps its eval.json, so rerunning the command skips it and only trains what's missing. If a
finished run was made with other settings, the command stops before it trains anything. The
results are written only once all of them are ready, and --select-only with some runs missing
doesn't replace a choice that's already saved. Nor does a search with other settings, or with
fewer trials or training seeds: it stops before any training, and needs its own --results-dir.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-27 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex found that a score could be reused under other settings and
that a failed choice could leave half-written results. Claude Code added the check on finished
runs, and Codex protected the results, also from a search with fewer trials or training seeds.
Claude Code moved that check to training/train.py and extended it to other settings.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from evaluation import run_episode
from evaluation.metrics import GAMMA, discounted_return
from training.parallel import run_jobs
from training.train import (
    REPO_ROOT, _git_commit, check_saved_record, load_run, make_env_for_run, read_run_config, settings_that_differ,
    train,
)

TRAIN_SEEDS = {"ppo": (1000, 1001), "recurrent_ppo": (1000,)}
VALIDATION_SEEDS = range(10_100, 10_300)  # the baselines' validation seeds (ahad-baselines)
CURVE_EPISODES = 100  # checkpoints are scored on the first 100 validation seeds
CHECKPOINT_FREQ = 100_000
DEFAULT_TIMESTEPS = {"ppo": 1_000_000, "recurrent_ppo": 300_000}
SE_RULE = 2.0

RESULTS_DIR = REPO_ROOT / "tuning" / "results"
RUNS_ROOT = REPO_ROOT / "runs" / "tuning"

# Library defaults of the tuned factors, written to chosen.json so the report can list them.
LIBRARY_DEFAULTS = {
    "ppo": {"learning_rate": 3e-4, "n_steps": 2048, "net_arch": [64, 64], "ent_coef": 0.0, "gae_lambda": 0.95},
    "recurrent_ppo": {
        "learning_rate": 3e-4, "n_steps": 128, "lstm_hidden_size": 256, "ent_coef": 0.0, "gae_lambda": 0.95,
    },
}
# The non-default values tried, one trial each.
SEARCH_SPACE = {
    "ppo": {
        "learning_rate": [1e-4, 1e-3],
        "n_steps": [1024, 4096],
        "net_arch": [[128, 128]],
        "ent_coef": [0.01],
        "gae_lambda": [0.9],
    },
    "recurrent_ppo": {
        "learning_rate": [1e-4, 1e-3],
        "n_steps": [256, 512],
        "lstm_hidden_size": [64],
        "ent_coef": [0.01],
        "gae_lambda": [0.9],
    },
}
POLICY_KWARGS = {"net_arch", "lstm_hidden_size"}  # factors that go inside policy_kwargs


# --- trials ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trial:
    name: str
    factor: str | None  # None for the default
    value: Any
    hparams: dict[str, Any]


def _value_label(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "x".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def to_hparams(factor: str, value: Any) -> dict[str, Any]:
    """One factor's setting as training.train hyperparameters."""
    if factor in POLICY_KWARGS:
        return {"policy_kwargs": {factor: value}}
    return {factor: value}


def make_trials(algo: str, search_space: dict[str, list] | None = None) -> list[Trial]:
    """The default, then one trial per non-default value, in SEARCH_SPACE order."""
    space = SEARCH_SPACE[algo] if search_space is None else search_space
    trials = [Trial("default", None, None, {})]
    for factor, values in space.items():
        for value in values:
            trials.append(Trial(f"{factor}-{_value_label(value)}", factor, value, to_hparams(factor, value)))
    names = [t.name for t in trials]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate trial names: {names}")
    return trials


# --- one training run, then its evaluation (runs in a worker process) ------------------------


def _returns(env, model, seeds: Sequence[int]) -> tuple[list[float], list[bool]]:
    returns, depleted = [], []
    for s in seeds:
        log = run_episode(env, model, seed=s)
        returns.append(discounted_return(log.rewards, GAMMA))
        depleted.append(bool(log.depleted.any()))
    return returns, depleted


def _checkpoint_steps(path: Path) -> int:
    return int(path.stem.split("_")[1])  # model_<N>_steps


def _has_curve_on(result: dict[str, Any], curve_seeds: list[int]) -> bool:
    """Whether a finished run's learning curve uses these episodes. eval.json lists them since
    2026-12-02. Before that, the curve's last point shows them: it's the final policy's mean
    return over the curve's episodes, which are the first of the validation episodes."""
    if "curve_seeds" in result:
        return result["curve_seeds"] == curve_seeds
    over_these = np.mean(result["returns"][:len(curve_seeds)])
    return bool(np.isclose(result["curve"][-1]["return_mean"], over_these, rtol=0, atol=1e-9))


def saved_result(
    algo: str,
    trial: str,
    hparams: dict[str, Any],
    seed: int,
    timesteps: int,
    out_root: str,
    val_seeds: list[int],
    curve_seeds: list[int],
    checkpoint_freq: int = CHECKPOINT_FREQ,
    torch_threads: int = 1,
) -> dict[str, Any] | None:
    """The eval.json of a finished (trial, seed), or None if it hasn't finished. It's an error if
    it was made with other settings, because its score would go into the results under these."""
    run_dir = Path(out_root) / algo / f"{trial}_seed{seed}"
    if not (run_dir / "eval.json").exists():
        return None
    result = json.loads((run_dir / "eval.json").read_text())
    different = settings_that_differ(run_dir, algo, seed, timesteps, hparams, checkpoint_freq, torch_threads)
    if result["val_seeds"] != val_seeds:
        different.append("validation episodes")
    elif not _has_curve_on(result, curve_seeds):
        different.append("curve episodes")
    if different:
        raise ValueError(f"{run_dir} differs in {', '.join(different)}. "
                         "Use a separate --out-root and --results-dir for different settings.")
    return {"git": read_run_config(run_dir)["git"], **result}  # eval.json has it since 2026-12-02


def run_trial_seed(
    algo: str,
    trial: str,
    hparams: dict[str, Any],
    seed: int,
    timesteps: int,
    out_root: str,
    val_seeds: list[int],
    curve_seeds: list[int],
    checkpoint_freq: int = CHECKPOINT_FREQ,
    torch_threads: int = 1,
) -> dict[str, Any]:
    """Train one (trial, seed), score its checkpoints and final policy, save eval.json."""
    finished = saved_result(algo, trial, hparams, seed, timesteps, out_root, val_seeds, curve_seeds,
                            checkpoint_freq, torch_threads)
    if finished is not None:
        return finished
    run_dir = Path(out_root) / algo / f"{trial}_seed{seed}"
    if run_dir.exists():  # an interrupted run: keep it aside rather than delete it
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.incomplete-{datetime.now():%Y%m%d-%H%M%S}"))

    train(
        algo, seed=seed, total_timesteps=timesteps, hparams=hparams, out_root=out_root,
        run_name=run_dir.name, checkpoint_freq=checkpoint_freq, torch_threads=torch_threads,
    )
    timing = json.loads((run_dir / "timing.json").read_text())
    env = make_env_for_run(run_dir)

    curve = []
    for ckpt in sorted((run_dir / "checkpoints").glob("model_*_steps.zip"), key=_checkpoint_steps):
        rets, _ = _returns(env, load_run(run_dir, checkpoint=ckpt.stem), curve_seeds)
        curve.append({"steps": _checkpoint_steps(ckpt), "return_mean": float(np.mean(rets)),
                      "return_se": float(np.std(rets, ddof=1) / np.sqrt(len(rets))) if len(rets) > 1 else 0.0})
    final_returns, final_depleted = _returns(env, load_run(run_dir), val_seeds)
    curve.append({"steps": timing["env_steps"], "final": True,
                  "return_mean": float(np.mean(final_returns[: len(curve_seeds)]))})

    result = {
        "algo": algo, "trial": trial, "seed": seed, "hparams": hparams, "timesteps": timesteps,
        "git": read_run_config(run_dir)["git"],
        "env_steps": timing["env_steps"], "wall_clock_seconds": timing["wall_clock_seconds"],
        "env_steps_per_second": timing["env_steps_per_second"],
        "val_seeds": list(val_seeds), "returns": final_returns, "depleted": final_depleted,
        "curve_seeds": list(curve_seeds), "curve": curve,
    }
    (run_dir / "eval.json").write_text(json.dumps(result, indent=1))
    return result


# --- choosing --------------------------------------------------------------------------------


def summarize(trials: Sequence[Trial], results: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """One row per trial, ranked by mean return. Needs the default trial and the same
    validation seeds everywhere."""
    by_trial: dict[str, list[dict]] = {}
    for r in results:
        by_trial.setdefault(r["trial"], []).append(r)
    if "default" not in by_trial:
        raise ValueError("the default trial has no results")
    seeds_ref = by_trial["default"][0]["val_seeds"]

    def per_episode(rs):  # (n_episodes,) average over training seeds
        for r in rs:
            if r["val_seeds"] != seeds_ref:
                raise ValueError(f"{r['trial']} seed {r['seed']} used different validation seeds")
        return np.mean([r["returns"] for r in rs], axis=0)

    default_ep = per_episode(by_trial["default"])
    n = len(default_ep)
    rows = []
    for t in trials:
        rs = sorted(by_trial.get(t.name, []), key=lambda r: r["seed"])
        if not rs:
            continue
        ep = per_episode(rs)
        diff = ep - default_ep
        rows.append({
            "trial": t.name, "factor": t.factor, "value": json.dumps(t.value),
            "n_train_seeds": len(rs), "train_seeds": json.dumps([r["seed"] for r in rs]),
            "return_mean": float(ep.mean()), "return_se": float(ep.std(ddof=1) / np.sqrt(n)),
            "seed_means": json.dumps([round(float(np.mean(r["returns"])), 4) for r in rs]),
            "diff_vs_default": float(diff.mean()),
            "diff_se": float(diff.std(ddof=1) / np.sqrt(n)) if t.name != "default" else 0.0,
            "depletion_rate": float(np.mean([d for r in rs for d in r["depleted"]])),
            "env_steps_per_second": float(np.mean([r["env_steps_per_second"] for r in rs])),
            "wall_clock_hours": float(np.mean([r["wall_clock_seconds"] for r in rs]) / 3600),
        })
    return pd.DataFrame(rows).sort_values("return_mean", ascending=False, ignore_index=True)


def choose(summary: pd.DataFrame, se_rule: float = SE_RULE) -> tuple[str, str]:
    """(chosen trial, reason)."""
    best = summary.iloc[0]
    if best["trial"] == "default":
        return "default", "the default has the best mean validation return"
    lead, se = best["diff_vs_default"], best["diff_se"]
    if lead > se_rule * se:
        return best["trial"], (f"{best['trial']} beats the default by {lead:.3f} "
                               f"(more than {se_rule:g} SE = {se_rule * se:.3f})")
    return "default", (f"the best trial, {best['trial']}, leads the default by only {lead:.3f}, "
                       f"within {se_rule:g} SE ({se_rule * se:.3f}), so the default stays")


def write_results(
    algo: str, trials: Sequence[Trial], results: Sequence[dict[str, Any]], results_dir: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    trial_rows, curve_rows = [], []
    for r in results:
        trial_rows.append({
            "trial": r["trial"], "seed": r["seed"], "return_mean": float(np.mean(r["returns"])),
            "return_se": float(np.std(r["returns"], ddof=1) / np.sqrt(len(r["returns"]))),
            "depletion_rate": float(np.mean(r["depleted"])), "env_steps": r["env_steps"],
            "wall_clock_seconds": r["wall_clock_seconds"], "env_steps_per_second": r["env_steps_per_second"],
            "commit": r["git"]["commit"], "dirty": r["git"]["dirty"],
        })
        for c in r["curve"]:
            curve_rows.append({"trial": r["trial"], "seed": r["seed"], **c})
    summary = summarize(trials, results)
    chosen, reason = choose(summary)
    chosen_hparams = next(t.hparams for t in trials if t.name == chosen)

    record = {
        **meta,
        "algo": algo,
        "method": "one factor at a time around the library defaults; score = mean discounted "
                  "return (gamma 0.99) of the final deterministic policy on the validation seeds, "
                  "averaged over the training seeds; trials on the training mix only",
        "rule": f"best mean return, unless its paired lead over the default is within {SE_RULE:g} SE",
        "library_defaults": LIBRARY_DEFAULTS.get(algo),
        "search_space": {
            f: [t.value for t in trials if t.factor == f]
            for f in dict.fromkeys(t.factor for t in trials if t.factor)
        },
        "requested_train_seeds": meta["train_seeds"],
        "train_seeds": sorted({r["seed"] for r in results}),
        "completed_seeds_by_trial": {r.trial: json.loads(r.train_seeds) for r in summary.itertuples()},
        "n_requested_trials": len(trials),
        "n_trials": len(summary),
        "n_training_runs": len(results),
        "ranking": summary[["trial", "return_mean", "return_se", "diff_vs_default", "diff_se",
                            "seed_means", "depletion_rate"]].to_dict(orient="records"),
        "chosen_trial": chosen,
        "chosen_hparams": chosen_hparams,
        "reason": reason,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    # Write everything next to the saved results first, so an error can't leave them half replaced.
    with TemporaryDirectory(dir=results_dir) as temp:
        stage = Path(temp)
        pd.DataFrame(trial_rows).to_csv(stage / f"{algo}_trials.csv", index=False)
        pd.DataFrame(curve_rows).to_csv(stage / f"{algo}_curves.csv", index=False)
        summary.to_csv(stage / f"{algo}_summary.csv", index=False)
        (stage / f"{algo}_hparams.json").write_text(json.dumps(chosen_hparams, indent=2))
        (stage / f"{algo}_chosen.json").write_text(json.dumps(record, indent=2))
        for path in stage.iterdir():
            path.replace(results_dir / path.name)
    return record


# --- driver ----------------------------------------------------------------------------------


def _runs_behind(choice: dict[str, Any]) -> set[tuple[str, int]]:
    """The (trial, training seed) pairs that a saved <algo>_chosen.json was chosen from."""
    seeds = choice.get("completed_seeds_by_trial")
    if seeds is None:  # our own searches, from before 2026-12-02: every trial had the same seeds
        seeds = {row["trial"]: choice["train_seeds"] for row in choice["ranking"]}
    return {(trial, seed) for trial, trial_seeds in seeds.items() for seed in trial_seeds}


def tune(
    algo: str,
    timesteps: int | None = None,
    train_seeds: Sequence[int] | None = None,
    val_seeds: Sequence[int] = VALIDATION_SEEDS,
    curve_episodes: int = CURVE_EPISODES,
    workers: int = 1,
    trials: Sequence[Trial] | None = None,
    base_hparams: dict[str, Any] | None = None,
    out_root: Path | str = RUNS_ROOT,
    results_dir: Path | str = RESULTS_DIR,
    checkpoint_freq: int = CHECKPOINT_FREQ,
    select_only: bool = False,
    command: str | None = None,
) -> dict[str, Any]:
    """Run every (trial, training seed) that's missing, then pick and write the results.

    base_hparams sit under every trial's own setting; they're for the tests' tiny runs
    and stay empty in real tuning, so the default trial is the library default.
    """
    timesteps = DEFAULT_TIMESTEPS[algo] if timesteps is None else timesteps
    if timesteps < 1 or curve_episodes < 1 or not len(val_seeds):
        raise ValueError("timesteps, curve_episodes and the number of validation episodes must be at least 1")
    train_seeds = TRAIN_SEEDS[algo] if train_seeds is None else train_seeds
    trials = list(trials) if trials is not None else make_trials(algo)
    base = dict(base_hparams or {})
    jobs = []
    for t in trials:
        hp = {**base, **t.hparams}
        if "policy_kwargs" in base and "policy_kwargs" in t.hparams:
            hp["policy_kwargs"] = {**base["policy_kwargs"], **t.hparams["policy_kwargs"]}
        for s in train_seeds:
            jobs.append(dict(
                algo=algo, trial=t.name, hparams=hp, seed=int(s), timesteps=int(timesteps),
                out_root=str(out_root), val_seeds=[int(v) for v in val_seeds],
                curve_seeds=[int(v) for v in list(val_seeds)[:curve_episodes]],
                checkpoint_freq=checkpoint_freq,
            ))

    settings = {
        "timesteps": int(timesteps),
        "val_seeds": f"{min(val_seeds)}-{max(val_seeds)} ({len(val_seeds)} episodes, deterministic)",
        "curve_episodes": curve_episodes,
        "checkpoint_freq": checkpoint_freq,
        "base_hparams": base,
    }
    chosen_path = Path(results_dir) / f"{algo}_chosen.json"
    # Both checks stop the command before any training: one reads the finished runs, the other the saved choice.
    finished = [saved_result(**job) for job in jobs]
    check_saved_record(chosen_path, settings, [(job["trial"], job["seed"]) for job in jobs], _runs_behind)
    if select_only:
        results = [r for r in finished if r is not None]
        if results and len(results) < len(jobs) and chosen_path.is_file():
            raise ValueError(f"{len(jobs) - len(results)} of {len(jobs)} runs are missing, so this would replace the "
                             f"choice saved in {results_dir} with one from part of the search. "
                             "Use a separate --results-dir.")
        for job, r in zip(jobs, finished):
            if r is None:
                print(f"missing: {job['trial']} seed {job['seed']}")
    else:
        done = {"n": 0}

        def progress(job, result):
            done["n"] += 1
            if isinstance(result, Exception):
                status = f"FAILED: {result!r}"
            else:
                status = (f"return {np.mean(result['returns']):.3f}, "
                          f"{result['env_steps_per_second']:.0f} steps/s")
            print(f"[{done['n']}/{len(jobs)}] {job['trial']} seed {job['seed']}: {status}", flush=True)

        outcome = run_jobs(run_trial_seed, jobs, workers=workers, on_done=progress)
        failed = [j for j, r in zip(jobs, outcome) if isinstance(r, Exception)]
        if failed:
            raise RuntimeError(f"{len(failed)} training runs failed; rerun to retry only those: "
                               f"{[(j['trial'], j['seed']) for j in failed]}")
        results = outcome

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "git": _git_commit(),
        "train_seeds": [int(s) for s in train_seeds],
        **settings,
    }
    return write_results(algo, trials, results, Path(results_dir), meta)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Tune PPO or RecurrentPPO hyperparameters.")
    parser.add_argument("--algo", required=True, choices=sorted(SEARCH_SPACE))
    parser.add_argument("--timesteps", type=int, help="default: 1M for ppo, 300k for recurrent_ppo")
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--train-seeds", type=int, nargs="+",
                        help="default: 1000 1001 for ppo, 1000 for recurrent_ppo")
    parser.add_argument("--episodes", type=int, default=len(VALIDATION_SEEDS),
                        help="validation episodes, from seed 10,100")
    parser.add_argument("--curve-episodes", type=int, default=CURVE_EPISODES)
    parser.add_argument("--trials", nargs="+", help="run only these trial names")
    parser.add_argument("--out-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="list the trials and exit")
    parser.add_argument("--select-only", action="store_true", help="pick from finished runs only")
    args = parser.parse_args(argv)

    trials = make_trials(args.algo)
    if args.trials:
        unknown = set(args.trials) - {t.name for t in trials}
        if unknown:
            parser.error(f"unknown trials {sorted(unknown)}; known: {[t.name for t in trials]}")
        trials = [t for t in trials if t.name in args.trials or t.name == "default"]
    train_seeds = args.train_seeds or list(TRAIN_SEEDS[args.algo])
    if args.dry_run:
        for t in trials:
            print(f"{t.name:24s} {json.dumps(t.hparams)}")
        print(f"{len(trials)} trials x {len(train_seeds)} seeds = {len(trials) * len(train_seeds)} runs")
        return {}

    val_seeds = range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.episodes)
    record = tune(
        args.algo, timesteps=args.timesteps, train_seeds=train_seeds, val_seeds=val_seeds,
        curve_episodes=args.curve_episodes, workers=args.workers, trials=trials,
        out_root=args.out_root, results_dir=args.results_dir, select_only=args.select_only,
        command=" ".join(["python -m tuning.tune", *(argv if argv is not None else sys.argv[1:])]),
    )
    print(f"chosen: {record['chosen_trial']} ({record['reason']})")
    print(f"hyperparameters: {args.results_dir / (args.algo + '_hparams.json')}")
    return record


if __name__ == "__main__":
    main()
