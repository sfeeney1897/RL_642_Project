"""Train a governor: SB3 PPO on the 5-step history, or sb3-contrib RecurrentPPO
(MlpLstmPolicy) on the 1-step observation.

Usage, from the repo root with the `fishery` conda env active:

    python -m training.train --algo ppo --seed 0 --timesteps 1000000
    python -m training.train --algo recurrent_ppo --seed 0 --timesteps 1000000
    python -m training.train --algo ppo --seed 0 --timesteps 20000 --set learning_rate=1e-4 --env noise_sigma=0.01

Each run writes to runs/<algo>/<run_name>/:

    run_config.json   everything needed to reproduce the run: algorithm, seed, step budget,
                      RL hyperparameters, the full FisheryConfig, population, history_len,
                      n_envs, package versions, git commit
    tensorboard/      SB3's TensorBoard logs (rollout/ep_rew_mean comes from the Monitor wrapper)
    checkpoints/      the model every --checkpoint-freq env steps
    model.zip         the final model
    timing.json       wall-clock training time and env steps per second

Hyperparameters default to SB3's own defaults, except gamma, which is set to the spec's
gamma_G = 0.99 explicitly (also SB3's default) so it's always written to run_config.json.
Override with --hparams file.json and/or --set key=value (values are parsed as JSON when
possible, so --set policy_kwargs='{"net_arch": [64, 64]}' works).

The env config is whatever FisheryConfig's defaults are on the current branch, plus any
--env key=value overrides, so the same script works before and after ahad-dev (fleet
changes) is merged; run_config.json records which version a run used.

Load a finished run for evaluation with load_run(run_dir) and make_env_for_run(run_dir).

Training uses the CPU: SB3 recommends it for MLP policies.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-24 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex added checkpoint_freq to the saved config, and Claude
Code added settings_that_differ and check_saved_record, from checks that Codex wrote for
experiments.main_runs and tuning.tune.
The make_vec_env / CheckpointCallback / tensorboard_log usage follows the
Stable-Baselines3 documentation (https://stable-baselines3.readthedocs.io).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import sb3_contrib
import stable_baselines3
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

import fishery
from fishery import FisheryConfig, FisheryEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_ROOT = REPO_ROOT / "runs"

ALGOS = {
    "ppo": (PPO, "MlpPolicy", 5),
    "recurrent_ppo": (RecurrentPPO, "MlpLstmPolicy", 1),
}

POPULATIONS = {
    "training": fishery.TRAINING,
    "aggressive_heavy": fishery.AGGRESSIVE_HEAVY,
}

DEFAULT_HPARAMS = {"gamma": 0.99}


# --- configs ---------------------------------------------------------------------------------


def parse_value(text: str) -> Any:
    """'3e-4' -> 0.0003, '[50, 150]' -> [50, 150], 'true' -> True, 'abc' -> 'abc'."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_assignments(items: list[str] | None) -> dict[str, Any]:
    """['a=1', 'b=x'] -> {'a': 1, 'b': 'x'}."""
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {item!r}")
        out[key.strip()] = parse_value(value.strip())
    return out


def make_config(overrides: dict[str, Any] | None = None) -> FisheryConfig:
    """FisheryConfig defaults plus overrides. JSON lists become tuples, since the
    config's range fields are tuples."""
    overrides = dict(overrides or {})
    known = {f.name for f in dataclasses.fields(FisheryConfig)}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"unknown FisheryConfig fields: {sorted(unknown)}")
    for key, value in overrides.items():
        if isinstance(value, list):
            overrides[key] = tuple(value)
    return FisheryConfig(**overrides)


def _git_commit() -> dict[str, Any]:
    def run(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None}


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "sb3_contrib": sb3_contrib.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


# --- training --------------------------------------------------------------------------------


def train(
    algo: str,
    seed: int,
    total_timesteps: int,
    hparams: dict[str, Any] | None = None,
    env_overrides: dict[str, Any] | None = None,
    population: str = "training",
    history_len: int | None = None,
    n_envs: int = 1,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    run_name: str | None = None,
    checkpoint_freq: int = 100_000,
    progress_bar: bool = False,
    verbose: int = 0,
    torch_threads: int | None = None,
) -> Path:
    """Train one governor and return its run directory.

    torch_threads: set to 1 when running several seeds as parallel processes, so they
    don't compete for every core.
    """
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {sorted(ALGOS)}, got {algo!r}")
    if population not in POPULATIONS:
        raise ValueError(f"population must be one of {sorted(POPULATIONS)}, got {population!r}")
    model_cls, policy, default_history = ALGOS[algo]
    history_len = default_history if history_len is None else history_len
    config = make_config(env_overrides)
    pop_spec = POPULATIONS[population]
    full_hparams = {**DEFAULT_HPARAMS, **(hparams or {})}

    run_name = run_name or f"seed{seed}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(out_root) / algo / run_name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; pick another run_name")
    (run_dir / "checkpoints").mkdir(parents=True)

    run_config = {
        "algo": algo,
        "policy": policy,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "hparams": full_hparams,
        "env_config": dataclasses.asdict(config),
        "population": population,
        "history_len": history_len,
        "n_envs": n_envs,
        "checkpoint_freq": checkpoint_freq,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "started": datetime.now().isoformat(timespec="seconds"),
        "git": _git_commit(),
        "versions": _versions(),
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    # Env i of the vector env is seeded with seed + i at its first reset, then continues
    # from its own generator. Monitor (added by make_vec_env) logs episode returns.
    vec_env = make_vec_env(
        lambda: FisheryEnv(config=config, population=pop_spec, history_len=history_len),
        n_envs=n_envs,
        seed=seed,
    )
    model = model_cls(
        policy,
        vec_env,
        seed=seed,
        device="cpu",
        tensorboard_log=str(run_dir / "tensorboard"),
        verbose=verbose,
        **full_hparams,
    )
    checkpoint = CheckpointCallback(
        save_freq=max(checkpoint_freq // n_envs, 1),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="model",
    )

    start = time.perf_counter()
    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint,
        tb_log_name="run",
        progress_bar=progress_bar,
    )
    wall = time.perf_counter() - start

    model.save(run_dir / "model.zip")
    timing = {
        "wall_clock_seconds": wall,
        "env_steps": int(model.num_timesteps),
        "env_steps_per_second": model.num_timesteps / wall if wall > 0 else None,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    vec_env.close()
    return run_dir


# --- loading a finished run ------------------------------------------------------------------


def read_run_config(run_dir: Path | str) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "run_config.json").read_text())


def settings_that_differ(
    run_dir: Path | str, algo: str, seed: int, total_timesteps: int, hparams: dict[str, Any], checkpoint_freq: int,
    torch_threads: int,
) -> list[str]:
    """The settings of a saved run that aren't what train() would use now, given these arguments
    and its defaults. Tuning and the main runs reuse a finished run only if this list is empty."""
    saved = read_run_config(run_dir)
    # FisheryConfig may have gained fields since. They take their defaults, as in make_env_for_run.
    saved["env_config"] = dataclasses.asdict(make_config(saved["env_config"]))
    _, policy, history_len = ALGOS[algo]
    wanted = {
        "algo": algo, "policy": policy, "seed": seed, "total_timesteps": total_timesteps,
        "hparams": {**DEFAULT_HPARAMS, **hparams}, "env_config": dataclasses.asdict(make_config()),
        "population": "training", "history_len": history_len, "n_envs": 1, "device": "cpu",
        "torch_threads": torch_threads,
    }
    if "checkpoint_freq" in saved:  # runs from before 2026-12-02 didn't save it
        wanted["checkpoint_freq"] = checkpoint_freq
    saved, wanted = (json.loads(json.dumps(settings)) for settings in (saved, wanted))  # tuples to lists
    return [name for name, value in wanted.items() if saved.get(name) != value]


def check_saved_record(
    path: Path, settings: dict[str, Any], runs: Iterable[Any], saved_runs: Callable[[dict[str, Any]], Iterable[Any]],
    what: str = "runs",
) -> None:
    """Stop if a command with these settings and runs would replace the record saved at path with
    one that has other settings, or that leaves out some of its runs. Repeating a command, or adding
    runs to it, is fine. Tuning, the main runs and the choice of checkpoints call this before they
    start, because their records take hours to make and the runs behind them aren't in the repository.
    """
    if not path.is_file():
        return
    saved = json.loads(path.read_text())
    needed = set(saved_runs(saved))
    if not needed:
        return  # every run of a first attempt failed, so there's nothing to lose
    settings = json.loads(json.dumps(settings))  # tuples to lists
    different = [f"{name} {saved.get(name)}, not {value}" for name, value in settings.items()
                 if saved.get(name) != value]
    if different:
        raise ValueError(f"This would replace {path}, which was made with {'; '.join(different)}. "
                         "Use a separate --results-dir.")
    left_out = needed - set(runs)
    if left_out:
        raise ValueError(f"This would replace {path} with a record that leaves out {len(left_out)} of its "
                         f"{len(needed)} {what}. Use a separate --results-dir.")


def load_run(run_dir: Path | str, checkpoint: str | None = None):
    """The trained model of a run (or one of its checkpoints, e.g. 'model_100000_steps')."""
    run_dir = Path(run_dir)
    cfg = read_run_config(run_dir)
    model_cls = ALGOS[cfg["algo"]][0]
    path = run_dir / "model.zip" if checkpoint is None else run_dir / "checkpoints" / f"{checkpoint}.zip"
    return model_cls.load(path, device="cpu")


def make_env_for_run(run_dir: Path | str, population: str | None = None, **config_overrides) -> FisheryEnv:
    """A FisheryEnv matching the run's training env, with optional changes for evaluation
    scenarios, e.g. make_env_for_run(d, population="aggressive_heavy", max_steps=400)."""
    cfg = read_run_config(run_dir)
    env_config = {**cfg["env_config"], **config_overrides}
    return FisheryEnv(
        config=make_config(env_config),
        population=POPULATIONS[population or cfg["population"]],
        history_len=cfg["history_len"],
    )


# --- CLI -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--algo", required=True, choices=sorted(ALGOS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--hparams", type=Path, help="JSON file of RL hyperparameters")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="RL hyperparameter overrides")
    parser.add_argument("--env", nargs="*", metavar="KEY=VALUE", help="FisheryConfig overrides")
    parser.add_argument("--population", default="training", choices=sorted(POPULATIONS))
    parser.add_argument("--history-len", type=int, help="default: 5 for ppo, 1 for recurrent_ppo")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-name")
    parser.add_argument("--checkpoint-freq", type=int, default=100_000)
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, help="use 1 when running seeds in parallel")
    args = parser.parse_args(argv)

    hparams = json.loads(args.hparams.read_text()) if args.hparams else {}
    hparams.update(parse_assignments(args.set))
    run_dir = train(
        algo=args.algo,
        seed=args.seed,
        total_timesteps=args.timesteps,
        hparams=hparams,
        env_overrides=parse_assignments(args.env),
        population=args.population,
        history_len=args.history_len,
        n_envs=args.n_envs,
        out_root=args.out_root,
        run_name=args.run_name,
        checkpoint_freq=args.checkpoint_freq,
        progress_bar=args.progress_bar,
        verbose=args.verbose,
        torch_threads=args.torch_threads,
    )
    timing = json.loads((run_dir / "timing.json").read_text())
    print(f"{run_dir}: {timing['env_steps']} steps in {timing['wall_clock_seconds']:.1f} s "
          f"({timing['env_steps_per_second']:.0f} steps/s)")
    return run_dir


if __name__ == "__main__":
    main()
