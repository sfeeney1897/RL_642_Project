"""Criterion 6, the learnability check: does PPO with default settings beat the best
constant charge? (docs/design/fleet-changes-and-pilots.md, "The learnability check")

Run from the repo root, after the sweep has written chosen.json:

    python -m pilots.ppo_check --timesteps 300000 --seeds 0 1

For each seed, it trains SB3 PPO with its default hyperparameters (and gamma = 0.99) on
the 5-step history, using training.train.train with the sweep's final configuration.
Each model is then evaluated deterministically on the held-out pilot seeds
10,000-10,099, paired with the best constant charge from chosen.json and the informed
reference on the same seeds. The results go to pilots/results/ppo_check.json.

Criterion 6 passes if every seed's PPO beats the best constant charge: the mean paired
difference is more than 2 standard errors. Its jump share in change episodes is
reported, as in criterion 4. If it fails, rerun with --timesteps 1000000 before
changing any parameter.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from fishery import TRAINING, FisheryEnv
from fishery.controllers import ConstantCharge, InformedEscapement
from pilots import criteria
from pilots.metrics import change_jump, jump_fits
from pilots.run_pilots import REPO_ROOT, mean_se, run
from training.train import load_run, make_config, read_run_config, train

EVAL_SEEDS = range(10_000, 10_100)  # the pilots' held-out seeds; Sean's start at 100,000
RESULTS = REPO_ROOT / "pilots" / "results"


def _strict(x):
    """NaN (e.g. the jump share when training has no fleet changes) becomes null, so the
    file is strict JSON."""
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_strict(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def jump_share(r, tau_max: float) -> float:
    """The share of change episodes whose charge jumps by >= JUMP_FRAC * tau_max. Changes
    too near the start or end of an episode to measure are skipped."""
    assert r.charges is not None, "run the controller with keep_charges=True"
    jumps = [
        change_jump(c, t_c) for c, t_c in zip(r.charges, r.change_steps) if t_c is not None and jump_fits(t_c, len(c))
    ]
    if not jumps:
        return float("nan")
    return float(np.mean(np.array(jumps) >= criteria.JUMP_FRAC * tau_max))


def check(
    timesteps: int,
    seeds: Sequence[int],
    chosen_path: Path = RESULTS / "chosen.json",
    runs_root: Path = REPO_ROOT / "runs" / "pilot_ppo_check",
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    hparams: dict | None = None,
) -> dict:
    chosen = json.loads(Path(chosen_path).read_text())
    final = chosen["final_config"]
    config = make_config(final)  # JSON lists become tuples
    best_tau = chosen["confirmation"]["summary"]["best_constant_tau"]

    env = FisheryEnv(config=config, population=TRAINING, history_len=5)
    constant = run(env, ConstantCharge(env, best_tau), eval_seeds)
    informed = run(env, InformedEscapement(env), eval_seeds, keep_charges=True)

    per_seed = []
    for seed in seeds:
        run_dir = train(
            "ppo", seed=seed, total_timesteps=timesteps, hparams=hparams, env_overrides=final,
            out_root=runs_root, run_name=f"seed{seed}_{timesteps}_{datetime.now():%Y%m%d-%H%M%S}",
        )
        assert make_config(read_run_config(run_dir)["env_config"]) == config  # trained on the final config
        timing = json.loads((run_dir / "timing.json").read_text())
        ppo = run(env, load_run(run_dir), eval_seeds, keep_charges=True)
        diff, diff_se = mean_se(ppo.returns - constant.returns)
        ret, ret_se = mean_se(ppo.returns)
        per_seed.append({
            "seed": seed,
            "run_dir": str(run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir),
            "return_mean": ret,
            "return_se": ret_se,
            "minus_best_constant": diff,
            "minus_best_constant_se": diff_se,
            "beats_best_constant": criteria.beats(diff, diff_se),
            "jump_share": jump_share(ppo, config.tau_max),
            "depletion": float(ppo.depleted.mean()),
            "wall_clock_seconds": timing["wall_clock_seconds"],
            "env_steps_per_second": timing["env_steps_per_second"],
        })

    const_mean, const_se = mean_se(constant.returns)
    inf_mean, inf_se = mean_se(informed.returns)
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": f"python -m pilots.ppo_check --timesteps {timesteps} --seeds {' '.join(map(str, seeds))}",
        "algorithm": "SB3 PPO, MlpPolicy, default hyperparameters plus gamma = 0.99, history_len = 5",
        "hparams_overrides": hparams or {},
        "timesteps": timesteps,
        "train_seeds": list(seeds),
        "eval_seeds": f"{eval_seeds[0]}-{eval_seeds[-1]} ({len(eval_seeds)} episodes, deterministic)",
        "config": final,
        "best_constant_tau": best_tau,
        "best_constant": {"return_mean": const_mean, "return_se": const_se},
        "informed": {"return_mean": inf_mean, "return_se": inf_se, "jump_share": jump_share(informed, config.tau_max)},
        "ppo": per_seed,
        "criterion_6_passes": all(s["beats_best_constant"] for s in per_seed),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Criterion 6: does default PPO beat the best constant charge?")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--chosen", type=Path, default=RESULTS / "chosen.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "ppo_check.json")
    args = parser.parse_args(argv)
    result = check(args.timesteps, args.seeds, chosen_path=args.chosen)
    args.out.write_text(json.dumps(_strict(result), indent=2, allow_nan=False) + "\n")
    for s in result["ppo"]:
        jumps = "" if math.isnan(s["jump_share"]) else f", jump share {s['jump_share']:.0%}"  # NaN: no fleet changes
        print(f"seed {s['seed']}: PPO {s['return_mean']:.2f} ± {s['return_se']:.2f}, "
              f"minus best constant {s['minus_best_constant']:.2f} ± {s['minus_best_constant_se']:.2f}{jumps}")
    print(f"best constant {result['best_constant']['return_mean']:.2f}, informed {result['informed']['return_mean']:.2f}; "
          f"criterion 6 passes: {result['criterion_6_passes']}  -> {args.out}")
    return result


if __name__ == "__main__":
    main()
