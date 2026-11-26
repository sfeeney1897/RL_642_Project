"""The pilot sweep. It runs the pilot controllers on each configuration, checks the
criteria, chooses each open parameter by the design's rule, and logs everything.

Run from the repo root (a few minutes on 8 cores at 200 episodes):

    python -m pilots.run_pilots --episodes 200 --out pilots/results

It writes three files to --out:
    criteria.csv  one row per configuration tried: every summary number, and each gate
    sweep.csv     one row per configuration and controller: the mean return and its SE
    chosen.json   the search space, the trial count, each chosen value and the reason

The search (docs/design/fleet-changes-and-pilots.md, "Search"):
    stage 1  picks tau_max, with everything else at today's values;
    stage 2  varies each other factor alone, around the chosen tau_max;
    stage 3  confirms the chosen values together, and picks sigma at those values.

Seeds: every configuration and controller runs seeds 0 .. episodes - 1, so the
comparisons are paired. The pilots own seeds 0-10,099. Sean's held-out evaluation
starts at 100,000.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluation import run_episode
from evaluation.metrics import GAMMA, discounted_return, recovery_time
from fishery import AGGRESSIVE_HEAVY, TRAINING, FisheryConfig, FisheryEnv
from fishery.controllers import ConstantCharge, FleetBlindEscapement, InformedEscapement
from pilots import criteria
from pilots.metrics import change_jump, charge_movement, jump_fits

REPO_ROOT = Path(__file__).resolve().parent.parent

N_CONSTANTS = 17  # the constant-charge grid: tau = k * tau_max / 16 for k = 0 .. 16
RECOVERY_START = 0.2  # S_0 / K in the recovery checks (criteria 1 and 5)

# Today's values: where the 2026-11-25 sweep started, before the pilots changed any default.
# Pinned (not FisheryConfig()) so a rerun reproduces that sweep after the defaults change.
BASELINE = FisheryConfig(
    carrying_capacity=1.0,
    growth_rate=0.5,
    tau_max=2.0,
    intervention_cost=0.05,
    depletion_penalty=1.0,
    noise_sigma=0.0,
    fleet_change_prob=0.5,
    fleet_change_window=(50, 150),
    fleet_turnover=0.5,
)

SEARCH = {  # each value tried; today's value is BASELINE's and is always in the list
    "tau_max": (2.0, 3.0, 4.0),
    "intervention_cost": (0.01, 0.025, 0.05, 0.1),
    "depletion_penalty": (0.5, 1.0, 2.0),
    "growth_rate": (0.3, 0.5, 0.8),
    "fleet_turnover": (0.25, 0.5, 0.75),
    "fleet_change_prob": (0.5, 1.0),
}
STAGE_1 = ("tau_max",)
STAGE_2 = ("intervention_cost", "depletion_penalty", "growth_rate", "fleet_turnover", "fleet_change_prob")
SIGMAS = (0.0, 0.005, 0.01, 0.02)  # for the noise condition only; training keeps sigma = 0

# Design decisions made after the sweep, which replace the rule's value for a parameter.
# They're applied before stage 3, so the confirmation and sigma runs use the config that's
# actually used, and chosen.json records the rule's value next to each override.
OVERRIDES: dict[str, tuple[object, str]] = {
    "fleet_change_prob": (
        0.0,
        "Claude's call after the sweep (2026-11-25): train on a fixed fleet, as in the proposal. "
        "On the same seeds, random turnover left every controller that reads the stock unchanged "
        "(informed 8.663 vs 8.663, fleet gap 0.111 vs 0.113, cost of ignoring a change 0.03). "
        "A systematic change does matter (aggressive entry: ignoring it costs 0.93), so that is an "
        "evaluation scenario instead. Evidence: pilots/results/change_effect.json.",
    ),
}

KEPT_AS_FIRST_TRIES = {
    "carrying_capacity": "K = 1 normalizes the units",
    "harvester (a, b) ranges": "fishery/populations.py ORDINARY and AGGRESSIVE",
    "training mixture": "75% ordinary, 25% aggressive",
    "fleet_change_window": "[50, 150)",
}

# Controllers reported in sweep.csv. The *_shift ones run on AGGRESSIVE_HEAVY.
RETURN_NAMES = (
    "no_charge",
    "full_charge",
    "best_constant",
    "hindsight_constant",
    "informed",
    "frozen",
    "fleet_blind",
    "informed_shift",
    "fleet_blind_shift",
)


# --- one configuration ----------------------------------------------------------------------


@dataclasses.dataclass
class Run:
    """Per-episode results of one controller on one set of seeds."""

    returns: np.ndarray  # discounted return
    depleted: np.ndarray  # some S_{t+1} < S_crit
    recovered: np.ndarray  # S >= K/2 held for 10 steps (evaluation.metrics.recovery_time)
    benefits: np.ndarray  # discounted benefit
    costs: np.ndarray  # discounted intervention cost
    change_steps: list  # fleet_change_step from each reset (None if no change)
    charges: list | None  # each episode's charges, if keep_charges


def run(env, controller, seeds: Sequence[int], initial_stock: float | None = None, keep_charges: bool = False) -> Run:
    """Run `controller` on each seed through evaluation.run_episode, keeping only what
    the summary needs, so 200 episodes don't keep 200 full logs in memory."""
    options = None if initial_stock is None else {"initial_stock": initial_stock}
    K = env.unwrapped.config.carrying_capacity
    returns, depleted, recovered, benefits, costs, change_steps, charges = [], [], [], [], [], [], []
    for seed in seeds:
        log = run_episode(env, controller, seed, options=options)
        returns.append(discounted_return(log.rewards, GAMMA))
        depleted.append(bool(log.depleted.any()))
        recovered.append(recovery_time(log.stocks, K) is not None)
        benefits.append(discounted_return(log.benefits, GAMMA))
        costs.append(discounted_return(log.intervention_costs, GAMMA))
        change_steps.append(log.reset_info["fleet_change_step"])
        if keep_charges:
            charges.append(log.charges)
    return Run(
        np.array(returns),
        np.array(depleted),
        np.array(recovered),
        np.array(benefits),
        np.array(costs),
        change_steps,
        charges if keep_charges else None,
    )


def mean_se(x) -> tuple[float, float]:
    """The mean and its standard error. NaN when there are too few values, without the
    RuntimeWarning that pytest.ini turns into an error."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


def constant_grid(tau_max: float) -> np.ndarray:
    return np.linspace(0.0, tau_max, N_CONSTANTS)


def summarize(config: FisheryConfig, episodes: int) -> dict:
    """Every pilot number for one configuration, as a flat dict (criteria.evaluate reads it).

    With the config's fleet changes:
      - TRAINING: the 17 constant charges, and the informed, frozen and fleet-blind rules;
      - AGGRESSIVE_HEAVY: the informed and fleet-blind rules.
    With a fixed fleet (fleet_change_prob = 0), the validation runs:
      - TRAINING at no charge from a drawn S_0 (depletion);
      - TRAINING and AGGRESSIVE_HEAVY at full charge from 0.2 K (recovery).
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    seeds = range(episodes)
    K = config.carrying_capacity
    fixed = dataclasses.replace(config, fleet_change_prob=0.0)
    train = FisheryEnv(config=config, population=TRAINING)
    shift = FisheryEnv(config=config, population=AGGRESSIVE_HEAVY)
    train_fixed = FisheryEnv(config=fixed, population=TRAINING)
    shift_fixed = FisheryEnv(config=fixed, population=AGGRESSIVE_HEAVY)

    grid = constant_grid(config.tau_max)
    constants = [run(train, ConstantCharge(train, tau), seeds) for tau in grid]
    R = np.stack([c.returns for c in constants])  # (17, episodes)
    best_k = int(np.argmax(R.mean(axis=1)))
    informed = run(train, InformedEscapement(train), seeds, keep_charges=True)
    frozen = run(train, InformedEscapement(train, frozen=True), seeds)
    blind = run(train, FleetBlindEscapement(train), seeds)
    informed_shift = run(shift, InformedEscapement(shift), seeds)
    blind_shift = run(shift, FleetBlindEscapement(shift), seeds)
    start = RECOVERY_START * K
    no_charge_fixed = run(train_fixed, ConstantCharge(train_fixed, 0.0), seeds)
    full_fixed = run(train_fixed, ConstantCharge(train_fixed, config.tau_max), seeds, initial_stock=start)
    full_shift_fixed = run(shift_fixed, ConstantCharge(shift_fixed, config.tau_max), seeds, initial_stock=start)

    returns = {
        "no_charge": R[0],
        "full_charge": R[-1],
        "best_constant": R[best_k],
        "hindsight_constant": R.max(axis=0),  # the best grid constant for each episode
        "informed": informed.returns,
        "frozen": frozen.returns,
        "fleet_blind": blind.returns,
        "informed_shift": informed_shift.returns,
        "fleet_blind_shift": blind_shift.returns,
    }
    s: dict = {"episodes": episodes, "best_constant_tau": float(grid[best_k])}
    for name in RETURN_NAMES:
        s[f"return_mean_{name}"], s[f"return_se_{name}"] = mean_se(returns[name])
    # Paired differences over the same seeds (criterion 2).
    s["adapt_gap"], s["adapt_gap_se"] = mean_se(informed.returns - R[best_k])
    s["fleet_gap"], s["fleet_gap_se"] = mean_se(informed.returns - blind.returns)
    s["fleet_gap_shift"], s["fleet_gap_shift_se"] = mean_se(informed_shift.returns - blind_shift.returns)
    # Criterion 3.
    s["informed_benefit"] = float(informed.benefits.mean())
    s["informed_cost"] = float(informed.costs.mean())
    # Criteria 1 and 5.
    s["depletion_no_charge"] = float(no_charge_fixed.depleted.mean())
    s["recovery_full_charge"] = float(full_fixed.recovered.mean())
    s["recovery_aggressive_heavy"] = float(full_shift_fixed.recovered.mean())
    # Depletion under each controller, for the report.
    s["depletion_best_constant"] = float(constants[best_k].depleted.mean())
    s["depletion_informed"] = float(informed.depleted.mean())
    s["depletion_fleet_blind"] = float(blind.depleted.mean())
    s["depletion_informed_shift"] = float(informed_shift.depleted.mean())
    s["depletion_fleet_blind_shift"] = float(blind_shift.depleted.mean())
    # Criterion 4 (reported, not a gate): change episodes only.
    charges = informed.charges
    assert charges is not None  # run(..., keep_charges=True) above
    change = np.array([t_c is not None for t_c in informed.change_steps])
    jumps = [
        change_jump(c, t_c) for c, t_c in zip(charges, informed.change_steps) if t_c is not None and jump_fits(t_c, len(c))
    ]
    s["change_episodes"] = int(change.sum())
    s["jump_skipped"] = int(change.sum()) - len(jumps)  # changes too near the start or end to measure
    s["jump_share"] = (
        float(np.mean(np.array(jumps) >= criteria.JUMP_FRAC * config.tau_max)) if jumps else float("nan")
    )
    s["frozen_gap"], s["frozen_gap_se"] = mean_se((informed.returns - frozen.returns)[change])
    # How the informed reference's charge moves (reported).
    moves = np.array([charge_movement(c) for c in charges])
    s["movement_early"], s["movement_late"] = float(moves[:, 0].mean()), float(moves[:, 1].mean())
    s["settled_spread"] = float(np.std([c[-1] for c in charges]))
    return s


# --- the search ------------------------------------------------------------------------------


def run_all(configs: Sequence[FisheryConfig], episodes: int, workers: int, cache: dict, log: Callable) -> None:
    """Summarize every config not already in `cache` (FisheryConfig is frozen, so it's a
    dict key), in parallel processes when workers > 1."""
    todo = [c for c in dict.fromkeys(configs) if c not in cache]
    if not todo:
        return
    start = time.perf_counter()
    if workers <= 1:
        for c in todo:
            cache[c] = summarize(c, episodes)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            for c, summary in zip(todo, pool.map(summarize, todo, [episodes] * len(todo))):
                cache[c] = summary
    log(f"  ran {len(todo)} configuration(s) in {time.perf_counter() - start:.0f} s")


def sweep(
    episodes: int,
    workers: int = 1,
    baseline: FisheryConfig = BASELINE,
    search: dict = SEARCH,
    stage_1: Sequence[str] = STAGE_1,
    stage_2: Sequence[str] = STAGE_2,
    sigmas: Sequence[float] = SIGMAS,
    overrides: dict | None = None,
    log: Callable = print,
) -> dict:
    """The three-stage search. Returns the rows tried, the decisions, the final config,
    its confirmation summary, the sigma choice and the summary of every configuration."""
    cache: dict[FisheryConfig, dict] = {}
    rows: list[dict] = []
    decisions: dict[str, criteria.Choice] = {}
    center = baseline
    for stage, params in ((1, stage_1), (2, stage_2)):
        log(f"stage {stage}: {', '.join(params)}")
        tried = {p: [dataclasses.replace(center, **{p: v}) for v in search[p]] for p in params}
        run_all([c for cs in tried.values() for c in cs], episodes, workers, cache, log)
        chosen = {}
        for p, configs in tried.items():
            rows += [{"stage": stage, "param": p, "value": v, "config": c} for v, c in zip(search[p], configs)]
            decisions[p] = criteria.choose_value(
                [(v, cache[c]) for v, c in zip(search[p], configs)], today=getattr(baseline, p)
            )
            chosen[p] = decisions[p].value
            log(f"  {p} = {decisions[p].value}: {decisions[p].reason}")
        center = dataclasses.replace(center, **chosen)

    overrides = OVERRIDES if overrides is None else overrides
    by_rule = center
    for p, (value, reason) in overrides.items():
        log(f"  override {p}: {getattr(by_rule, p)} -> {value} ({reason[:60]}...)")
    center = dataclasses.replace(by_rule, **{p: value for p, (value, _) in overrides.items()})

    log("stage 3: confirmation and sigma")
    final = dataclasses.replace(center, noise_sigma=0.0)
    sigma_configs = [dataclasses.replace(final, noise_sigma=s) for s in sigmas]
    run_all([final, *sigma_configs], episodes, workers, cache, log)
    rows += [{"stage": 3, "param": "noise_sigma", "value": s, "config": c} for s, c in zip(sigmas, sigma_configs)]
    confirmation = cache[final]
    sigma_rows = [(s, cache[c]) for s, c in zip(sigmas, sigma_configs)]
    sigma_choice = criteria.pick_sigma(sigma_rows)
    sigma_fallback = None if sigma_choice.ok else criteria.fallback_sigma(sigma_rows)
    sigma_used = sigma_choice.value if sigma_fallback is None else sigma_fallback.value
    log(f"  confirmation passes every gate: {criteria.passes(confirmation)}")
    log(f"  noise_sigma (criterion 7) = {sigma_choice.value}: {sigma_choice.reason}")
    if sigma_fallback is not None:
        log(f"  noise_sigma used = {sigma_used}: {sigma_fallback.reason}")
    return {
        "baseline": baseline,
        "search": {p: tuple(search[p]) for p in (*stage_1, *stage_2)},
        "stages": {"1": list(stage_1), "2": list(stage_2), "3": ["confirmation", "noise_sigma"]},
        "sigmas": tuple(sigmas),
        "rows": rows,
        "decisions": decisions,
        "final_by_rule": by_rule,
        "overrides": overrides,
        "final": final,
        "confirmation": confirmation,
        "sigma": sigma_choice,
        "sigma_fallback": sigma_fallback,
        "sigma_used": sigma_used,
        "summaries": cache,
    }


# --- output ----------------------------------------------------------------------------------


def _git() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _json_value(x):
    """NaN -> None, tuples -> lists, so chosen.json is strict JSON."""
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, tuple):
        return [_json_value(v) for v in x]
    return x


def write_outputs(result: dict, out: Path, episodes: int, seconds: float, git: dict | None = None) -> None:
    """git: the repo state from before the run. main() records it before the sweep,
    because writing these files changes tracked files and would make any later check
    read as dirty."""
    git = _git() if git is None else git
    out.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]

    criteria_rows = []
    for r in rows:
        s = result["summaries"][r["config"]]
        gates = criteria.evaluate(s)
        criteria_rows.append(
            {"stage": r["stage"], "param": r["param"], "value": r["value"], **s, **gates, "passes": all(gates.values())}
        )
    with open(out / "criteria.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(criteria_rows[0]))
        writer.writeheader()
        writer.writerows(criteria_rows)

    with open(out / "sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "param", "value", "controller", "return_mean", "return_se"])
        for r in rows:
            s = result["summaries"][r["config"]]
            for name in RETURN_NAMES:
                writer.writerow([r["stage"], r["param"], r["value"], name, s[f"return_mean_{name}"], s[f"return_se_{name}"]])

    def choice_json(choice: criteria.Choice, today=None) -> dict:
        d = {"value": choice.value, "reason": choice.reason, "passed": list(choice.passed), "ok": choice.ok}
        return d if today is None else {"today": today, **d}

    chosen = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "design": "docs/design/fleet-changes-and-pilots.md (Criteria, Search)",
        "command": f"python -m pilots.run_pilots --episodes {episodes}",
        "episodes_per_configuration": episodes,
        "seeds": f"0-{episodes - 1}, the same for every controller and configuration",
        "trials": {
            "configurations_run": len(result["summaries"]),
            "rows_in_criteria_csv": len(rows),
            "runs_per_configuration": "25 controller runs of `episodes` episodes each (see summarize)",
        },
        "runtime_seconds": round(seconds, 1),
        "search_space": {**{p: list(v) for p, v in result["search"].items()}, "noise_sigma": list(result["sigmas"])},
        "stages": result["stages"],
        "thresholds": {
            "DEPLETION_MIN": criteria.DEPLETION_MIN,
            "RECOVERY_MIN": criteria.RECOVERY_MIN,
            "ADAPT_MARGIN": criteria.ADAPT_MARGIN,
            "BEATS_SE": criteria.BEATS_SE,
            "SHIFT_RECOVERY_MIN": criteria.SHIFT_RECOVERY_MIN,
            "JUMP_FRAC": criteria.JUMP_FRAC,
            "SIGMA_DROP": criteria.SIGMA_DROP,
        },
        "baseline": {k: _json_value(v) for k, v in dataclasses.asdict(result["baseline"]).items()},
        "decisions": {p: choice_json(c, getattr(result["baseline"], p)) for p, c in result["decisions"].items()},
        "noise_sigma": {
            **choice_json(result["sigma"]),
            "fallback": None if result["sigma_fallback"] is None else choice_json(result["sigma_fallback"]),
            "used": result["sigma_used"],  # fishery.config.NOISE_SIGMA must equal this
        },
        "kept_as_first_tries": KEPT_AS_FIRST_TRIES,
        "final_config_by_rule": {k: _json_value(v) for k, v in dataclasses.asdict(result["final_by_rule"]).items()},
        "overrides": {
            p: {"value": value, "rule_value": getattr(result["final_by_rule"], p), "reason": reason}
            for p, (value, reason) in result["overrides"].items()
        },
        "final_config": {k: _json_value(v) for k, v in dataclasses.asdict(result["final"]).items()},  # used
        "confirmation": {
            "passes": criteria.passes(result["confirmation"]),
            "gates": criteria.evaluate(result["confirmation"]),
            "summary": {k: _json_value(v) for k, v in result["confirmation"].items()},
        },
    }
    (out / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Run the pilot sweep and choose the open parameters.")
    parser.add_argument("--episodes", type=int, default=200, help="episodes per configuration (seeds 0..n-1)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "pilots" / "results")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel processes")
    args = parser.parse_args(argv)
    if args.episodes < 2:
        parser.error("--episodes must be at least 2, so standard errors exist")
    git = _git()  # before any output is written
    start = time.perf_counter()
    result = sweep(args.episodes, workers=args.workers, log=lambda msg: print(msg, flush=True))
    seconds = time.perf_counter() - start
    write_outputs(result, args.out, args.episodes, seconds, git=git)
    print(f"wrote {args.out}/criteria.csv, sweep.csv and chosen.json ({seconds:.0f} s)")
    return result


if __name__ == "__main__":
    main()
