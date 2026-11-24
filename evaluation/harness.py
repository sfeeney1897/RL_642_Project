"""Run any controller on Fishery episodes and record everything needed for the metrics.

A controller is anything with SB3's predict signature:

    action, state = controller.predict(obs, state=None, episode_start=None, deterministic=True)

That covers trained PPO and RecurrentPPO models (pass the model itself), the informed
reference in fishery/controllers.py, and the baselines, so every controller runs through
the same loop and sees the same episodes.

Recurrent policies: the loop threads the returned `state` into the next call and passes
episode_start=[True] on an episode's first step and [False] after it, as
sb3-contrib's RecurrentPPO docs require. Stateless controllers ignore both.

Matched episodes: a seed fixes the population, the fleet-change schedule, S_0 and the
whole demand-noise sequence (the env draws N noise values every step, whatever the
action), so evaluating two controllers on the same seeds gives them identical fisheries
and identical noise.

Longer rollouts: the env truncates at config.max_steps. To check for depletion after
step 200, build the evaluation env with dataclasses.replace(config, max_steps=T).

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-24 at Sean's request.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from fishery.config import FisheryConfig

# Seeds below this are reserved for Ahad's pilot runs (docs/design/fleet-changes-and-pilots.md).
HELD_OUT_SEED_START = 100_000


class Controller(Protocol):
    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, Any]: ...


@dataclass
class EpisodeLog:
    """One evaluated episode.

    Arrays indexed by step t = 0..T-1 hold that step's values; `stocks` has T + 1
    entries, S_0 through S_T. `infos` keeps every raw step info dict, for anything
    the convenience arrays don't cover (for example fleet_changed on ahad-dev).
    """

    seed: int
    config: FisheryConfig
    reset_info: dict
    observations: np.ndarray  # (T + 1, obs_dim): the reset observation, then one per step
    actions: np.ndarray  # (T,): the raw action u_t each controller returned (before env clipping)
    rewards: np.ndarray  # (T,)
    stocks: np.ndarray  # (T + 1,): S_0 .. S_T
    charges: np.ndarray  # (T,): tau_t
    total_harvests: np.ndarray  # (T,): H_t
    harvests: np.ndarray  # (T, N): h_{i,t}
    benefits: np.ndarray  # (T,)
    intervention_costs: np.ndarray  # (T,): already weighted, c * tau / tau_max
    depletion_penalties: np.ndarray  # (T,)
    depleted: np.ndarray  # (T,) bool: S_{t+1} < S_crit
    infos: list[dict] = field(repr=False)
    truncated: bool = True

    @property
    def length(self) -> int:
        return len(self.rewards)


def _single_action(action) -> np.ndarray:
    """Turn whatever predict returned into the env's (1,) float32 action."""
    values = np.asarray(action, dtype=np.float32).reshape(-1)
    if values.size != 1:
        raise ValueError(f"controller returned {values.size} action values; expected 1")
    return values


def run_episode(
    env,
    controller: Controller,
    seed: int,
    options: dict | None = None,
    deterministic: bool = True,
) -> EpisodeLog:
    """Reset `env` with `seed` (and `options`, e.g. {"initial_stock": 0.2}) and run
    `controller` until the env truncates or terminates."""
    cfg = env.unwrapped.config
    obs, reset_info = env.reset(seed=seed, options=options)

    observations = [np.asarray(obs, dtype=np.float32).copy()]
    stocks = [float(reset_info["stock"])]
    actions, rewards, infos = [], [], []

    state = None
    episode_start = np.array([True])
    done = False
    truncated = False
    while not done:
        action, state = controller.predict(
            obs, state=state, episode_start=episode_start, deterministic=deterministic
        )
        episode_start = np.array([False])
        action = _single_action(action)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        observations.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(float(action[0]))
        rewards.append(float(reward))
        stocks.append(float(info["next_stock"]))
        infos.append(info)

    def series(key, dtype=float):
        return np.array([info[key] for info in infos], dtype=dtype)

    return EpisodeLog(
        seed=seed,
        config=cfg,
        reset_info=reset_info,
        observations=np.stack(observations),
        actions=np.array(actions),
        rewards=np.array(rewards),
        stocks=np.array(stocks),
        charges=series("charge"),
        total_harvests=series("total_harvest"),
        harvests=np.stack([info["harvests"] for info in infos]),
        benefits=series("benefit"),
        intervention_costs=series("intervention_cost"),
        depletion_penalties=series("depletion_penalty"),
        depleted=series("depleted", dtype=bool),
        infos=infos,
        truncated=bool(truncated),
    )


def evaluate(
    env,
    controller: Controller,
    seeds: Iterable[int],
    options: dict | None = None,
    deterministic: bool = True,
) -> list[EpisodeLog]:
    """run_episode on each seed, in order. Use the same seeds for every controller."""
    return [run_episode(env, controller, s, options=options, deterministic=deterministic) for s in seeds]


def held_out_seeds(n: int, start: int = HELD_OUT_SEED_START) -> Sequence[int]:
    """n evaluation seeds that don't overlap the pilot runs' seeds (0-10,099)."""
    if start < HELD_OUT_SEED_START:
        raise ValueError(f"held-out seeds start at {HELD_OUT_SEED_START} or above, got {start}")
    return range(start, start + n)
