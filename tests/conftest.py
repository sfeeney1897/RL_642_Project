"""Shared test fixtures, written with the scaffold (Claude Code).

A test receives a fixture by naming it as an argument, for example:

    def test_something(make_env, rollout, fixed_ordinary):
        env = make_env(population=fixed_ordinary)
        infos = rollout(env, u=-1.0, steps=50)
"""

from __future__ import annotations

import numpy as np
import pytest

from fishery import FisheryConfig, FisheryEnv, HarvesterType, PopulationSpec

# Every harvester has a = 0.03 and b = 0.05; zero-width ranges make sampling deterministic.
# At tau = 0, total demand is 8 * 0.03 = 0.24, more than growth can ever replace
# (r K / 4 = 0.125 with the default r = 0.5 and K = 1), so the stock depletes.
# At tau = tau_max = 2, every request is max(0, 0.03 - 0.05 * 2) = 0, so the stock recovers.
FIXED_ORDINARY = PopulationSpec(
    "fixed_ordinary",
    types=(HarvesterType("fixed", a_range=(0.03, 0.03), b_range=(0.05, 0.05)),),
    proportions=(1.0,),
)


@pytest.fixture
def fixed_ordinary() -> PopulationSpec:
    """The deterministic test population described above."""
    return FIXED_ORDINARY


@pytest.fixture
def make_env():
    """make_env(history_len=5, population=None, **config_overrides) -> FisheryEnv

    Config fields you don't override keep their FisheryConfig defaults.
    population=None means the TRAINING mixture.
    """

    def _make_env(
        history_len: int = 5, population: PopulationSpec | None = None, **config_overrides
    ) -> FisheryEnv:
        return FisheryEnv(
            config=FisheryConfig(**config_overrides), population=population, history_len=history_len
        )

    return _make_env


@pytest.fixture
def rollout():
    """rollout(env, u=None, steps=200, initial_stock=None, seed=0) -> list of step info dicts

    Resets env with `seed` (and S_0 = initial_stock when given), then steps until
    `steps` steps have run or the episode is truncated.
    u: a constant action in [-1, 1], or None for random actions from a generator
       seeded with `seed`, so the same call always replays the same episode.
    """

    def _rollout(
        env: FisheryEnv,
        u: float | None = None,
        steps: int = 200,
        initial_stock: float | None = None,
        seed: int = 0,
    ) -> list[dict]:
        options = None if initial_stock is None else {"initial_stock": initial_stock}
        env.reset(seed=seed, options=options)
        action_rng = np.random.default_rng(seed)
        infos = []
        for _ in range(steps):
            u_t = action_rng.uniform(-1.0, 1.0) if u is None else u
            _, _, terminated, truncated, info = env.step(np.array([u_t], dtype=np.float32))
            infos.append(info)
            if terminated or truncated:
                break
        return infos

    return _rollout
