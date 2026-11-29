"""The evaluation scenarios. Each one varies one factor from training, as the spec asks
(docs/design/baselines-and-scenarios.md):

    from fishery.scenarios import SCENARIOS, make_env
    env = make_env("aggressive_heavy", history_len=5)
    env = make_env("training", max_steps=400)  # longer rollouts, to catch delayed depletion

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from fishery.config import NOISE_SIGMA, RECRUITMENT_SIGMA, FisheryConfig
from fishery.env import FisheryEnv
from fishery.populations import AGGRESSIVE_HEAVY, AGGRESSIVE_ONLY, MIXED_50, TRAINING, PopulationSpec

# Aggressive entry: an unannounced, one-way change in the middle of the episode.
ENTRY_STEP = 100
ENTRY_TURNOVER = 0.5


@dataclass(frozen=True)
class Scenario:
    """One evaluation condition: a population, the FisheryConfig fields that differ from
    the defaults (the training setting), and where newcomers come from if the fleet changes."""

    name: str
    description: str
    population: PopulationSpec = TRAINING
    overrides: dict = field(default_factory=dict)
    change_population: PopulationSpec | None = None

    def config(self, **extra) -> FisheryConfig:
        return dataclasses.replace(FisheryConfig(), **{**self.overrides, **extra})


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario("training", "in-distribution: the training mix and starting stock"),
        Scenario("mixed_50", "50% aggressive harvesters (training: 25%)", population=MIXED_50),
        Scenario("aggressive_heavy", "75% aggressive harvesters", population=AGGRESSIVE_HEAVY),
        Scenario(
            "aggressive_only",
            "every harvester aggressive; some can't be stopped at tau_max, so recovery may be infeasible",
            population=AGGRESSIVE_ONLY,
        ),
        Scenario("healthy_start", "S_0 ~ U[0.8K, K]", overrides={"initial_stock_range": (0.8, 1.0)}),
        Scenario(
            "depleted_start", "S_0 ~ U[0.1K, 0.2K], below the training range",
            overrides={"initial_stock_range": (0.1, 0.2)},
        ),
        Scenario("noise", f"demand noise sigma = {NOISE_SIGMA}", overrides={"noise_sigma": NOISE_SIGMA}),
        Scenario(
            "recruitment_shocks",
            f"each season's regrowth is multiplied by a random factor with mean 1 (log-sd {RECRUITMENT_SIGMA}), "
            "as in Reed's stochastic model",
            overrides={"growth_noise_sigma": RECRUITMENT_SIGMA},
        ),
        Scenario(
            "aggressive_entry",
            f"at step {ENTRY_STEP}, each harvester leaves with probability {ENTRY_TURNOVER} "
            "and every newcomer is aggressive",
            overrides={
                "fleet_change_prob": 1.0,
                "fleet_change_window": (ENTRY_STEP, ENTRY_STEP + 1),
                "fleet_turnover": ENTRY_TURNOVER,
            },
            change_population=AGGRESSIVE_ONLY,
        ),
    )
}


def make_env(name: str, history_len: int = 5, **config_overrides) -> FisheryEnv:
    """The env for scenario `name`. config_overrides change any other FisheryConfig field,
    e.g. max_steps=400 for longer rollouts."""
    s = SCENARIOS[name]
    return FisheryEnv(
        config=s.config(**config_overrides),
        population=s.population,
        history_len=history_len,
        change_population=s.change_population,
    )
