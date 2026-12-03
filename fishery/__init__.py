"""Fishery governance simulator: a Gymnasium environment for a fish stock shared by
self-interested harvesters, where the agent sets a per-unit extraction charge.

Spec: report/lit_survey.tex ("Problem Formulation"). Design: docs/design/fishery-env.md.

Scaffolded by Claude Code.
"""

import gymnasium

from fishery.config import FisheryConfig
from fishery.env import FisheryEnv
from fishery.populations import (
    AGGRESSIVE,
    AGGRESSIVE_HEAVY,
    AGGRESSIVE_ONLY,
    MIXED_50,
    ORDINARY,
    TRAINING,
    HarvesterType,
    PopulationSpec,
    sample_population,
)

__all__ = [
    "AGGRESSIVE",
    "AGGRESSIVE_HEAVY",
    "AGGRESSIVE_ONLY",
    "MIXED_50",
    "ORDINARY",
    "TRAINING",
    "FisheryConfig",
    "FisheryEnv",
    "HarvesterType",
    "PopulationSpec",
    "sample_population",
]

# Lets training scripts call gymnasium.make("Fishery-v0", history_len=...). There is no
# max_episode_steps here because the env truncates itself at config.max_steps.
if "Fishery-v0" not in gymnasium.registry:
    gymnasium.register(id="Fishery-v0", entry_point="fishery.env:FisheryEnv")
