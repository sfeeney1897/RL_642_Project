"""Harvester types and population mixtures.

Spec: report/lit_survey.tex, "Harvester Population". Each harvester requests
q_i = max(0, a_i - b_i * tau). A population is sampled from a PopulationSpec at every
reset and stays fixed for the episode; the governor never sees a or b.

All ranges and proportions are PLACEHOLDERS (Claude's first try). With them, the training
mix depletes the stock at tau = 0 (expected demand about 0.30, above r K / 4 = 0.125) and
can recover at tau_max (expected demand about 0.01). The pilot runs set the real values.

Scaffolded by Claude Code. sample_population is Ahad's (Task 3 of the plan).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HarvesterType:
    """A kind of harvester. Each one draws a_i and b_i uniformly from these ranges."""

    name: str
    a_range: tuple[float, float]  # baseline demand a_i > 0
    b_range: tuple[float, float]  # responsiveness to the charge b_i > 0

    def __post_init__(self):
        for label, (low, high) in (("a_range", self.a_range), ("b_range", self.b_range)):
            if not 0 < low <= high:
                raise ValueError(f"{self.name}: {label} must satisfy 0 < low <= high, got {(low, high)}")


@dataclass(frozen=True)
class PopulationSpec:
    """A mixture of harvester types, with each type's share of the population."""

    name: str
    types: tuple[HarvesterType, ...]
    proportions: tuple[float, ...]

    def __post_init__(self):
        if len(self.types) == 0 or len(self.types) != len(self.proportions):
            raise ValueError(f"{self.name}: needs one proportion per type")
        if any(p < 0 for p in self.proportions) or not np.isclose(sum(self.proportions), 1.0):
            raise ValueError(f"{self.name}: proportions must be non-negative and sum to 1")


# Shut-off charge a/b: ordinary harvesters stop at a charge between 0.33 and 1.33, so the
# placeholder tau_max = 2 stops all of them; aggressive ones need between 1 and 4, so some
# keep fishing even at the cap.
ORDINARY = HarvesterType("ordinary", a_range=(0.02, 0.04), b_range=(0.03, 0.06))
AGGRESSIVE = HarvesterType("aggressive", a_range=(0.04, 0.08), b_range=(0.02, 0.04))

TRAINING = PopulationSpec("training", (ORDINARY, AGGRESSIVE), (0.75, 0.25))
# The first zero-shot shift; the rest come with the evaluation-scenarios task (Nov 29).
AGGRESSIVE_HEAVY = PopulationSpec("aggressive_heavy", (ORDINARY, AGGRESSIVE), (0.25, 0.75))


def sample_population(
    spec: PopulationSpec, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Draw one episode's harvesters from a population spec, in two steps.

    1. Composition: decide which type each of the n harvesters is. This is
       modeling choice 2 in docs/design/fishery-env.md:
         - exact proportions: the same counts every episode (TRAINING with
           n = 8 always has 6 ordinary and 2 aggressive). Less variation
           between episodes. Shares such as 1/3 need a rounding rule so the
           counts still add up to n.
         - random draw: each harvester's type is drawn independently with
           the given probabilities. Compositions vary between episodes
           (sometimes 0 aggressive, sometimes 4), so training sees more variety.
       Write one sentence for the report on which you chose and why.
    2. Parameters: draw each harvester's a_i and b_i uniformly from its
       type's a_range and b_range.

    Use:
        spec.types, spec.proportions: the types and their shares.
        n: the number of harvesters (config.n_harvesters).
        rng: the env's random generator. Draw only from it, never from
            np.random directly, so a seed fixes the whole episode.
        rng.uniform(low, high), rng.choice(...), rng.permutation(...):
            generator methods you may need.

    Returns:
        (a, b, type_names): arrays of n floats, and a list of n type names.
    """
    ################################
    #   YOUR IMPLEMENTATION HERE   #
    ################################
    pass
