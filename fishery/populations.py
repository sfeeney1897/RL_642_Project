"""Harvester types and population mixtures.

Spec: report/lit_survey.tex, "Harvester Population". Each harvester requests
q_i = max(0, a_i - b_i * tau). A population is sampled from a PopulationSpec at every
reset and stays fixed for the episode, except for at most one unannounced fleet change
(docs/design/fleet-changes-and-pilots.md). The governor never sees a or b.

The ranges and proportions are Claude's first try. The pilot sweep (2026-11-25) kept
them, as the design says it should unless a criterion fails, and the report must say so.
Expected total demand for 8 harvesters, at tau = 0 and at the chosen tau_max = 3:
TRAINING 0.30 and 0.0011, AGGRESSIVE_HEAVY 0.42 and 0.0033. Both are well above the
largest sustainable catch r K / 4 = 0.125 at tau = 0, so the stock depletes, and far
below it at tau_max, so it recovers.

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
                raise ValueError(
                    f"{self.name}: {label} must satisfy 0 < low <= high, got {(low, high)}"
                )


# rng.choice rejects probabilities whose sum misses 1 by more than about 1.5e-8. PopulationSpec
# is stricter than that, so any spec that can be created can also be sampled.
_PROPORTION_SUM_TOL = 1e-9


@dataclass(frozen=True)
class PopulationSpec:
    """A mixture of harvester types. Each harvester's type is drawn independently with
    these proportions as probabilities (see sample_population), so a proportion is the
    type's expected share of a population, not a fixed count."""

    name: str
    types: tuple[HarvesterType, ...]
    proportions: tuple[float, ...]  # the probability of each type; they sum to 1

    def __post_init__(self):
        if len(self.types) == 0 or len(self.types) != len(self.proportions):
            raise ValueError(f"{self.name}: needs one proportion per type")
        total = sum(self.proportions)
        if any(p < 0 for p in self.proportions) or abs(total - 1.0) > _PROPORTION_SUM_TOL:
            raise ValueError(
                f"{self.name}: proportions must be non-negative and sum to 1, got a sum of {total}"
            )


# Shut-off charge a/b: ordinary harvesters stop at a charge between 0.33 and 1.33, so any
# tau_max above that stops all of them. Aggressive ones need between 1 and 4, so some keep
# fishing even at the chosen cap of 3. At the old cap of 2, about 22% of AGGRESSIVE_HEAVY
# fisheries couldn't recover from 0.2 K, which is why the pilots raised it (criterion 5).
ORDINARY = HarvesterType("ordinary", a_range=(0.02, 0.04), b_range=(0.03, 0.06))
AGGRESSIVE = HarvesterType("aggressive", a_range=(0.04, 0.08), b_range=(0.02, 0.04))

TRAINING = PopulationSpec("training", (ORDINARY, AGGRESSIVE), (0.75, 0.25))
# The zero-shot shifts (fishery/scenarios.py): 50%, 75% and 100% aggressive. The last one is
# also where the newcomers come from in the aggressive-entry scenario. Added by Claude on
# 2026-11-25, except AGGRESSIVE_HEAVY (Nov 21).
MIXED_50 = PopulationSpec("mixed_50", (ORDINARY, AGGRESSIVE), (0.5, 0.5))
AGGRESSIVE_HEAVY = PopulationSpec("aggressive_heavy", (ORDINARY, AGGRESSIVE), (0.25, 0.75))
AGGRESSIVE_ONLY = PopulationSpec("aggressive_only", (AGGRESSIVE,), (1.0,))


def sample_population(
    spec: PopulationSpec, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Draw one episode's harvesters from a population spec, in two steps.

    1. Composition: draw each harvester's type independently, using the spec's
       proportions as the probabilities. The composition therefore varies
       between episodes: TRAINING with n = 8 has 2 aggressive harvesters on
       average, but sometimes 0 and occasionally 4 or more. This is modeling
       choice 2 in docs/design/fishery-env.md, decided 2026-11-21. It matches
       the spec's mixture training distribution (lit_survey.tex lines 584-589),
       gives the governor a hidden demand level to infer from its catch history,
       and makes the zero-shot shift a change in the mixture proportions.
    2. Parameters: draw each harvester's a_i and b_i uniformly from its own
       type's a_range and b_range.

    Draw in a fixed order (all n types, then all a, then all b), so a seed
    always gives the same population. Changing the order later changes which
    population a seed gives, and earlier runs stop reproducing.

    Use:
        spec.types, spec.proportions: the types and their probabilities.
        n: the number of harvesters (config.n_harvesters).
        rng: the env's random generator. Draw only from it, never from
            np.random directly, so a seed fixes the whole episode.
        rng.choice(...), rng.uniform(low, high): the generator methods this needs.

    Returns:
        (a, b, type_names): arrays of n floats, and a list of n type names.
    """

    idx = rng.choice(len(spec.types), size=n, p=spec.proportions)

    a_low = np.array([spec.types[k].a_range[0] for k in idx])
    a_high = np.array([spec.types[k].a_range[1] for k in idx])
    b_low = np.array([spec.types[k].b_range[0] for k in idx])
    b_high = np.array([spec.types[k].b_range[1] for k in idx])

    a = rng.uniform(a_low, a_high)   # all n a's first
    b = rng.uniform(b_low, b_high)   # then all n b's
    type_names = [spec.types[k].name for k in idx]

    return a, b, type_names
