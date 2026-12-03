"""Simulator parameters.

The values marked PILOT were set by the pilot sweep on 2026-11-25. pilots/run_pilots.py
applies the rule in docs/design/fleet-changes-and-pilots.md ("Search"), and
pilots/results/chosen.json records the search space, the trial count and why each value
was chosen. "FIRST TRY" values were kept from the first try without a sweep, as the
design says, and the report must say so. The other values come from
report/lit_survey.tex (spec).
OpenAI Codex added finite scalar and integral count validation during the December 2 audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

# The demand noise for the noise scenario. pilots/results/chosen.json records it as
# noise_sigma "used", and tests/test_chosen_values.py checks that the two match.
# Criterion 7 found no qualifying sigma: noise up to 0.02 didn't lower the best constant
# charge's return; it rose from -1.04 to -0.84, because the zero floor on requests turns
# symmetric noise into extra expected catch near a harvester's shut-off charge. So the
# sweep used the fallback rule added on 2026-11-25 (pilots.criteria.fallback_sigma): the
# largest sigma tried at which criterion 2 still holds. See
# docs/design/fleet-changes-and-pilots.md ("Results").
NOISE_SIGMA = 0.02

# The recruitment-shock size for the recruitment_shocks scenario. This is Claude's call
# (2026-11-25), and a moderate first try. Tested on 100 episodes, it makes the charge adjust
# every season, while the tuned stock rule and the informed reference stay close (7.99 and 8.01).
# Larger shocks hurt the adaptive rule sharply (3.26 at 0.3). Training keeps 0.
RECRUITMENT_SIGMA = 0.2


@dataclass(frozen=True)
class FisheryConfig:
    """All simulator parameters. Make variants with dataclasses.replace(config, field=value)
    and log a run's settings with dataclasses.asdict(config)."""

    n_harvesters: int = 8  # N (spec)
    carrying_capacity: float = 1.0  # K (FIRST TRY; K = 1 normalizes the units)
    growth_rate: float = 0.5  # r, with 0 < r <= 1 (PILOT: today's value passes every gate; chosen.json)
    tau_max: float = 3.0  # the largest charge (PILOT: 2.0 failed criterion 5, 77.5% < 80%; chosen.json)
    epsilon: float = 0.05  # the fraction of stock that can't be caught (spec)
    s_crit_frac: float = 0.1  # S_crit = 0.1 K (spec)
    intervention_cost: float = 0.05  # c (PILOT: today's value passes every gate; chosen.json)
    depletion_penalty: float = 1.0  # lambda (PILOT: today's value passes every gate; chosen.json)
    noise_sigma: float = 0.0  # sigma; 0 in training. The noise scenario uses NOISE_SIGMA below.
    # Environmental shocks to recruitment, as in Reed (1979): each season's regrowth is multiplied
    # by a mean-one lognormal factor with this log-sd (capped at K). 0 in training; the
    # recruitment_shocks scenario uses RECRUITMENT_SIGMA. Added by Claude on 2026-11-25.
    growth_noise_sigma: float = 0.0
    benefit: str = "log"  # "log" (spec) or "linear" (the spec's linear-benefit variant)
    max_steps: int = 200  # episodes are truncated here (spec)
    initial_stock_range: tuple[float, float] = (0.2, 1.0)  # S_0 ~ U[0.2 K, K], fractions of K (spec)
    # One unannounced fleet change per episode at most (docs/design/fleet-changes-and-pilots.md).
    # Training uses a fixed fleet, as in the proposal (Claude's call after the pilots,
    # 2026-11-25). The sweep's rule kept 0.5, but random turnover had no measurable effect on
    # any controller that reads the stock (pilots/results/change_effect.json). Evaluation
    # scenarios turn changes on, for example aggressive entry.
    fleet_change_prob: float = 0.0  # chance that an episode has a change (PILOT, overridden; chosen.json)
    fleet_change_window: tuple[int, int] = (50, 150)  # change step drawn from [lo, hi) (FIRST TRY)
    fleet_turnover: float = 0.5  # each harvester's chance of leaving when changes are on (PILOT; chosen.json)

    def __post_init__(self):
        low, high = self.initial_stock_range
        lo, hi = self.fleet_change_window
        window_is_steps = isinstance(lo, Integral) and isinstance(hi, Integral)
        for name in ("carrying_capacity", "tau_max", "intervention_cost", "depletion_penalty",
                     "noise_sigma", "growth_noise_sigma"):
            if not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        checks = [
            (isinstance(self.n_harvesters, Integral) and self.n_harvesters >= 1, "n_harvesters must be a positive integer"),
            (self.carrying_capacity > 0, "carrying_capacity must be positive"),
            (0 < self.growth_rate <= 1, "growth_rate must satisfy 0 < r <= 1 (keeps the stock in [0, K])"),
            (self.tau_max > 0, "tau_max must be positive"),
            (0 < self.epsilon < 1, "epsilon must be in (0, 1)"),
            (0 < self.s_crit_frac < 1, "s_crit_frac must be in (0, 1)"),
            (self.intervention_cost >= 0, "intervention_cost must be non-negative"),
            (self.depletion_penalty >= 0, "depletion_penalty must be non-negative"),
            (self.noise_sigma >= 0, "noise_sigma must be non-negative"),
            (self.growth_noise_sigma >= 0, "growth_noise_sigma must be non-negative"),
            (self.benefit in ("log", "linear"), "benefit must be 'log' or 'linear'"),
            (isinstance(self.max_steps, Integral) and self.max_steps >= 1, "max_steps must be a positive integer"),
            (0 <= low <= high <= 1, "initial_stock_range must satisfy 0 <= low <= high <= 1 (fractions of K)"),
            (0 <= self.fleet_change_prob <= 1, "fleet_change_prob must be in [0, 1]"),
            (0 <= self.fleet_turnover <= 1, "fleet_turnover must be in [0, 1]"),
            (
                window_is_steps and 0 <= lo < hi,
                "fleet_change_window must be two integer steps with 0 <= lo < hi",
            ),
            # The window has to fit in the episode only when a change can happen, so short
            # episodes with changes off are valid (PR #3 review, 2026-11-25).
            (
                self.fleet_change_prob == 0 or not window_is_steps or hi <= self.max_steps,
                "fleet_change_window must end by max_steps when fleet changes are on; for "
                "shorter episodes, move the window or set fleet_change_prob=0",
            ),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @property
    def s_crit(self) -> float:
        """The depletion threshold S_crit (spec: 0.1 K)."""
        return self.s_crit_frac * self.carrying_capacity

    @property
    def h0(self) -> float:
        """The reference harvest scale h0 = K / N (spec)."""
        return self.carrying_capacity / self.n_harvesters
