"""Simulator parameters.

Values marked PLACEHOLDER are Claude's first-try values, chosen so the spec's validation
conditions hold (the stock depletes with no charge and recovers under a feasible one).
The pilot runs (TASKS.md, Sun Nov 22) replace them, and the report must say how each
value was chosen. The other values come from report/lit_survey.tex.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class FisheryConfig:
    """All simulator parameters. Make variants with dataclasses.replace(config, field=value)
    and log a run's settings with dataclasses.asdict(config)."""

    n_harvesters: int = 8  # N (spec)
    carrying_capacity: float = 1.0  # K (PLACEHOLDER; K = 1 normalizes the units)
    growth_rate: float = 0.5  # r, with 0 < r <= 1 (PLACEHOLDER)
    tau_max: float = 2.0  # the largest charge (PLACEHOLDER)
    epsilon: float = 0.05  # the fraction of stock that can't be caught (spec)
    s_crit_frac: float = 0.1  # S_crit = 0.1 K (spec)
    intervention_cost: float = 0.05  # c (PLACEHOLDER)
    depletion_penalty: float = 1.0  # lambda (PLACEHOLDER)
    noise_sigma: float = 0.0  # sigma; 0 means deterministic responses (robustness runs set it)
    benefit: str = "log"  # "log" (spec) or "linear" (the spec's linear-benefit variant)
    max_steps: int = 200  # episodes are truncated here (spec)
    initial_stock_range: tuple[float, float] = (0.2, 1.0)  # S_0 ~ U[0.2 K, K], fractions of K (spec)
    # One unannounced fleet change per episode at most (docs/design/fleet-changes-and-pilots.md).
    fleet_change_prob: float = 0.5  # chance that an episode has a change (PLACEHOLDER)
    fleet_change_window: tuple[int, int] = (50, 150)  # change step drawn from [lo, hi) (PLACEHOLDER)
    fleet_turnover: float = 0.5  # each harvester's chance of leaving at the change (PLACEHOLDER)

    def __post_init__(self):
        low, high = self.initial_stock_range
        lo, hi = self.fleet_change_window
        window_is_steps = isinstance(lo, Integral) and isinstance(hi, Integral)
        checks = [
            (self.n_harvesters >= 1, "n_harvesters must be at least 1"),
            (self.carrying_capacity > 0, "carrying_capacity must be positive"),
            (0 < self.growth_rate <= 1, "growth_rate must satisfy 0 < r <= 1 (keeps the stock in [0, K])"),
            (self.tau_max > 0, "tau_max must be positive"),
            (0 < self.epsilon < 1, "epsilon must be in (0, 1)"),
            (0 < self.s_crit_frac < 1, "s_crit_frac must be in (0, 1)"),
            (self.intervention_cost >= 0, "intervention_cost must be non-negative"),
            (self.depletion_penalty >= 0, "depletion_penalty must be non-negative"),
            (self.noise_sigma >= 0, "noise_sigma must be non-negative"),
            (self.benefit in ("log", "linear"), "benefit must be 'log' or 'linear'"),
            (self.max_steps >= 1, "max_steps must be at least 1"),
            (0 <= low <= high <= 1, "initial_stock_range must satisfy 0 <= low <= high <= 1 (fractions of K)"),
            (0 <= self.fleet_change_prob <= 1, "fleet_change_prob must be in [0, 1]"),
            (0 <= self.fleet_turnover <= 1, "fleet_turnover must be in [0, 1]"),
            (
                window_is_steps and 0 <= lo < hi <= self.max_steps,
                "fleet_change_window must be two integer steps with 0 <= lo < hi <= max_steps",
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
