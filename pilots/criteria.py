"""The pilot criteria, and the rule that picks each parameter's value
(docs/design/fleet-changes-and-pilots.md, "Criteria" and "Search").

The thresholds were fixed on 2026-11-25, after the pre-check and before any sweep ran.
A summary is the flat dict that pilots.run_pilots.summarize returns for one configuration.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DEPLETION_MIN = 0.95  # criterion 1: share of no-charge episodes that deplete (fixed fleet)
RECOVERY_MIN = 0.95  # criterion 1: share of full-charge episodes that recover from 0.2 K
ADAPT_MARGIN = 5.0  # criterion 2a: the informed reference beats the best constant by >= 5
BEATS_SE = 2.0  # "beats": the mean paired difference is more than 2 standard errors
SHIFT_RECOVERY_MIN = 0.80  # criterion 5: AGGRESSIVE_HEAVY recovery share at full charge
JUMP_FRAC = 0.1  # criterion 4 (reported, not a gate): a jump counts if >= 0.1 tau_max
SIGMA_DROP = 1.0  # criterion 7: sigma must lower the best constant's return by >= 1

# The checks a configuration must pass. Criterion 4 is reported only; 6 is the PPO check
# and 7 picks sigma, so neither is a gate here.
GATES = (
    "c1_no_charge_depletes",
    "c1_full_charge_recovers",
    "c2a_room_to_adapt",
    "c2b_room_to_infer_training",
    "c2b_room_to_infer_shift",
    "c3_fishing_beats_regulating",
    "c5_shift_recovers",
)
CRITERION_2 = ("c2a_room_to_adapt", "c2b_room_to_infer_training", "c2b_room_to_infer_shift")


def beats(diff_mean: float, diff_se: float, margin: float = 0.0) -> bool:
    """True if a paired difference is at least `margin` and more than BEATS_SE standard
    errors above zero. NaN (too few episodes) never beats."""
    return bool(diff_mean >= margin and diff_mean > BEATS_SE * diff_se)


def evaluate(summary: dict) -> dict[str, bool]:
    """Pass or fail for each gate in GATES."""
    s = summary
    return {
        "c1_no_charge_depletes": s["depletion_no_charge"] >= DEPLETION_MIN,
        "c1_full_charge_recovers": s["recovery_full_charge"] >= RECOVERY_MIN,
        "c2a_room_to_adapt": beats(s["adapt_gap"], s["adapt_gap_se"], ADAPT_MARGIN),
        "c2b_room_to_infer_training": beats(s["fleet_gap"], s["fleet_gap_se"]),
        "c2b_room_to_infer_shift": beats(s["fleet_gap_shift"], s["fleet_gap_shift_se"]),
        "c3_fishing_beats_regulating": s["informed_benefit"] > s["informed_cost"],
        "c5_shift_recovers": s["recovery_aggressive_heavy"] >= SHIFT_RECOVERY_MIN,
    }


def passes(summary: dict) -> bool:
    return all(evaluate(summary).values())


@dataclass(frozen=True)
class Choice:
    """The value the rule picked for one parameter, and why."""

    value: object
    reason: str
    passed: tuple  # every value tried that passed all the gates
    ok: bool  # False if no value passed, in which case today's value is kept and flagged


def choose_value(candidates: Sequence[tuple[object, dict]], today) -> Choice:
    """The design's rule for one parameter, given (value, summary) for each value tried:

    1. A value must pass every gate.
    2. If today's value passes, it stays, to keep changes to a minimum.
    3. Otherwise the passing value with the largest in-distribution fleet gap wins: the
       most room to learn something a stock rule can't.

    If nothing passes, today's value is kept and the Choice has ok=False.
    """
    passing = [(v, s) for v, s in candidates if passes(s)]
    passed = tuple(v for v, _ in passing)
    if not passing:
        return Choice(today, f"no value tried passed every gate, so today's value {today} is kept (flagged)", passed, False)
    if today in passed:
        return Choice(today, f"today's value {today} passes every gate, so it stays", passed, True)
    value, summary = max(passing, key=lambda vs: vs[1]["fleet_gap"])
    return Choice(
        value,
        f"today's value {today} fails a gate; of the passing values {list(passed)}, "
        f"{value} has the largest fleet gap ({summary['fleet_gap']:.3f})",
        passed,
        True,
    )


def pick_sigma(candidates: Sequence[tuple[float, dict]]) -> Choice:
    """Criterion 7, given (sigma, summary) for each sigma tried, including sigma = 0:
    the smallest sigma that lowers the best constant charge's return by >= SIGMA_DROP
    while every part of criterion 2 still holds at that sigma.

    If none qualifies, the Choice has value None and ok=False.
    """
    by_sigma = dict(candidates)
    if 0.0 not in by_sigma:
        raise ValueError("pick_sigma needs the sigma = 0 run as its reference")
    reference = by_sigma[0.0]["return_mean_best_constant"]
    qualifying = []
    for sigma in sorted(by_sigma):
        if sigma == 0.0:
            continue
        drop = reference - by_sigma[sigma]["return_mean_best_constant"]
        gates = evaluate(by_sigma[sigma])
        if drop >= SIGMA_DROP and all(gates[k] for k in CRITERION_2):
            qualifying.append((sigma, drop))
    if not qualifying:
        return Choice(None, f"no sigma tried lowered the best constant's return by >= {SIGMA_DROP} while criterion 2 held", (), False)
    sigma, drop = qualifying[0]
    return Choice(
        sigma,
        f"the smallest sigma that lowers the best constant's return by >= {SIGMA_DROP} "
        f"(by {drop:.2f}) while criterion 2 holds",
        tuple(s for s, _ in qualifying),
        True,
    )


def fallback_sigma(candidates: Sequence[tuple[float, dict]]) -> Choice:
    """Used only when pick_sigma finds nothing: the largest sigma tried at which every part
    of criterion 2 still holds, which is the most noise that doesn't swamp the problem.

    Added on 2026-11-25, after the sweep showed that no sigma tried lowers the best
    constant's return. The report must say this rule came after the sweep. The Choice has
    value None if criterion 2 fails at every sigma > 0.
    """
    holding = tuple(
        sigma for sigma, s in sorted(candidates) if sigma > 0 and all(evaluate(s)[k] for k in CRITERION_2)
    )
    if not holding:
        return Choice(None, "criterion 2 fails at every sigma > 0 tried", (), False)
    return Choice(holding[-1], "fallback: the largest sigma tried at which criterion 2 still holds", holding, True)
