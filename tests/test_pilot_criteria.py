"""Tests for pilots/criteria.py: the gates, the rule that picks a value, and pick_sigma.

Claude Code wrote these on 2026-11-25.
"""

from __future__ import annotations

import math

import pytest

from pilots import criteria
from pilots.criteria import beats, choose_value, evaluate, passes, pick_sigma


def summary(**overrides) -> dict:
    """A summary that passes every gate with room to spare. Override one number to fail one gate."""
    s = {
        "depletion_no_charge": 1.0,
        "recovery_full_charge": 1.0,
        "adapt_gap": 10.0,
        "adapt_gap_se": 0.5,
        "fleet_gap": 0.2,
        "fleet_gap_se": 0.02,
        "fleet_gap_shift": 2.0,
        "fleet_gap_shift_se": 0.5,
        "informed_benefit": 20.0,
        "informed_cost": 2.0,
        "recovery_aggressive_heavy": 0.9,
        "return_mean_best_constant": -2.0,
    }
    s.update(overrides)
    return s


def test_a_good_summary_passes_every_gate():
    gates = evaluate(summary())
    assert set(gates) == set(criteria.GATES)
    assert all(gates.values()) and passes(summary())


@pytest.mark.parametrize(
    "gate, overrides",
    [
        ("c1_no_charge_depletes", {"depletion_no_charge": 0.94}),
        ("c1_full_charge_recovers", {"recovery_full_charge": 0.94}),
        ("c2a_room_to_adapt", {"adapt_gap": 4.9}),
        ("c2a_room_to_adapt", {"adapt_gap": 6.0, "adapt_gap_se": 3.1}),  # >= 5, but not > 2 SE
        ("c2b_room_to_infer_training", {"fleet_gap": 0.03, "fleet_gap_se": 0.02}),
        ("c2b_room_to_infer_training", {"fleet_gap": -0.5}),
        ("c2b_room_to_infer_shift", {"fleet_gap_shift": 0.9, "fleet_gap_shift_se": 0.5}),
        ("c3_fishing_beats_regulating", {"informed_benefit": 2.0}),  # equal is not more
        ("c5_shift_recovers", {"recovery_aggressive_heavy": 0.79}),
    ],
)
def test_each_gate_fails_on_its_own(gate, overrides):
    gates = evaluate(summary(**overrides))
    assert not gates[gate]
    assert all(ok for name, ok in gates.items() if name != gate)
    assert not passes(summary(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"depletion_no_charge": 0.95},
        {"recovery_full_charge": 0.95},
        {"recovery_aggressive_heavy": 0.80},
        {"adapt_gap": 5.0},
    ],
)
def test_the_share_and_margin_thresholds_are_inclusive(overrides):
    assert passes(summary(**overrides))


def test_beats_needs_more_than_two_standard_errors_and_nan_never_beats():
    assert beats(1.0, 0.49)
    assert not beats(1.0, 0.5)  # exactly 2 SE is not more than 2 SE
    assert not beats(math.nan, 0.1)
    assert not beats(1.0, math.nan)


def test_todays_value_stays_when_it_passes():
    choice = choose_value([(2.0, summary(fleet_gap=0.1)), (3.0, summary(fleet_gap=0.5))], today=2.0)
    assert choice.value == 2.0 and choice.ok and choice.passed == (2.0, 3.0)


def test_otherwise_the_passing_value_with_the_largest_fleet_gap_wins():
    candidates = [
        (2.0, summary(recovery_aggressive_heavy=0.5)),  # today's value fails
        (3.0, summary(fleet_gap=0.3)),
        (4.0, summary(fleet_gap=0.2)),
    ]
    choice = choose_value(candidates, today=2.0)
    assert choice.value == 3.0 and choice.ok and choice.passed == (3.0, 4.0)


def test_a_failing_value_never_wins_however_large_its_fleet_gap():
    candidates = [
        (2.0, summary(recovery_aggressive_heavy=0.5)),
        (3.0, summary(fleet_gap=0.2)),
        (4.0, summary(depletion_no_charge=0.0, fleet_gap=9.0)),
    ]
    assert choose_value(candidates, today=2.0).value == 3.0


def test_when_nothing_passes_todays_value_is_kept_and_flagged():
    candidates = [(2.0, summary(recovery_aggressive_heavy=0.5)), (3.0, summary(recovery_full_charge=0.0))]
    choice = choose_value(candidates, today=2.0)
    assert choice.value == 2.0 and not choice.ok and choice.passed == ()


def test_pick_sigma_takes_the_smallest_sigma_that_lowers_the_best_constant_by_one():
    candidates = [
        (0.0, summary(return_mean_best_constant=-2.0)),
        (0.005, summary(return_mean_best_constant=-2.5)),  # a drop of 0.5: too small
        (0.01, summary(return_mean_best_constant=-3.0)),  # a drop of exactly 1: the first to qualify
        (0.02, summary(return_mean_best_constant=-5.0)),
    ]
    choice = pick_sigma(candidates)
    assert choice.value == 0.01 and choice.ok and choice.passed == (0.01, 0.02)


def test_pick_sigma_skips_a_sigma_where_criterion_2_fails():
    candidates = [
        (0.0, summary()),
        (0.01, summary(return_mean_best_constant=-3.5, fleet_gap=0.0)),  # drops enough, but 2b fails
        (0.02, summary(return_mean_best_constant=-5.0)),
    ]
    assert pick_sigma(candidates).value == 0.02


def test_pick_sigma_checks_only_criterion_2():
    # Criterion 7 asks only that criterion 2 still holds at that sigma.
    candidates = [(0.0, summary()), (0.01, summary(return_mean_best_constant=-3.0, recovery_aggressive_heavy=0.5))]
    assert pick_sigma(candidates).value == 0.01


def test_pick_sigma_reports_none_when_no_sigma_qualifies():
    choice = pick_sigma([(0.0, summary()), (0.01, summary(return_mean_best_constant=-2.5))])
    assert choice.value is None and not choice.ok


def test_pick_sigma_needs_the_sigma_zero_reference():
    with pytest.raises(ValueError):
        pick_sigma([(0.01, summary())])


def test_fallback_sigma_is_the_largest_sigma_where_criterion_2_holds():
    from pilots.criteria import fallback_sigma

    candidates = [
        (0.0, summary()),
        (0.005, summary()),
        (0.01, summary()),
        (0.02, summary(fleet_gap_shift=0.0)),  # criterion 2b fails here
    ]
    choice = fallback_sigma(candidates)
    assert choice.value == 0.01 and choice.ok and choice.passed == (0.005, 0.01)
    assert fallback_sigma([(0.0, summary()), (0.01, summary(adapt_gap=0.0))]).value is None
