"""Smoke test for pilots/change_effect.py. Claude Code wrote it on 2026-11-25."""

from __future__ import annotations

from pilots.change_effect import TURNOVER_KEYS, aggressive_entry, random_turnover


def test_both_comparisons_run_and_report_their_numbers():
    turnover = random_turnover(episodes=2, workers=1)
    assert set(turnover) == {"0", "0.5", "1"}
    assert all(set(row) == set(TURNOVER_KEYS) for row in turnover.values())
    entry = aggressive_entry(episodes=2, best_constant_tau=1.875)
    for key in ("informed_minus_frozen", "informed_minus_fleet_blind", "depletion_frozen", "return_mean_best_constant"):
        assert key in entry
