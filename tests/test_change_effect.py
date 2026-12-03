"""Smoke test for pilots/change_effect.py. Claude Code wrote it on 2026-11-25, and added the
checks on what's printed on 2026-12-02."""

from __future__ import annotations

from functools import partial

from pilots import change_effect
from pilots.change_effect import TURNOVER_KEYS, random_turnover


def test_both_comparisons_run_and_report_their_numbers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(change_effect, "random_turnover", partial(random_turnover, workers=1))
    result = change_effect.main(["--episodes", "2", "--out", str(tmp_path / "change_effect.json")])
    turnover, entry = result["random_turnover_by_fleet_change_prob"], result["aggressive_entry"]
    assert set(turnover) == {"0", "0.5", "1"}
    assert all(set(row) == set(TURNOVER_KEYS) for row in turnover.values())
    for key in ("informed_minus_frozen", "informed_minus_fleet_blind", "depletion_frozen", "return_mean_best_constant"):
        assert key in entry
    never, _, always, _ = capsys.readouterr().out.splitlines()
    assert never.startswith("p = 0:") and "frozen gap" not in never  # nothing to ignore without a change
    assert always.startswith("p = 1:") and "frozen gap" in always
