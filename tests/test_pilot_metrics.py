"""Tests for pilots/metrics.py, on hand-made charge sequences.

Claude Code wrote these on 2026-11-25.
"""

from __future__ import annotations

import numpy as np
import pytest

from pilots.metrics import change_jump, charge_movement


def test_change_jump_measures_a_step_in_the_charge():
    taus = np.r_[np.full(100, 0.5), np.full(100, 1.5)]
    assert change_jump(taus, 100) == pytest.approx(1.0)


def test_change_jump_counts_a_drop_like_a_rise():
    up = np.r_[np.full(100, 0.5), np.full(100, 1.5)]
    assert change_jump(up[::-1], 100) == pytest.approx(change_jump(up, 100))


def test_change_jump_is_zero_for_a_flat_charge():
    assert change_jump(np.full(200, 0.7), 80) == 0.0


def test_change_jump_reads_only_its_two_windows():
    # Only [t_c - 20, t_c) and [t_c + 30, t_c + 50) count, so changes anywhere else,
    # including the 30 settling steps right after the change, leave the jump alone.
    t_c = 100
    taus = np.full(200, 1.0)
    taus[t_c + 30 : t_c + 50] = 2.0
    noisy = taus.copy()
    noisy[: t_c - 20] = 9.0  # long before the change
    noisy[t_c : t_c + 30] = -5.0  # while the charge settles
    noisy[t_c + 50 :] = 7.0  # long after
    assert change_jump(taus, t_c) == pytest.approx(1.0)
    assert change_jump(noisy, t_c) == pytest.approx(1.0)


@pytest.mark.parametrize("t_c", [20, 150])
def test_change_jump_accepts_the_tightest_windows(t_c):
    # The windows need steps t_c - 20 to t_c + 49, which fit in 200 steps for 20 <= t_c <= 150.
    assert change_jump(np.zeros(200), t_c) == 0.0


@pytest.mark.parametrize("t_c", [19, 151])
def test_change_jump_rejects_windows_outside_the_episode(t_c):
    with pytest.raises(ValueError):
        change_jump(np.zeros(200), t_c)


def test_charge_movement_splits_early_and_late_moves():
    # Steps 0-19 climb by 0.1 a step; then the charge stays where it got to.
    taus = np.r_[0.1 * np.arange(20), np.full(180, 1.9)]
    early, late = charge_movement(taus)
    assert early == pytest.approx(0.1)
    assert late == pytest.approx(0.0)


def test_charge_movement_counts_size_not_direction():
    taus = np.tile([0.0, 1.0], 100)  # every move has size 1, up or down
    assert charge_movement(taus) == pytest.approx((1.0, 1.0))


def test_the_move_into_step_20_counts_as_late():
    # The only move is tau_20 - tau_19, one of the 180 late moves (t = 20 .. 199).
    taus = np.zeros(200)
    taus[20:] = 1.0
    assert charge_movement(taus) == pytest.approx((0.0, 1.0 / 180))


@pytest.mark.parametrize("n", [1, 20])
def test_charge_movement_rejects_episodes_too_short_for_both_parts(n):
    with pytest.raises(ValueError):
        charge_movement(np.zeros(n))


@pytest.mark.parametrize("t_c, fits", [(19, False), (20, True), (150, True), (151, False)])
def test_jump_fits_says_whether_both_windows_fit(t_c, fits):
    from pilots.metrics import jump_fits

    assert jump_fits(t_c, 200) is fits
