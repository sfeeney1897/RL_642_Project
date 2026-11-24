"""Unit tests for evaluation/metrics.py, on hand-made trajectories with known answers.

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-24 at Sean's request.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.harness import EpisodeLog
from evaluation.metrics import (
    discounted_return,
    episode_metrics,
    first_true,
    gini,
    metrics_table,
    recovery_time,
)
from fishery import FisheryConfig


# --- discounted return ---------------------------------------------------------------------


def test_discounted_return_by_hand():
    assert discounted_return([1.0, 1.0, 1.0], gamma=0.5) == pytest.approx(1.75)
    assert discounted_return([2.0, -4.0], gamma=0.9) == pytest.approx(2.0 - 3.6)


def test_discounted_return_gamma_one_is_the_sum_and_empty_is_zero():
    assert discounted_return([0.5, 0.25, 0.25], gamma=1.0) == pytest.approx(1.0)
    assert discounted_return([], gamma=0.99) == 0.0


# --- first_true ----------------------------------------------------------------------------


def test_first_true():
    assert first_true([False, False, True, True]) == 2
    assert first_true([True]) == 0
    assert first_true([False, False]) is None
    assert first_true([]) is None


# --- recovery time -------------------------------------------------------------------------


def test_recovery_time_is_the_start_of_the_first_full_run():
    stocks = [0.2, 0.3, 0.4] + [0.6] * 10
    assert recovery_time(stocks, K=1.0) == 3


def test_recovery_time_threshold_is_inclusive():
    assert recovery_time([0.5] * 10, K=1.0) == 0


def test_recovery_time_dip_restarts_the_count():
    # 9 steps above, a dip, then 10 above: recovery starts after the dip.
    stocks = [0.6] * 9 + [0.49] + [0.6] * 10
    assert recovery_time(stocks, K=1.0) == 10


def test_recovery_time_run_cut_off_by_the_end_is_a_non_recovery():
    assert recovery_time([0.1] * 5 + [0.9] * 9, K=1.0) is None
    assert recovery_time([0.1] * 50, K=1.0) is None


def test_recovery_time_scales_with_K_and_hold():
    assert recovery_time([1.0, 2.0, 2.0, 2.0], K=4.0, hold=3) == 1
    with pytest.raises(ValueError):
        recovery_time([1.0], K=1.0, hold=0)


# --- Gini ----------------------------------------------------------------------------------


def test_gini_equal_shares_is_zero():
    assert gini([3.0, 3.0, 3.0, 3.0]) == pytest.approx(0.0)


def test_gini_one_holds_everything():
    # (n - 1) / n for n = 4
    assert gini([0.0, 0.0, 5.0, 0.0]) == pytest.approx(0.75)


def test_gini_two_values_by_hand():
    # Mean absolute difference over all ordered pairs / (2 * mean): (0 + 2 + 2 + 0) / 4 / (2 * 2)
    assert gini([1.0, 3.0]) == pytest.approx(0.25)
    assert gini([3.0, 1.0]) == pytest.approx(0.25)  # order doesn't matter


def test_gini_matches_the_pairwise_definition():
    x = np.random.default_rng(0).uniform(0, 1, size=8)
    pairwise = np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) ** 2 * x.mean())
    assert gini(x) == pytest.approx(pairwise)


def test_gini_all_zero_is_nan_and_bad_input_raises():
    assert math.isnan(gini([0.0, 0.0]))
    with pytest.raises(ValueError):
        gini([1.0, -1.0])
    with pytest.raises(ValueError):
        gini([])


# --- episode_metrics on a hand-built log ---------------------------------------------------


def _log(stocks, harvests, charges, config=None, seed=0):
    """An EpisodeLog built by hand. Rewards here are just benefit - cost - penalty."""
    cfg = config or FisheryConfig(n_harvesters=2, tau_max=2.0, intervention_cost=0.1)
    stocks = np.asarray(stocks, dtype=float)
    harvests = np.asarray(harvests, dtype=float)
    charges = np.asarray(charges, dtype=float)
    T = len(charges)
    depleted = stocks[1:] < cfg.s_crit
    benefits = np.ones(T)
    costs = cfg.intervention_cost * charges / cfg.tau_max
    penalties = cfg.depletion_penalty * depleted
    return EpisodeLog(
        seed=seed,
        config=cfg,
        reset_info={"stock": stocks[0]},
        observations=np.zeros((T + 1, 3), dtype=np.float32),
        actions=charges / cfg.tau_max * 2 - 1,
        rewards=benefits - costs - penalties,
        stocks=stocks,
        charges=charges,
        total_harvests=harvests.sum(axis=1),
        harvests=harvests,
        benefits=benefits,
        intervention_costs=costs,
        depletion_penalties=penalties,
        depleted=depleted,
        infos=[{} for _ in range(T)],
    )


def test_episode_metrics_on_a_depleting_episode():
    # 3 steps; S_2 = 0.05 < S_crit = 0.1. Harvester 0 takes everything.
    log = _log(
        stocks=[0.5, 0.2, 0.05, 0.3],
        harvests=[[0.1, 0.0], [0.2, 0.0], [0.0, 0.0]],
        charges=[0.0, 1.0, 2.0],
    )
    m = episode_metrics(log, gamma=1.0)
    assert m["length"] == 3
    assert m["depleted"] is True
    assert m["first_depletion_step"] == 1  # the step whose next stock, S_2, is depleted
    assert m["steps_depleted"] == 1
    assert m["intervention_cost"] == pytest.approx(0.1 * (0 + 0.5 + 1.0))
    assert m["mean_charge"] == pytest.approx(1.0)
    assert m["total_harvest"] == pytest.approx(0.3)
    assert m["zero_harvest"] is False
    assert m["gini_harvest"] == pytest.approx(0.5)  # (n - 1) / n with n = 2
    assert m["recovered"] is False and m["recovery_time"] is None
    assert m["undiscounted_return"] == pytest.approx(3 - 0.15 - 1.0)
    assert m["discounted_return"] == pytest.approx(m["undiscounted_return"])
    assert m["min_stock"] == pytest.approx(0.05)
    assert m["final_stock"] == pytest.approx(0.3)


def test_episode_metrics_on_a_recovering_zero_harvest_episode():
    stocks = [0.2, 0.3, 0.4] + [0.6] * 10  # recovers at t = 3
    T = len(stocks) - 1
    log = _log(stocks=stocks, harvests=np.zeros((T, 2)), charges=np.full(T, 2.0))
    m = episode_metrics(log)
    assert m["depleted"] is False and m["first_depletion_step"] is None
    assert m["recovered"] is True and m["recovery_time"] == 3
    assert m["zero_harvest"] is True and math.isnan(m["gini_harvest"])


def test_metrics_table_adds_label_columns():
    logs = [
        _log([0.5, 0.5], [[0.1, 0.1]], [0.0], seed=7),
        _log([0.5, 0.5], [[0.1, 0.3]], [0.0], seed=8),
    ]
    df = metrics_table(logs, controller="constant", train_seed=2)
    assert list(df["seed"]) == [7, 8]
    assert (df["controller"] == "constant").all() and (df["train_seed"] == 2).all()
    assert df.loc[0, "gini_harvest"] == pytest.approx(0.0)
