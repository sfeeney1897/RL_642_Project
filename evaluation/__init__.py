"""Evaluation harness and metrics for every controller (learned, baseline or reference).

AI use: Claude Code (Opus 5.5) wrote this package on 2026-11-24 at Sean's request.
"""

from evaluation.harness import HELD_OUT_SEED_START, EpisodeLog, evaluate, held_out_seeds, run_episode
from evaluation.metrics import (
    discounted_return,
    episode_metrics,
    first_true,
    gini,
    metrics_table,
    recovery_time,
)

__all__ = [
    "HELD_OUT_SEED_START",
    "EpisodeLog",
    "discounted_return",
    "episode_metrics",
    "evaluate",
    "first_true",
    "gini",
    "held_out_seeds",
    "metrics_table",
    "recovery_time",
    "run_episode",
]
