"""Pilot-only metrics: how much a controller's charge moves within an episode
(docs/design/fleet-changes-and-pilots.md, "Metrics").

The discounted return, depletion and recovery are in evaluation/metrics.py.

AI use: Claude Code wrote this module on 2026-11-25.
"""

from __future__ import annotations

import numpy as np

JUMP_BEFORE = 20  # the jump compares the 20 steps before the change ...
JUMP_AFTER = (30, 50)  # ... with steps t_c + 30 to t_c + 49, after the charge has settled
EARLY_STEPS = 20  # charge_movement's "early" part: steps 0-19


def jump_fits(t_c: int, n_steps: int, before: int = JUMP_BEFORE, after: tuple[int, int] = JUMP_AFTER) -> bool:
    """True if change_jump's two windows around a change at step t_c fit in an episode of
    n_steps steps. Callers skip, and count, the change episodes where they don't."""
    return t_c - before >= 0 and t_c + after[1] <= n_steps


def change_jump(taus, t_c: int, before: int = JUMP_BEFORE, after: tuple[int, int] = JUMP_AFTER) -> float:
    """How far the charge moves after a fleet change at step t_c:

        | mean tau over [t_c + after[0], t_c + after[1])  -  mean tau over [t_c - before, t_c) |

    The gap of after[0] steps lets the charge settle on the new fleet first.
    Raises ValueError if either window doesn't fit inside the episode.
    """
    taus = np.asarray(taus, dtype=float)
    lo, hi = t_c + after[0], t_c + after[1]
    if before < 1 or not 0 <= after[0] < after[1]:
        raise ValueError(f"bad windows: before={before}, after={after}")
    if t_c - before < 0 or hi > len(taus):
        raise ValueError(
            f"the windows around t_c = {t_c} need steps {t_c - before} to {hi - 1}, "
            f"but the episode has steps 0 to {len(taus) - 1}"
        )
    return float(abs(taus[lo:hi].mean() - taus[t_c - before : t_c].mean()))


def charge_movement(taus, early_steps: int = EARLY_STEPS) -> tuple[float, float]:
    """The mean step-to-step move |tau_t - tau_{t-1}|, early and late:

        early: over t = 1 .. early_steps - 1 (the moves within steps 0 to early_steps - 1)
        late:  over t = early_steps .. T - 1 (every later move)

    Raises ValueError if either part would be empty.
    """
    taus = np.asarray(taus, dtype=float)
    if early_steps < 2 or len(taus) <= early_steps:
        raise ValueError(f"need early_steps >= 2 and more than {early_steps} steps, got {len(taus)}")
    moves = np.abs(np.diff(taus))
    return float(moves[: early_steps - 1].mean()), float(moves[early_steps - 1 :].mean())
