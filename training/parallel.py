"""Run independent jobs (training runs) as separate processes.

Each job is a picklable top-level function plus its keyword arguments. With workers <= 1
the jobs run one after another in this process, which is what the tests use.

Each training process should set torch to one thread (train(torch_threads=1)), so that
several processes don't compete for every core.

AI use: Claude Code (Opus 5.5) wrote this module on 2026-11-27 at Sean's request.
"""

from __future__ import annotations

import multiprocessing
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any


def run_jobs(
    fn: Callable[..., Any],
    jobs: Sequence[dict[str, Any]],
    workers: int,
    on_done: Callable[[dict[str, Any], Any], None] | None = None,
) -> list[Any]:
    """fn(**job) for every job; results come back in job order.

    A failing job doesn't stop the others: its result is the exception, and on_done gets
    it too. Callers decide whether a failure is fatal.
    """
    results: list[Any] = [None] * len(jobs)
    if workers <= 1:
        for i, job in enumerate(jobs):
            try:
                results[i] = fn(**job)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                traceback.print_exc()
                results[i] = exc
            if on_done:
                on_done(job, results[i])
        return results

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(fn, **job): i for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                print(f"job {jobs[i]} failed: {exc!r}")
                results[i] = exc
            if on_done:
                on_done(jobs[i], results[i])
    return results
