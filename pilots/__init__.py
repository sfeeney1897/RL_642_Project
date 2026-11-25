"""Pilot runs that choose the open simulator parameters
(docs/design/fleet-changes-and-pilots.md, "The pilot runs").

Run the sweep from the repo root with `python -m pilots.run_pilots`. The discounted
return, depletion and recovery come from the evaluation package, so the pilots and the
final evaluation compute them the same way.

AI use: Claude Code wrote this package on 2026-11-25 (Ahad deferred the split to Claude).
"""
