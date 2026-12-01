"""The code's defaults must be the values the pilot sweep chose and saved, so the report,
pilots/results/chosen.json and fishery/config.py can't drift apart.

Claude Code wrote these on 2026-11-25.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fishery import FisheryConfig
from fishery.config import NOISE_SIGMA

CHOSEN = json.loads((Path(__file__).resolve().parent.parent / "pilots" / "results" / "chosen.json").read_text())


def test_the_defaults_are_the_sweeps_final_config():
    final: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in CHOSEN["final_config"].items()}
    assert FisheryConfig() == FisheryConfig(**final)


def test_the_noise_scenarios_sigma_is_the_one_the_sweep_used():
    assert NOISE_SIGMA == CHOSEN["noise_sigma"]["used"]


def test_the_sweep_passed_and_logged_a_reason_for_every_choice():
    assert CHOSEN["confirmation"]["passes"]
    for name, decision in CHOSEN["decisions"].items():
        assert decision["ok"] and decision["reason"], name


def test_the_tuned_baselines_are_the_ones_the_tuning_chose():
    from fishery.controllers import TUNED

    tuned = json.loads((Path(__file__).resolve().parent.parent / "pilots" / "results" / "baselines.json").read_text())
    assert TUNED == {name: tuned["baselines"][name]["chosen"] for name in TUNED}
