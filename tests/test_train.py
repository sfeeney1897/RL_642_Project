"""Tests for training/train.py, using tiny step budgets (this checks the plumbing, not learning).

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-24 at Sean's request.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from evaluation import run_episode
from fishery import FisheryConfig
from training.train import (
    load_run,
    main,
    make_config,
    make_env_for_run,
    parse_assignments,
    read_run_config,
    train,
)

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}
TINY_RPPO = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


def test_parse_assignments():
    parsed = parse_assignments(["learning_rate=3e-4", "net=[64, 64]", "flag=true", "name=abc"])
    assert parsed == {"learning_rate": 3e-4, "net": [64, 64], "flag": True, "name": "abc"}
    assert parse_assignments(None) == {}
    with pytest.raises(ValueError):
        parse_assignments(["no_equals_sign"])


def test_make_config_overrides_and_lists_become_tuples():
    cfg = make_config({"noise_sigma": 0.01, "initial_stock_range": [0.2, 0.2]})
    assert cfg.noise_sigma == 0.01
    assert cfg.initial_stock_range == (0.2, 0.2)
    assert make_config() == FisheryConfig()
    with pytest.raises(ValueError, match="unknown"):
        make_config({"not_a_field": 1})


def test_ppo_run_writes_everything_and_loads_back(tmp_path):
    run_dir = train(
        "ppo", seed=0, total_timesteps=128, hparams={**TINY_PPO, "learning_rate": 1e-4},
        env_overrides={"noise_sigma": 0.01}, out_root=tmp_path, run_name="tiny", checkpoint_freq=64,
    )
    assert run_dir == tmp_path / "ppo" / "tiny"
    for name in ("run_config.json", "timing.json", "model.zip"):
        assert (run_dir / name).is_file()
    assert any((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    assert (run_dir / "checkpoints" / "model_64_steps.zip").is_file()

    cfg = read_run_config(run_dir)
    assert cfg["algo"] == "ppo" and cfg["policy"] == "MlpPolicy"
    assert cfg["seed"] == 0 and cfg["history_len"] == 5 and cfg["total_timesteps"] == 128
    assert cfg["hparams"] == {"gamma": 0.99, **TINY_PPO, "learning_rate": 1e-4}
    expected_env = json.loads(json.dumps(dataclasses.asdict(make_config({"noise_sigma": 0.01}))))
    assert cfg["env_config"] == expected_env
    assert cfg["versions"]["stable_baselines3"]

    timing = json.loads((run_dir / "timing.json").read_text())
    assert timing["env_steps"] >= 128 and timing["wall_clock_seconds"] > 0

    model = load_run(run_dir)
    env = make_env_for_run(run_dir)
    assert env.config.noise_sigma == 0.01 and env.history_len == 5
    assert run_episode(env, model, seed=100_000).length == env.config.max_steps
    load_run(run_dir, checkpoint="model_64_steps")


def test_recurrent_ppo_run_uses_one_step_observations(tmp_path):
    run_dir = train("recurrent_ppo", seed=1, total_timesteps=64, hparams=TINY_RPPO,
                    out_root=tmp_path, run_name="tiny")
    cfg = read_run_config(run_dir)
    assert cfg["policy"] == "MlpLstmPolicy" and cfg["history_len"] == 1
    model = load_run(run_dir)
    env = make_env_for_run(run_dir)
    assert env.observation_space.shape == (3,)
    assert run_episode(env, model, seed=100_000).length == env.config.max_steps


def test_same_seed_trains_the_same_policy(tmp_path):
    dirs = [
        train("ppo", seed=3, total_timesteps=128, hparams=TINY_PPO, out_root=tmp_path, run_name=name)
        for name in ("a", "b")
    ]
    actions = [run_episode(make_env_for_run(d), load_run(d), seed=100_001).actions for d in dirs]
    np.testing.assert_array_equal(actions[0], actions[1])


def test_eval_env_can_change_population_and_horizon(tmp_path):
    run_dir = train("ppo", seed=0, total_timesteps=64, hparams=TINY_PPO, out_root=tmp_path, run_name="x")
    env = make_env_for_run(run_dir, population="aggressive_heavy", max_steps=400)
    assert env.population.name == "aggressive_heavy" and env.config.max_steps == 400


def test_existing_run_dir_is_not_overwritten(tmp_path):
    train("ppo", seed=0, total_timesteps=64, hparams=TINY_PPO, out_root=tmp_path, run_name="same")
    with pytest.raises(FileExistsError):
        train("ppo", seed=0, total_timesteps=64, hparams=TINY_PPO, out_root=tmp_path, run_name="same")


def test_bad_algo_or_population_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        train("dqn", seed=0, total_timesteps=64, out_root=tmp_path)
    with pytest.raises(ValueError):
        train("ppo", seed=0, total_timesteps=64, population="nope", out_root=tmp_path)


def test_cli(tmp_path, capsys):
    run_dir = main([
        "--algo", "ppo", "--seed", "2", "--timesteps", "64", "--out-root", str(tmp_path),
        "--run-name", "cli", "--set", "n_steps=64", "batch_size=32", "n_epochs=1",
        "--env", "initial_stock_range=[0.5, 0.5]",
    ])
    cfg = read_run_config(run_dir)
    assert cfg["hparams"]["n_steps"] == 64
    assert cfg["env_config"]["initial_stock_range"] == [0.5, 0.5]
    assert "steps/s" in capsys.readouterr().out
