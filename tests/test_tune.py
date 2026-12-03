"""Tests for tuning/tune.py, experiments/main_runs.py and training/parallel.py, using tiny
step budgets (this checks the plumbing and the choosing rule, not learning).

AI use: Claude Code (Opus 5.5) wrote these tests on 2026-11-27 at Sean's request. On
2026-12-02, at Ahad's, OpenAI Codex added the ones about the main runs' configuration, the
saved choice that must survive an empty, partial or smaller search, and the final policy's ties,
and Claude Code added those about reusing finished runs and the other saved records.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import experiments.main_runs as main_runs_mod
import experiments.select_checkpoints as select_mod
import training.train as train_mod
import tuning.tune as tune_mod
from experiments.main_runs import main as main_runs_cli
from experiments.main_runs import main_runs
from experiments.select_checkpoints import select_checkpoints
from training.parallel import run_jobs
from training.train import REPO_ROOT, check_saved_record, read_run_config
from tuning.tune import SEARCH_SPACE, Trial, choose, make_trials, summarize, tune

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}
TINY_RPPO = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


# --- trials ----------------------------------------------------------------------------------


@pytest.mark.parametrize("algo", sorted(SEARCH_SPACE))
def test_trials_are_the_default_plus_one_per_value(algo):
    trials = make_trials(algo)
    assert trials[0] == Trial("default", None, None, {})
    assert len(trials) == 1 + sum(len(v) for v in SEARCH_SPACE[algo].values()) == 8
    assert len({t.name for t in trials}) == len(trials)
    for t in trials[1:]:
        assert len(t.hparams) == 1  # exactly one factor changed


def test_policy_kwargs_factors_go_inside_policy_kwargs():
    by_name = {t.name: t for t in make_trials("ppo") + make_trials("recurrent_ppo")}
    assert by_name["net_arch-128x128"].hparams == {"policy_kwargs": {"net_arch": [128, 128]}}
    assert by_name["lstm_hidden_size-64"].hparams == {"policy_kwargs": {"lstm_hidden_size": 64}}
    assert by_name["learning_rate-0.0001"].hparams == {"learning_rate": 1e-4}


# --- choosing --------------------------------------------------------------------------------


def _fake(trial, seed, returns):
    return {"trial": trial, "seed": seed, "val_seeds": list(range(len(returns))), "returns": list(returns),
            "depleted": [False] * len(returns), "env_steps_per_second": 100.0, "wall_clock_seconds": 3600.0}


def _summary(lead, noise=0.1, n=200):
    rng = np.random.default_rng(0)
    base = rng.normal(8.0, 1.0, n)  # episode-to-episode variation, shared by every trial
    trials = [Trial("default", None, None, {}), Trial("x-1", "x", 1, {"x": 1})]
    results = [
        _fake("default", 0, base + rng.normal(0, noise, n)), _fake("default", 1, base + rng.normal(0, noise, n)),
        _fake("x-1", 0, base + lead + rng.normal(0, noise, n)), _fake("x-1", 1, base + lead + rng.normal(0, noise, n)),
    ]
    return summarize(trials, results)


def test_clear_winner_is_chosen():
    chosen, reason = choose(_summary(lead=0.5))
    assert chosen == "x-1" and "beats the default" in reason


def test_lead_within_two_se_keeps_the_default():
    summary = _summary(lead=0.005)
    row = summary.set_index("trial").loc["x-1"]
    assert 0 < row["diff_vs_default"] < 2 * row["diff_se"]
    chosen, reason = choose(summary)
    assert chosen == "default" and "within 2 SE" in reason


def test_worse_trial_keeps_the_default():
    assert choose(_summary(lead=-0.5))[0] == "default"


def test_paired_se_is_much_smaller_than_the_episode_spread():
    row = _summary(lead=0.1).set_index("trial").loc["x-1"]
    assert row["diff_se"] < row["return_se"] / 5  # pairing removes the shared episode variation


def test_summary_rejects_mismatched_validation_seeds():
    trials = [Trial("default", None, None, {}), Trial("x-1", "x", 1, {"x": 1})]
    bad = _fake("x-1", 0, [1.0, 2.0, 3.0])
    bad["val_seeds"] = [7, 8, 9]
    with pytest.raises(ValueError, match="different validation seeds"):
        summarize(trials, [_fake("default", 0, [1.0, 2.0, 3.0]), bad])


# --- end to end, tiny ------------------------------------------------------------------------


def _tiny_tune(tmp_path, algo="ppo", base=TINY_PPO, space=None, seeds=(5,), **changes):
    trials = make_trials(algo, space or {"learning_rate": [1e-3]})
    settings = dict(timesteps=128, train_seeds=seeds, val_seeds=range(10_100, 10_103), curve_episodes=2,
                    trials=trials, base_hparams=base, out_root=tmp_path / "runs", results_dir=tmp_path / "results",
                    checkpoint_freq=64, command="test")
    return tune(algo, **{**settings, **changes})


def _at_commit(monkeypatch, name):
    """Make every record say that the code is at this commit."""
    for module in (train_mod, tune_mod, main_runs_mod):
        monkeypatch.setattr(module, "_git_commit", lambda: {"commit": name, "branch": "main", "dirty": False})


def test_tiny_ppo_tuning_writes_every_output(tmp_path):
    record = _tiny_tune(tmp_path, seeds=(5, 6))
    res = tmp_path / "results"
    for name in ("trials.csv", "curves.csv", "summary.csv", "chosen.json", "hparams.json"):
        assert (res / f"ppo_{name}").is_file()
    assert record["n_trials"] == 2 and record["n_training_runs"] == 4
    assert record["search_space"] == {"learning_rate": [1e-3]}
    assert record["chosen_trial"] in ("default", "learning_rate-0.001")
    chosen_trial = next(t for t in make_trials("ppo", {"learning_rate": [1e-3]}) if t.name == record["chosen_trial"])
    assert json.loads((res / "ppo_hparams.json").read_text()) == chosen_trial.hparams
    assert record["val_seeds"].startswith("10100-10102")

    trials = pd.read_csv(res / "ppo_trials.csv")
    assert len(trials) == 4 and set(trials["seed"]) == {5, 6}
    curves = pd.read_csv(res / "ppo_curves.csv")
    assert {64, 128} <= set(curves["steps"])  # checkpoints at 64 and 128 steps, plus the final policy

    # The trial's own setting reached training, on top of the tiny base.
    cfg = read_run_config(tmp_path / "runs" / "ppo" / "learning_rate-0.001_seed5")
    assert cfg["hparams"]["learning_rate"] == 1e-3 and cfg["hparams"]["n_steps"] == 64


def test_rerun_reuses_finished_runs(tmp_path, monkeypatch):
    _tiny_tune(tmp_path)

    def no_training(*args, **kwargs):
        raise AssertionError("a finished run was trained again")

    monkeypatch.setattr(tune_mod, "train", no_training)
    _tiny_tune(tmp_path)  # every eval.json exists, so nothing trains


@pytest.fixture(scope="module")
def finished_tuning(tmp_path_factory):
    path = tmp_path_factory.mktemp("finished")
    _tiny_tune(path)
    return path


@pytest.mark.parametrize("select_only", [False, True])
@pytest.mark.parametrize("change,what", [
    ({"timesteps": 256}, "total_timesteps"),
    ({"base_hparams": {**TINY_PPO, "gamma": 0.9}}, "hparams"),
    ({"val_seeds": range(10_100, 10_105)}, "validation episodes"),
    ({"curve_episodes": 3}, "curve episodes"),
])
def test_a_score_made_with_other_settings_is_refused(finished_tuning, change, what, select_only):
    record = finished_tuning / "results" / "ppo_chosen.json"
    before = record.read_bytes()
    with pytest.raises(ValueError, match=f"differs in {what}"):
        _tiny_tune(finished_tuning, select_only=select_only, **change)
    assert record.read_bytes() == before


def test_other_settings_stop_the_tuner_before_it_trains_anything(tmp_path, monkeypatch):
    _tiny_tune(tmp_path, trials=make_trials("ppo", {}))  # only the default trial
    monkeypatch.setattr(tune_mod, "train", lambda *a, **k: pytest.fail("it trained before checking the finished run"))
    with pytest.raises(ValueError, match="total_timesteps"):
        _tiny_tune(tmp_path, timesteps=256)  # the default is finished, at 128 steps, and the other trial is missing


def test_a_reused_trial_keeps_the_commit_that_trained_it(tmp_path, monkeypatch):
    _at_commit(monkeypatch, "old")
    _tiny_tune(tmp_path, trials=make_trials("ppo", {}))
    _at_commit(monkeypatch, "new")
    record = _tiny_tune(tmp_path)
    trials = pd.read_csv(tmp_path / "results" / "ppo_trials.csv").set_index("trial")
    assert trials["commit"].to_dict() == {"default": "old", "learning_rate-0.001": "new"}
    assert record["git"]["commit"] == "new"  # the code that compared them


def test_interrupted_run_is_set_aside_not_deleted(tmp_path):
    partial = tmp_path / "runs" / "ppo" / "default_seed5"
    partial.mkdir(parents=True)
    (partial / "marker.txt").write_text("unfinished")
    _tiny_tune(tmp_path)
    kept = list((tmp_path / "runs" / "ppo").glob("default_seed5.incomplete-*"))
    assert len(kept) == 1 and (kept[0] / "marker.txt").read_text() == "unfinished"
    assert (partial / "eval.json").is_file()


def test_select_only_trains_nothing(tmp_path, monkeypatch):
    _tiny_tune(tmp_path)
    monkeypatch.setattr(tune_mod, "run_jobs", lambda *a, **k: pytest.fail("select_only ran jobs"))
    trials = make_trials("ppo", {"learning_rate": [1e-3]})
    record = tune("ppo", timesteps=128, train_seeds=(5,), val_seeds=range(10_100, 10_103), curve_episodes=2,
                  trials=trials, base_hparams=TINY_PPO, out_root=tmp_path / "runs",
                  results_dir=tmp_path / "results", checkpoint_freq=64, select_only=True)
    assert record["n_training_runs"] == 2


def test_tiny_recurrent_tuning_merges_policy_kwargs(tmp_path):
    base = {**TINY_RPPO, "policy_kwargs": {"n_lstm_layers": 1}}
    _tiny_tune(tmp_path, algo="recurrent_ppo", base=base, space={"lstm_hidden_size": [16]})
    cfg = read_run_config(tmp_path / "runs" / "recurrent_ppo" / "lstm_hidden_size-16_seed5")
    assert cfg["history_len"] == 1
    assert cfg["hparams"]["policy_kwargs"] == {"n_lstm_layers": 1, "lstm_hidden_size": 16}


def test_dry_run_lists_trials(capsys):
    assert tune_mod.main(["--algo", "recurrent_ppo", "--dry-run"]) == {}
    out = capsys.readouterr().out
    assert "lstm_hidden_size-64" in out and "8 trials x 1 seeds = 8 runs" in out
    assert tune_mod.main(["--algo", "ppo", "--dry-run"]) == {}
    assert "8 trials x 2 seeds = 16 runs" in capsys.readouterr().out


def test_budgets_per_algo():
    assert tune_mod.TRAIN_SEEDS == {"ppo": (1000, 1001), "recurrent_ppo": (1000,)}
    assert tune_mod.DEFAULT_TIMESTEPS == {"ppo": 1_000_000, "recurrent_ppo": 300_000}


def test_one_training_seed_still_gives_a_paired_se():
    trials = [Trial("default", None, None, {}), Trial("x-1", "x", 1, {"x": 1})]
    rng = np.random.default_rng(1)
    base = rng.normal(8.0, 1.0, 50)
    summary = summarize(trials, [_fake("default", 0, base), _fake("x-1", 0, base + 0.3 + rng.normal(0, 0.1, 50))])
    row = summary.set_index("trial").loc["x-1"]
    assert row["n_train_seeds"] == 1 and row["diff_se"] > 0
    assert choose(summary)[0] == "x-1"


# --- main runs -------------------------------------------------------------------------------


def test_main_runs_trains_each_seed_once(tmp_path):
    kwargs = dict(seeds=[0, 1], timesteps=64, workers=1, out_root=tmp_path / "runs",
                  results_dir=tmp_path / "results", checkpoint_freq=64)
    manifest = main_runs("ppo", TINY_PPO, hparams_source="tiny", **kwargs)
    assert [r["seed"] for r in manifest["runs"]] == [0, 1] and manifest["failed_seeds"] == []
    assert manifest["hparams"] == TINY_PPO and manifest["timesteps"] == 64
    saved = json.loads((tmp_path / "results" / "main_runs_ppo.json").read_text())
    assert saved["runs"][0]["run_dir"].endswith("seed0")
    mtime = (tmp_path / "runs" / "ppo" / "seed0" / "model.zip").stat().st_mtime
    main_runs("ppo", TINY_PPO, **kwargs)  # finished seeds are skipped
    assert (tmp_path / "runs" / "ppo" / "seed0" / "model.zip").stat().st_mtime == mtime


def test_a_reused_model_keeps_the_commit_that_trained_it(tmp_path, monkeypatch):
    kwargs = dict(timesteps=64, workers=1, out_root=tmp_path / "runs", results_dir=tmp_path / "results",
                  checkpoint_freq=64)
    _at_commit(monkeypatch, "old")
    main_runs("ppo", TINY_PPO, seeds=[0], **kwargs)
    _at_commit(monkeypatch, "new")
    manifest = main_runs("ppo", TINY_PPO, seeds=[0, 1], **kwargs)
    assert [r["git"]["commit"] for r in manifest["runs"]] == ["old", "new"]
    assert manifest["git"]["commit"] == "new"  # the code that the command ran


def test_a_run_saved_before_a_setting_existed_is_reused(tmp_path):
    kwargs = dict(seeds=[0], timesteps=64, workers=1, out_root=tmp_path / "runs", results_dir=tmp_path / "results",
                  checkpoint_freq=64)
    main_runs("ppo", TINY_PPO, **kwargs)
    path = tmp_path / "runs" / "ppo" / "seed0" / "run_config.json"
    config = json.loads(path.read_text())
    del config["env_config"]["growth_noise_sigma"]  # our main runs were saved before it existed
    path.write_text(json.dumps(config))
    main_runs("ppo", TINY_PPO, **kwargs)
    config["env_config"]["tau_max"] = 2.0  # a simulator that really was different
    path.write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match="differs in env_config"):
        main_runs("ppo", TINY_PPO, **kwargs)


def test_main_runs_cli_reads_the_hparams_file(tmp_path):
    hp = tmp_path / "hp.json"
    hp.write_text(json.dumps(TINY_RPPO))
    manifest = main_runs_cli(["--algo", "recurrent_ppo", "--hparams", str(hp), "--seeds", "3", "--timesteps", "32",
                              "--workers", "1", "--out-root", str(tmp_path / "runs"),
                              "--results-dir", str(tmp_path / "results")])
    assert manifest["hparams_source"] == str(hp) and manifest["seeds"] == [3]
    assert read_run_config(tmp_path / "runs" / "recurrent_ppo" / "seed3")["hparams"]["n_steps"] == 32


# --- parallel runner -------------------------------------------------------------------------


def test_run_jobs_in_parallel_processes_keeps_job_order():
    assert run_jobs(dict, [{"a": 1}, {"b": 2}, {"c": 3}], workers=2) == [{"a": 1}, {"b": 2}, {"c": 3}]


@pytest.mark.parametrize("workers", [1, 2])
def test_run_jobs_returns_failures_instead_of_raising(workers):
    seen = []
    results = run_jobs(int, [{"x": "not a keyword int accepts"}], workers=workers,
                       on_done=lambda job, r: seen.append(r))
    assert isinstance(results[0], TypeError) and isinstance(seen[0], TypeError)


# --- checkpoint selection --------------------------------------------------------------------


def test_pick_takes_the_best_and_breaks_ties_late():
    from experiments.select_checkpoints import pick
    rows = pd.DataFrame({"policy": ["a", "b", "c"], "steps": [1, 2, 3], "return_mean": [8.0, 8.5, 8.5]})
    assert pick(rows)["policy"] == "c"
    rows.loc[2, "return_mean"] = 1.0
    assert pick(rows)["policy"] == "b"


@pytest.mark.parametrize("algo,hp", [("ppo", TINY_PPO), ("recurrent_ppo", TINY_RPPO)])
def test_select_checkpoints_scores_every_policy(tmp_path, algo, hp):
    from experiments.select_checkpoints import FINAL, load_picks, select_checkpoints
    main_runs(algo, hp, seeds=[0, 1], timesteps=128, workers=1, out_root=tmp_path / "runs",
              results_dir=tmp_path / "results", checkpoint_freq=64)
    (tmp_path / "runs" / algo / "seed1.incomplete-20261129-000000").mkdir()  # must be skipped
    record = select_checkpoints(algo, runs_root=tmp_path / "runs", results_dir=tmp_path / "results",
                                val_seeds=range(10_100, 10_103), workers=1)
    table = pd.read_csv(tmp_path / "results" / f"checkpoints_{algo}.csv")
    assert set(table["policy"]) == {"model_64_steps", "model_128_steps", FINAL}
    assert len(table) == 6 and record["n_policies_scored"] == 6
    for p in record["picks"]:
        rows = table[table["seed"] == p["seed"]]
        assert p["return_mean"] == rows["return_mean"].max()
        assert p["final_return_mean"] == rows.loc[rows["policy"] == FINAL, "return_mean"].item()
    picks = load_picks(algo, tmp_path / "results")
    assert set(picks) == {0, 1}
    assert all(v is None or v.startswith("model_") for v in picks.values())


def test_main_runs_checks_configuration_and_legacy_checkpoints(tmp_path):
    args = dict(seeds=[0], timesteps=128, workers=1, out_root=tmp_path / "runs",
                results_dir=tmp_path / "results", checkpoint_freq=64)
    main_runs("ppo", TINY_PPO, **args)
    run_dir = tmp_path / "runs" / "ppo" / "seed0"
    config_path = run_dir / "run_config.json"
    config = json.loads(config_path.read_text())
    del config["checkpoint_freq"]
    config_path.write_text(json.dumps(config))
    main_runs("ppo", TINY_PPO, **args)
    before = (tmp_path / "results" / "main_runs_ppo.json").read_bytes()
    with pytest.raises(RuntimeError, match="checkpoint files"):
        main_runs("ppo", TINY_PPO, **{**args, "checkpoint_freq": 32})
    assert (tmp_path / "results" / "main_runs_ppo.json").read_bytes() == before
    args["results_dir"] = tmp_path / "other_results"  # so that only the finished run is in the way
    with pytest.raises(RuntimeError, match="total_timesteps"):
        main_runs("ppo", TINY_PPO, **{**args, "timesteps": 64})
    # That failed attempt left a record with no finished runs, which may be replaced.
    assert json.loads((args["results_dir"] / "main_runs_ppo.json").read_text())["runs"] == []
    with pytest.raises(RuntimeError, match="hparams"):
        main_runs("ppo", {**TINY_PPO, "gamma": 0.9}, **args)


def _save_as_before_dec_2(run_dir):
    """eval.json without its curve's episodes and its commit, as our real tuning runs were saved."""
    saved = json.loads((run_dir / "eval.json").read_text())
    del saved["curve_seeds"], saved["git"]
    (run_dir / "eval.json").write_text(json.dumps(saved))


def test_an_older_tuning_run_is_reused_as_it_was_saved(tmp_path, monkeypatch):
    _tiny_tune(tmp_path)
    before = (tmp_path / "results" / "ppo_curves.csv").read_bytes()
    for run_dir in (tmp_path / "runs" / "ppo").iterdir():
        _save_as_before_dec_2(run_dir)
        for checkpoint in (run_dir / "checkpoints").iterdir():
            checkpoint.unlink()  # the saved curve must not depend on them
    monkeypatch.setattr(tune_mod, "run_episode", lambda *a, **k: pytest.fail("a finished run was played again"))
    _tiny_tune(tmp_path, select_only=True)
    assert (tmp_path / "results" / "ppo_curves.csv").read_bytes() == before


def test_an_older_tuning_run_with_another_curve_is_refused(tmp_path):
    _tiny_tune(tmp_path)  # two curve episodes
    for run_dir in (tmp_path / "runs" / "ppo").iterdir():
        _save_as_before_dec_2(run_dir)
    with pytest.raises(ValueError, match="curve episodes"):
        _tiny_tune(tmp_path, curve_episodes=1, select_only=True)


def test_empty_selection_preserves_previous_outputs(tmp_path):
    _tiny_tune(tmp_path)
    results = tmp_path / "results"
    before = {p.name: p.read_bytes() for p in results.iterdir()}
    with pytest.raises(ValueError, match="default trial has no results"):
        _tiny_tune(tmp_path, out_root=tmp_path / "empty", select_only=True)
    assert before == {p.name: p.read_bytes() for p in results.iterdir()}


def test_partial_selection_records_completed_seeds_and_preserves_existing_results(tmp_path):
    _tiny_tune(tmp_path, trials=make_trials("ppo", {}))  # one trial and one seed, of two each
    output = tmp_path / "partial"
    record = _tiny_tune(tmp_path, train_seeds=[5, 6], results_dir=output, select_only=True)
    assert record["requested_train_seeds"] == [5, 6]
    assert record["train_seeds"] == [5]
    assert record["completed_seeds_by_trial"] == {"default": [5]}
    assert record["n_requested_trials"] == 2 and record["n_trials"] == 1
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(ValueError, match="3 of 4 runs are missing"):
        _tiny_tune(tmp_path, train_seeds=[5, 6], results_dir=output, select_only=True)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}


@pytest.mark.parametrize("subset, legacy, select_only", [
    ("trials", True, True),
    ("seeds", False, False),
])
def test_smaller_search_cannot_replace_a_larger_choice(tmp_path, subset, legacy, select_only):
    _tiny_tune(tmp_path, seeds=(5, 6))
    results = tmp_path / "results"
    if legacy:
        path = results / "ppo_chosen.json"
        choice = json.loads(path.read_text())
        del choice["completed_seeds_by_trial"]  # the original published record uses train_seeds
        path.write_text(json.dumps(choice))

    before = {p.name: p.read_bytes() for p in results.iterdir()}
    request = {"seeds": (5, 6), "trials": make_trials("ppo", {})} if subset == "trials" else {"seeds": (5,)}
    with pytest.raises(ValueError, match="leaves out 2 of its 4 runs"):
        _tiny_tune(tmp_path, select_only=select_only, **request)
    assert before == {p.name: p.read_bytes() for p in results.iterdir()}

    choice = _tiny_tune(tmp_path, results_dir=tmp_path / "subset", select_only=True, **request)
    assert choice["n_training_runs"] == 2


def test_final_wins_tie_at_same_recorded_step():
    from experiments.select_checkpoints import pick
    rows = pd.DataFrame({"policy": ["model_128_steps", "final"], "steps": [128, 128], "return_mean": [8.5, 8.5]})
    assert pick(rows)["policy"] == "final"


# --- saved records ---------------------------------------------------------------------------


def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_a_record_may_be_replaced_by_the_same_runs_or_more(tmp_path):
    path = tmp_path / "record.json"
    settings = {"timesteps": 64, "hparams": {"net_arch": (8, 8)}}
    check_saved_record(path, settings, [0], lambda saved: saved["runs"])  # nothing is saved yet
    path.write_text(json.dumps({**settings, "runs": [0, 1]}))  # JSON has no tuples, so it saves a list
    check_saved_record(path, settings, [0, 1], lambda saved: saved["runs"])
    check_saved_record(path, settings, [2, 1, 0], lambda saved: saved["runs"])
    with pytest.raises(ValueError, match="leaves out 1 of its 2 runs"):
        check_saved_record(path, settings, [1, 2], lambda saved: saved["runs"])


def test_a_search_with_other_settings_cannot_replace_a_saved_one(tmp_path, monkeypatch):
    """As in a fresh clone, which has the saved results but not the runs behind them."""
    _tiny_tune(tmp_path)
    before = _files(tmp_path / "results")
    monkeypatch.setattr(tune_mod, "run_jobs", lambda *args, **kwargs: pytest.fail("it started to train"))
    for change, why in (({"timesteps": 64}, "timesteps 128, not 64"), ({"curve_episodes": 1}, "curve_episodes 2, not 1"),
                        ({"val_seeds": range(10_100, 10_102)}, r"val_seeds .*\(3 episodes, .*, not .*\(2 episodes"),
                        ({"base_hparams": {**TINY_PPO, "gamma": 0.9}}, "base_hparams")):
        with pytest.raises(ValueError, match=why):
            _tiny_tune(tmp_path, out_root=tmp_path / "no_runs", **change)
    assert _files(tmp_path / "results") == before


def test_other_main_runs_cannot_replace_the_saved_record(tmp_path, monkeypatch):
    args = dict(seeds=[0, 1], timesteps=64, workers=1, results_dir=tmp_path / "results", checkpoint_freq=64)
    main_runs("ppo", TINY_PPO, out_root=tmp_path / "runs", **args)
    before = _files(tmp_path / "results")
    monkeypatch.setattr(main_runs_mod, "run_jobs", lambda *args, **kwargs: pytest.fail("it started to train"))
    for hparams, change, why in ((TINY_PPO, {"seeds": [0]}, "leaves out 1 of its 2 runs"),
                                 (TINY_PPO, {"timesteps": 128}, "timesteps 64, not 128"),
                                 ({**TINY_PPO, "gamma": 0.9}, {}, "hparams {.*}, not {.*'gamma': 0.9}")):
        with pytest.raises(ValueError, match=why):
            main_runs("ppo", hparams, out_root=tmp_path / "no_runs", **{**args, **change})
    assert _files(tmp_path / "results") == before


def test_another_checkpoint_selection_cannot_replace_the_saved_one(tmp_path, monkeypatch):
    main_runs("ppo", TINY_PPO, seeds=[0, 1], timesteps=64, workers=1, out_root=tmp_path / "runs",
              results_dir=tmp_path / "results", checkpoint_freq=64)
    args = dict(runs_root=tmp_path / "runs", results_dir=tmp_path / "results", workers=1)
    select_checkpoints("ppo", val_seeds=range(10_100, 10_102), **args)
    before = _files(tmp_path / "results")
    monkeypatch.setattr(select_mod, "run_jobs", lambda *args, **kwargs: pytest.fail("it started to score"))
    with pytest.raises(ValueError, match=r"val_seeds .*\(2 episodes\), not .*\(3 episodes\)"):
        select_checkpoints("ppo", val_seeds=range(10_100, 10_103), **args)
    run_dir = tmp_path / "runs" / "ppo" / "seed1"
    for file, left_out in ((run_dir / "checkpoints" / "model_64_steps.zip", 1), (run_dir / "model.zip", 2)):
        file.unlink()  # without model.zip, the run isn't finished, so both of its policies are left out
        with pytest.raises(ValueError, match=f"leaves out {left_out} of its 4 policies"):
            select_checkpoints("ppo", val_seeds=range(10_100, 10_102), **args)
    assert _files(tmp_path / "results") == before


@pytest.mark.parametrize("algo", ["ppo", "recurrent_ppo"])
def test_the_readmes_commands_may_replace_our_saved_records(algo, tmp_path, monkeypatch):
    """The records in the repository are older than the checks, and must still pass them."""
    class Started(Exception):
        pass

    def start(*args, **kwargs):
        raise Started

    for module in (tune_mod, main_runs_mod, select_mod):
        monkeypatch.setattr(module, "run_jobs", start)
    for seed in range(5):  # what select_checkpoints looks for: each seed's finished run and its ten checkpoints
        run_dir = tmp_path / algo / f"seed{seed}"
        (run_dir / "checkpoints").mkdir(parents=True)
        for file in ("model.zip", *(f"checkpoints/model_{n}00000_steps.zip" for n in range(1, 11))):
            (run_dir / file).touch()
        (run_dir / "timing.json").write_text('{"env_steps": 1000000}')
    hparams = REPO_ROOT / "tuning" / "results" / f"{algo}_hparams.json"
    for command in (lambda: tune_mod.main(["--algo", algo, "--out-root", str(tmp_path / "no_runs")]),
                    lambda: main_runs_cli(["--algo", algo, "--hparams", str(hparams), "--out-root", str(tmp_path)]),
                    lambda: select_mod.main(["--algo", algo, "--runs-root", str(tmp_path)])):
        with pytest.raises(Started):
            command()
