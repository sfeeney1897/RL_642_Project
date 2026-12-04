# Learning to Govern Self-Interested Agents

CSCE 642 course project, Fall 2026, by Sean Feeney and Ahad Hussain.

Can a reinforcement-learning governor manage a shared resource for self-interested agents, even when they're far more aggressive than it usually saw in training? We test this in a simulated fishery that we built. Eight harvesters with different, hidden demands share a stock of fish that regrows. The governor's only tool is a charge on each unit of catch, and it sees only the stock and the recent catches and charges.

We trained two governors: PPO with a five-step history, and RecurrentPPO, which learns its own memory. Then we tested the frozen policies in nine scenarios, against four baselines and an informed reference that knows every harvester.

| On 500 held-out episodes | RecurrentPPO | PPO | Tuned stock rule | Informed reference |
|---|---:|---:|---:|---:|
| Mean return, training mix (25% aggressive harvesters) | 8.76 | 8.74 | 8.70 | 8.82 |
| Mean return, all-aggressive fleets | 6.81 | 1.06 | 6.41 | 7.64 |
| Episodes with a depleted stock, all-aggressive fleets | 0.6% | 17.4% | 0% | 0% |

Returns are discounted (γ = 0.99), and higher is better. With no charge at all, the stock collapses and the return is about −84. The learned governors are each training seed's best checkpoint on separate validation episodes. That choice matters: RecurrentPPO's final policies deplete the stock in 54.2% of the all-aggressive episodes.

The report, in `report/`, has the method, all the results, and how every parameter was chosen. The five-minute video summary is at https://youtu.be/UGIPJYOC1Xg.

## Setup

You need Python 3.12 and about 1.5 GB of disk space, on Windows, Linux, or a Mac with Apple silicon and macOS 14 or later. (The PyTorch version we pin has no build for Intel Macs.) Everything runs on a CPU. Run every command in this file from the repository's root folder.

macOS or Linux:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, run this before the last command. Otherwise pip also downloads several gigabytes of GPU libraries, which we don't use:

```
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Windows (PowerShell):

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To check the installation, run the tests. All 338 should pass, in under a minute:

```
python -m pytest
```

## See it work in three minutes

```
python quickstart.py
```

This trains a small PPO governor (300,000 steps, one seed). Then it runs that governor, the four baselines and the informed reference on the same 50 held-out episodes in two scenarios. On our laptop it prints:

```
scenario: training
  controller   mean return  depleted
  ppo                 8.77        0%
  no_charge         -83.95      100%
  constant           -1.60        2%
  stock_rule          8.87        0%
  adaptive            8.34        0%
  informed            8.93        0%

scenario: aggressive_only
  controller   mean return  depleted
  ppo                 1.01       26%
  no_charge         -85.33      100%
  constant          -58.92       76%
  stock_rule          6.41        0%
  adaptive           -4.35       28%
  informed            7.62        0%
```

PPO matches the tuned stock rule on the training mix. When every harvester is aggressive, PPO falls far behind the rule and depletes the stock in a quarter of the episodes. The report asks whether memory fixes that. Your numbers may differ slightly, because floating-point results vary between machines.

You can pass other scenarios, for example `python quickstart.py --scenarios recruitment_shocks aggressive_entry`:

| Scenario | What differs from training |
|---|---|
| `training` | nothing: each harvester is aggressive with probability 25% |
| `mixed_50`, `aggressive_heavy`, `aggressive_only` | 50%, 75% or 100% aggressive harvesters |
| `healthy_start`, `depleted_start` | the stock starts at 80–100%, or at 10–20%, of capacity (training: 20–100%) |
| `noise` | random noise in what each harvester asks for |
| `recruitment_shocks` | random shocks to how much the stock regrows |
| `aggressive_entry` | at step 100, each harvester leaves with probability 50%, and every newcomer is aggressive |

The environment also works on its own:

```python
import gymnasium as gym
import fishery  # registers Fishery-v0

env = gym.make("Fishery-v0")
obs, info = env.reset(seed=0)  # the stock, then the last 5 catches and the last 5 charges
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())  # an action in [-1, 1] sets the charge
```

## What's where

| Path | What it holds |
|---|---|
| `fishery/` | The simulator: the Gymnasium environment (`env.py`), its physics (`dynamics.py`), the harvester populations, the nine scenarios, and the baselines and informed reference (`controllers.py`) |
| `training/`, `tuning/` | Training PPO and RecurrentPPO, and the search for their hyperparameters |
| `evaluation/` | Runs any controller on chosen episodes and computes the metrics |
| `experiments/` | The main training runs, the choice of checkpoints, the held-out evaluation, the statistics, and the results figures |
| `models/` | The ten trained governors in the report: for each training seed of PPO and RecurrentPPO, the checkpoint we chose and the final policy |
| `pilots/` | The pilot runs that set the simulator's parameters and tuned the baselines |
| `*/results/` | What those scripts wrote, including the numbers behind the report's tables and figures |
| `tests/` | The automated tests |
| `docs/design/` | Design notes: the environment, the pilot runs, and the baselines and scenarios |
| `report/` | The report (`main.tex`), its figures and tables, and our proposal with the literature survey (`lit_survey.tex`) |
| `video/` | The video's script and slides, and the finished video (`final.mp4`, also on YouTube) |
| `TASKS.md` | Who did what |

## Reproduce the results

The result files are in the repository, so you can rerun any step in the first table on its own. Each script's docstring describes it, and most scripts list their options with `--help`.

**The simulator's parameters and the baselines.** The times are for an 8-core Apple M1 laptop. On December 2, we reran all of these commands on it in a plain copy of the repository, and every result came out the same. On other hardware, the last digits can differ.

| Command | Time | What it writes |
|---|---|---|
| `python -m pilots.run_pilots --episodes 200` | 3 min | The sweep that set the simulator's parameters: `chosen.json`, `criteria.csv`, `sweep.csv` |
| `python -m pilots.gap_tails --episodes 400` | 15 s | Why we kept the growth rate: `gap_tails.json` |
| `python -m pilots.change_effect --episodes 200` | 1 min | Whether fleet changes matter: `change_effect.json` |
| `python -m pilots.tune_baselines --episodes 200` | 5 min | The baselines' grid searches: `baselines.json` |
| `python -m pilots.scenario_check --episodes 200` | 1 min | Whether the stock can recover in every scenario: `scenarios.json` |
| `python -m pilots.ppo_check --timesteps 300000 --seeds 0 1` | 4 min | Whether PPO learns at all: `ppo_check.json` |
| `python -m pilots.figures` | 5 s | `report/figures/episode.pdf`, and the tables `parameters`, `baselines` and `change_effect` in `report/tables/` |

**The governors.** The times are for a 12-core Windows PC, with several runs in parallel.

| Command | Time | What it writes |
|---|---|---|
| `python -m tuning.tune --algo ppo` | 16 runs of 17 min | PPO's hyperparameter search: `tuning/results/ppo_*` |
| `python -m tuning.tune --algo recurrent_ppo --workers 8` | 2.6 h | RecurrentPPO's search: `tuning/results/recurrent_ppo_*` |
| `python -m experiments.main_runs --algo ppo --hparams tuning/results/ppo_hparams.json` | 23 min | Five trained PPO governors, in `runs/main/ppo/` |
| `python -m experiments.main_runs --algo recurrent_ppo --hparams tuning/results/recurrent_ppo_hparams.json` | 5.7 h | Five trained RecurrentPPO governors, in `runs/main/recurrent_ppo/` |
| `python -m experiments.select_checkpoints --algo ppo`, then the same with `--algo recurrent_ppo` | a few min each | Each seed's best checkpoint on validation episodes: `checkpoints_*` |
| `python -m experiments.evaluate` | 35 min | Every controller on the 500 held-out episodes of every scenario: `eval_h200*` |
| `python -m experiments.stats` | 2 min | Means, paired differences and 95% intervals: `stats_h200.csv`. Each training seed's mean: `seed_means_h200.csv` |
| `python -m experiments.figures` | 5 s | The results figures and tables, in `report/figures/` and `report/tables/` |

For the 400-step evaluation in the report's appendix, add `--max-steps 400` to the last three commands.

**Without retraining.** `models/` holds the ten governors that the report evaluates. For each training seed it has the checkpoint that we chose (in `checkpoints/`), the final policy (`model.zip`) and the run's settings, laid out like `runs/main/`. So the held-out evaluation, and everything after it, runs without the hours of training:

```
python -m experiments.evaluate --runs-root models --results-dir runs/eval_models --checkpoints-dir experiments/results
python -m experiments.stats --results-dir runs/eval_models
```

This writes to its own folder, so it can't replace our results. On December 4, we ran both commands in a plain copy of the repository on an 8-core Apple M1 laptop. The first took 26 minutes with `--workers 7`, and the second under a minute. Our own results are from a Windows PC. Every mean return and every interval came within 0.00001 of them, and every depletion rate was the same. To look at one governor, `training.train.load_run("models/recurrent_ppo/seed0", "model_500000_steps")` loads it and `make_env_for_run` builds its environment. `checkpoints_*.json` names each seed's chosen checkpoint.

The other training outputs (`runs/`: every checkpoint and the TensorBoard logs) and the per-episode results (`eval_*_episodes.csv.gz`) are too large for the repository. So `select_checkpoints` needs `main_runs` first, and `stats` needs `evaluate` first. `python -m experiments.figures` works straight away from the saved statistics.

To try other settings, give your runs their own folders, so that they don't replace our results:

- **`tune` and `main_runs`:** `--out-root` for the runs and `--results-dir` for the results.
- **`select_checkpoints` and `evaluate`:** the same two folders, as `--runs-root` and `--results-dir`. To evaluate the governors in `runs/main/` on other episodes or scenarios, give `evaluate` only its own `--results-dir`, with `--checkpoints-dir experiments/results`.
- **`stats` and `figures`:** the same `--results-dir`. `figures` always writes to `report/`, so run it again without options to get our figures back.
- **The pilot commands:** `--out`.

The first four commands stop before they replace our results with ones that have other settings or fewer runs. The others don't check.

We corrected how the intervals of a governor's selected policy minus its final one are computed after our last full run, and filled them in on December 3 by rerunning `experiments.stats` from the per-episode results. That changed no other number. The same rerun added one comparison, RecurrentPPO's final policies minus PPO's, which the results section quotes. It uses its own random stream, so the earlier intervals stayed exactly as they were.

Each kind of run has its own episode seeds, so no controller is tested on an episode that it was tuned on:

| Episode seeds | Used for |
|---|---|
| 0–10,099 | Pilot runs |
| 10,100–10,299 | Validation: tuning the baselines and the governors, and choosing checkpoints |
| 10,300–10,499 | Previewing the scenarios |
| 100,000–100,499 | The held-out evaluation in the report |

## Build the report

With [Tectonic](https://tectonic-typesetting.github.io/):

```
cd report
mkdir -p build
tectonic --outdir build main.tex
```

With TeX Live or MiKTeX, use `latexmk -pdf -outdir=build main.tex` instead. The PDF is `report/build/main.pdf`.

## AI assistance

We used two AI coding assistants, as [the course's AI policy](https://people.engr.tamu.edu/guni/csce642/policies.html) allows: Claude Code (Anthropic, model Claude Opus 5.5) on both tracks from the start, and OpenAI Codex for reviews, fixes and drafts on December 2.

- **Simulator code.** Claude Code scaffolded the environment, the informed reference and their tests. Ahad then wrote the functions that make them work, with tests for them: the harvesters' requests, the catch and its allocation, the regrowth and the reward; the population sampler; the environment's step and observation history; the fleet-change schedule; and the informed reference's methods. From November 25, Claude Code wrote the pilot, baseline, tuning and scenario code.
- **Learning code.** Claude Code wrote the training, tuning, evaluation, statistics and figure code at Sean's direction, from November 24 to 29. Sean decided what to run, including cutting RecurrentPPO's tuning trials to one seed and 300,000 steps. Choosing each seed's policy by its validation return was Claude Code's suggestion after the main runs, and Sean accepted it. On December 3, it also copied the ten evaluated governors into `models/` and checked that they give the same results, filled in the statistics' missing intervals, and corrected four sentences in the results that said more than the data.
- **Writing.** Claude Code drafted the design notes, this README and most of the report. Codex drafted the report's sections on the governors, the experimental setup, the RL hyperparameters, the results and the 400-step evaluation, and Claude Code corrected and completed them. The report's AI-use section lists who drafted what.
- **Video.** Claude Code drafted the script and built the slides. It rewrote both on December 3, after Codex's review. Ahad recorded the first part in their own words, and Claude Code then matched the script to it. Claude Code also edited Ahad's part: it transcribed the recordings with the Whisper speech-recognition model to find the cuts, took out mistakes and long pauses, removed the background noise with macOS's voice isolation, and laid the sound over the slides. Sean recorded the second part, and on December 3 Claude Code assembled the finished video with FFmpeg: it cut four sentences from the first part, trimmed the silences at the ends of Sean's clips, matched their loudness to Ahad's, laid them over their slides and joined the two parts. Sean is responsible for the finished video. The voices are our own, not generated.
- **Review.** On December 2, at Ahad's request, Codex reviewed the code, the report, the video's script and the slides in four rounds. It corrected the statistics that compare a governor's selected and final policies. It found that the training, tuning and evaluation scripts could reuse results made with other settings, or replace saved results with ones from other settings or fewer runs. It also found that the simulator and the quick start accepted some invalid inputs. It fixed most of this itself, with tests. For the report, it found a source, a table that cut off half steps, and statements that were wrong or too strong. Claude Code checked every point and every change, and corrected what was still wrong. On December 4, Claude Code made a last check for Ahad: it reran the 200-step evaluation from the saved policies on Ahad's laptop, redrew every figure and table from our result files, and checked the newest numbers, the references and the links.

We reviewed and tested all of it. Each module's docstring says what Claude Code and Codex wrote.

## Libraries

We use [Gymnasium](https://gymnasium.farama.org/), [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (PPO) and [sb3-contrib](https://sb3-contrib.readthedocs.io/) (RecurrentPPO), with PyTorch, NumPy, pandas and Matplotlib. All are unmodified, and `requirements.txt` pins their versions. `training/train.py` follows the usage shown in Stable-Baselines3's documentation. We copied no code from other sources.
