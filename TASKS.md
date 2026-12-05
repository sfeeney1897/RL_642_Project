# Task Split

Who owns what for the learned fishery governor project, from Tue Nov 17 to the final submission on **Fri Dec 4, 2026 at 11:59pm**.

The work is split into two tracks of about the same size. **Ahad** builds the simulator and the controllers the learned governor is compared against. **Sean** builds the training and evaluation pipeline that produces the results. The kickoff, code reviews, results review and shared report sections are done together.

Mark a task done by changing `[ ]` to `[x]` and pushing. If you swap tasks or tracks, update this file so it stays the source of truth.

## At a glance

| Area | Ahad: simulator and controllers | Sean: learning and evaluation |
|---|---|---|
| Code | Simulator, validation tests, baselines, informed reference, evaluation scenarios | PPO and RecurrentPPO training, hyperparameters, evaluation harness, metrics, statistics, figures |
| Report | Introduction, related work, problem formulation, baselines, environment parameter choices | Methods, experimental setup, results, RL hyperparameter choices |
| Also owns | README and final report PDF (from Dec 1) | Main training runs, the finished video and its unlisted upload |
| Video | Part 1 of `video/script.md`: the problem, the charge, how a governor learns, the two benchmarks (3:34, recorded) | Part 2: the two governors, their training, the results, the takeaways (about 1:50) |

**From Tue Dec 1 (Ahad's call):** Claude Code drafts all of Ahad's remaining writing: the simulator track's report sections, first drafts of the shared sections (abstract, discussion, conclusion), the README and the video slides. It also builds and checks the final PDF. Ahad reads the drafts, to be able to explain them, records Part 1 of the video, and submits. Sean's sections stay with Sean, and so does the finished video. Claude Code edited Part 1 of it.

## Ahad: simulator and controllers

This track is the critical path: the real experiments can't start until the simulator works.

**Code**

- [x] **Sat Nov 21** · **Fishery environment.** Stock dynamics, proportional catch allocation, the welfare reward, the 5-step history observation and the one-step version for RecurrentPPO, 200-step truncation, optional demand noise. It is the `fishery/` package, registered as `Fishery-v0`; `docs/design/fishery-env.md` has the interface Sean builds against.
- [x] **Sat Nov 21** · **Harvester populations.** The training mixture, shifted mixtures for the zero-shot tests, and a hook to swap harvesters mid-episode for the stretch goal. Done so far: `TRAINING`, the first shift (`AGGRESSIVE_HEAVY`) and the `replace_harvesters` hook. The other shifted mixtures come with the evaluation scenarios.
- [x] **Sat Nov 21** · **Validation tests.** Gymnasium and SB3 env checkers, stock bounds, catch bookkeeping, depletion with no charge, recovery under a feasible charge, peak growth of rK/4 at K/2. They live in `tests/` and run with `.venv/bin/python -m pytest`. Depletion and recovery are checked on a fixed stand-in population, so the pilot runs check the random training mix.
- [x] **Sun Nov 22** · **Fleet change.** At most one unannounced fleet change per episode: some harvesters leave mid-episode and newcomers replace them. Training used it from Nov 22. The pilots (Nov 25) then showed that random turnover had no effect on controllers that read the stock, so training uses a fixed fleet again. The change now drives the aggressive-entry evaluation scenario. Design: `docs/design/fleet-changes-and-pilots.md`.
- [x] **Sun Nov 22** · **Pilot runs.** Pick τ_max, K, r, c, λ, σ and the harvester (a, b) ranges, logging how each value was chosen. Check that the training mix depletes with no charge and recovers under a feasible charge across many episodes, and rerun `tests/test_scenarios.py` after each change. Done Wed Nov 25:
  - `python -m pilots.run_pilots` ran 17 configurations (16 distinct) at 200 episodes each and chose τ_max = 3. The other values stayed; σ = 0.02 is for the noise scenario only. Fleet changes are off in training: Claude's call, recorded as an override, with evidence in `pilots/results/change_effect.json`.
  - `pilots/results/chosen.json` has the search space, the trial count and the reason for each value, and the `FisheryConfig` defaults are now those values.
  - `pilots/results/ppo_check.json` is the PPO learnability check. PPO with default settings, trained on the fixed fleet, scores 8.74 and 8.81 on held-out seeds at 300,000 steps, against 8.89 for the informed reference and −1.55 for the best constant.
- [x] **Mon Nov 30** (moved from Tue Nov 24; Ahad is away Nov 27–29) · **Baselines.** No charge, constant charge, stock-dependent rule and adaptive feedback rule, each tuned on validation episodes with the search logged. Built and tuned on Nov 25 on the branch `ahad-baselines`: `make_baselines(env)` in `fishery/controllers.py`, tuned by `pilots/tune_baselines.py`, with results in `pilots/results/baselines.json`. The stock rule scores 8.65 against the informed reference's 8.76 on validation seeds. It reached `main` through Sean's PR #4 on Mon Nov 30.
- [x] **Sun Nov 22** (moved up from Tue Nov 24) · **Informed escapement reference** that knows every harvester's parameters. Done: `InformedEscapement` in `fishery/controllers.py`, with a frozen variant that keeps the fleet from the start of the episode. Also added on Nov 25: `FleetBlindEscapement`, the same rule assuming the training mix's average fleet, which reads only the stock.
- [x] **Mon Nov 30** (moved from Sun Nov 29) · **Evaluation scenarios.** Shifted populations, healthy and depleted starting stock, noisy responses (σ = 0.02), and aggressive entry. In the aggressive-entry scenario, at step 100 each harvester leaves with probability 0.5, and every newcomer is aggressive (`change_population`). Built on Nov 25 on `ahad-baselines`: `fishery/scenarios.py` (`make_env(name)`, 9 scenarios, including `recruitment_shocks`, which adds Reed-style random regrowth to test realism). The feasibility check found recovery feasible in all of them (`pilots/results/scenarios.json`). It reached `main` through Sean's PR #4 on Mon Nov 30.
- [ ] *If time allows:* the DP reference, and sensitivity sweeps over ε, r, S₀, c, λ, S_crit and the linear-benefit variant.

**Report sections** (draft by Wed Dec 2). The report is `report/main.tex`, with one file per section in `report/sections/` (set up Tue Dec 1). The top of each file says what goes in it, and the survey's text is already in the sections it covered.

- [x] Introduction and motivation (`intro.tex`). Claude Code drafted it on Dec 1, and added the sources on changing fleets on Dec 2.
- [x] Related work, condensed from the literature survey (`related_work.tex`). Claude Code did it on Dec 2. It runs about two and a half pages, and it ties our method to the course readings (Sutton and Barto, TRPO, PPO, SAC).
- [x] Problem formulation, updated with the final parameter values (`formulation.tex`). Claude Code drafted it on Dec 1 at Ahad's request, and Ahad reviews it.
- [x] Baselines and the informed reference (`baselines.tex`). Claude Code drafted it on Dec 1.
- [x] How the environment and baseline parameters were chosen (`params_env.tex`). Claude Code drafted it on Dec 1.

**Deliverables**

- [x] **Wed Dec 2** · **README.** Setup, tests, a three-minute quick start (`python quickstart.py`), and how to reproduce each result, with run times. Claude Code wrote it. It ran the setup, the tests, the quick start, and every pilot and figure command in a plain copy of the repository, as a grader with the zip would, and the pilot results came out the same. It did not rerun the governors' tuning, training or evaluation, which take hours.
- [x] **Thu Dec 3** · **Video, Part 1.** Recorded in Ahad's own words. Claude Code edited it and matched `video/script.md` and `video/slides.pdf` to it. The result was `video/part1.mp4` (3:34). `video/script.md` lists the sentences that can go from it, so that the video stays under 5 minutes. Once it was joined into `video/final.mp4`, Sean removed it from the repository on Dec 3; git history still has it.
- [x] **Fri Dec 4** (moved from Thu Dec 3, and from Sean on Tue Dec 1) · **Final PDF.** Put the video and GitHub links at the top, compile, check every citation and reference, and zip the repo (it stays private; Claude's call, Dec 1). Changed Dec 4 (Sean's call): the repository goes public, so the report links to it and there is no zip. Claude Code assembles and checks it, and Ahad uploads it. Done Dec 4: Claude Code built it, checked its links, references, spelling and newest numbers, and reran the 200-step evaluation from `models/` on Ahad's Mac, with the same results.

## Sean: learning and evaluation

Starts on a stand-in environment (Gymnasium's `Pendulum-v1` has the same continuous action and 200-step limit), so nothing waits on the simulator. Switches to the real one when it lands on Nov 21.

**Code**

- [x] **Wed Nov 18** · **Setup.** Python 3.12 environment from `requirements.txt` (commands in `CLAUDE.md`). Done Tue Nov 24, as the conda env `fishery`; all pinned versions installed and every test passes.
- [x] **Sun Nov 22** · **Training scripts.** PPO on the 5-step history and RecurrentPPO on one-step observations, sharing configs, seeds, TensorBoard logs, checkpoints and wall-clock timing. Done Tue Nov 24: `training/train.py` (usage in `CLAUDE.md`), with tests in `tests/test_train.py`.
- [x] **Tue Nov 24** · **RL hyperparameters,** chosen and logged. RecurrentPPO gets its own tuning pass instead of reusing PPO's settings. Done Sat Nov 28 with `python -m tuning.tune` (8 trials per algorithm, scored on validation seeds 10,100–10,299; results in `tuning/results/`). PPO: 2 seeds at 1M steps each, and SB3's defaults won (8.70). RecurrentPPO: cut to 1 seed at 300k steps to fit the compute (Sean's call), and a learning rate of 1e-4 won (8.59 against the default's 6.12).
- [x] **Tue Nov 24** · **Evaluation harness.** Runs any controller (learned, baseline or reference) on held-out episodes, carrying the LSTM state for RecurrentPPO. Done: `evaluation/harness.py`. Any controller with SB3's `predict(obs, state, episode_start)` works, and held-out seeds start at 100,000.
- [x] **Tue Nov 24** · **Metrics, with unit tests.** Discounted return, depletion rate, intervention cost, recovery time, Gini of cumulative harvest. Done: `evaluation/metrics.py`, with tests in `tests/test_metrics.py`.
- [x] **Sun Nov 29** · **Main runs.** 5 seeds each of PPO and RecurrentPPO at matched step budgets, evaluated in every scenario. Done Sun Nov 29:
  - `python -m experiments.main_runs` trained seeds 0–4 of each at 1M steps (PPO about 0.4 h per seed, RecurrentPPO about 5.7 h). Records are in `experiments/results/main_runs_*.json`.
  - RecurrentPPO's final policies swung widely between checkpoints, so `python -m experiments.select_checkpoints` keeps, for every seed of both algorithms, the saved policy with the best validation return. This rule was decided after the runs, and the report must say so. The final policies are evaluated too, for comparison.
  - `python -m experiments.evaluate` runs every governor, baseline and reference on the same 500 held-out episodes (seeds 100,000–100,499) in all 9 scenarios, at 200 and at 400 steps (`--max-steps 400`). It needs Ahad's `ahad-baselines`, merged into `sean-eval` for now.
- [x] **Mon Nov 30** · **Statistics and figures.** Error bars that separate seed-to-seed from episode-to-episode variation, plus the results tables. Done Sun Nov 29: `python -m experiments.stats`, then `python -m experiments.figures`. Every mean and difference gets a seed SE, an episode SE and a 95% two-way bootstrap interval. The figures go to `report/figures/` (`fleet_shift`, `other_scenarios`, `learning_curves`), the LaTeX tables to `report/tables/`, with `_h400` versions for the 400-step pass.
- [x] ~~*If time allows:* the stretch-goal experiment (an unannounced mid-episode population change).~~ Now an evaluation scenario, aggressive entry (see Ahad's evaluation scenarios). Training doesn't include changes, so the main runs test this zero-shot.

Status on Tue Nov 24: setup, the training script, the evaluation harness and the metrics are done on the `sean-dev` branch (commits `996400f` and `01db890`), not yet merged to `main`. Their 36 new tests pass on `sean-dev` and against `ahad-dev`'s fleet-change env. Measured on Sean's 12-core Windows PC: PPO trains at about 1,300 env steps/s and RecurrentPPO at about 100–130, so 1M RecurrentPPO steps take 2–3 hours per seed. Still to do: the RL hyperparameters, which wait on the environment parameters being frozen after Ahad's pilot runs. Open questions for Ahad: when the parameters freeze, and whether the Gini should be computed per harvester or per slot once fleet changes are in.

Answered on Wed Nov 25 (Ahad, with Claude Code): the parameters froze on Nov 25 and are the `FisheryConfig` defaults (see `pilots/results/chosen.json`). Keep the Gini per slot and state that in the report. Training has no fleet changes, so this only matters in the aggressive-entry scenario, where a per-harvester Gini would mostly measure how long each harvester was in the fishery. PR #2 merged `sean-dev` into `main`, and its description has a few follow-ups.

Status on Mon Nov 30: the tuning, main runs, evaluation and statistics are done. They're on two branches: `sean-tuning` (tuning, main runs, checkpoint picks) and `sean-eval`, which builds on it and merges in `ahad-baselines` for the evaluation. Merge `ahad-baselines` into `main` first, then `sean-eval`. The headline results at 200 steps, for the results review:
- In-distribution, every controller that reads the stock is close: RecurrentPPO 8.76, PPO 8.74, stock rule 8.70, informed reference 8.82.
- Under the fleet shifts, RecurrentPPO clearly beats PPO (100% aggressive: +5.75, 95% CI [+0.97, +12.82]). PPO's generalization depends on the seed: seed 1 falls to −12.4 there and depletes 48% of episodes.
- RecurrentPPO against the tuned stock rule: clearly ahead with recruitment shocks (+0.15 [+0.13, +0.18]) and aggressive entry, but at 100% aggressive the lead (+0.41 [−0.10, +0.77]) is not clear once seed variation counts. The report's main claim needs agreeing on.
- At 400 steps, the ranking with all-aggressive fleets and both governors' depletion rates are the same. (Corrected on Dec 2: nine of the 99 depletion rates do rise, most of all the adaptive rule's with recruitment shocks, from 8.0% to 14.4%.)

**Report sections** (draft by Wed Dec 2). OpenAI Codex drafted all four and the appendix on Dec 2, at Ahad's request, and Claude Code corrected and completed them. Done Dec 3: at Sean's request, Claude Code checked every number in them against the result files and corrected the sentences that said more than the data (PR #12), and updated what `ai_use.tex` says about the learning track (PR #14).

- [x] Methods: the two governors, observation design, training setup (`methods.tex`)
- [x] Experimental setup and evaluation protocol (`setup.tex`)
- [x] Results, with figures and tables (`results.tex`)
- [x] How the RL hyperparameters were chosen (`params_rl.tex`)

**Deliverables**

- [x] **Thu Dec 3** · **Video, Part 2.** Record your voice for slides 7 to 11, with the lines in `video/script.md`. Aim for about 1:50. Done Dec 3 (1:42 before trimming).
- [x] **Fri Dec 4** · **Finished video.** Join both parts into one mp4 of 5 minutes or less, upload it to YouTube as unlisted, and send Ahad the link. `video/script.md` says how, and which sentences can go from Part 1. Done Dec 3: Claude Code joined the parts with FFmpeg (4:47), and Sean uploaded it as unlisted: https://youtu.be/UGIPJYOC1Xg. The link is at the top of `report/main.tex` and in the README.
- ~~**Thu Dec 3** · **Final PDF.**~~ Moved to Ahad on Tue Dec 1.

## Together

- [x] **Tue Nov 17 – Wed Nov 18** · **Kickoff, as a pair.** Settle the open choices: whether the governor sees requested extraction Q or actual catch H, the harvester types, and the ranges for the pilot runs. Then freeze the interface both tracks build against: the observation and action spaces, the keys in each step's `info` dict, and the config format. Status on Nov 22: Ahad decided that the governor sees H (not Q), that a population's composition is a random draw, and that the history starts as zeros at reset. The interface is written up in `docs/design/fishery-env.md`, and Sean's OK on all of it is pending in the Handoff 1 PR. The pilot ranges come with the pilot runs. Done: PR #1 (Handoff 1) froze the interface on Nov 22, Sean built the whole learning track on it, and the pilot sweep set the ranges on Nov 25.
- [ ] **Ongoing** · **Code review.** Each of you reviews the other's code before it lands on `main`.
- [x] **Tue Dec 1** (moved from Mon Nov 30) · **Results review.** The report's main claim: both learned governors match the tuned stock rule in-distribution; under zero-shot shifts to more aggressive fleets, memory is what makes learning generalize (RecurrentPPO − PPO at 100% aggressive: +5.75, 95% CI [+0.97, +12.82]); and neither clearly beats the stock rule once seed variation counts (+0.41 [−0.10, +0.77]). `report/sections/results.tex` has the numbers. Dec 2, after a review by OpenAI Codex: the report and the video now say that the *recurrent governor* generalizes, rather than that *memory* is what makes it generalize, because the two governors also differ in their inputs and hyperparameters. They also say that the result depends on the checkpoint rule: the final recurrent policies deplete 54.2% of the all-aggressive episodes, against 0.6% for the selected ones.
- [x] **Wed Dec 2** · **Shared writing.** The abstract, the discussion of merits and deficiencies, and the conclusion. Claude Code drafted them on Dec 2, and corrected them after the Codex review. Sean's changes came on Dec 3 (PR #12).
- [ ] **Thu Dec 3** · **Proofreading.** Proofread each other's sections. The video has no joint intro any more: we record separately, Ahad opens it and Sean closes it.
- [ ] **Fri Dec 4** · **Submit by 11:59pm.** One of you uploads the report to Canvas. Each of you uploads your own contribution statement.

## Schedule and handoffs

| Date | Who | Milestone |
|---|---|---|
| Tue Nov 17 – Wed Nov 18 | Both | Kickoff; environment interface frozen |
| **Sat Nov 21** | Ahad → Sean | **Handoff 1:** the simulator passes its validation tests, and Sean points the training scripts at it |
| **Mon Nov 30** (moved from Tue Nov 24) | Ahad → Sean | **Handoff 2:** tuned baselines and the informed reference plug into the evaluation harness. The first PPO results (the learnability check) came on Wed Nov 25. |
| Wed Nov 25 – Sun Nov 29 | Both | Thanksgiving week (Nov 26): long training runs go overnight, scenarios get finished, drafting starts |
| Fri Nov 27 – Sun Nov 29 | Sean | Ahad is away. Sean reviews and merges PR #3, then tunes the RL hyperparameters and starts the main training runs on the frozen config. |
| **Tue Dec 1** (moved from Mon Nov 30) | Sean → Both | **Handoff 3:** experiments frozen and figures ready; results review |
| Tue Dec 1 – Wed Dec 2 | Both | Write sections and the README |
| Thu Dec 3 | Both | Record the video separately: Ahad reads Part 1 and Sean reads Part 2, and Sean joins them. Ahad assembles the PDF. Proofread each other's sections |
| Fri Dec 4 | Both | Sean uploads the finished video. Submit by 11:59pm |

## Worth knowing

- **RecurrentPPO is slow.** In a smoke test on Ahad's Mac, RecurrentPPO trained at about 200 environment steps per second, against about 1,900 for PPO. A million RecurrentPPO steps takes roughly 1.4 hours per seed, so start those runs early and leave them overnight.
- **Log every parameter choice.** The report has to say how each value was chosen: first try, trial and error, and roughly how many trials. Ahad logs the environment and baseline choices. Sean logs the RL hyperparameters.
- **Contribution statements.** Each of you privately describes your own role and your partner's. This file is the list to start from.
- **What the course asks for.** The assignment says teams are "strongly encouraged to collaborate on all aspects together (i.e., pair programming rather than divide-and-conquer)." The kickoff, code reviews, results review and shared writing keep both of you across the whole project, so either of you can explain any part of it.
- **Swapping.** The two tracks are sized to match, so you can swap them if you prefer.
- **Merging PRs.** Use "Create a merge commit" rather than "Squash and merge". Squashing replaces a branch's commits with a new one, so a long-running branch such as `ahad-dev` would show its old commits again in its next PR.
