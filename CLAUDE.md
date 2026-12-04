# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

**Before pushing, run `git fetch` and look at what's new on your branch.** On Dec 2, Claude Code and OpenAI Codex both worked on `ahad-writing` without knowing it. Use a separate branch for each tool.

Two-person RL course project (assignment spec: `course_context.txt`). Practice-type project: train a **governor** that sets a per-unit extraction charge on a simulated fishery shared by heterogeneous, self-interested harvesters, then test whether it generalizes zero-shot to harvester populations unseen in training.

`README.md` is the run guide that graders use: the setup, `python quickstart.py` (a three-minute demo, tested in `tests/test_quickstart.py`), every reproduction command with its run time, and the AI-assistance section. Update it when a command changes.

The simulator lives in `fishery/`, a Gymnasium env scaffolded on 2026-11-21 (design: `docs/design/fishery-env.md`), with its tests in `tests/`. Add run/test commands to this file as code lands. Final deliverables are due **Fri Dec 4, 2026, 11:59pm** Central (12:59am Sat on an Eastern clock), with no late days: source code with a README run guide, a conference-style report PDF, and a 5-minute unlisted video.

- `report/lit_survey.tex` — **design source of truth** (proposal + literature survey, dated Nov 9). Its Problem Formulation, Baselines, and Experiments sections are the implementation spec. If code must deviate, flag it: the final report has to describe what was actually built.
- `report/sample.bib` — shared BibTeX database for all report files.
- `TASKS.md` — who owns each task (Ahad: simulator and controllers; Sean: learning and evaluation), due dates, and handoffs. Check it before starting work, and tick a task's box when it is finished.
- `docs/design/fishery-env.md` — the environment design: the interface Sean builds against (observation layout, `info` keys, `Fishery-v0`), the placeholder parameters, and who writes what.

## Setup

Python 3.12 virtualenv; every dependency is pinned in `requirements.txt`.

- macOS/Linux: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Windows: `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`

Run the tests with `.venv/bin/python -m pytest` (Windows: `.venv\Scripts\python -m pytest`). `pytest.ini` turns NumPy RuntimeWarnings into errors, so a 0/0 in the physics fails loudly. SB3's `check_env` re-raises any `TypeError` from `reset` as "The reset() method must accept a `seed` parameter"; the real cause is the chained exception above it.

Train on CPU: SB3 recommends CPU for MLP-policy PPO and warns when run on a GPU. Rough single-env CPU throughput from a smoke test (Apple Silicon): PPO ≈ 1,900 env steps/s, RecurrentPPO ≈ 200 env steps/s. In the Nov 25 PPO checks on Ahad's Mac, PPO trained at 2,100–2,800 steps/s (300,000 steps in about 2 minutes). On Sean's Windows PC (12 cores, 2026-11-24): PPO ≈ 1,300 steps/s, RecurrentPPO ≈ 100–130 steps/s, and 4 parallel envs didn't speed RecurrentPPO up. Size RecurrentPPO step budgets and seed counts accordingly.

Train with `python -m training.train --algo {ppo,recurrent_ppo} --seed S --timesteps N` (options: `--set key=value` for RL hyperparameters, `--env key=value` for `FisheryConfig` overrides, `--torch-threads 1` when running seeds as parallel processes). Each run writes `runs/<algo>/<run_name>/` with `run_config.json`, TensorBoard logs, checkpoints, `model.zip` and `timing.json`. `tuning.tune` and `experiments.main_runs` skip a finished run if its saved settings match, and stop if they don't (`training.train.settings_that_differ`), so give a quick test its own `--out-root` and `--results-dir`. They and `experiments.select_checkpoints` also stop, before any work, if the results saved in `--results-dir` have other settings or if the new ones would leave out some of their runs (`training.train.check_saved_record`). `experiments.evaluate` stops rather than replace a saved evaluation of other episodes, scenarios or training seeds, so give a quick look its own `--results-dir`, with `--checkpoints-dir experiments/results`. Evaluate with `evaluation.evaluate(env, model, evaluation.held_out_seeds(n))`, using `training.train.load_run` and `make_env_for_run` to rebuild a run's model and env. Held-out evaluation seeds start at 100,000. Sean also uses a conda env (`conda activate fishery`) instead of `.venv`.

Pilot runs (Ahad's track; design: `docs/design/fleet-changes-and-pilots.md`; they use seeds 0–10,099):
- `python -m pilots.run_pilots --episodes 200` runs the parameter sweep, about 3 minutes on 8 cores. It writes `pilots/results/criteria.csv`, `sweep.csv` and `chosen.json`. `BASELINE` pins the values the 2026-11-25 sweep started from, so a rerun reproduces it.
- `python -m pilots.gap_tails --episodes 400` gives the fleet gap's per-episode distribution at r = 0.3 and 0.5, written to `gap_tails.json`.
- `python -m pilots.ppo_check --timesteps 300000 --seeds 0 1` is criterion 6: does PPO with default settings beat the best constant charge? It writes `ppo_check.json` and trains into `runs/pilot_ppo_check/`.
- `python -m pilots.tune_baselines` tunes the baselines on validation seeds 10,100–10,299 and writes `baselines.json`, which `fishery.controllers.TUNED` must match. `python -m pilots.scenario_check` previews every evaluation scenario and flags infeasible recovery, writing `scenarios.json`. `python -m pilots.figures` writes `report/figures/episode.pdf` and `report/tables/*.tex`, and the report needs `\usepackage{booktabs}` and `\usepackage{graphicx}` for them.
- For evaluation, use `fishery.scenarios.make_env(name, history_len)` to build each of the 9 scenarios, and `fishery.controllers.make_baselines(env)` to get the 4 tuned baselines. The design is in `docs/design/baselines-and-scenarios.md`. `recruitment_shocks` turns on `growth_noise_sigma` (Reed-style mean-one lognormal shocks to regrowth). It's 0 in training, where step() then draws nothing.

## Claude Code plugins

`.claude/settings.json` turns on the plugins both partners use, all from Anthropic's official marketplace. Committing that file enables them but doesn't download them, so each partner installs them once per clone. Open Claude Code once first, since that registers the official marketplace:

```
claude plugin install context7@claude-plugins-official --scope project
claude plugin install superpowers@claude-plugins-official --scope project
claude plugin install code-review@claude-plugins-official --scope project
claude plugin install pr-review-toolkit@claude-plugins-official --scope project
claude plugin install commit-commands@claude-plugins-official --scope project
```

- `context7`: current Gymnasium, SB3 and sb3-contrib docs. Its MCP server asks for approval on first use. Its index lags the pinned versions (it had Gymnasium 1.2.3 and SB3 2.7.1 on 2026-11-21), so check exact signatures in the installed source under `.venv/lib/python3.12/site-packages/`.
- `superpowers`: process skills for brainstorming, writing plans, TDD, systematic debugging, and verifying before claiming something works.
- `code-review`, `pr-review-toolkit`: a first pass before the partner review that every change needs before it lands on `main`.
- `commit-commands`: `/commit` and `/commit-push-pr`.

Personal choices go in `.claude/settings.local.json`. It is git-ignored and overrides the project file one plugin at a time, so to skip a shared plugin, set its id to `false` there. Coaching mode is optional: Claude scaffolds stubs and you write the logic. To turn it on, run `claude plugin install learning-output-style@claude-plugins-official --scope local`. It already includes explanatory mode, so if that plugin is on, also run `claude plugin disable explanatory-output-style@claude-plugins-official --scope local`.

## Environment spec (summarized from `lit_survey.tex`)

Stack: Python, custom Gymnasium env, Stable-Baselines3 `PPO` (feedforward governor) vs. sb3-contrib `RecurrentPPO` with `MlpLstmPolicy` (recurrent governor), compared under matched environment-step budgets (also report wall-clock training time).

Step order (symbols as in the report):
1. Action `u ∈ [-1, 1]` → charge `τ = (τ_max/2)(u + 1)`.
2. Requests `q_i = max(0, a_i − b_i τ)`; `Q = Σ q_i`. (Robustness variant: add `η_i ~ U[−σ, σ]` inside the max.)
3. Catch `H = min(Q, (1 − ε)S)`, `ε = 0.05`; allocated proportionally `h_i = H q_i / Q` (all 0 if `Q = 0`).
4. Escapement `X = S − H`; regrowth `S' = X + rX(1 − X/K)`, `0 < r ≤ 1`.
5. Reward `R = (1/N) Σ log(1 + h_i/h0) − c τ/τ_max − λ·1{S' < S_crit}`, `h0 = K/N`, `S_crit = 0.1K`. Charges are transfers, not welfare losses. A linear-benefit variant is also planned.

Defaults: N = 8, 200-step episodes, γ_G = 0.99, training `S_0 ~ U[0.2K, K]`. `(a_i, b_i)` are resampled each episode from a mixture of ordinary and aggressive/less-responsive types, fixed within the episode in training, and **hidden from the governor**. The env supports at most one unannounced fleet change per episode (`docs/design/fleet-changes-and-pilots.md`). Training used it from Nov 22 to 25, when the pilots showed random turnover had no effect, so now only evaluation scenarios turn it on.

Easy-to-break invariants:
- The 200-step limit is a training cutoff: end episodes with `truncated=True`; nothing — including depletion — sets `terminated=True`. SB3 bootstraps from the final state only on truncation (rationale: Pardo et al. 2018, cited in the report). The time step is not observed.
- Observations — feedforward: stock/K + last 5 aggregate catches `H` + last 5 charges. RecurrentPPO: stock/K + most recent catch + most recent charge (memory must be learned).
- Custom RecurrentPPO evaluation loops must thread the LSTM `state` and `episode_start` flags through `model.predict`.

The pilot runs set the open parameters on 2026-11-25. `pilots/results/chosen.json` gives each value's reason, and the design doc's "Results" section summarizes them. The report must say how each was chosen.
- **Chosen by the sweep:** τ_max = 3. At 2, only 77.5% of `AGGRESSIVE_HEAVY` episodes recovered at full charge.
- **Kept because today's value passed every gate:** r = 0.5, c = 0.05, λ = 1, and `fleet_turnover` = 0.5 (used only when changes are on).
- **Overridden after the sweep (Claude's call, recorded in `chosen.json` under `overrides`):** `fleet_change_prob` = 0, so training has no fleet changes. The rule had kept 0.5. The evidence is `pilots/results/change_effect.json`.
- **Noise:** σ = 0.02 in the noise scenario only (`NOISE_SIGMA`, Claude's call, because criterion 7 found no value). Training uses 0.
- **Kept as first tries:** K = 1, the `(a_i, b_i)` ranges, the 75/25 mixture and the change window [50, 150).
- **What the pilots found** (the report should frame the main result around it):
  - In-distribution, a stock-only rule (`FleetBlindEscapement`) gets within 0.11 of the informed reference (8.55 vs 8.66), so we expect learned governors to roughly match the stock-dependent baseline on the training mix.
  - Knowing the fleet pays mainly under the zero-shot shift: 4.53 ± 1.29 on `AGGRESSIVE_HEAVY`, and 0.31 ± 0.11 under aggressive entry (`pilots/results/change_effect.json`).
  - The pilot criteria were revised after a pre-check and before the sweep (criterion 4 became report-only, and 2b was added). The report must say so.

Decided 2026-11-21: the governor observes the actual aggregate catch `H`, not the requested `Q`. This is the only reading of `lit_survey.tex` that fits both the adaptive baseline's "observed aggregate harvest" and the rule that baselines see exactly what the governor sees (lines 753–758). The final report's observation list should say "aggregate catch" to remove the ambiguity.

Two more modeling choices were decided on 2026-11-21 (Ahad, on Claude's recommendation). `docs/design/fishery-env.md` records the reasoning. Claude drafted the report sentences below, which the report's AI-use statement covers. When they go into the report, write `75\%`, `25\%` and `$\tau = 0$` in LaTeX, and update the percentages if the pilot runs change `TRAINING`'s proportions.
- **Population composition: a random draw.** "We draw each harvester's type independently according to the mixture proportions (75% ordinary and 25% aggressive in training) rather than fixing the number of each type, because this matches how our formulation defines the training distribution, makes the population's composition, and with it total demand, vary between episodes so that the governor has something to infer from its catch history, and turns the zero-shot test into a shift in mixture proportions under which heavily aggressive fisheries are rare, but possible, during training."
- **History at reset: zeros.** "We fill the observation history with zeros at reset (no catch and no charge yet) rather than with an unregulated pre-history, because a pre-history would reveal the population's total demand at τ = 0 in the very first observation, handing the governor the hidden information it is meant to infer, whereas zeros reveal only how many of the first k steps have passed, which the recurrent governor can also infer because its memory is reset at the start of every episode."

## Controllers to compare against

All act only through the charge; every non-informed controller gets exactly the governor's observations and charge bounds.
- No intervention (`τ = 0`); constant charge (tuned on validation episodes); stock-dependent rule (charge rises as stock falls, tuned).
- Adaptive feedback: `τ_{t+1} = clip(τ_t + k(X* − X_t)/K, 0, τ_max)`; `k`, `X*` tuned on validation episodes.
- Informed escapement reference: knows all `(a_i, b_i)`; picks the feasible `τ` whose induced catch is closest to `max(0, S_t − X*)`, `X* = K/2` initially. A reference, **not** an upper bound. Optional stronger reference: DP on discretized stock × charge.
- In `fishery/controllers.py`, all with SB3's `predict(obs, state, episode_start)`:
  - `InformedEscapement`, with `frozen=True` for the frozen variant;
  - `FleetBlindEscapement`, the same rule assuming the training mix's average fleet: a stock-only rule used by the pilots;
  - `ConstantCharge`, which covers no charge and the constant charge.
  - `StockRule`, a hockey-stick charge that rises as the stock falls, and `AdaptiveFeedback`, the spec's escapement feedback with a tuned first-step charge `tau_init`;
  - `TUNED` and `make_baselines(env)`, which hold the tuned baselines, built on Nov 25 on the branch `ahad-baselines`.

## Evaluation protocol

- First milestone (validation): env passes the Gymnasium and SB3 env checkers; stock stays in bounds and requested/actual/remaining quantities are consistent; the default population depletes the stock without intervention and recovers under feasible intervention; growth increment peaks at `X = K/2` with `rK/4`.
- 5 training seeds; frozen policies on held-out episodes; error bars that separate seed variation from episode variation.
- Conditions (vary one factor at a time where possible): in-distribution populations; more aggressive/less responsive mixes (zero-shot); healthy vs. depleted `S_0`; noisy responses, matched across controllers.
- Metrics: discounted return (longer rollouts to catch delayed depletion); depletion rate (episodes with any `S < S_crit`); cumulative intervention cost; recovery time (first step with `S ≥ K/2` held for 10 consecutive steps — report non-recoveries, don't drop them); Gini of cumulative harvest alongside total harvest (zero-harvest episodes reported separately).
- Compare to references with return *differences*, not percentages, when reference returns are near zero or negative. Flag population settings where recovery is infeasible; don't discard them.
- The stretch goal, an unannounced mid-episode population change, is an evaluation scenario: **aggressive entry**. At step 100, each harvester leaves with probability 0.5, and every newcomer is aggressive. Training has no changes. From Nov 22 to 25, training had random turnover. The pilots showed it changed nothing for controllers that read the stock: ignoring a change cost 0.03, against 0.93 for aggressive entry. The report can tell this as a finding.
- The sources that motivate the fleet shifts and the aggressive-entry scenario are `palomares2019creep` ("effort creep") and `berkes2006roving` (new harvesting that outpaces regulators). The introduction and the related work cite them, and the top of `related_work.tex` says how each was checked.

## Course rules that affect the code

- **AI tools** (the syllabus's "AI Statement"; the same rules appear under "Appropriate use of AI tools" at https://people.engr.tamu.edu/guni/csce642/policies.html): allowed on the project for code and writing, but every use must be disclosed (tool and purpose) in a code comment, the README, or the report. Not disclosing is what counts as the violation. AI-generated material that informed the work must also be cited in the report like any other source, with an in-text citation and a reference-list entry in `report/sample.bib`. Both partners must be able to explain any part of the submission, possibly one-on-one with the instructor or a TA, and are responsible for every bug, including ones an AI introduced. Report only numbers from runs actually performed, and check that every reference exists and supports its claim. The README needs an AI-assistance section. It and `report/sections/ai_use.tex` must say the same things, so change both together.
- The report must state how every parameter value was chosen (first try, trial and error, roughly how many trials). Tuning/pilot scripts should save their search space, trial count, and chosen value.
- All borrowed code needs attribution in the report; when adapting code from SB3/Gymnasium docs or elsewhere, leave a comment naming the source.
- The course prefers one well-analyzed experiment against a clear baseline over many shallow ones.

## Report (LaTeX)

- Self-contained `article` files in `report/` using BibTeX with `\bibliographystyle{plain}` (not biblatex/biber). Build from `report/` with `tectonic --outdir <dir> lit_survey.tex` (runs BibTeX itself), or `latexmk -pdf lit_survey.tex` with a TeX Live/MiKTeX install.
- The final report is `report/main.tex`, with one file per section in `report/sections/`. The top of each file says who owns it and which result files hold its numbers. Build it from `report/` with `mkdir -p build && tectonic --keep-logs --outdir build main.tex` (`build/` is git-ignored). Then `grep -n undefined build/main.log` must print nothing: tectonic succeeds even when a `\cite` key or a `\ref` label is wrong, and only the log says so. `\todo{...}` marks unfinished text, so `grep -n 'todo{' report/sections/*.tex report/main.tex` must print nothing before submitting. `\fitwidth{}` shrinks a table to the text width only when it's wider. Put each figure or table after the paragraph that first cites it. `placeins` keeps it inside its section.
- Make the figures and tables only with their commands, `python -m experiments.figures` (and again with `--max-steps 400`) and `python -m pilots.figures`. They draw completely from committed files on any machine. The small dots for single training seeds come from `experiments/results/seed_means_*.csv`.
- The video script is `video/script.md`. Ahad reads Part 1 (recorded on Dec 3, edited by Claude Code) and Sean reads Part 2. Sean is responsible for the finished video: joining the parts, keeping it under 5 minutes, and uploading it. Done Dec 3: `video/final.mp4` (4:47, https://youtu.be/UGIPJYOC1Xg). `video/part1.mp4` was removed after it was joined in; git history still has it. The script's lines for Part 1 are what Ahad says in the recording, so don't reword them. The slides are `video/slides.pdf`, a copy of the editable deck on claude.ai that the script links to. `video/slides.key` is the same for Keynote, with each slide as a picture. The speaker notes in the deck and the Keynote file are the script's spoken lines, so change the script, the deck, the PDF and the Keynote file together.
- Cite keys are `firstauthorYEARkeyword` (e.g. `schulman2017ppo`); web docs use descriptive keys (`gymnasium_docs`). `plain` prints only cited entries, so extra `.bib` entries are harmless.

## Repository quirks

- Text files are UTF-8/ASCII with LF line endings, except `pilots/results/criteria.csv` and `sweep.csv`: Python's `csv` module writes CRLF.
- `.gitignore` covers `.venv/`, Python caches, LaTeX intermediates, and `.claude/settings.local.json`. Add training-output directories (TensorBoard logs, SB3 model `.zip`s) to it when the code creates them.
