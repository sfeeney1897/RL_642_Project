# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Two-person RL course project (assignment spec: `course_context.txt`). Practice-type project: train a **governor** that sets a per-unit extraction charge on a simulated fishery shared by heterogeneous, self-interested harvesters, then test whether it generalizes zero-shot to harvester populations unseen in training.

As of 2026-11-17 the repo holds the written plan and the Python environment, but no project code yet. Add run/test commands to this file as code lands. Final deliverables are due **Fri Dec 4, 2026, 11:59pm**: source code with a README run guide, a conference-style report PDF, and a 5-minute unlisted video.

- `report/lit_survey.tex` — **design source of truth** (proposal + literature survey, dated Nov 9). Its Problem Formulation, Baselines, and Experiments sections are the implementation spec. If code must deviate, flag it: the final report has to describe what was actually built.
- `report/sample.bib` — shared BibTeX database for all report files.
- `TASKS.md` — who owns each task (Ahad: simulator and controllers; Sean: learning and evaluation), due dates, and handoffs. Check it before starting work, and tick a task's box when it is finished.

## Setup

Python 3.12 virtualenv; every dependency is pinned in `requirements.txt`.

- macOS/Linux: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Windows: `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`

Train on CPU: SB3 recommends CPU for MLP-policy PPO and warns when run on a GPU. Rough single-env CPU throughput from a smoke test (Apple Silicon): PPO ≈ 1,900 env steps/s, RecurrentPPO ≈ 200 env steps/s. Size RecurrentPPO step budgets and seed counts accordingly.

## Environment spec (summarized from `lit_survey.tex`)

Stack: Python, custom Gymnasium env, Stable-Baselines3 `PPO` (feedforward governor) vs. sb3-contrib `RecurrentPPO` with `MlpLstmPolicy` (recurrent governor), compared under matched environment-step budgets (also report wall-clock training time).

Step order (symbols as in the report):
1. Action `u ∈ [-1, 1]` → charge `τ = (τ_max/2)(u + 1)`.
2. Requests `q_i = max(0, a_i − b_i τ)`; `Q = Σ q_i`. (Robustness variant: add `η_i ~ U[−σ, σ]` inside the max.)
3. Catch `H = min(Q, (1 − ε)S)`, `ε = 0.05`; allocated proportionally `h_i = H q_i / Q` (all 0 if `Q = 0`).
4. Escapement `X = S − H`; regrowth `S' = X + rX(1 − X/K)`, `0 < r ≤ 1`.
5. Reward `R = (1/N) Σ log(1 + h_i/h0) − c τ/τ_max − λ·1{S' < S_crit}`, `h0 = K/N`, `S_crit = 0.1K`. Charges are transfers, not welfare losses. A linear-benefit variant is also planned.

Defaults: N = 8, 200-step episodes, γ_G = 0.99, training `S_0 ~ U[0.2K, K]`. `(a_i, b_i)` are resampled each episode from a mixture of ordinary and aggressive/less-responsive types, fixed within the episode, and **hidden from the governor**.

Easy-to-break invariants:
- The 200-step limit is a training cutoff: end episodes with `truncated=True`; nothing — including depletion — sets `terminated=True`. SB3 bootstraps from the final state only on truncation (rationale: Pardo et al. 2018, cited in the report). The time step is not observed.
- Observations — feedforward: stock/K + last 5 aggregate extractions + last 5 charges. RecurrentPPO: stock/K + most recent extraction + most recent charge (memory must be learned).
- Custom RecurrentPPO evaluation loops must thread the LSTM `state` and `episode_start` flags through `model.predict`.

Not yet fixed by the report (to be set by pilot runs, and the report must say how): `τ_max`, `K`, `r`, `c`, `λ`, `σ`, `(a_i, b_i)` ranges, and mixture proportions. Also ambiguous: the report calls requested `Q` "extraction" and observes "aggregate extraction", but the adaptive baseline uses "observed aggregate harvest" (`H`) — confirm with the user which the governor sees.

## Controllers to compare against

All act only through the charge; every non-informed controller gets exactly the governor's observations and charge bounds.
- No intervention (`τ = 0`); constant charge (tuned on validation episodes); stock-dependent rule (charge rises as stock falls, tuned).
- Adaptive feedback: `τ_{t+1} = clip(τ_t + k(X* − X_t)/K, 0, τ_max)`; `k`, `X*` tuned on validation episodes.
- Informed escapement reference: knows all `(a_i, b_i)`; picks the feasible `τ` whose induced catch is closest to `max(0, S_t − X*)`, `X* = K/2` initially. A reference, **not** an upper bound. Optional stronger reference: DP on discretized stock × charge.

## Evaluation protocol

- First milestone (validation): env passes the Gymnasium and SB3 env checkers; stock stays in bounds and requested/actual/remaining quantities are consistent; the default population depletes the stock without intervention and recovers under feasible intervention; growth increment peaks at `X = K/2` with `rK/4`.
- 5 training seeds; frozen policies on held-out episodes; error bars that separate seed variation from episode variation.
- Conditions (vary one factor at a time where possible): in-distribution populations; more aggressive/less responsive mixes (zero-shot); healthy vs. depleted `S_0`; noisy responses, matched across controllers.
- Metrics: discounted return (longer rollouts to catch delayed depletion); depletion rate (episodes with any `S < S_crit`); cumulative intervention cost; recovery time (first step with `S ≥ K/2` held for 10 consecutive steps — report non-recoveries, don't drop them); Gini of cumulative harvest alongside total harvest (zero-harvest episodes reported separately).
- Compare to references with return *differences*, not percentages, when reference returns are near zero or negative. Flag population settings where recovery is infeasible; don't discard them.
- Stretch goal, only after the above: an unannounced mid-episode population change.

## Course rules that affect the code

- The report must state how every parameter value was chosen (first try, trial and error, roughly how many trials). Tuning/pilot scripts should save their search space, trial count, and chosen value.
- All borrowed code needs attribution in the report; when adapting code from SB3/Gymnasium docs or elsewhere, leave a comment naming the source.
- The course prefers one well-analyzed experiment against a clear baseline over many shallow ones.

## Report (LaTeX)

- Self-contained `article` files in `report/` using BibTeX with `\bibliographystyle{plain}` (not biblatex/biber). Build from `report/` with `tectonic --outdir <dir> lit_survey.tex` (runs BibTeX itself), or `latexmk -pdf lit_survey.tex` with a TeX Live/MiKTeX install.
- Cite keys are `firstauthorYEARkeyword` (e.g. `schulman2017ppo`); web docs use descriptive keys (`gymnasium_docs`). `plain` prints only cited entries, so extra `.bib` entries are harmless.

## Repository quirks

- `README.md` is UTF-16LE with CRLF line endings, so grep and exact-string edits fail on it; rewrite it as UTF-8 before editing. All other text files are UTF-8/ASCII with LF.
- `.gitignore` covers `.venv/`, Python caches, and LaTeX intermediates. Add training-output directories (TensorBoard logs, SB3 model `.zip`s) to it when the code creates them.
