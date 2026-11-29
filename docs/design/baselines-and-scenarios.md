# Design: the baselines, their tuning, and the evaluation scenarios

Status: written by Claude Code on 2026-11-25, the night before Ahad's time away. Ahad deferred these calls to Claude, and reviews them on Mon Nov 30 before Handoff 2. The spec is `report/lit_survey.tex` ("Baselines", "Experiments"), summarized in `CLAUDE.md`.

## Baselines

Every baseline gets exactly the governor's observations and charge bounds, and has SB3's `predict(obs, state, episode_start)`, so Sean's `evaluation.evaluate` runs them unchanged. They live in `fishery/controllers.py`.

| Baseline | Rule | Tuned parameters |
|---|---|---|
| No intervention | τ = 0 (`ConstantCharge(env, 0)`) | none |
| Constant charge | the same τ every step (`ConstantCharge`) | τ, on a grid of 61 values from 0 to τ_max (steps of 0.05) |
| Stock-dependent rule (`StockRule`) | τ = τ_top when S ≤ S_lo, 0 when S ≥ S_hi, and linear in between, so the charge rises as the stock falls. It's the shape of the "hockey-stick" harvest control rules used in fisheries management, turned into a charge. | S_lo ∈ {0, 0.1, …, 0.7} K, S_hi ∈ {S_lo + 0.1, …, 1} K, τ_top ∈ {1, 1.5, 2, 2.5, 3}: 260 combinations |
| Adaptive feedback (`AdaptiveFeedback`) | the spec's τ_{t+1} = clip(τ_t + k (X* − X_t)/K, 0, τ_max), starting from τ_init | k ∈ {0.5, 1, 2, 4, 8, 16, 32}, X* ∈ {0.3, …, 0.7} K, τ_init ∈ {0, ¼, ½, ¾, 1} τ_max: 175 combinations |

How the adaptive rule reads the escapement X_t = S_t − H_t:
- **H_t** is the most recent catch in the current observation.
- **S_t** is the stock in the previous observation, which the rule remembers. The observation holds only today's stock, and recovering S_t from the growth curve would need r, which the governor doesn't see.
- **τ_t** is the most recent charge in the observation.
- **On the first step** there's no X yet, so the rule charges τ_init. The spec doesn't say what the first charge should be.
  - Claude's call: tune τ_init as well.
  - The reason: with τ = 0 on the first step (the zero history), the untuned rule scored −2.3 against 7.6 with τ_init = 1.5, because that one unregulated step nearly empties a low starting stock.
  - The rule resets its memory when `episode_start` is set, or when the history is all zeros, which happens only right after a reset.

**Tuning:**
- **Seeds:** validation seeds 10,100–10,299 (200 episodes), on the training mix. They're disjoint from the pilots (0–10,099) and from Sean's held-out evaluation (100,000 and up).
- **Objective:** the mean discounted return (γ = 0.99).
- **Method:** an exhaustive grid search, and the best mean wins.
- **Output:** `python -m pilots.tune_baselines` writes `pilots/results/baselines.json`, with each grid, the trial count, the winner, and the runner-up's gap. `fishery.controllers.TUNED` holds the winners, and a test keeps the two in sync.
- **Why only in-distribution:** the baselines are tuned on the training mix only, just as the governor is trained only there. Evaluating everything on the shifts is then zero-shot for every controller alike.

The informed escapement reference and the fleet-blind rule are references, not baselines. The informed one knows the fleet, and the fleet-blind rule is untuned.

## Evaluation scenarios

`fishery/scenarios.py` names each condition once, and `make_env(name, history_len)` builds it. Each scenario varies one factor from training, as the spec asks.

| Scenario | What differs from training | Tests |
|---|---|---|
| `training` | nothing | in-distribution performance |
| `mixed_50` | 50% aggressive (training: 25%) | a mild zero-shot shift |
| `aggressive_heavy` | 75% aggressive | the main zero-shot shift |
| `aggressive_only` | 100% aggressive | an extreme shift, where recovery may be infeasible (flagged, not dropped) |
| `healthy_start` | S_0 ~ U[0.8K, K] | a stock that starts near capacity |
| `depleted_start` | S_0 ~ U[0.1K, 0.2K], below the training range | recovery from a depleted stock |
| `noise` | σ = 0.02 (`NOISE_SIGMA`) | noisy responses |
| `recruitment_shocks` | each season's regrowth × a mean-one lognormal shock, log-sd 0.2 (`RECRUITMENT_SIGMA`), as in Reed (1979) | robustness to environmental uncertainty (added later on 2026-11-25; see below) |
| `aggressive_entry` | at step 100, each harvester leaves with probability 0.5, and every newcomer is aggressive | adapting to an unannounced mid-episode change: the proposal's stretch goal (`pilots/results/change_effect.json`) |

`python -m pilots.scenario_check` writes `pilots/results/scenarios.json`. It previews every scenario on seeds 10,300–10,499: no-charge depletion, recovery at full charge from 0.2K (the feasibility flag), and the returns of the references and the tuned baselines. Sean's evaluation on held-out seeds produces the official numbers.

## Results (2026-11-25)

**Tuning** (`python -m pilots.tune_baselines --episodes 200`, 496 trials at clean commit `0c6706b`; `pilots/results/baselines.json`), on validation seeds 10,100–10,299:

| Baseline | Tuned value | Trials | Validation return |
|---|---|---|---|
| No charge | none | none | −84.29 ± 0.11 |
| Constant charge | τ = 1.45 | 61 | −0.36 ± 0.63 |
| Stock rule | S_lo = 0.2, S_hi = 0.7, τ_top = 3 | 260 | 8.65 ± 0.04 |
| Adaptive feedback | k = 8, X* = 0.5, τ_init = 0.75 | 175 | 8.12 ± 0.07 |
| *Informed reference (not tuned)* | none | none | 8.76 ± 0.04 |
| *Fleet-blind rule (not tuned)* | none | none | 8.65 ± 0.04 |

- **The tuned stock rule ties the fleet-blind rule** (8.65 each) and is 0.11 below the informed reference. That confirms the pilot finding with a tuned baseline: on the training mix, reading the stock is nearly enough.
- **Runner-ups are close:**
  - the stock rule's is (0.3, 0.7, 2.5), only 0.013 behind;
  - the adaptive rule's is τ_init = 1.5, 0.038 behind;
  - the constant's is τ = 1.5, 0.25 behind.
- **The stock rule's τ_top sits on the edge of its grid,** but that edge is τ_max, which the env can't exceed, so the grid needs no extending.

**Scenario preview** (`python -m pilots.scenario_check`, seeds 10,300–10,499, at commit `fda479b`; `pilots/results/scenarios.json`):

| Scenario | Recovery feasible | Informed | Stock rule | Adaptive | Constant | Informed − stock rule |
|---|---|---|---|---|---|---|
| training | yes | 8.80 | 8.71 | 8.18 | −0.39 | 0.10 |
| mixed_50 | yes | 8.18 | 7.87 | 7.17 | −7.32 | 0.31 |
| aggressive_heavy | yes | 7.84 | 7.06 | 4.26 | −27.71 | 0.78 |
| aggressive_only | yes | 7.64 | 6.47 | 0.21 | −55.35 | 1.17 |
| healthy_start | yes | 9.10 | 9.00 | 8.44 | 0.47 | 0.10 |
| depleted_start | yes | 8.20 | 8.09 | 2.31 | −24.97 | 0.11 |
| noise | yes | 8.58 | 8.49 | 7.89 | −1.06 | 0.10 |
| recruitment_shocks | yes | 8.09 | 8.06 | 5.93 | −2.57 | 0.03 |
| aggressive_entry | yes | 8.58 | 8.37 | 7.89 | −1.67 | 0.22 |

- **Every scenario is feasible.** Full charge recovers 100% of episodes from 0.2K, even with an all-aggressive fleet at τ_max = 3.
- **The room a governor that infers the fleet could win grows with the shift.** The informed reference's lead over the tuned stock rule goes from 0.10 on the training mix to 1.17 with an all-aggressive fleet.
- **The constant charge doesn't survive the shifts.** Adaptive feedback is fragile: it depletes the stock in 14% (`aggressive_heavy`), 22% (`aggressive_only`) and 52% (`depleted_start`) of episodes.
- **Official numbers** come from Sean's held-out evaluation (seeds 100,000 and up). This table is a preview.

**Figures and tables:** `python -m pilots.figures` writes `report/figures/episode.pdf` and `report/tables/{parameters,baselines,change_effect}.tex`. A grouped bar chart across scenarios was tried and dropped. The constant's large negative returns squash the scale, and Sean's main results figure makes the same comparison with the learned governors included.

## Recruitment shocks: an evaluation scenario, not part of training (2026-11-25)

Ahad asked whether the simulator is realistic without noise in the fish population. In Reed (1979) and Ju et al. (2025), both in our literature survey, the stock is stochastic. Our survey chose deterministic regrowth on purpose, to isolate uncertainty about harvester behavior, and that choice is why the charge goes flat once the stock is on target. Claude tested Reed-style shocks with scratch scripts, on 100 episodes, seeds 10,300–10,399:

| Shock log-sd | Informed | Tuned stock rule | Adaptive | PPO (trained without shocks) | Charge movement after step 20 |
|---|---|---|---|---|---|
| 0 | 8.80 | 8.70 | 8.22 | 8.65 / 8.70 | 0.008 |
| 0.1 | 8.60 | 8.46 | 7.44 | 8.48 / 8.53 | 0.41 |
| 0.2 | 8.01 | 7.99 | 5.52 | 7.81 / 7.85 | 0.74 |
| 0.3 | 6.92 | 7.01 | 3.26 | 6.23 / 6.10 | 0.79 |

- **The charge adjusts every season.** Shocks make the charge move 50–100 times more after step 20.
- **The K/2 escapement reference stops being optimal.** At 0.3 the tuned stock rule beats it, as Reed's theory allows.
- **Training with shocks didn't help.** A PPO trained with shocks at 0.2 (300k steps, one seed, default settings) scored 7.81 against the stock rule's 7.99, a difference of −0.18 ± 0.02.

So training stays deterministic, as in the proposal, and the shocks become the `recruitment_shocks` evaluation scenario. That's a robustness test of realism, it costs no retraining, and its episodes show an active charge.

## Left open for review

- The grid resolutions. They were first tries, chosen to finish in under a minute on 8 cores, and the report should say so.
- Grid edges: only the stock rule's τ_top sits on an edge, and that edge is τ_max, the most the env allows, so nothing needs extending.
