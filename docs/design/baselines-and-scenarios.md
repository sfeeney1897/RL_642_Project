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
| `aggressive_entry` | at step 100, each harvester leaves with probability 0.5, and every newcomer is aggressive | adapting to an unannounced mid-episode change: the proposal's stretch goal (`pilots/results/change_effect.json`) |

`python -m pilots.scenario_check` writes `pilots/results/scenarios.json`. It previews every scenario on seeds 10,300–10,499: no-charge depletion, recovery at full charge from 0.2K (the feasibility flag), and the returns of the references and the tuned baselines. Sean's evaluation on held-out seeds produces the official numbers.

## Left open for review

- The grid resolutions. They were first tries, chosen to finish in under a minute on 8 cores, and the report should say so.
- Whether the stock rule's best τ_top or thresholds sit on the edge of their grid. The tuning output reports that, and the grid would be extended if so.
