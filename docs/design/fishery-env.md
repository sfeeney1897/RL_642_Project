# Fishery environment: design

Date: 2026-11-21 · Owner: Ahad · Status: approved by Ahad on 2026-11-21

Spec: `report/lit_survey.tex`, sections "Problem Formulation" and "Simplest First Result". This doc covers only what the spec leaves open.

This is a snapshot of the design as approved. After the pilot runs, the real parameter values live in `fishery/config.py`. Update this doc only if the interface table changes.

## Intent

Build the spec's fishery simulator as one Gymnasium environment. Sean's PPO and RecurrentPPO training and Ahad's baselines all run on it, so every controller faces identical dynamics. It is built homework-style: Claude scaffolds stubs and boilerplate, and Ahad writes the model logic and the test assertions.

- **Goals:** dynamics exactly as specified; an interface Sean can build against from Handoff 1 onward; the validation tests the spec lists.
- **Non-goals for this task:** tuning parameters (pilot runs, Sun Nov 22), baselines and the informed reference (Tue Nov 24), evaluation scenarios (Sun Nov 29), the DP reference, rendering.
- **Anti-goals:** physics implemented anywhere other than `fishery/dynamics.py`; any code path that sets `terminated=True`; an observation that leaks harvester parameters or the time step.

## Approaches

- **A. Pure dynamics functions plus one env class with `history_len` (chosen).** The physics can be tested directly, and the informed reference reuses the env's own functions.
- B. One-step env plus a history wrapper. Gymnasium's frame stacker would repeat the stock, which is not the spec's observation. The observation logic would be split across two classes, and every baseline would need the wrapper too.
- C. All logic inside `step()`. The physics would be testable only through whole episodes, and the informed reference would duplicate the catch logic.

## Decisions

- **The observation uses the actual catch H, not the requested Q.** Ahad decided this on 2026-11-21, based on `lit_survey.tex` lines 753–758.
- **Approach A.** Ahad decided this on 2026-11-21.
- **A population's composition is a random draw.** Each harvester's type is drawn independently, with the spec's proportions as probabilities, so the number of each type varies between episodes. Ahad decided this on 2026-11-21, on Claude's recommendation. It matches the spec's mixture training distribution (`lit_survey.tex` lines 584–589), it gives the governor a hidden demand level to infer from its catch history, and it makes the zero-shot shift a change in the mixture proportions.
- **The observation history starts as zeros at reset:** no catch and no charge before the first step. Ahad decided this on 2026-11-21, on Claude's recommendation. An unregulated pre-history would show the population's total demand in the first observation, which is what the governor is meant to infer. Zeros reveal only how many of the first k steps have passed, which RecurrentPPO can also infer because its memory is reset at every episode start.
- **The code is written from scratch.** Only the stub format comes from the course homework repo, not any of its code. The homework license forbids publishing solutions, and reused prior work would have to be cited as such. Agreed on 2026-11-21.
- Claude's calls, open to correction:
  - Units are normalized, with `K = 1` by default.
  - `FisheryConfig` is a frozen dataclass. Variants come from `dataclasses.replace` and are logged with `dataclasses.asdict`.
  - The env clips `u` to [-1, 1], because baselines may pass raw values.
  - The env counts its own steps and truncates at `max_steps`. It is registered as `Fishery-v0` without a `TimeLimit` wrapper.
  - Placeholder parameter values (below) are chosen so the validation conditions hold. Pilot runs replace them.

## Interface (what Sean builds against)

```python
env = FisheryEnv(config=FisheryConfig(), population=TRAINING, history_len=5)
env = gymnasium.make("Fishery-v0", history_len=1)  # equivalent, via the registry
```

| Item | Contract |
|---|---|
| Action | `Box(-1, 1, (1,), float32)`. The env clips `u`, then maps it to `tau = (tau_max / 2) * (u + 1)`. |
| Observation | `Box(0, 1, (1 + 2k,), float32)` with `k = history_len`: `[S/K, H[t-1]/K, ..., H[t-k]/K, tau[t-1]/tau_max, ..., tau[t-k]/tau_max]`, most recent first. `k = 5` gives 11 values (PPO); `k = 1` gives 3 values (RecurrentPPO). At reset the history is all zeros, so the first observation is `[S_0/K, 0, ..., 0]`. |
| Episode end | `truncated=True` after `max_steps` (200) steps. `terminated` is always `False`. |
| `reset(seed, options)` | `S_0 ~ U[0.2K, K]` unless `options["initial_stock"]` gives `S_0` (same units as K). The population is resampled from the spec on every reset, then the episode's fleet-change schedule is drawn, then `S_0`. A seed therefore gives the same harvesters and schedule whether `S_0` is drawn or set. |
| Fleet change | At most one per episode, unannounced: with probability `fleet_change_prob`, at a step drawn from `fleet_change_window`, each harvester leaves with probability `fleet_turnover`, and newcomers drawn from `change_population` (default: the episode's own spec) take the leavers' places. Configs that differ only in these settings give the same population and `S_0` for a seed. **Off in training** (`fleet_change_prob = 0` since 2026-11-25). Evaluation scenarios turn it on. See `docs/design/fleet-changes-and-pilots.md`. |
| reset `info` | `stock`, `a`, `b`, `types`, `fleet_change_step` (the change step, or None). These are for analysis only; controllers other than the informed reference must not read them. |
| step `info` | `stock` (S_t, before harvest), `charge` (tau_t), `requests` (q, shape N), `total_request` (Q), `harvests` (h, shape N), `total_harvest` (H), `escapement` (X), `next_stock` (S_t+1), `benefit`, `intervention_cost`, `depletion_penalty`, `depleted` (S_t+1 < S_crit), `fleet_changed` (True only on the change step) |
| Privileged access | `env.unwrapped.population_params` returns `(a, b)` for the current fleet, so it reflects a change. Only the informed reference may use it. |
| Manual changes | `env.unwrapped.replace_harvesters(indices, a, b, type_name)` swaps harvesters mid-episode. `type_name` is one name, or one per index. The scheduled change uses it, and evaluation scripts can call it for a change at an exact step. |
| Constructor | `FisheryEnv(config=None, population=None, history_len=5, render_mode=None, change_population=None)`. `gymnasium.make("Fishery-v0", ...)` passes the same keywords. |

The reward is `benefit - intervention_cost - depletion_penalty`, using the already-weighted terms in `info`. That way Sean's metrics (cost, depletion rate, recovery time, Gini of cumulative harvest) all come from the step `info` without re-deriving anything.

## Parameters

| Parameter | Value | Source |
|---|---|---|
| N | 8 | spec |
| Episode length | 200 | spec |
| ε | 0.05 | spec |
| S_crit | 0.1 K | spec |
| S_0 (training) | U[0.2 K, K] | spec |
| Benefit | `"log"`, with a `"linear"` variant | spec |
| K | 1.0 | first try, kept by the pilots (K = 1 normalizes the units) |
| r | 0.5 | pilots (2026-11-25): today's value passed every criterion |
| tau_max | **3.0** | pilots (2026-11-25): 2.0 failed criterion 5 (77.5% of `AGGRESSIVE_HEAVY` episodes recovered at full charge, against 80%) |
| c | 0.05 | pilots: today's value passed |
| λ | 1.0 | pilots: today's value passed |
| σ | 0.0 in training; 0.02 in the noise scenario (`fishery.config.NOISE_SIGMA`) | Claude's call: criterion 7 found no qualifying σ |
| `growth_noise_sigma` | 0.0 in training; 0.2 in the `recruitment_shocks` scenario (`RECRUITMENT_SIGMA`) | Claude's call (2026-11-25), as an evaluation scenario only; see `docs/design/baselines-and-scenarios.md` |
| `fleet_change_prob` | **0.0** (training) | pilots: the rule kept 0.5, and Claude overrode it after the sweep, because random turnover had no measurable effect (`pilots/results/change_effect.json`; added 2026-11-22) |
| `fleet_change_window` | [50, 150) | first try, kept by the pilots (added 2026-11-22) |
| `fleet_turnover` | 0.5 | pilots: today's value passed (added 2026-11-22) |

These are the `FisheryConfig` defaults. The pilot sweep on 2026-11-25 set them by the rule in `docs/design/fleet-changes-and-pilots.md`. `pilots/results/chosen.json` has the search space, the trial count and the reason for each value, and that doc's "Results" section summarizes them. With r = 0.5, the largest sustainable catch is rK/4 = 0.125 per step. Expected total demand is about 0.30 at tau = 0 (0.42 for `AGGRESSIVE_HEAVY`), so the stock depletes without a charge. At tau_max = 3 it's 0.0011 (0.0033), so the stock can recover from 0.2 K.

## Populations

`HarvesterType(name, a_range, b_range)` and `PopulationSpec(name, types, proportions)`. A population is sampled on each reset and fixed within the episode.

| Type | a | b | Shut-off charge a/b |
|---|---|---|---|
| ordinary | U[0.02, 0.04] | U[0.03, 0.06] | 0.33–1.33 |
| aggressive (higher demand, less responsive) | U[0.04, 0.08] | U[0.02, 0.04] | 1–4 |

In `TRAINING`, each harvester is ordinary with probability 0.75 and aggressive with probability 0.25, so a population of 8 has 2 aggressive harvesters on average but sometimes none and occasionally 4 or more. `AGGRESSIVE_HEAVY` uses 0.25 and 0.75 and is the first zero-shot shift; the other shifts come with the evaluation-scenarios task. All values are placeholders for the pilots.

## Files

```
fishery/__init__.py      exports; registers Fishery-v0
fishery/config.py        FisheryConfig
fishery/dynamics.py      requests, catch_and_allocate, regrowth, reward_terms
fishery/populations.py   HarvesterType, PopulationSpec, TRAINING, AGGRESSIVE_HEAVY, sample_population
fishery/env.py           FisheryEnv
tests/test_dynamics.py   physics checks
tests/test_env.py        API checks: Gymnasium and SB3 env checkers, truncation, seeding
tests/test_scenarios.py  depletion at tau = 0, recovery under a feasible charge
tests/test_populations.py  population sampling
tests/conftest.py        shared test fixtures (a fixed population, make_env, rollout)
pytest.ini               test paths
```

## Who writes what

- **Claude (scaffolding):** the files above, plus the config, the spaces, assembling `info`, registration, the env-checker tests, the test fixtures, and the `replace_harvesters` hook. Every TODO uses the homework's stub format: a one-line summary, a `Use:` list of exactly what the function may touch, a `Returns:` line, then the boxed `#   YOUR IMPLEMENTATION HERE   #` banner and `pass`. Stubs don't use `raise NotImplementedError`.
- **Ahad (the TODOs):** the four dynamics functions, population sampling, initializing the history in `reset`, the body of `step`, and the assertions in the physics, population and scenario tests.

Two of Ahad's TODOs are modeling choices the report must justify:

1. **What fills the observation history at reset,** before any step has happened. Decided on 2026-11-21: zeros (see Decisions).
2. **How a population's composition is drawn:** the exact proportions every episode (for example, 2 of 8 aggressive) or a random draw each episode. Decided on 2026-11-21: the random draw (see Decisions).

## Done means

All tests pass under `.venv/bin/python -m pytest`, including both env checkers for `history_len` 5 and 1, and Sean can create the env with `gymnasium.make("Fishery-v0")`. That is Handoff 1.

## Commits

Claude's scaffolding goes in its own commits with a `Co-Authored-By: Claude` trailer. Ahad commits the TODO implementations. That way `git log` records who wrote what, which serves the syllabus's AI-disclosure requirement and the record keeping Student Rule 20.1.2.3 asks for.
