# Design: fleet changes and the pilot runs

Status: approved by Ahad on 2026-11-22. Written by Claude Code from that day's conversation; it builds on `docs/design/fishery-env.md`. Revised by Claude on 2026-11-25, after a pre-check and before any sweep ran: the controllers, the criteria, the search and who writes what. Ahad deferred these calls to Claude. See "Pre-check (2026-11-25)". The sweep ran the same evening, and its outcome is in "Results (2026-11-25)".

## Intent

Ahad wants parameters under which the learned governor visibly learns something:

- intervening clearly beats not intervening;
- the charge adapts to what the harvesters do instead of settling on one number;
- every value is easy to defend from actual runs, and realistic for a two-person project with 12 days left.

A quick check with today's placeholder values (100 training episodes, γ = 0.99, nothing saved) gave these returns:

| Controller | Discounted return |
|---|---|
| Best single constant charge (τ = 1.5) | −1.30 |
| Best constant charge for each episode, picked with hindsight | 6.27 |
| Informed escapement reference, which knows a, b and S | 8.28 |

Two things follow from these numbers:

- **Adapting is worth a lot.** Most of the +9.6 gap comes from matching the charge to the episode's fleet. The best constant charge differs by up to 1.38 between fleets.
- **With a fleet that stays fixed for the whole episode, a good charge goes flat early.** The reference's charge moves about 0.044 per step over steps 0–19 and about 0.005 per step after step 100. A single episode's charge plot therefore looks flat after the start.

The fix is to let the fleet change during training episodes. That promotes the proposal's stretch goal, an unannounced population change in the middle of an episode, into the main experiment.

## Goals, non-goals, anti-goals

Goals:

- A training episode can contain one unannounced fleet change, so a good governor has to notice it and adjust its charge.
- The pilot runs choose every open parameter by stated criteria, measured over many seeded episodes. The search space, the trial count and the chosen values are saved.
- Before Sean's main runs, there is evidence that adapting pays off and that PPO with default settings learns to beat the best constant charge.

Non-goals:

- Harvesters that respond to the charge (an "open access" fleet that joins when fishing pays and leaves when charged). Considered and rejected, for time.
- Calibrating to a real fish species. Units stay normalized, with K = 1.
- Tuning RL hyperparameters. That's Sean's work.

Anti-goals, which would count as failure even if the code works:

- Any change to the observation or action spaces. The governor still sees only S/K, past catches and past charges, and nothing announces a change.
- A parameter value without a logged reason.
- A shifted test population where recovery is impossible in most episodes.

## Approaches considered

1. **Keep the formulation and only tune parameters.** This is the cheapest option. The governor still has to infer the fleet, but each episode's charge plot is flat after the start.
2. **Chosen: the fleet can change within an episode.**
   - It's realistic: vessels enter and leave real fisheries.
   - The charge visibly responds within an episode.
   - It sharpens the comparison between PPO's 5-step history and RecurrentPPO's learned memory.
   - It's already in the proposal as the stretch goal, and it reuses the `replace_harvesters` hook.
   - The interface Sean builds against stays the same apart from two new `info` keys.
3. **A fleet that responds to the charge.** This is the most realistic and the most dynamic option, but it's a new model to build and validate with 12 days left.

Within approach 2, the governor **trains** with fleet changes. This is Claude's call, made after Ahad said "do what you recommend". The governor is then tested on unseen mixtures and on change patterns it never saw in training. Testing only on changes would keep the stretch goal's original framing. The risk is that a governor trained on fixed fleets might never learn to adjust, which is the opposite of what Ahad wants.

## The fleet-change model

At every reset, the env draws the episode's change schedule from `self.np_random`, in this order:

1. **Whether the episode has a change:** yes with probability `fleet_change_prob`.
2. **The step t_c at which it happens:** an integer drawn uniformly from `fleet_change_window` = [lo, hi), as `lo + int(rng.random() * (hi - lo))`. That's one draw whatever the window. `rng.integers(lo, hi)` would use no randomness at all when the window is a single step, so a scenario with a change at a fixed step would get a different S₀ for the same seed.
3. **Which harvesters leave:** each one independently, with probability `fleet_turnover`.
4. **The newcomers:** a full population of N, drawn with `sample_population` from the change spec. By default, the change spec is the episode's own spec. Only the slots of the harvesters who leave are used.

All four values are drawn on every reset, whether or not a change happens. The number of random draws therefore never depends on the outcome, and a config with changes turned off still gives the same population and S₀ for each seed.

The schedule is drawn after the population and before S₀. A seed therefore gives the same harvesters and the same schedule whether S₀ is drawn or set through `options["initial_stock"]`.

The change happens if the episode has one and at least one harvester leaves. Then, at the start of step t_c (before the requests are computed), `replace_harvesters` swaps in the newcomers, and that step's `info["fleet_changed"]` is True. Otherwise nothing changes, and `reset`'s `info["fleet_change_step"]` is None.

The observation stays the same. The governor can only notice the change through the catches that follow.

## Interface changes

| Item | Change |
|---|---|
| `FisheryConfig` | Three new fields: `fleet_change_prob` (0 ≤ p ≤ 1); `fleet_change_window` (integers with 0 ≤ lo < hi ≤ `max_steps`); `fleet_turnover` (0 ≤ ρ ≤ 1). The defaults are the training setting, so changes are on unless a config turns them off. They start as placeholders, `fleet_change_prob=0.5`, `fleet_change_window=(50, 150)` and `fleet_turnover=0.5`, until the pilots set them. |
| `FisheryEnv(...)` | A new keyword, `change_population: PopulationSpec \| None = None`. It's the spec newcomers are drawn from; None means the episode's own spec. Evaluation scenarios use it, for example a spec with only aggressive harvesters to model aggressive entry. |
| reset `info` | A new key, `fleet_change_step`: an int, or None if there's no change. Analysis only. |
| step `info` | A new key, `fleet_changed`: a bool that's True only on the step where the change happens. |
| `population_params` | Already returns the current fleet, so the informed reference sees the change. |
| `replace_harvesters` | `type_name` may now also be a list with one name per index, because newcomers can be of different types. Evaluation scripts can still call it directly to make a change at an exact step. |

Nothing else changes. `CLAUDE.md` (its environment spec says the fleet is fixed within an episode) and `docs/design/fishery-env.md` (its interface table) are updated to match. The validation tests for depletion and recovery on the fixed stand-in population set `fleet_change_prob=0` explicitly. The bookkeeping test keeps changes on, so it also checks the bookkeeping across a change.

## The informed reference, moved up from Tuesday

The pilots need the informed reference, so Ahad writes it now, as a controller using the call shape proposed in PR #1:

```python
action, state = controller.predict(obs, state=None, episode_start=None)
```

- **What it holds:** the env, so it can read `population_params`.
- **What it does:** at each step, it reads S_t from the observation. On a fine grid of charges, it picks the cheapest one whose catch is closest to max(0, S_t − X*), with X* = K/2. That's the spec's definition.
- **What it ignores:** demand noise, which it can't know.

It goes in `fishery/controllers.py`, where Tuesday's baselines will also live.

## The pilot runs

### Controllers

- **No charge** (τ = 0) and **full charge** (τ = τ_max).
- **Constant charges** on a grid with steps of τ_max / 16.
- **The hindsight constant:** for each episode, the best grid constant for that episode.
- **The informed reference.**
- **The frozen reference:** the informed reference using the fleet it saw at reset, never updated. In change episodes, its gap to the informed reference shows what ignoring a change costs.
- **The fleet-blind rule** (added 2026-11-25): the informed reference's escapement rule, but with the training mix's average fleet in place of the episode's fleet. Each type sits at the midpoint of its ranges and is weighted by its expected count (6 ordinary and 2 aggressive for `TRAINING`). It reads only S, so it's a stock-dependent rule that needs no tuning. Its gap to the informed reference is what knowing the hidden fleet is worth.

### Metrics

Each is computed per configuration, over a fixed set of seeds:

- **Return:** the mean discounted return (γ = 0.99) for each controller, with its standard error across episodes.
- **Depletion rate:** the share of episodes in which S ever falls below S_crit.
- **Recovery rate:** the share of episodes, started at S₀ = 0.2K and run at τ_max, that meet the spec's recovery definition (S ≥ K/2 for 10 consecutive steps).
- **Benefit and intervention cost** of the informed reference, as discounted sums.
- **How much the informed reference's charge moves:**
  - the mean |Δτ| over steps 0–19, and over the rest of the episode;
  - the spread of its settled charge (at step 199) across episodes;
  - in change episodes, the jump |mean τ over [t_c + 30, t_c + 50) − mean τ over [t_c − 20, t_c)|.
- **The fleet gap** (added 2026-11-25): the informed reference's return minus the fleet-blind rule's, paired over the same seeds. It's measured on `TRAINING` and on `AGGRESSIVE_HEAVY`, both with changes.

### Criteria

These are Claude's proposal. They were revised on 2026-11-25, after the pre-check below and before any sweep ran, and they stay fixed from now on. "Beats" means the mean paired difference over the same seeds is more than two standard errors.

| # | Criterion | Measured on | Pre-check at today's values |
|---|---|---|---|
| 1 | With no charge, ≥ 95% of episodes deplete; at full charge, ≥ 95% recover from 0.2K | `TRAINING`, fixed fleet | 100% and 98% (Nov 22) |
| 2a | Room to adapt: the informed reference beats the best constant charge by ≥ 5 | `TRAINING`, with changes | 10.4 |
| 2b | Room to infer: the informed reference beats the fleet-blind rule, both in-distribution and on the shift | `TRAINING` and `AGGRESSIVE_HEAVY`, with changes | 0.12 ± 0.01 and 2.08 ± 0.74 |
| 3 | Fishing is worth more than regulating: the informed reference's benefit exceeds its intervention cost | `TRAINING`, with changes | to measure |
| 4 | Reported, not pass/fail: the share of change episodes where the informed reference's charge jumps by ≥ 0.1 τ_max, and what ignoring the change costs (the informed − frozen gap) | `TRAINING`, with changes | 39%; 0.033 ± 0.006 |
| 5 | The zero-shot shift is feasible: at full charge, ≥ 80% of `AGGRESSIVE_HEAVY` episodes recover from 0.2K | `AGGRESSIVE_HEAVY`, fixed fleet | 78% (Nov 22) |
| 6 | A default PPO learns: it beats the best constant charge on held-out seeds. Its jump share is reported as in criterion 4. | `TRAINING`, with changes | after the freeze |
| 7 | Noise matters but doesn't swamp the problem: σ is the smallest value tried that lowers the best constant charge's return by ≥ 1, as long as criterion 2 still holds at that σ | `TRAINING`, with changes | to measure |

### Pre-check (2026-11-25)

Before writing the criteria code, Claude ran a quick check at today's values. It used 200 episodes (seeds 0–199) and scratch scripts, and none of it is saved as a pilot result. The official numbers come from the sweep.

| Discounted return | `TRAINING`, with changes | `AGGRESSIVE_HEAVY`, with changes |
|---|---|---|
| Informed reference | 8.20 ± 0.05 | 4.19 ± 1.08 |
| Fleet-blind rule | 8.07 ± 0.06 | 2.11 ± 1.30 |
| Best constant charge (τ = 1.75, the best on `TRAINING`) | −2.16 ± 0.39 | −9.61 ± 1.97 |
| Informed − fleet-blind, paired | 0.12 ± 0.01 | 2.08 ± 0.74 |

What it showed:
- **The old criterion 4 couldn't pass.** Ignoring a change cost 0.033 ± 0.006, against a threshold of 1, and the jump share was 39%, against 50%.
  - It also failed at p = 1 and ρ = 0.75 (0.044, 42%), and at τ_max = 4 (0.041, 18%).
  - r = 0.3 reached a 55% jump share, but its gap of 0.31 came from one depleted episode.
- **The reason: stock feedback.** The frozen and fleet-blind rules still read S at every step, so a wrong guess about the fleet only shifts the escapement a little, and the next step corrects it. Near X* = K/2 the growth curve is flat (its slope is zero at the peak), so a small escapement error costs very little.
- **The old criterion 2 measured the wrong thing.** It compared the informed reference with the best constant, which credits stock feedback, not inference of the hidden fleet. Criterion 2b now measures the inference directly.
- **The shift is different.** On `AGGRESSIVE_HEAVY`, the average-fleet guess is always wrong in the same direction, and knowing the fleet pays about 2.

For the report: on the training mix, a stock-dependent rule should come close to the informed reference. A learned governor's advantage over that baseline is therefore expected mainly under the zero-shot shift.

### Search

One factor is varied at a time, with 200 episodes per point (seeds 0–199). It runs in three stages (revised 2026-11-25):

1. **τ_max first,** with everything else at today's values. τ_max decides whether the stock can recover at all (criteria 1 and 5), and criterion 5 fails at today's τ_max = 2 (78%). A search centered on a failing value would fail for every other factor too.
2. **The other factors,** one at a time, around the chosen τ_max.
3. **A confirmation run** of all the chosen values together, then **σ**, at those values.

The rule for each factor:
- A value must pass criteria 1, 2a, 2b, 3 and 5.
- If several values pass, today's value wins, to keep changes to a minimum.
- If today's value fails, the passing value with the largest in-distribution fleet gap wins: the most room to learn something a stock rule can't.

`pilots/run_pilots.py` applies this rule mechanically and writes the result to `chosen.json`.

| Parameter | Values tried | Today |
|---|---|---|
| τ_max | 2, 3, 4 | 2 |
| c | 0.01, 0.025, 0.05, 0.1 | 0.05 |
| λ | 0.5, 1, 2 | 1 |
| r | 0.3, 0.5, 0.8 | 0.5 |
| `fleet_turnover` | 0.25, 0.5, 0.75 | new |
| `fleet_change_prob` | 0.5, 1.0 | new |
| σ (only for the noise condition) | 0, 0.005, 0.01, 0.02 | 0 |

Some values are kept as first tries, and reported that way, unless a criterion fails: K = 1, the (a, b) ranges, the 75/25 mixture, and the change window [50, 150).

That's about 20 configurations, and the scripted sweep takes minutes.

### The learnability check

With the chosen values, train SB3 `PPO("MlpPolicy", env)` with its default hyperparameters:

- `history_len=5`, 300,000 steps (about 3 minutes), 2 seeds;
- evaluated on held-out seeds 10,000–10,099.

If it doesn't beat the best constant charge, repeat at 1,000,000 steps before changing any parameter. RecurrentPPO is skipped in the pilots, since it takes about 25 minutes per 300,000 steps, unless there's time.

**Seed ranges:** the pilots use seeds 0–9,999 and 10,000–10,099. Sean's held-out evaluation should use seeds from 100,000 up, so nothing overlaps.

### Outputs

- **`pilots/run_pilots.py`** runs the sweep, and **`pilots/ppo_check.py`** runs the learnability check. Run both from the repo root, as `python -m pilots.run_pilots`.
- **`pilots/results/sweep.csv`** has one row per configuration and controller, with the metrics.
- **`pilots/results/chosen.json`** records the search space, the trial count, the chosen values, and the criterion that picked each.
- **The chosen values become the `FisheryConfig` defaults,** and the parameter table in `docs/design/fishery-env.md` is updated.

### Results (2026-11-25)

The final run, `python -m pilots.run_pilots --episodes 200`, ran 17 configurations in 241 s on 8 cores, at the clean commit `36265c8`. It used the fixed informed reference (see "Fixes from the PR #3 review") and the override below. The numbers here come from that run (`pilots/results/chosen.json`, `criteria.csv` and `sweep.csv`), except where another file is named. Earlier runs that evening made the same decisions.

| Parameter | Tried | Chosen | Why |
|---|---|---|---|
| τ_max | 2, 3, 4 | **3** | 2 fails criterion 5: only 77.5% of `AGGRESSIVE_HEAVY` episodes recover at full charge. 3 and 4 both pass every gate. 3 has the slightly larger fleet gap (0.113 vs 0.106, within one SE) and is the smaller change. |
| c | 0.01, 0.025, 0.05, 0.1 | 0.05 | today's value passes every gate |
| λ | 0.5, 1, 2 | 1 | today's value passes every gate |
| r | 0.3, 0.5, 0.8 | 0.5 | today's value passes every gate (for r = 0.3, see below) |
| `fleet_turnover` | 0.25, 0.5, 0.75 | 0.5 | today's value passes every gate (it applies only when changes are on) |
| `fleet_change_prob` | 0.5, 1 | **0**, overridden | The rule kept today's 0.5. Claude overrode it after the sweep (see "Decision after the pilots"). |
| σ (noise scenario only) | 0, 0.005, 0.01, 0.02 | 0.02 | Criterion 7 found no value, so the fallback rule picked it (see below). |

Kept as first tries, because no criterion failed: K = 1, the (a, b) ranges, the 75/25 mixture and the change window [50, 150).

The confirmation run uses the values actually used (with no fleet changes) on 200 episodes, seeds 0–199, and passes every gate:

| Controller | Discounted return |
|---|---|
| Informed reference | 8.66 ± 0.04 |
| Fleet-blind rule | 8.55 |
| Hindsight constant (the best grid charge for each episode) | 6.10 |
| Best constant charge (τ = 1.875) | −1.04 ± 0.11 |
| No charge | −84.2 |

- **Room to adapt (2a):** informed − best constant = 9.71 ± 0.15.
- **Room to infer (2b):** informed − fleet-blind = 0.111 ± 0.010 on `TRAINING`, and 4.53 ± 1.29 on `AGGRESSIVE_HEAVY` (7.77 vs 3.24). On the shift, the fleet-blind rule depletes the stock in 4.5% of episodes, and the informed reference in none.
- **Validation (1 and 5):** with no charge, 100% of episodes deplete. At full charge, 100% recover from 0.2K, on both mixes.
- **Fishing beats regulating (3):** the informed reference's benefit is 9.59, and its cost 0.93.
- **Reported (4):** training has no fleet changes now, so there's no jump share to report. With random turnover at p = 0.5, the jump share was 23%, and ignoring a change cost 0.032 (`change_effect.json`).
- **Learnability (6), from `python -m pilots.ppo_check --timesteps 300000 --seeds 0 1` (`ppo_check.json`):** PPO with default settings, trained on the fixed fleet, passes.
  - On held-out seeds 10,000–10,099, it scores 8.74 ± 0.06 (seed 0) and 8.81 ± 0.07 (seed 1). The informed reference scores 8.89 ± 0.06 and the best constant charge −1.55 ± 0.15, so PPO beats the constant by 10.3 ± 0.2.
  - Each seed trained in about 2 minutes (2,100–2,600 steps/s). Getting within 0.1–0.15 of the informed reference that fast fits the pre-check: on the training mix, a stock rule is nearly enough.
  - An earlier run that evening, with random turnover in training, gave 8.78 and 8.81, so turnover made no difference here either.

Two calls beyond the rule (Claude's, since Ahad deferred them):
- **r stays at 0.5, as the rule says, after a check.**
  - In the sweep (stage 2, at p = 0.5), the fleet gap at r = 0.3 was 1.77 ± 0.80, 15 times its value at r = 0.5, which looked like more room to infer.
  - `python -m pilots.gap_tails --episodes 400` (`gap_tails.json`, at the values used) shows a tail effect. The mean gap is 1.22 ± 0.47 at r = 0.3, but the median is 0.022, smaller than the 0.070 at r = 0.5. The mean comes from the 1.5% of episodes in which the fleet-blind rule collapses the stock.
  - A learner would see that signal in about 2% of episodes, so r = 0.3 gives a noisier learning problem, not a better one.
- **σ = 0.02 for the noise scenario, by a fallback rule added after the sweep.**
  - Criterion 7 found no qualifying σ. Noise up to 0.02 didn't lower the best constant charge's return; it went from −1.04 at σ = 0 to −0.84 at 0.02.
  - The reason: the zero floor on requests turns symmetric noise into extra expected catch near a harvester's shut-off charge.
  - The fallback (`pilots.criteria.fallback_sigma`) takes the largest σ tried at which criterion 2 still holds. That's 0.02, which lowers the informed reference's return by 0.22. The report must say that this rule came after the sweep. Training keeps σ = 0.

### Decision after the pilots: train on a fixed fleet (2026-11-25)

Ahad asked whether the fleet change of Nov 22 had the effect it was meant to have. `python -m pilots.change_effect --episodes 200` (`change_effect.json`) answers it on the same seeds, at the values used:

| `fleet_change_prob` | 0 | 0.5 | 1 |
|---|---|---|---|
| Informed reference | 8.663 | 8.663 | 8.683 |
| Fleet-blind rule | 8.551 | 8.550 | 8.571 |
| Fleet gap (knowing the fleet is worth) | 0.111 | 0.113 | 0.113 |
| Late charge movement, mean \|Δτ\| per step | 0.007 | 0.008 | 0.008 |
| Cost of ignoring a change (informed − frozen) | – | 0.032 | 0.033 |
| Hindsight constant | 6.10 | 5.60 | 5.29 |

None of the three intended effects appeared:
- **The charge still goes flat.** Late charge movement goes from 0.007 to 0.008 per step.
- **Nothing forces a governor to notice the change.** Ignoring it costs 0.03.
- **The hidden fleet doesn't matter more.** The fleet gap stays at 0.11.

The only effect is on a single charge per episode, even one chosen with hindsight, which gets worse (6.10 down to 5.60). That doesn't touch any controller that reads the stock.

The reason is that random turnover draws the newcomers from the same mix as the harvesters who leave. Total demand barely changes on average, and stock feedback corrects whatever mismatch is left.

A systematic change is different. In **aggressive entry**, at step 100 each harvester leaves with probability 0.5, and every newcomer is aggressive. There, ignoring the change costs 0.93 ± 0.30, about 30 times as much, and the fleet-blind rule falls 0.31 ± 0.11 behind the informed reference.

So training goes back to the proposal's fixed fleet within an episode (`fleet_change_prob = 0`). The sweep records this as an override (`OVERRIDES` in `pilots/run_pilots.py`, and `overrides` in `chosen.json`), next to the rule's value of 0.5. The confirmation and σ runs use the overridden config. Aggressive entry becomes an evaluation scenario: the proposal's stretch goal, now with evidence that it tests adaptation. For the report, this is a finding rather than a deviation: random turnover in training didn't change anything for controllers that read the stock.

### Fixes from the PR #3 review (2026-11-25)

- **The informed reference was one step behind every fleet change.** It read `population_params` before `step()` swapped the harvesters, so on step t_c it set the charge for the fleet that was leaving. It now reads `FisheryEnv.fleet_for_next_step`, which includes a change that's due. The frozen reference also recaptures its fleet at step 0, so a loop that never passes `episode_start` doesn't keep an old fleet.
- **Short episodes were rejected.** The change window has to fit in the episode only when changes are on, so `FisheryConfig(max_steps=100, fleet_change_prob=0)` is valid.
- **Smaller fixes:**
  - `change_jump` windows that don't fit are skipped and counted (`jump_skipped`);
  - the σ that's used is recorded in `chosen.json`;
  - the sweep records its git state before writing its outputs.

## Who writes what

Claude:
- this doc and the plan;
- the new config fields, with their validation;
- the stubs, in the homework format, for drawing and applying the change, the informed reference and the pilot metrics;
- the API tests for the new interface;
- the harness plumbing in `pilots/run_pilots.py`, meaning the loop over configurations and writing the results.

Claude also reviews each task with break-it checks.

Ahad:
- drawing and applying the fleet change;
- the informed reference.

Revised 2026-11-25: Ahad now defers to Claude's judgment on the split, so Claude also writes the following, and Ahad reviews it:
- the pilot metrics, the criteria and the harness;
- the fleet-blind rule;
- running the sweep and the PPO check, and choosing the values by the rule above.

The harness reuses Sean's `evaluation/` package (the episode loop, the discounted return, depletion and recovery), so the pilots and the final evaluation compute each metric the same way.

## Schedule

- **Sun Nov 22, evening:** approve this doc and the plan, then build the fleet-change feature until its tests pass.
- **Mon Nov 23:** the informed reference, the pilot metrics, the sweep, choosing the values, and the PPO check. Then PR #2.
- **Tue Nov 24:** the four baselines and Handoff 2, as planned.

`TASKS.md` changes to match:
- the pilot runs and the informed reference move to Mon Nov 23;
- the stretch goal is marked as promoted;
- a new item covers the fleet-change feature.

## For the report

- Clearly mark the change from the literature survey: (a_i, b_i) are no longer fixed for the whole episode, because some training episodes contain one unannounced fleet change. Give the pilot evidence as the reason.
- Find, check and cite a source on fleet turnover or "effort creep" in real fisheries.
- For each chosen value, give the criterion that picked it and point to `chosen.json`.

## Left to the builder

Variable names inside methods, the exact grid resolution for the reference, whether the harness runs in parallel, and plot styles.
