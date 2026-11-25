"""Controllers that set the charge: the informed escapement reference, the fleet-blind
rule used by the pilot runs, and the constant charge. The other baselines go here too.

Every controller has the same call shape as an SB3 model, so evaluation code can run a
trained governor and a baseline the same way:

    action, state = controller.predict(observation, state=None, episode_start=None, deterministic=True)

Design: docs/design/fleet-changes-and-pilots.md ("The informed reference", "Controllers").
AI use: for InformedEscapement, Claude Code wrote the class layout, __init__ and the
docstrings, and Ahad wrote the method bodies. After the PR #3 review (2026-11-25), Claude
changed predict in two ways: it now reads the fleet that fishes next, and the frozen
variant recaptures its fleet at step 0. Claude Code also wrote ConstantCharge and
FleetBlindEscapement (2026-11-25).
"""

from __future__ import annotations

import numpy as np

from fishery import dynamics
from fishery.populations import TRAINING, PopulationSpec


def _action_from_charge(tau: float, tau_max: float) -> np.ndarray:
    """The env action for charge tau: the inverse of dynamics.charge_from_action."""
    u = float(np.clip(2.0 * tau / tau_max - 1.0, -1.0, 1.0))
    return np.array([u], dtype=np.float32)


class ConstantCharge:
    """The same charge on every step.

    ConstantCharge(env, 0.0) is the no-intervention baseline. The constant-charge
    baseline is this class with a tuned tau.

    Args:
        env: the Fishery env, wrapped or not. Only env.unwrapped.config.tau_max is used.
        tau: the charge, in [0, tau_max].
    """

    def __init__(self, env, tau: float):
        tau_max = env.unwrapped.config.tau_max
        if not 0.0 <= tau <= tau_max:
            raise ValueError(f"tau must be in [0, {tau_max}], got {tau}")
        self.tau = float(tau)
        self._action = _action_from_charge(self.tau, tau_max)

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True):
        return self._action.copy(), None


class InformedEscapement:
    """The informed escapement reference (lit_survey.tex, "Baselines").

    It is the only controller that knows every harvester's (a_i, b_i). At each step it
    reads S_t from the observation and, on a fine grid of charges, picks the cheapest
    charge whose catch is closest to max(0, S_t - X*), with X* = target_frac * K. It
    ignores demand noise, which it can't know. It is a reference, not an upper bound.

    frozen=True gives the frozen reference: it keeps the fleet it saw at the start of
    the episode and never updates it. In episodes with a fleet change, its gap to the
    informed reference shows what ignoring the change costs.

    Args:
        env: the Fishery env, wrapped or not. Only env.unwrapped.config,
            env.unwrapped.fleet_for_next_step and env.unwrapped.elapsed_steps are used.
            The last two are PRIVILEGED.
        target_frac: X* / K, the escapement the reference aims for (0.5 in the spec).
        grid_size: how many charges, evenly spaced from 0 to tau_max, it compares.
        frozen: if True, use the fleet captured at the start of the episode.
    """

    def __init__(self, env, target_frac: float = 0.5, grid_size: int = 201, frozen: bool = False):
        if not 0.0 <= target_frac <= 1.0:
            raise ValueError(f"target_frac must be in [0, 1], got {target_frac}")
        if grid_size < 2:
            raise ValueError(f"grid_size must be at least 2, got {grid_size}")
        cfg = env.unwrapped.config
        self.env = env
        self.target_frac = target_frac
        self.frozen = frozen
        self._K = cfg.carrying_capacity
        self._tau_max = cfg.tau_max
        self._epsilon = cfg.epsilon
        self._taus = np.linspace(0.0, cfg.tau_max, grid_size)  # the charge grid, cheapest first
        self._frozen_params = None  # (a, b) captured at the episode start when frozen=True

    def _catch_on_grid(self, S: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        The total catch H at every charge on the grid, for stock S and fleet (a, b),
        with no demand noise.
        Use:
            self._taus: the grid of charges, shape (grid_size,), from 0 to tau_max.
            dynamics.requests(a, b, tau): each harvester's request at charge tau. It
                broadcasts like any NumPy expression, so if tau is a column of charges,
                you get every charge's requests at once, shape (grid_size, N).
            the catch rule from dynamics.catch_and_allocate: H = min(Q, (1 - eps) * S),
                with Q the sum of the requests and eps = self._epsilon.
            Vectorize: no Python loop over the grid. A loop over 201 charges on every
                step makes the pilot sweep about 100 times slower.
        Returns:
            H: array of shape (grid_size,), where H[j] is the catch at self._taus[j].
        """

        tau = self._taus[:, None]                      # (grid_size, 1)
        Q = dynamics.requests(a, b, tau).sum(axis=1)   # (grid_size, N) -> (grid_size,)
        return np.minimum(Q, (1.0 - self._epsilon) * S)

    def _choose_charge(self, S: float, a: np.ndarray, b: np.ndarray) -> float:
        """
        The cheapest grid charge whose catch is closest to the target max(0, S - X*).
        Use:
            self._catch_on_grid(S, a, b): the catch at every grid charge.
            X* = self.target_frac * self._K.
            Ties: several charges can be equally close. For example, when S = 0 every
                charge catches 0. Take the cheapest. The grid is sorted cheapest first,
                and np.argmin returns the first of several equal minimums.
        Returns:
            tau: the chosen charge, a float in [0, tau_max].
        """

        H = self._catch_on_grid(S, a, b)
        target = max(0.0, S - self.target_frac * self._K)
        j = int(np.argmin(np.abs(H - target)))
        return float(self._taus[j])


    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True):
        """
        Choose this step's action, in the same call shape as an SB3 model.
        Use:
            observation: one observation, shape (obs_dim,). observation[0] is S / K, so
                S = observation[0] * self._K. (SB3 names this parameter observation.)
            episode_start: truthy on an episode's first call. SB3-style loops pass
                np.array([True]), so test it with np.any(...); None counts as False.
            self.env.unwrapped.fleet_for_next_step: the fleet (a, b) that fishes in the
                step this action is for, as copies. It already includes a fleet change
                that's due on that step, so the reference isn't one step behind it.
                With self.frozen, use self._frozen_params instead. It's captured from
                fleet_for_next_step whenever episode_start is truthy, nothing has been
                captured yet, or the env is at step 0 (a new episode, even if the
                caller never passes episode_start).
            self._choose_charge(S, a, b): the charge.
            The action is the inverse of dynamics.charge_from_action:
                u = 2 * tau / tau_max - 1.
            state and deterministic are ignored: this controller has no memory and
                no randomness.
        Returns:
            (action, None): action is np.array([u], dtype=np.float32) with u in [-1, 1],
            and None is the state.
        """

        S = float(np.asarray(observation).reshape(-1)[0]) * self._K
        env = self.env.unwrapped

        if self.frozen:
            first = episode_start is not None and bool(np.any(episode_start))
            if first or self._frozen_params is None or env.elapsed_steps == 0:
                a, b = env.fleet_for_next_step
                self._frozen_params = (a, b)
            else:
                a, b = self._frozen_params
        else:
            a, b = env.fleet_for_next_step

        tau = self._choose_charge(S, a, b)
        tau_max = float(self._taus[-1])
        u = float(np.clip(2.0 * tau / tau_max - 1.0, -1.0, 1.0))
        return np.array([u], dtype=np.float32), None


class FleetBlindEscapement(InformedEscapement):
    """The informed reference's escapement rule without knowledge of the fleet. It
    assumes the average fleet of a population spec, never the episode's real one.

    In the assumed fleet, each type sits at the midpoint of its a and b ranges and is
    weighted by its expected count, n * proportion. For TRAINING with n = 8 that's 6
    ordinary and 2 aggressive harvesters. The rule reads only S from the observation, so
    it is a stock-dependent rule with nothing to tune. Its gap to InformedEscapement is
    what knowing the hidden fleet is worth (criterion 2b in
    docs/design/fleet-changes-and-pilots.md).

    Args:
        env: the Fishery env. Only env.unwrapped.config is used, never
            population_params.
        spec: the population it assumes. The default is TRAINING, even when it runs on a
            shifted population: like a governor trained on the training mix, it knows
            only that mix.
        target_frac, grid_size: as in InformedEscapement.
    """

    def __init__(self, env, spec: PopulationSpec = TRAINING, target_frac: float = 0.5, grid_size: int = 201):
        super().__init__(env, target_frac=target_frac, grid_size=grid_size, frozen=False)
        weights = env.unwrapped.config.n_harvesters * np.asarray(spec.proportions, dtype=float)
        a_mid = np.array([0.5 * (t.a_range[0] + t.a_range[1]) for t in spec.types])
        b_mid = np.array([0.5 * (t.b_range[0] + t.b_range[1]) for t in spec.types])
        # For w >= 0, w * max(0, a - b tau) = max(0, w a - w b tau). So one "harvester"
        # per type with (w a, w b) requests as much in total as w copies of (a, b).
        self.assumed_a = weights * a_mid
        self.assumed_b = weights * b_mid

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True):
        S = float(np.asarray(observation).reshape(-1)[0]) * self._K
        tau = self._choose_charge(S, self.assumed_a, self.assumed_b)
        return _action_from_charge(tau, self._tau_max), None


class StockRule:
    """The stock-dependent baseline: the charge rises as the stock falls.

        tau = tau_top                                  if S <= s_lo
        tau = tau_top * (s_hi - S) / (s_hi - s_lo)     if s_lo < S < s_hi
        tau = 0                                        if S >= s_hi

    S, s_lo and s_hi are fractions of K. This is the "hockey-stick" shape of the harvest
    control rules used in fisheries management, written as a charge. It reads only S from
    the observation. pilots/tune_baselines.py tunes it (docs/design/baselines-and-scenarios.md).
    """

    def __init__(self, env, s_lo: float, s_hi: float, tau_top: float):
        tau_max = env.unwrapped.config.tau_max
        if not 0.0 <= s_lo < s_hi <= 1.0:
            raise ValueError(f"need 0 <= s_lo < s_hi <= 1, got s_lo={s_lo}, s_hi={s_hi}")
        if not 0.0 <= tau_top <= tau_max:
            raise ValueError(f"tau_top must be in [0, {tau_max}], got {tau_top}")
        self.s_lo, self.s_hi, self.tau_top = float(s_lo), float(s_hi), float(tau_top)
        self._tau_max = tau_max

    def charge(self, stock_frac: float) -> float:
        """The charge at stock S = stock_frac * K."""
        ramp = np.clip((self.s_hi - stock_frac) / (self.s_hi - self.s_lo), 0.0, 1.0)
        return float(self.tau_top * ramp)

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True):
        stock_frac = float(np.asarray(observation).reshape(-1)[0])
        return _action_from_charge(self.charge(stock_frac), self._tau_max), None


class AdaptiveFeedback:
    """The adaptive-feedback baseline (spec): move the charge toward a target escapement,

        tau_{t+1} = clip(tau_t + k * (X* - X_t) / K, 0, tau_max),   X_t = S_t - H_t,

    with X* = x_target * K, and tau_init on an episode's first step. Everything comes
    from observations:
      - tau_t and H_t are the most recent charge and catch in the current observation;
      - S_t is the stock in the previous observation, which the rule remembers. The current
        observation holds only S_{t+1}, and recovering S_t from the growth curve would
        need r, which the governor doesn't see.
    On an episode's first step there is no X yet, so the rule charges tau_init. The spec
    doesn't say what the first charge should be. Claude's call (2026-11-25) was to tune
    it too, because a fixed 0 lets the unregulated first step nearly empty a low stock,
    which would handicap this baseline unfairly. The rule forgets the remembered stock
    when episode_start is set, or when the history is all zeros, which happens only right
    after a reset. pilots/tune_baselines.py tunes k, x_target and tau_init.
    """

    def __init__(self, env, k: float, x_target: float, tau_init: float):
        cfg = env.unwrapped.config
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        if not 0.0 <= x_target <= 1.0:
            raise ValueError(f"x_target must be in [0, 1] (a fraction of K), got {x_target}")
        if not 0.0 <= tau_init <= cfg.tau_max:
            raise ValueError(f"tau_init must be in [0, {cfg.tau_max}], got {tau_init}")
        self.k, self.x_target, self.tau_init = float(k), float(x_target), float(tau_init)
        self._K, self._tau_max = cfg.carrying_capacity, cfg.tau_max
        self._history_len = env.unwrapped.history_len
        self._prev_stock: float | None = None

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True):
        o = np.asarray(observation, dtype=float).reshape(-1)
        if (episode_start is not None and bool(np.any(episode_start))) or not o[1:].any():
            self._prev_stock = None
        stock = float(o[0]) * self._K
        last_catch = float(o[1]) * self._K  # H_t
        last_charge = float(o[1 + self._history_len]) * self._tau_max  # tau_t
        if self._prev_stock is None:
            tau = self.tau_init  # the first step: no escapement yet
        else:
            escapement = self._prev_stock - last_catch  # X_t = S_t - H_t
            step = self.k * (self.x_target * self._K - escapement) / self._K
            tau = float(np.clip(last_charge + step, 0.0, self._tau_max))
        self._prev_stock = stock
        return _action_from_charge(tau, self._tau_max), None


# The baselines' tuned parameters: pilots/tune_baselines.py on validation seeds 10,100-10,299,
# with the full grids and runner-ups in pilots/results/baselines.json.
# tests/test_chosen_values.py keeps this dict equal to that file's winners.
TUNED = {
    "constant": {"tau": 1.45},
    "stock_rule": {"s_lo": 0.2, "s_hi": 0.7, "tau_top": 3.0},
    "adaptive": {"k": 8.0, "x_target": 0.5, "tau_init": 0.75},
}


def make_baselines(env) -> dict:
    """The four baselines, with their tuned parameters, by name. Each call returns new
    instances. AdaptiveFeedback remembers the last stock, so don't share one instance
    between two envs that are stepped in turn."""
    return {
        "no_charge": ConstantCharge(env, 0.0),
        "constant": ConstantCharge(env, **TUNED["constant"]),
        "stock_rule": StockRule(env, **TUNED["stock_rule"]),
        "adaptive": AdaptiveFeedback(env, **TUNED["adaptive"]),
    }
