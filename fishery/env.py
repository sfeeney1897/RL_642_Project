"""FisheryEnv, the Gymnasium environment (design: docs/design/fishery-env.md).

Observation, with k = history_len and the most recent entry first:

    [S/K, H[t-1]/K, ..., H[t-k]/K, tau[t-1]/tau_max, ..., tau[t-k]/tau_max]

k = 5 for the feedforward PPO governor and k = 1 for RecurrentPPO. H is the actual
catch, not the requested Q (decided 2026-11-21; lit_survey.tex lines 753-758). At reset
the history is all zeros (no catch and no charge yet, also decided 2026-11-21), so the
first observation is [S_0/K, 0, ..., 0].

Episodes never terminate. They are truncated after config.max_steps steps, because the
200-step limit is a training cutoff, not the end of the fishery (Pardo et al. 2018).

Scaffolded by Claude Code. _init_history and step are Ahad's (Task 4 of the plan).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fishery import dynamics
from fishery.config import FisheryConfig
from fishery.populations import TRAINING, PopulationSpec, sample_population


class FisheryEnv(gym.Env):
    """A fishery shared by N self-interested harvesters; the agent sets the charge."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: FisheryConfig | None = None,
        population: PopulationSpec | None = None,
        history_len: int = 5,
        render_mode: str | None = None,
    ):
        if history_len < 1:
            raise ValueError("history_len must be at least 1")
        if render_mode is not None:
            raise ValueError("FisheryEnv has no render modes")
        self.config = config if config is not None else FisheryConfig()
        self.population = population if population is not None else TRAINING
        self.history_len = history_len
        self.render_mode = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(1 + 2 * history_len,), dtype=np.float32
        )

        # Episode state, set by reset().
        n = self.config.n_harvesters
        self._stock = 0.0
        self._a = np.zeros(n)
        self._b = np.zeros(n)
        self._types: list[str] = []
        self._t = 0
        self._catch_history = np.zeros(history_len)  # raw H values, most recent first
        self._charge_history = np.zeros(history_len)  # raw tau values, most recent first

    # --- reset ----------------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode: draw a new population, then S_0, then fill the history.

        options["initial_stock"] sets S_0 (same units as K) instead of drawing it.
        """
        super().reset(seed=seed)
        cfg = self.config
        options = options or {}

        # Check the option before drawing anything, so a bad value leaves the episode unchanged.
        if "initial_stock" in options:
            stock = float(options["initial_stock"])
            if not 0.0 <= stock <= cfg.carrying_capacity:
                raise ValueError(f"initial_stock must be in [0, K], got {stock}")

        # The population is drawn before S_0, so a seed gives the same harvesters whether S_0
        # is drawn or set: scenarios that change only S_0 then compare the same fisheries.
        a, b, types = sample_population(self.population, cfg.n_harvesters, self.np_random)
        if "initial_stock" not in options:
            low, high = cfg.initial_stock_range
            stock = float(self.np_random.uniform(low, high)) * cfg.carrying_capacity
        self._stock = stock
        self._a = np.asarray(a, dtype=float)
        self._b = np.asarray(b, dtype=float)
        self._types = list(types)
        self._t = 0

        # NaN until _init_history fills them, so a skipped TODO shows up as an
        # invalid observation instead of silently looking like a real history.
        self._catch_history = np.full(self.history_len, np.nan)
        self._charge_history = np.full(self.history_len, np.nan)
        self._init_history()

        info = {
            "stock": self._stock,
            "a": self._a.copy(),
            "b": self._b.copy(),
            "types": list(self._types),
        }
        return self._get_obs(), info

    def _init_history(self) -> None:
        """
        Fill the observation history before the first step with zeros: no catch
        and no charge yet. This is modeling choice 1 in docs/design/fishery-env.md,
        decided 2026-11-21. Nothing has happened before reset, so something has to
        stand in for the last k catches and charges.

        Zeros were chosen over an unregulated pre-history (every past charge 0, and
        every past catch what this population would take at tau = 0). That
        pre-history would show the population's total demand in the very first
        observation, which is the hidden information the governor is meant to
        infer. Zeros reveal only how many of the first k steps have passed since
        reset, and the recurrent governor can infer that too, because its memory
        is reset at the start of every episode.

        Use:
            self.history_len: k.
            self._catch_history, self._charge_history: arrays of length k to fill
                with raw values (H in stock units, tau in charge units);
                _get_obs() normalizes them.
        """

        self._catch_history.fill(0)
        self._charge_history.fill(0)

    # --- step -----------------------------------------------------------------------------

    def step(self, action):
        """
        Advance the fishery one step, in the spec's order (see fishery/dynamics.py):

          1. the charge from the action: dynamics.charge_from_action(action, tau_max)
          2. demand noise, only when config.noise_sigma > 0: one draw per harvester
             from U[-sigma, sigma], using self.np_random (never np.random)
          3. requests, then catch and allocation, then the escapement X = S - H,
             then regrowth
          4. the three reward terms; the reward is benefit - cost - penalty
          5. record this step in the history: self._push_history(H, tau)
          6. move the state forward: the stock becomes S_{t+1} and the step count rises
          7. truncated is True once the step count reaches config.max_steps;
             terminated is always False (depletion never ends an episode)

        Use:
            self._stock, self._a, self._b, self._t, self.config
            dynamics.charge_from_action, requests, catch_and_allocate, regrowth, reward_terms
            self._push_history(catch, charge)
            self._get_obs()
            self._step_info(stock, tau, q, H, h, X, next_stock, benefit, cost, penalty)

        Returns:
            (observation, reward, terminated, truncated, info): reward is a float and
            info comes from self._step_info(...), called with the stock from before the
            step (S_t) and the new one (S_{t+1}).
        """

        cfg = self.config
        stock = self._stock
        tau = dynamics.charge_from_action(action, cfg.tau_max)
        noise_sigma = cfg.noise_sigma
        if noise_sigma > 0:
            noise = self.np_random.uniform(-noise_sigma, noise_sigma, cfg.n_harvesters)
        else:
            noise = None

        q = dynamics.requests(self._a, self._b, tau, noise)
        H, h = dynamics.catch_and_allocate(q, stock, cfg.epsilon)
        X = stock - H
        next_stock = float(dynamics.regrowth(X, cfg.growth_rate, cfg.carrying_capacity))
        benefit, intervention_cost, depletion_penalty = dynamics.reward_terms(
            h, tau, next_stock, cfg
        )

        self._push_history(H, tau)

        info = self._step_info(
            stock, tau, q, H, h, X, next_stock, benefit, intervention_cost, depletion_penalty
        )

        self._t += 1
        self._stock = next_stock
        truncated = self._t >= cfg.max_steps
        reward = benefit - intervention_cost - depletion_penalty

        return (self._get_obs(), reward, False, truncated, info)

    # --- helpers (Claude) -----------------------------------------------------------------

    def _push_history(self, catch: float, charge: float) -> None:
        """Record this step's catch H and charge tau as the most recent history entries."""
        self._catch_history = np.roll(self._catch_history, 1)
        self._catch_history[0] = catch
        self._charge_history = np.roll(self._charge_history, 1)
        self._charge_history[0] = charge

    def _get_obs(self) -> np.ndarray:
        """[S/K, H[t-1]/K ... H[t-k]/K, tau[t-1]/tau_max ... tau[t-k]/tau_max] as float32."""
        cfg = self.config
        obs = np.concatenate(
            (
                [self._stock / cfg.carrying_capacity],
                self._catch_history / cfg.carrying_capacity,
                self._charge_history / cfg.tau_max,
            )
        )
        return obs.astype(np.float32)

    def _step_info(self, stock, tau, q, H, h, X, next_stock, benefit, cost, penalty) -> dict:
        """The per-step info dict (keys documented in docs/design/fishery-env.md).

        Arrays are copied, so a later step can't change an info dict already returned.
        """
        return {
            "stock": float(stock),
            "charge": float(tau),
            "requests": np.array(q, dtype=float),
            "total_request": float(np.sum(q)),
            "harvests": np.array(h, dtype=float),
            "total_harvest": float(H),
            "escapement": float(X),
            "next_stock": float(next_stock),
            "benefit": float(benefit),
            "intervention_cost": float(cost),
            "depletion_penalty": float(penalty),
            "depleted": bool(next_stock < self.config.s_crit),
        }

    @property
    def population_params(self) -> tuple[np.ndarray, np.ndarray]:
        """(a, b) for the current episode, as copies.

        PRIVILEGED: only the informed reference may use this. Every other controller
        sees only the observation.
        """
        return self._a.copy(), self._b.copy()

    def replace_harvesters(self, indices, a, b, type_name: str = "replaced") -> None:
        """Swap harvesters mid-episode, for the stretch goal's unannounced population change.

        indices: which harvesters to replace. a, b: their new parameters (scalars apply
        to every index). The governor gets no signal that anything changed.
        """
        idx = np.atleast_1d(np.asarray(indices, dtype=int))
        new_a = np.broadcast_to(np.asarray(a, dtype=float), idx.shape)
        new_b = np.broadcast_to(np.asarray(b, dtype=float), idx.shape)
        if np.any(new_a <= 0) or np.any(new_b <= 0):
            raise ValueError("a and b must be positive")
        self._a[idx] = new_a
        self._b[idx] = new_b
        for i in idx:
            self._types[i] = type_name
