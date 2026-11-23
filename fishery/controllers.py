"""Controllers that set the charge. For now this is the informed escapement reference;
Tuesday's baselines will go here too.

Every controller has the same call shape as an SB3 model, so evaluation code can run a
trained governor and a baseline the same way:

    action, state = controller.predict(obs, state=None, episode_start=None, deterministic=True)

Design: docs/design/fleet-changes-and-pilots.md ("The informed reference").
AI use: Claude Code wrote the class layout, __init__ and the docstrings; Ahad wrote the
method bodies.
"""

from __future__ import annotations

import numpy as np

from fishery import dynamics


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
        env: the Fishery env, wrapped or not. Only env.unwrapped.config and
            env.unwrapped.population_params are used (the latter is PRIVILEGED).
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


    def predict(self, obs, state=None, episode_start=None, deterministic: bool = True):
        """
        Choose this step's action, in the same call shape as an SB3 model.
        Use:
            obs: one observation, shape (obs_dim,). obs[0] is S / K, so S = obs[0] * self._K.
            episode_start: truthy on an episode's first call. SB3-style loops pass
                np.array([True]), so test it with np.any(...); None counts as False.
            self.env.unwrapped.population_params: the current fleet (a, b), as copies.
                With self.frozen, instead use self._frozen_params, captured from it
                whenever episode_start is truthy or nothing has been captured yet.
            self._choose_charge(S, a, b): the charge.
            The action is the inverse of dynamics.charge_from_action:
                u = 2 * tau / tau_max - 1.
            state and deterministic are ignored: this controller has no memory and
                no randomness.
        Returns:
            (action, None): action is np.array([u], dtype=np.float32) with u in [-1, 1],
            and None is the state.
        """

        S = float(np.asarray(obs).reshape(-1)[0]) * self._K

        if self.frozen:
            first = episode_start is not None and bool(np.any(episode_start))
            if first or self._frozen_params is None:
                a, b = self.env.unwrapped.population_params
                self._frozen_params = (a, b)
            else:
                a, b = self._frozen_params
        else:
            a, b = self.env.unwrapped.population_params

        tau = self._choose_charge(S, a, b)
        tau_max = float(self._taus[-1])
        u = float(np.clip(2.0 * tau / tau_max - 1.0, -1.0, 1.0))
        return np.array([u], dtype=np.float32), None
