"""The true LBF dynamics and the true policies of a team behind the planner interface
(algos/ours/planner.py: env.step(key, joint, rng) and team.sample(key, rng)), cached by state key.

Used by the known-team planner, the upper normalisation anchor of LBF (design doc 3, section 8, user 2026-11-28),
and by the LBF configuration pre-check (scripts/precheck_lbf_config.py keeps its own copy, as it was run).
"""
import numpy as np

from env.lbf.dynamics import transition
from env.lbf.state import LbfState
from env.lbf.teammates import make_teammate


class LbfTrueModel:

    def __init__(self, spec, team):
        self.spec = spec
        self.num_actions = spec.num_actions
        nf = spec.params["num_food"]
        self._from_key = lambda k: LbfState.from_key(k, spec.world_size, nf)
        self.mates = [make_teammate(t, i + 1, sight=spec.params["teammate_sight"]) for i, t in enumerate(team)]
        self._states, self._cum = {}, {}

    def _state(self, key):
        s = self._states.get(key)
        if s is None:
            if len(self._states) > 200_000:
                self._states.clear()
                self._cum.clear()
            s = self._states[key] = self._from_key(key)
        return s

    def sample(self, key, rng):
        cum = self._cum.get(key)
        if cum is None:
            s = self._state(key)
            cum = self._cum[key] = [np.cumsum(m.policy(s)) for m in self.mates]
        u = rng.random(len(cum))
        return tuple(min(int(np.searchsorted(c, x, side="right")), self.num_actions - 1) for c, x in zip(cum, u))

    def step(self, key, joint, rng):
        nxt, reward = transition(self._state(key), list(joint))
        return nxt.key, float(sum(reward)), nxt.is_terminal
