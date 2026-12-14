"""Designer-provided ("perfect") models of the Pursuit domain for the auxiliary baselines of TEAMSTER
(Ribeiro et al., 2023, table of compared methods; restructure of 2026-11-30, experiments 3 and 4):

  TruePursuitEnv   the real dynamics behind the interface of the learned environment model
                   (step(key, joint, rng) -> (next_key, reward01, terminal); frozen() / snapshot(); replay_fit no-op)
  TrueTeamSim      the real policies of a team behind the interface of TeamSim
                   (policies / cumulative / sample / likelihood), one hand-coded teammate per teammate index

Learns Team = TruePursuitEnv + learned team models; Learns Environment = learned environment model + TrueTeamSim;
PLASTIC-Model = TruePursuitEnv + TrueTeamSim. Same functions as scripts/precheck_mismatch.TrueModel.
"""
import numpy as np

from env.pursuit.dynamics import transition
from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import make_teammate

_CACHE_MAX = 200_000


class TruePursuitEnv:

    def __init__(self, world_size):
        self.world_size = tuple(world_size)
        self._states = {}

    def _state(self, key):
        s = self._states.get(key)
        if s is None:
            if len(self._states) > _CACHE_MAX:
                self._states.clear()
            s = self._states[key] = PursuitState.from_key(key, self.world_size)
        return s

    def step(self, key, joint, rng):
        nxt, _ = transition(self._state(tuple(key)), list(joint), rng)
        term = bool(nxt.is_terminal)
        return tuple(int(v) for v in nxt.key), (1.0 if term else 0.0), term

    # interface of the learned environment model (algos/common/env_model.py)
    def frozen(self):
        return self

    def snapshot(self):
        return TruePursuitEnv(self.world_size)

    def replay_fit(self, *args, **kwargs):
        return None

    def movement_accuracy(self):
        return 1.0

    def __getstate__(self):                     # picklable without the cache
        return {"world_size": self.world_size}

    def __setstate__(self, d):
        self.__init__(d["world_size"])


class TrueTeamSim:
    """types[n-1] is the real type of teammate n (in the training order of the session). `view` / `view_radius`:
    the teammates' view (handcoded.py); a memoryless local teammate is still a function of the state key,
    a teammate with memory is not (it needs the path-keyed planner of the recurrent design, doc 2, 12-08)."""

    def __init__(self, types, world_size, num_actions=4, view="global", view_radius=1):
        if view == "local_mem":
            raise NotImplementedError("teammates with memory are not a function of the state key")
        self.types = tuple(types)
        self.world_size = tuple(world_size)
        self.num_actions = int(num_actions)
        self.view, self.view_radius = view, int(view_radius)
        self.mates = [make_teammate(t, i + 1, self.world_size, view, view_radius) for i, t in enumerate(self.types)]
        if any(m.stateful for m in self.mates):
            raise NotImplementedError("teammates with memory are not a function of the state key")
        self._states = {}
        self._cache = {}

    def _state(self, key):
        s = self._states.get(key)
        if s is None:
            if len(self._states) > _CACHE_MAX:
                self._states.clear()
            s = self._states[key] = PursuitState.from_key(key, self.world_size)
        return s

    def policies(self, key):
        key = tuple(key)
        out = self._cache.get(key)
        if out is None:
            if len(self._cache) > _CACHE_MAX:
                self._cache.clear()
            s = self._state(key)
            out = [np.asarray(m.policy(s), dtype=np.float64) for m in self.mates]
            self._cache[key] = out
        return out

    def cumulative(self, key):
        ck = ("c", tuple(key))
        out = self._cache.get(ck)
        if out is None:
            out = [np.cumsum(p) for p in self.policies(key)]
            self._cache[ck] = out
        return out

    def sample(self, key, rng):
        """Same random-number use as TeamSim.sample."""
        cum = self.cumulative(key)
        u = rng.random(len(cum))
        return tuple(min(int(np.searchsorted(c, x)), self.num_actions - 1) for c, x in zip(cum, u))

    def likelihood(self, key, mates):
        pol = self.policies(key)
        out = 1.0
        for n, a in enumerate(mates):
            out *= pol[n][a]
        return float(out)

    def __getstate__(self):
        return {"types": self.types, "world_size": self.world_size, "num_actions": self.num_actions,
                "view": self.view, "view_radius": self.view_radius}

    def __setstate__(self, d):
        self.__init__(d["types"], d["world_size"], d["num_actions"], d.get("view", "global"), d.get("view_radius", 1))
