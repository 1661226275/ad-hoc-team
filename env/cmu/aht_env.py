"""Ad hoc teamwork wrapper of the CMU navigation domains (NTU, ISR, Pentagon; TEAMSTER section 5.1).

One environment = one team. The ad hoc agent is agent 0, teammates 1..N in the order of `team`. State key: the flat
tuple (x0, y0, x1, y1, ...). Reset: the agents on distinct start cells drawn at random (the original random.sample).
Reward: +100 on reaching the solved state, -1 otherwise (the original's values; it pays them one step later, see
env/cmu/dynamics.py). terminated = solved; truncated = step cap.
"""
import numpy as np

from env.cmu import layouts
from env.cmu.dynamics import transition, solved, NUM_ACTIONS
from env.cmu.local_obs import local_obs_from_key, obs_dim
from env.cmu.teammates import make_teammate


class CmuState:
    __slots__ = ("positions",)

    def __init__(self, positions):
        self.positions = [tuple(int(v) for v in p) for p in positions]

    @property
    def key(self):
        return tuple(v for p in self.positions for v in p)

    @classmethod
    def from_key(cls, key):
        return cls([(key[2 * i], key[2 * i + 1]) for i in range(len(key) // 2)])


class AHTCmuEnv:
    num_actions = NUM_ACTIONS

    def __init__(self, team, layout="isr", view_radius=2, max_steps=100, seed=0):
        self.layout_name = layout
        self.layout = layouts.load(layout)
        self.world_size = self.layout.shape                       # (rows, cols)
        self.goals = layouts.goals(self.layout)
        self.obstacles = layouts.obstacles(self.layout)
        self.starts = layouts.start_positions(self.layout)
        self.team = tuple(team)
        self.num_teammates = len(self.team)
        assert self.num_teammates + 1 == len(self.goals), "one agent per goal (TEAMSTER cmu.create)"
        self.view_radius, self.max_steps = view_radius, max_steps
        self.obs_dim = obs_dim(self.num_teammates)
        self.teammates = [make_teammate(t, i + 1, self.layout, self.goals, self.obstacles) for i, t in enumerate(self.team)]
        self.rng = np.random.default_rng(seed)
        self.state, self.t = None, 0

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        idx = self.rng.choice(len(self.starts), size=self.num_teammates + 1, replace=False)
        self.state = CmuState([self.starts[int(i)] for i in idx])
        self.t = 0
        return self.state

    def observe(self, state=None):
        s = self.state if state is None else state
        return local_obs_from_key(s.key, self.world_size, self.view_radius)

    def teammate_actions(self, state):
        return [int(self.rng.choice(NUM_ACTIONS, p=m.policy(state.positions))) for m in self.teammates]

    def step(self, action):
        mates = self.teammate_actions(self.state)
        nxt = CmuState(transition(self.state.positions, [int(action)] + mates, self.layout, self.goals))
        self.state = nxt
        self.t += 1
        terminated = solved(nxt.positions, self.goals)
        truncated = (not terminated) and self.t >= self.max_steps
        return nxt, (100.0 if terminated else -1.0), terminated, truncated, tuple(mates)
