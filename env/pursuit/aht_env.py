"""Ad hoc teamwork wrapper around the ported Pursuit domain.

One environment = one team. The ad hoc agent is predator 0; teammates occupy indices
1..N in the order given by `team` (a sequence of type names such as ("TA", "TA", "GR")).
All randomness (initial state, teammate action sampling, move order, prey) comes from a
single generator owned by the environment, so an episode is reproducible from its seed.
"""
import numpy as np

from env.pursuit.dynamics import transition, NUM_ACTIONS
from env.pursuit.local_obs import local_obs, obs_dim
from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import PursuitTeammate, make_teammate


class AHTPursuitEnv:

    num_actions = NUM_ACTIONS

    def __init__(self, team, world_size=(5, 5), view_radius=1, max_steps=150, seed=0, teammate_view="global"):
        self.num_teammates = len(team)
        self.num_agents = self.num_teammates + 1
        self.world_size = tuple(world_size)
        self.view_radius = view_radius
        self.max_steps = max_steps
        self.obs_dim = obs_dim(self.num_teammates)
        self.teammate_view = teammate_view          # handcoded.py: global (default) | local | local_mem
        self.teammates = [
            (t if isinstance(t, PursuitTeammate) else make_teammate(t, i + 1, self.world_size, teammate_view, view_radius))
            for i, t in enumerate(team)
        ]
        self.team = tuple(t if isinstance(t, str) else getattr(t, "short", "GEN") for t in team)
        self._stateful = [m for m in self.teammates if m.stateful]
        self.rng = np.random.default_rng(seed)
        self.state = None
        self.t = 0

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.state = PursuitState.random_state(self.num_agents, self.world_size, self.rng)
        self.t = 0
        for m in self._stateful:
            m.reset()
        return self.state

    def observe(self, state=None):
        return local_obs(self.state if state is None else state, self.view_radius)

    def teammate_actions(self, state):
        actions = []
        for teammate in self.teammates:
            pi = teammate.policy(state)
            actions.append(int(self.rng.choice(NUM_ACTIONS, p=pi)))
        for m, a in zip(self.teammates, actions):  # teammates with memory commit this step's observation
            if m.stateful:
                m.observe(state, a)
        return actions

    def step(self, action):
        """Returns next_state, reward, terminated, truncated, teammate_actions."""
        mates = self.teammate_actions(self.state)
        joint = [int(action)] + mates
        next_state, reward = transition(self.state, joint, self.rng)
        self.state = next_state
        self.t += 1
        terminated = next_state.is_terminal
        truncated = (not terminated) and self.t >= self.max_steps
        return next_state, reward, terminated, truncated, tuple(mates)
