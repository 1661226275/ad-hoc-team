"""Ad hoc teamwork wrapper around the ported Level-Based Foraging domain.

One environment = one team. The ad hoc agent is agent 0; teammates occupy indices 1..N in the
order given by `team` (type names such as ("H1", "H1", "TA")). The reward of a step is the sum of
all agents' rewards, so an episode return lies in [0, 1] and equals 1 when all food is loaded.
`terminated` = all food loaded; `truncated` = step cap reached.
"""
import numpy as np

from env.lbf.dynamics import transition
from env.lbf.features import level_scales
from env.lbf.local_obs import local_obs, obs_dim
from env.lbf.state import LbfState, NUM_ACTIONS
from env.lbf.teammates import make_teammate


class AHTLbfEnv:

    num_actions = NUM_ACTIONS

    def __init__(self, team, world_size=(8, 8), view_radius=2, max_steps=50, seed=0, num_food=3,
                 min_player_level=1, max_player_level=2, min_food_level=1, max_food_level=None,
                 force_coop=True, teammate_sight=2):
        self.team = tuple(team)
        self.num_teammates = len(self.team)
        self.num_agents = self.num_teammates + 1
        self.world_size = tuple(world_size)
        self.view_radius = view_radius
        self.max_steps = max_steps
        self.num_food = num_food
        self.spawn = dict(min_player_level=min_player_level, max_player_level=max_player_level,
                          min_food_level=min_food_level, max_food_level=max_food_level, force_coop=force_coop)
        self.obs_dim = obs_dim(self.num_teammates, num_food)
        # level divisors of the observation: the largest possible levels (= the original 2 / 6 for the default rule)
        self.level_scale, self.food_scale = level_scales(
            {"max_player_level": max_player_level, "max_food_level": max_food_level}, self.num_agents)
        self.teammates = [make_teammate(t, i + 1, sight=teammate_sight) for i, t in enumerate(self.team)]
        self.rng = np.random.default_rng(seed)
        self.state = None
        self.t = 0

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.state = LbfState.random_state(self.num_agents, self.world_size, self.num_food, self.rng, **self.spawn)
        self.t = 0
        return self.state

    def observe(self, state=None):
        return local_obs(self.state if state is None else state, self.view_radius, 0, self.level_scale,
                         self.food_scale)

    def teammate_actions(self, state):
        return [int(self.rng.choice(NUM_ACTIONS, p=mate.policy(state))) for mate in self.teammates]

    def step(self, action):
        """Returns next_state, reward, terminated, truncated, teammate_actions."""
        mates = self.teammate_actions(self.state)
        next_state, rewards = transition(self.state, [int(action)] + mates)
        self.state = next_state
        self.t += 1
        terminated = next_state.is_terminal
        truncated = (not terminated) and self.t >= self.max_steps
        return next_state, float(sum(rewards)), terminated, truncated, tuple(mates)
