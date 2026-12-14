"""PursuitState, ported from TEAMSTER pursuit-domain/environment/PursuitState.py.

Changes w.r.t. the official file:
  * `random_state` / `move_prey_randomly` take an explicit `np.random.Generator`
    instead of the global `np.random` / `random` modules (reproducible per-env streams).
  * `key` property (flat int tuple) for fast hashing by planners.
Everything else (features, terminal test, the `randint(0, w - 1)` initial-position
quirk of the official code) is kept as is.
"""
import numpy as np

from env.pursuit.utils import neighbors, prey_directions, direction_x, distance, direction_y


class PursuitState:

    __slots__ = ("_agent_positions", "num_agents", "_prey_positions", "_terminal", "_world_size", "_occupied")

    def __init__(self, agent_positions, prey_positions, world_size):

        assert (isinstance(agent_positions, tuple))
        assert (isinstance(prey_positions, tuple))
        assert (isinstance(world_size, tuple))
        assert (len(world_size) == 2)

        self._agent_positions = agent_positions
        self.num_agents = len(agent_positions)
        self._prey_positions = prey_positions
        self._terminal = True
        self._world_size = world_size
        self._occupied = None

        for prey in prey_positions:
            if not self.cornered_position(prey):
                self._terminal = False
                break

    # ########## #
    # Properties #
    # ########## #

    @property
    def agents_positions(self):
        return self._agent_positions

    @property
    def prey_positions(self):
        return self._prey_positions

    @property
    def is_terminal(self):
        return self._terminal

    @property
    def world_size(self):
        return self._world_size

    @property
    def key(self):
        """Flat tuple (x0, y0, ..., x_prey, y_prey) of python ints."""
        out = []
        for x, y in self._agent_positions:
            out.append(int(x)); out.append(int(y))
        for x, y in self._prey_positions:
            out.append(int(x)); out.append(int(y))
        return tuple(out)

    # ######## #
    # Features #
    # ######## #

    def features(self):
        return np.concatenate((np.array(self._agent_positions), np.array(self._prey_positions))).reshape(-1)

    def features_relative_prey(self):
        prey = self._prey_positions[0]
        relative_pos = []
        w, h = self._world_size
        for pos in self._agent_positions:
            relative_pos.append(self.distance_to(prey, pos, w, h))
        features = np.concatenate(relative_pos).reshape(-1)
        return features

    def features_relative_agent(self, agent_id):

        feature_array = []
        agent = self._agent_positions[agent_id]
        w, h = self._world_size

        # Teammates
        for i, teammate in enumerate(self._agent_positions):
            if i == agent_id: continue
            d = self.distance_to(agent, teammate, w, h)
            feature_array.append(d)

        # Sort (from closest to furthest)
        feature_array.sort(key=lambda dists: sum(abs(dists)))

        # Prey
        prey = self._prey_positions[0]
        d = self.distance_to(agent, prey, w, h)
        feature_array.append(d)

        return np.concatenate(feature_array).reshape(-1)

    # ######### #
    # Auxiliary #
    # ######### #

    @staticmethod
    def distance_to(pivot, other, w, h):
        dx, dy = distance(pivot, other, w, h)
        dx = dx * direction_x(pivot, other, w)
        dy = dy * direction_y(pivot, other, h)
        return np.array([dx, dy])

    @staticmethod
    def move_prey_randomly(rng):
        possible_prey_directions = prey_directions()
        return possible_prey_directions[int(rng.integers(len(possible_prey_directions)))]

    def cornered_position(self, position):
        for neighbor in neighbors(position, self._world_size):
            if neighbor not in self.occupied_cells:
                return False
        return True

    @property
    def occupied_cells(self):
        if not self._occupied: self._occupied = set(self._agent_positions) | set(self._prey_positions)
        return self._occupied

    # ######### #
    # Operators #
    # ######### #

    def __add__(self, other):
        assert (isinstance(other, np.ndarray))
        features = self.features()
        new_features = (features + other) % ([self._world_size[0], self._world_size[1]] * (len(features) // 2))
        return PursuitState.from_features(new_features, self._world_size)

    def __radd__(self, other):
        return self.__add__(other)

    def __hash__(self):
        return hash(self._agent_positions)

    def __eq__(self, other):
        return self.agents_positions == other.agents_positions and \
               self.prey_positions == other.prey_positions and \
               self.world_size == other.world_size

    def __repr__(self):
        return f"PursuitState(agents={self._agent_positions}, prey={self._prey_positions})"

    # ############ #
    # Constructors #
    # ############ #

    @staticmethod
    def random_state(num_agents, world_size, rng):

        assert (num_agents >= 4)
        world_size = tuple(world_size)
        num_preys = num_agents // 4

        assert (world_size[0] * world_size[1] > num_agents + num_preys)
        filled_positions = set()

        prey_positions = [(0, 0)] * num_preys
        agents_positions = [(0, 0)] * num_agents

        prey_positions, filled_positions = PursuitState._process(num_preys, world_size, prey_positions, filled_positions, rng)
        agents_positions, filled_positions = PursuitState._process(num_agents, world_size, agents_positions, filled_positions, rng)

        return PursuitState(prey_positions=tuple(prey_positions), agent_positions=tuple(agents_positions), world_size=world_size)

    @staticmethod
    def _process(num_entities, world_size, positions, filled_positions, rng):
        for e in range(num_entities):
            while True:
                # NOTE: official code uses np.random.randint(0, world_size - 1), whose upper bound is
                # exclusive, so initial positions only fall in [0, w-2]. Kept for comparability.
                position = (int(rng.integers(0, world_size[0] - 1)), int(rng.integers(0, world_size[1] - 1)))
                if position not in filled_positions:
                    break
            positions[e] = position
            filled_positions.add(position)
        return positions, filled_positions

    @staticmethod
    def from_features(features, world_size):
        features = np.asarray(features).reshape(-1, 2)
        agent_positions = tuple((int(p[0]), int(p[1])) for p in features[:4])
        prey_position = ((int(features[4][0]), int(features[4][1])),)
        return PursuitState(agent_positions=agent_positions, prey_positions=prey_position, world_size=world_size)

    @staticmethod
    def from_key(key, world_size):
        agent_positions = tuple((key[2 * i], key[2 * i + 1]) for i in range(4))
        return PursuitState(agent_positions=agent_positions, prey_positions=((key[8], key[9]),), world_size=world_size)
