"""Fast feature / simulation helpers on flat state keys.

A state key is the tuple (x0, y0, x1, y1, x2, y2, x3, y3, xp, yp). These functions
reproduce, on keys, the features of env.pursuit.state.PursuitState and the collision fix
of TEAMSTER pursuit-domain/models/utils.py, avoiding object construction inside planners.
`tests/test_fastsim.py` checks them against the reference implementations.
"""
import numpy as np

from env.pursuit.utils import prey_directions

NUM_AGENTS = 4
NUM_ENTITIES = 5
NUM_ACTIONS = 4
PREY = 4
DIRECTIONS = prey_directions()                       # STAY, RIGHT, LEFT, DOWN, UP
DIRECTION_INDEX = {d: i for i, d in enumerate(DIRECTIONS)}
AGENT_MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))     # RIGHT, LEFT, DOWN, UP


def _delta_table(size):
    """T[a][b] = signed shortest displacement from a to b (0 on exact ties), as PursuitState.distance_to."""
    table = [[0] * size for _ in range(size)]
    for a in range(size):
        for b in range(size):
            fwd = (b - a) % size
            bwd = (a - b) % size
            if fwd < bwd: table[a][b] = fwd
            elif bwd < fwd: table[a][b] = -bwd
            else: table[a][b] = 0
    return table


class FastSim:
    num_actions = NUM_ACTIONS
    key_len = 10
    phi_dim = vphi_dim = 8

    def __init__(self, world_size):
        self.w, self.h = world_size
        self.world_size = tuple(world_size)
        self._dx = _delta_table(self.w)
        self._dy = _delta_table(self.h)
        self._rel_agent_cache = {}
        self._rel_prey_cache = {}
        self._terminal_cache = {}

    # ---------------------------------------------------------------- features

    def rel_agent(self, key, agent):
        """== PursuitState.features_relative_agent(agent), as a tuple of 8 ints."""
        ck = (key, agent)
        out = self._rel_agent_cache.get(ck)
        if out is None:
            ax, ay = key[2 * agent], key[2 * agent + 1]
            dxr, dyr = self._dx[ax], self._dy[ay]
            mates = []
            for i in range(NUM_AGENTS):
                if i == agent:
                    continue
                mates.append((dxr[key[2 * i]], dyr[key[2 * i + 1]]))
            mates.sort(key=lambda d: abs(d[0]) + abs(d[1]))          # stable, like the official list.sort
            out = (mates[0][0], mates[0][1], mates[1][0], mates[1][1], mates[2][0], mates[2][1],
                   dxr[key[8]], dyr[key[9]])
            if len(self._rel_agent_cache) > 2_000_000:
                self._rel_agent_cache.clear()
            self._rel_agent_cache[ck] = out
        return out

    def rel_prey(self, key):
        """== PursuitState.features_relative_prey(), as a tuple of 8 ints."""
        out = self._rel_prey_cache.get(key)
        if out is None:
            dxr, dyr = self._dx[key[8]], self._dy[key[9]]
            out = (dxr[key[0]], dyr[key[1]], dxr[key[2]], dyr[key[3]],
                   dxr[key[4]], dyr[key[5]], dxr[key[6]], dyr[key[7]])
            if len(self._rel_prey_cache) > 2_000_000:
                self._rel_prey_cache.clear()
            self._rel_prey_cache[key] = out
        return out

    # names of the domain interface (algos/common/domain.py); the same functions
    def teammate_features(self, key, agent):
        return self.rel_agent(key, agent)

    def value_features(self, key):
        return self.rel_prey(key)

    def transition_features(self, key, joint):
        """[5, 29] float array: for each entity, one-hot id (5) + relative features (8) + joint actions one-hot (16).
        == models/utils.py transition_network_features for entity = 0..4."""
        X = np.zeros((NUM_ENTITIES, NUM_ENTITIES + 8 + NUM_AGENTS * NUM_ACTIONS))
        for e in range(NUM_ENTITIES):
            X[e, e] = 1.0
            X[e, 5:13] = self.rel_agent(key, e) if e != PREY else self.rel_prey(key)
        for i, a in enumerate(joint):
            X[:, 13 + i * NUM_ACTIONS + a] = 1.0
        return X

    def movement_labels(self, key, next_key):
        """Direction index (in DIRECTIONS) each entity moved, == models/utils.py compute_direction."""
        out = []
        for e in range(NUM_ENTITIES):
            sx, sy, tx, ty = key[2 * e], key[2 * e + 1], next_key[2 * e], next_key[2 * e + 1]
            # env.pursuit.utils.direction(source, target, w, h)
            dxf, dxb = (tx - sx) % self.w, (sx - tx) % self.w
            dyf, dyb = (ty - sy) % self.h, (sy - ty) % self.h
            if dxf < dxb: d = (1, 0)
            elif dxb < dxf: d = (-1, 0)
            elif dyf < dyb: d = (0, 1)
            elif dyb < dyf: d = (0, -1)
            else: d = (0, 0)
            out.append(DIRECTION_INDEX[d])
        return out

    # -------------------------------------------------------------- simulation

    def is_terminal(self, key):
        """True iff the prey's four neighbours are all occupied (PursuitState.is_terminal)."""
        out = self._terminal_cache.get(key)
        if out is None:
            px, py = key[8], key[9]
            occ = {(key[0], key[1]), (key[2], key[3]), (key[4], key[5]), (key[6], key[7]), (px, py)}
            out = True
            for mx, my in AGENT_MOVES:
                if ((px + mx) % self.w, (py + my) % self.h) not in occ:
                    out = False
                    break
            if len(self._terminal_cache) > 2_000_000:
                self._terminal_cache.clear()
            self._terminal_cache[key] = out
        return out

    def apply_directions(self, key, direction_indices):
        """Move every entity by its predicted direction (no collision handling)."""
        out = list(key)
        for e, di in enumerate(direction_indices):
            dx, dy = DIRECTIONS[di]
            out[2 * e] = (key[2 * e] + dx) % self.w
            out[2 * e + 1] = (key[2 * e + 1] + dy) % self.h
        return out

    def remove_collisions(self, key, positions, rng):
        """Port of models/utils.py remove_collisions/roll_back: entities that end up sharing a cell are
        rolled back (in random order) to where they were in `key`. `positions` is a mutable flat list."""
        vacancy = self.w + 99
        indices = [int(i) for i in rng.permutation(NUM_ENTITIES)]
        for target in indices:
            x1, y1 = positions[2 * target], positions[2 * target + 1]
            collision = False
            for other in range(NUM_ENTITIES):
                if target == other:
                    continue
                if positions[2 * other] == x1 and positions[2 * other + 1] == y1:
                    collision = True
                    break
            if collision:
                self._roll_back(target, positions, key, vacancy)
        return tuple(positions)

    def _roll_back(self, agent, positions, old, vacancy):
        positions[2 * agent] = vacancy
        positions[2 * agent + 1] = vacancy
        oldx, oldy = old[2 * agent], old[2 * agent + 1]
        for other in range(NUM_ENTITIES):
            if agent == other:
                continue
            if positions[2 * other] == oldx and positions[2 * other + 1] == oldy:
                self._roll_back(other, positions, old, vacancy)
                break
        positions[2 * agent] = oldx
        positions[2 * agent + 1] = oldy
