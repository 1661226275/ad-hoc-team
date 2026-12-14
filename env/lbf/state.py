"""Level-Based Foraging state (ported from lb-foraging, github.com/semitable/lb-foraging, MIT).

Positions are (row, col), as in the original. A state is the tuple of agents (row, col, level),
the tuple of food items (row, col, level; level 0 = already loaded or never spawned) and the total
food level spawned at the start of the episode (needed to normalise rewards). `key` is the flat
integer tuple of all of it, from which the state can be rebuilt.
"""
import numpy as np

NONE, NORTH, SOUTH, WEST, EAST, LOAD = range(6)
NUM_ACTIONS = 6
ACTION_NAMES = ("NONE", "NORTH", "SOUTH", "WEST", "EAST", "LOAD")
MOVES = {NORTH: (-1, 0), SOUTH: (1, 0), WEST: (0, -1), EAST: (0, 1)}


def key_len(num_agents, num_food):
    return 3 * num_agents + 3 * num_food + 1


class LbfState:
    __slots__ = ("agents", "foods", "food_total", "world_size", "_field")

    def __init__(self, agents, foods, food_total, world_size):
        self.agents = tuple(tuple(int(v) for v in a) for a in agents)
        self.foods = tuple(tuple(int(v) for v in f) for f in foods)
        self.food_total = int(food_total)
        self.world_size = tuple(world_size)          # (rows, cols)
        self._field = None

    @property
    def key(self):
        out = []
        for a in self.agents:
            out.extend(a)
        for f in self.foods:
            out.extend(f)
        out.append(self.food_total)
        return tuple(out)

    @classmethod
    def from_key(cls, key, world_size, num_food):
        n_agents = (len(key) - 1 - 3 * num_food) // 3
        agents = [key[3 * i:3 * i + 3] for i in range(n_agents)]
        base = 3 * n_agents
        foods = [key[base + 3 * j:base + 3 * j + 3] for j in range(num_food)]
        return cls(agents, foods, key[-1], world_size)

    @property
    def field(self):
        """[rows, cols] int array: level of the food in each cell, 0 = no food (read-only use)."""
        if self._field is None:
            f = np.zeros(self.world_size, dtype=np.int32)
            for r, c, lvl in self.foods:
                if lvl > 0:
                    f[r, c] = lvl
            self._field = f
        return self._field

    @property
    def is_terminal(self):
        return all(lvl == 0 for _, _, lvl in self.foods)

    def __eq__(self, other):
        return isinstance(other, LbfState) and self.key == other.key and self.world_size == other.world_size

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"LbfState(agents={self.agents}, foods={self.foods})"

    @classmethod
    def random_state(cls, num_agents, world_size, num_food, rng, min_player_level=1, max_player_level=2,
                     min_food_level=1, max_food_level=None, force_coop=True):
        """Initial state, same procedure as ForagingEnv.reset: players on random empty cells with a
        random level; food on inner cells, never adjacent (also diagonally) to another food and
        never two apart in the same row / column, with a level in [min, max] where max defaults to
        the sum of the three lowest player levels; force_coop sets min = max."""
        rows, cols = world_size
        agents = []
        for _ in range(num_agents):
            for _ in range(1000):
                r, c = int(rng.integers(0, rows)), int(rng.integers(0, cols))
                if all((r, c) != (a[0], a[1]) for a in agents):
                    agents.append((r, c, int(rng.integers(min_player_level, max_player_level + 1))))
                    break
        levels = sorted(a[2] for a in agents)
        # symbolic levels (precheck of the food setting, design doc 3, section 9):
        #   max "all"              = sum of every player's level (a food needs the whole team, ad hoc agent included)
        #   min "above_max_player" = highest player level + 1 (no player can load a food alone)
        #   min "tier"             = food 0 in [1, lowest player level] (anyone can load it alone), the others in
        #                            [highest player level + 1, max] (2026-11-28, LBF config precheck)
        tier = min_food_level == "tier"
        if max_food_level is None:
            max_lvl = int(sum(levels[:3]))
        elif max_food_level == "all":
            max_lvl = int(sum(levels))
        else:
            max_lvl = int(max_food_level)
        if force_coop:
            min_lvl = max_lvl
        elif tier:
            min_lvl = min(int(levels[-1]) + 1, max_lvl)
        elif min_food_level == "above_max_player":
            min_lvl = min(int(levels[-1]) + 1, max_lvl)
        else:
            min_lvl = int(min_food_level)
        field = np.zeros((rows, cols), dtype=np.int32)
        foods = []
        attempts = 0
        while len(foods) < num_food and attempts < 1000:
            attempts += 1
            r, c = int(rng.integers(1, rows - 1)), int(rng.integers(1, cols - 1))
            near = field[max(r - 1, 0):min(r + 2, rows), max(c - 1, 0):min(c + 2, cols)].sum()
            cross = field[max(r - 2, 0):min(r + 3, rows), c].sum() + field[r, max(c - 2, 0):min(c + 3, cols)].sum()
            if near > 0 or cross > 0 or any((r, c) == (a[0], a[1]) for a in agents):
                continue
            lo, hi = (1, int(levels[0])) if tier and not foods else (min_lvl, max_lvl)
            lvl = lo if lo == hi else int(rng.integers(lo, hi + 1))
            field[r, c] = lvl
            foods.append((r, c, lvl))
        while len(foods) < num_food:                 # could not place every item (tiny grids only)
            foods.append((0, 0, 0))
        return cls(agents, foods, int(field.sum()), world_size)


def state_vector(key, world_size, num_agents, num_food, max_level=6.0):
    """Normalised float vector of the full state (positions / (size - 1), levels / max_level)."""
    rows, cols = world_size
    k = np.asarray(key, dtype=np.float32)
    scale = np.array([rows - 1, cols - 1, max_level] * (num_agents + num_food) + [max_level * num_food],
                     dtype=np.float32)
    return k / scale
