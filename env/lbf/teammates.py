"""Hand-coded teammates for Level-Based Foraging. `policy(state)` returns a distribution over the
6 actions; `make_teammate(type_name, index, sight)` builds one.

H1-H4   ported from lbforaging/agents/heuristic_agent.py. They act on the partial observation of
        lb-foraging (window of radius `sight`, clipped at the grid border), which is rebuilt here
        from the full state, including the original's border quirk: near a border the other
        players are listed up to 2 * sight cells away on the far side. Where the original calls
        random.choice(valid actions) the policy is uniform over the valid actions.
            H1  closest food
            H2  food closest to the centre of the visible players
            H3  closest food whose level does not exceed its own
            H4  food closest to the centre of the visible players whose level does not exceed the
                sum of their levels
GR, TA, PD   no public implementation exists; written from the one-paragraph description in
        RecBayes (Ribeiro et al., 2026, section 5.2). They read the full state, like their Pursuit
        counterparts. Choices of mine are marked [choice].
            GR  greedy: goes to the closest food and ignores obstacles (a blocked move is simply
                issued and fails). [choice] distance = Manhattan, ties -> lowest food index; it
                heads for the closest of the food's four neighbour cells and moves along the axis
                with the larger remaining distance (ties: either, with equal probability).
            TA  teammate aware: targets the highest-level food and walks a shortest path around
                teammates and food. [choice] ties -> lowest food index; the four neighbour cells
                are handed out greedily: agents already next to the food keep their cell, then
                farthest agent first, each taking its closest free cell (as the Pursuit TA does); deterministic first step of a breadth-first path;
                NONE when no path exists.
            PD  probabilistic destinations: same target, but plans the surround jointly.
                [choice] the neighbour cells are assigned to the agents by minimising the total
                Manhattan distance; it then picks uniformly among the moves that shorten its
                obstacle-aware path to its own cell (NONE when there is none).
        All three LOAD whenever they stand next to their target food.
"""
from collections import deque
from itertools import permutations

import numpy as np

from env.lbf.dynamics import is_valid
from env.lbf.state import NONE, NORTH, SOUTH, WEST, EAST, LOAD, MOVES, NUM_ACTIONS

TYPES = ("H1", "H2", "H3", "H4", "GR", "TA", "PD")


def _one_hot(a):
    p = np.zeros(NUM_ACTIONS)
    p[a] = 1.0
    return p


def _uniform(actions):
    p = np.zeros(NUM_ACTIONS)
    p[list(actions)] = 1.0 / len(actions)
    return p


# --------------------------------------------------------------------------- H1-H4 (lb-foraging)

class Heuristic:
    """Common part of H1-H4: the observation of lb-foraging's `_make_obs`, `_closest_food` and
    `_move_towards`."""
    kind = None

    def __init__(self, index, sight):
        self.index, self.sight = index, sight

    def policy(self, state):
        s = self.sight
        r, c, level = state.agents[self.index]
        field = state.field
        rows, cols = field.shape
        window = field[max(r - s, 0):min(r + s + 1, rows), max(c - s, 0):min(c + s + 1, cols)]
        off_r, off_c = min(s, r), min(s, c)
        me = (off_r, off_c)                                  # own position inside the window
        players = []                                         # (window position, level) of visible players
        for (pr, pc, pl) in state.agents:
            tr, tc = pr - r + off_r, pc - c + off_c
            if min(tr, tc) >= 0 and max(tr, tc) <= 2 * s:
                players.append(((tr, tc), pl))
        valid = [a for a in range(NUM_ACTIONS) if is_valid(field, r, c, a)]

        if self.kind in ("H2", "H4"):
            start = np.rint(np.array([p for p, _ in players], dtype=float).mean(axis=0))
        else:
            start = me
        max_level = {"H1": None, "H2": None, "H3": level, "H4": sum(l for _, l in players)}[self.kind]
        target = self._closest_food(window, max_level, start)
        if target is None:
            return _uniform(valid)
        tr, tc = target
        if abs(tr - me[0]) + abs(tc - me[1]) == 1:
            return _one_hot(LOAD)
        if tr < me[0] and NORTH in valid:
            return _one_hot(NORTH)
        if tr > me[0] and SOUTH in valid:
            return _one_hot(SOUTH)
        if tc > me[1] and EAST in valid:
            return _one_hot(EAST)
        if tc < me[1] and WEST in valid:
            return _one_hot(WEST)
        return _uniform(valid)

    @staticmethod
    def _closest_food(window, max_level, start):
        f = window.copy()
        if max_level:
            f[f > max_level] = 0
        rr, cc = np.nonzero(f)
        if len(rr) == 0:
            return None
        i = int(((rr - start[0]) ** 2 + (cc - start[1]) ** 2).argmin())
        return int(rr[i]), int(cc[i])


def _heuristic(kind):
    return type(kind, (Heuristic,), {"kind": kind})


H1, H2, H3, H4 = (_heuristic(k) for k in ("H1", "H2", "H3", "H4"))


# ------------------------------------------------------------------------------ GR, TA, PD

def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _neighbours(cell, shape):
    """In-bounds orthogonal neighbours in the order N, S, W, E."""
    out = []
    for a in (NORTH, SOUTH, WEST, EAST):
        r, c = cell[0] + MOVES[a][0], cell[1] + MOVES[a][1]
        if 0 <= r < shape[0] and 0 <= c < shape[1]:
            out.append((r, c))
    return out


def _alive_foods(state):
    return [(j, (r, c), lvl) for j, (r, c, lvl) in enumerate(state.foods) if lvl > 0]


def _best_food(state):
    """Highest-level food, ties -> lowest index. None when no food is left."""
    foods = _alive_foods(state)
    if not foods:
        return None
    return max(foods, key=lambda f: (f[2], -f[0]))[1]


def _distances_to(goal, blocked, shape):
    """Breadth-first distances from every free cell to `goal` (cells in `blocked` are walls)."""
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for nb in _neighbours(cell, shape):
            if nb not in dist and nb not in blocked:
                dist[nb] = dist[cell] + 1
                queue.append(nb)
    return dist


class Greedy:

    def __init__(self, index, sight=None):
        self.index = index

    def policy(self, state):
        foods = _alive_foods(state)
        if not foods:
            return _one_hot(NONE)
        me = state.agents[self.index][:2]
        _, food, _ = min(foods, key=lambda f: (_manhattan(me, f[1]), f[0]))
        if _manhattan(me, food) == 1:
            return _one_hot(LOAD)
        dest = min(_neighbours(food, state.world_size), key=lambda cell: _manhattan(me, cell))
        dr, dc = dest[0] - me[0], dest[1] - me[1]
        vertical = NORTH if dr < 0 else SOUTH
        horizontal = WEST if dc < 0 else EAST
        if abs(dr) > abs(dc):
            return _one_hot(vertical)
        if abs(dc) > abs(dr):
            return _one_hot(horizontal)
        return _uniform([vertical, horizontal])


class TeammateAware:

    def __init__(self, index, sight=None):
        self.index = index

    def _assignment(self, state, food):
        """Farthest agent first, each takes its closest free neighbour cell of the food."""
        cells = _neighbours(food, state.world_size)
        order = sorted(range(len(state.agents)), key=lambda i: (-_manhattan(state.agents[i][:2], food), i))
        taken, out = set(), {}
        for i in order:                                         # agents already next to the food keep their cell
            if state.agents[i][:2] in cells and state.agents[i][:2] not in taken:
                out[i] = state.agents[i][:2]
                taken.add(out[i])
        for i in order:
            if i in out:
                continue
            free = [cell for cell in cells if cell not in taken]
            if not free:
                break
            out[i] = min(free, key=lambda cell: _manhattan(state.agents[i][:2], cell))
            taken.add(out[i])
        return out

    def _blocked(self, state):
        cells = {(r, c) for _, (r, c), _ in _alive_foods(state)}
        cells |= {a[:2] for i, a in enumerate(state.agents) if i != self.index}
        return cells

    def _moves(self, state):
        """-> ("load",) | ("none",) | ("moves", [actions that shorten the path to the own cell])."""
        food = _best_food(state)
        if food is None:
            return ("none",)
        me = state.agents[self.index][:2]
        if _manhattan(me, food) == 1:
            return ("load",)
        dest = self._assignment(state, food).get(self.index)
        if dest is None:
            return ("none",)
        blocked = self._blocked(state) - {dest}
        dist = _distances_to(dest, blocked, state.world_size)
        if me not in dist:
            return ("none",)
        good = []
        for a in (NORTH, SOUTH, WEST, EAST):
            nb = (me[0] + MOVES[a][0], me[1] + MOVES[a][1])
            if nb in dist and dist[nb] == dist[me] - 1:
                good.append(a)
        return ("moves", good) if good else ("none",)

    def policy(self, state):
        res = self._moves(state)
        if res[0] == "load":
            return _one_hot(LOAD)
        if res[0] == "none":
            return _one_hot(NONE)
        return _one_hot(res[1][0])                              # deterministic: first shortest-path move


class ProbabilisticDestinations(TeammateAware):

    def _assignment(self, state, food):
        """Joint plan: the assignment of neighbour cells to agents with the smallest total distance."""
        cells = _neighbours(food, state.world_size)
        agents = [a[:2] for a in state.agents]
        k = min(len(cells), len(agents))
        best, best_cost = None, None
        for perm in permutations(range(len(cells)), k):
            cost = sum(_manhattan(agents[i], cells[perm[i]]) for i in range(k))
            if best_cost is None or cost < best_cost:
                best, best_cost = perm, cost
        return {i: cells[best[i]] for i in range(k)}

    def policy(self, state):
        res = self._moves(state)
        if res[0] == "load":
            return _one_hot(LOAD)
        if res[0] == "none":
            return _one_hot(NONE)
        return _uniform(res[1])                                 # any shortest-path move, uniformly


_CLASSES = {"H1": H1, "H2": H2, "H3": H3, "H4": H4, "GR": Greedy, "TA": TeammateAware,
            "PD": ProbabilisticDestinations}


def make_teammate(type_name, index, sight=2):
    return _CLASSES[type_name](index, sight)
