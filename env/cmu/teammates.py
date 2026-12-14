"""Hand-coded teammates of the CMU navigation domains, ported from TEAMSTER cmu-domain/backend/environments/cmu.py
(class OldCMUTeammate; paper: Altruistic / Selfish / Weighted-Altruistic, code: teammate aware / greedy / probabilistic
destinations). `policy(positions)` returns the distribution over the 5 actions.

Every agent's A* distance to every goal (other agents as obstacles; env.pursuit.astar, the same A* as the original,
called with the same (rows, cols) world-size argument):
  GR  greedy: walks to the closest goal not occupied by a teammate (ties: the original's sort order);
  TA  teammate aware: the goal assignment (permutation of goals over agents) with the smallest total distance;
      ties uniformly at random;
  PD  probabilistic destinations: an assignment drawn with softmin(total distance) among the non-blocked ones
      (only one non-blocked: as TA).
The original SAMPLES the assignment inside policy() and returns a one-hot action; here the policy is the exact mixture
of those one-hot actions over the assignment distribution (same behaviour, exact likelihoods).
Walking: the first A* step towards the goal with walls and teammates as obstacles; at the goal: STAY; no path: uniform.
"""
import itertools
import math

import numpy as np

from env.cmu.dynamics import NUM_ACTIONS, STAY
from env.pursuit.astar import A_star_search
from env.pursuit.utils import agent_directions, action_meanings

TYPES = ("TA", "GR", "PD")                    # TEAMSTER cmu-domain TEAMS order: teammate aware, greedy, prob. dest.
_ORIGINAL_NAMES = {"TA": "teammate aware", "GR": "greedy", "PD": "probabilistic destinations"}
_CMU_INDEX = {"Up": 0, "Down": 1, "Left": 2, "Right": 3}


def _one_hot(a):
    p = np.zeros(NUM_ACTIONS)
    p[a] = 1.0
    return p


class CmuTeammate:

    def __init__(self, index, type_name, layout, goals, obstacles):
        self.index, self.type = index, type_name
        self.layout, self.goals, self.obstacles = layout, list(goals), list(obstacles)
        self.rows, self.cols = layout.shape

    def _distances(self, cell, obstacles):
        out = []
        for goal in self.goals:
            action, d = A_star_search(cell, set(obstacles), goal, (self.rows, self.cols))
            out.append(d if action is not None else math.inf)
        return np.array(out, dtype=float)

    def _goto(self, cell, goal, obstacles):
        action, _ = A_star_search(cell, set(obstacles), goal, (self.rows, self.cols))
        if action is None:
            return np.ones(NUM_ACTIONS) / NUM_ACTIONS
        if action == (0, 0):
            return _one_hot(STAY)
        meaning = action_meanings()[agent_directions().index(action)]
        return _one_hot(_CMU_INDEX[meaning])

    def policy(self, positions):
        positions = [tuple(int(v) for v in p) for p in positions]
        me = positions[self.index]
        mates = [p for i, p in enumerate(positions) if i != self.index]
        mate_ids = [i for i in range(len(positions)) if i != self.index]
        my_obstacles = self.obstacles + mates
        my_d = self._distances(me, my_obstacles)
        if self.type == "GR":
            order = sorted(range(len(self.goals)), key=lambda g: my_d[g])        # stable, like sorted(dict.items())
            best = None
            for g in order:
                if all(m != self.goals[g] for m in mates):
                    best = self.goals[g]
                    break
            return self._goto(me, best, my_obstacles)
        dists = []
        for agent in range(len(positions)):
            if agent == self.index:
                dists.append(my_d)
            else:
                others = [p for t2, p in enumerate(mates) if t2 != agent]       # the original's indexing, kept
                dists.append(self._distances(mates[mate_ids.index(agent)], self.obstacles + [me] + others))
        strategies = list(itertools.permutations(range(len(self.goals)), r=len(positions)))
        steps = np.array([sum(dists[a][s[a]] for a in range(len(s))) for s in strategies])
        weights = np.zeros(len(strategies))
        argmins = np.flatnonzero(steps == steps.min())
        if self.type == "PD":
            ok = np.flatnonzero(steps != np.inf)
            if len(ok) > 1:
                s = steps[ok]
                w = np.exp(-(s - s.min()))
                weights[ok] = w / w.sum()
            else:
                weights[argmins] = 1.0 / len(argmins)
        else:
            weights[argmins] = 1.0 / len(argmins)
        out = np.zeros(NUM_ACTIONS)
        cache = {}
        for k in np.flatnonzero(weights):
            goal = self.goals[strategies[k][self.index]]
            if goal not in cache:
                cache[goal] = self._goto(me, goal, my_obstacles)
            out += weights[k] * cache[goal]
        return out


def make_teammate(type_name, index, layout, goals, obstacles):
    return CmuTeammate(index, type_name, layout, goals, obstacles)
