"""Hand-coded Pursuit teammates.

TA / GR / PD are ported from TEAMSTER pursuit-domain/agents/teammates/*.py: the body of
each `policy` is the official code, except that it receives a PursuitState directly
(the official code rebuilds it from features) and yaaf's one-line policy helpers are inlined.

GP (greedy probabilistic) is ported from Barrett's original C++ implementation,
rl_pursuit/src/controller/PredatorGreedyProbabilistic.cpp (+ getGreedyDesiredPosition in
PredatorGreedy.cpp). TEAMSTER's code does not include it.

Every teammate exposes `policy(state) -> np.ndarray[4]`, an action distribution over
(RIGHT, LEFT, DOWN, UP), i.e. the order of env.pursuit.utils.agent_directions().

Teammate view (design doc 3, section 1.0, 2026-12-08), switch `spec.teammate_view`:
  global     the official rules on the full state (default; unchanged)
  local      the same rule on what the teammate sees: its own position and the entities inside its
             (2r+1) x (2r+1) window (torus, the ad hoc agent's window, env/pursuit/local_obs.py). Unseen
             predators are not obstacles; TA assigns the cells around the prey among the predators it sees
             (itself included). Prey out of view -> uniform random move.
  local_mem  as local, plus one memory cell: the prey's last seen position. While the prey is out of view the
             rule acts as if the prey sat in that cell; the memory is dropped when that cell is in view and the
             prey is not there. The memory is a deterministic function of the teammate's own observation
             history (design doc 1, section 5.3). Stateful: reset() at episode start, policy(state) is pure,
             observe(state, action) commits the step (the action taken; this rule does not use it, a recurrent
             learned teammate does, env/pursuit/teammates/learned.py).
"""
from collections import deque
import itertools
import math

import numpy as np

from env.pursuit.astar import A_star_search
from env.pursuit.local_obs import _wrapped_delta
from env.pursuit.utils import (direction, direction_x, direction_y, distance, move, agent_directions,
                               argmin, argmax, manhattan_distance, softmax, neighbors)

NUM_ACTIONS = 4


def random_policy(num_actions=NUM_ACTIONS):
    return np.zeros((num_actions,)) + 1 / num_actions


def policy_from_action(action, num_actions=NUM_ACTIONS):
    policy = np.zeros((num_actions,))
    policy[action] = 1.0
    return policy


class PursuitTeammate:

    name = "teammate"
    short = "??"
    stateful = False

    def __init__(self, id, world_size):
        self._id = id
        self._action_space = agent_directions()
        self._num_actions = len(self._action_space)
        self.world_size = world_size

    @property
    def id(self):
        return self._id

    def policy(self, state):
        raise NotImplementedError()


class GreedyAgent(PursuitTeammate):

    name = "greedy"
    short = "GR"

    def policy(self, state):

        policy = np.zeros((self._num_actions,))

        w, h = state.world_size
        my_pos = state.agents_positions[self.id]
        closest_prey, d = None, None
        for prey in state.prey_positions:

            distance_to_prey = sum(distance(my_pos, prey, w, h))

            # already neighboring some prey
            if distance_to_prey == 1:
                chosen_action = direction(my_pos, prey, w, h)
                action_index = self._action_space.index(tuple(chosen_action))
                policy[action_index] = 1.0
                return policy

            # get the closest non cornered prey
            if d is None or (not state.cornered_position(prey) and distance_to_prey < d):
                closest_prey, d = prey, distance_to_prey

        # unoccupied neighboring cells, sorted by proximity to agent
        targets = [move(closest_prey, dir, (w, h)) for dir in self._action_space]
        targets = list(filter(lambda x: x not in state.occupied_cells, targets))

        if len(targets) == 0:
            policy = random_policy(self._num_actions)
            return policy

        target = min(targets, key=lambda pos: sum(distance(my_pos, pos, w, h)))

        dx, dy = distance(my_pos, target, w, h)
        move_x = (direction_x(my_pos, target, w), 0)
        move_y = (0, direction_y(my_pos, target, h))
        pos_x = move(my_pos, move_x, (w, h))
        pos_y = move(my_pos, move_y, (w, h))

        # moving horizontally since there's a free cell
        if pos_x not in state.occupied_cells and (dx > dy or dx <= dy and pos_y in state.occupied_cells):
            action = move_x
            if action == (0, 0):
                return random_policy(self._num_actions)
            else:
                action_index = self._action_space.index(action)
                policy[action_index] = 1.0
                return policy

        # moving vertically since there's a free cell
        elif pos_y not in state.occupied_cells and (dx <= dy or dx > dy and pos_x in state.occupied_cells):
            action = move_y
            if action == (0, 0):
                return random_policy(self._num_actions)
            else:
                action_index = self._action_space.index(action)
                policy[action_index] = 1.0
                return policy

        # moving randomly since there are no free cells towards prey
        else:
            policy = random_policy(self._num_actions)
            return policy


class TeammateAwareAgent(PursuitTeammate):

    name = "teammate aware"
    short = "TA"

    def policy(self, state):

        actions = agent_directions()
        num_actions = len(actions)
        position = state.agents_positions[self.id]
        w, h = state.world_size

        # Official code loops over preys looking for the closest non-cornered one; with a single
        # prey the first iteration always selects it (the `d is None` branch short-circuits).
        closest_prey = state.prey_positions[0]
        last_prey_position = closest_prey

        agents = state.agents_positions

        # sort the agents by the worst shortest distance to the prey
        neighboring = [move(closest_prey, d, (w, h)) for d in actions]
        distances = [[sum(distance(a, p, w, h)) for p in neighboring] for a in agents]
        target_prey = 0
        for _ in range(len(agents)):
            min_distances = [min(d) for d in distances]
            min_indices = [argmin(d) for d in distances]
            selected_agent = argmax(min_distances)
            target_prey = min_indices[selected_agent]
            if selected_agent == self.id:
                break
            # remove the target from other agents
            for d in distances:
                d[target_prey] = 2 ** 31
            # remove the agent itself
            for i in range(len(distances[selected_agent])):
                distances[selected_agent][i] = -1

        target_prey = neighboring[target_prey]
        # if already at destination, just follow the prey
        if position == target_prey:
            action = tuple(direction(position, last_prey_position, w, h))
            a = actions.index(action)
            return policy_from_action(a, num_actions)

        action, _ = A_star_search(position, state.occupied_cells - {target_prey}, target_prey, (w, h))

        if action is None:
            return random_policy(num_actions)
        else:
            a = actions.index(tuple(action))
            return policy_from_action(a, num_actions)


class ProbabilisticDestinationsAgent(PursuitTeammate):

    name = "probabilistic destinations"
    short = "PD"

    def policy(self, state):

        directions = agent_directions()
        policy = np.zeros(4)
        w, h = state.world_size
        cell = state.agents_positions[self.id]
        prey = state.prey_positions[0]

        # don't go further than half the world
        maximum_lookout_distance = min(min(w, h) // 2, manhattan_distance(cell, prey, w, h))
        # if im next to the prey, move onto it
        if maximum_lookout_distance == 1:
            action = agent_directions().index(direction(cell, prey, w, h))
            return policy_from_action(action, 4)

        distances = np.arange(1, maximum_lookout_distance)
        distance_probabilities = softmax(distances, -1)
        for i in range(len(distances)):
            dist = distances[i]
            # all destinations at distance = dist from the prey, which are unblocked and which action should the
            # agent take
            destinations, destination_directions = self.compute_destinations(dist, state)
            if len(destinations) == 0:
                continue

            # distances between each destination and me
            dist_to_me = np.array([manhattan_distance(cell, dest, w, h) for dest in destinations])

            dist_to_me_probs = softmax(dist_to_me, -1)
            for j, d in enumerate(destination_directions):
                policy[directions.index(d)] += dist_to_me_probs[j] * distance_probabilities[i]

        # if nothing available, move randomly to an unblocked cell
        if sum(policy) == 0:
            for d in directions:
                if move(cell, d, (w, h)) not in state.occupied_cells:
                    policy[directions.index(d)] = 1.0

        # (not in the official code) fully boxed in: every move is blocked, any action is a no-op
        if sum(policy) == 0:
            return random_policy(4)

        policy /= sum(policy)

        return policy

    def compute_destinations(self, distance, state):

        w, h = state.world_size
        px, py = state.prey_positions[0]
        my_pos = state.agents_positions[self.id]
        all_dests = []
        all_actions = []

        def destinations():
            # from top to right
            for i in range(distance):
                yield (px + i) % w, (py - distance + i) % h

            # from right to bottom
            for i in range(distance):
                yield (px + distance - i) % w, (py + i) % h

            # from bottom to left
            for i in range(distance):
                yield (px - i) % w, (py + distance - i) % h

            # from left to top
            for i in range(distance):
                yield (px - distance + i) % w, (py - i) % h

        for dest in destinations():
            action = direction(my_pos, dest, w, h)
            # (0, 0) happens when the agent already sits on the destination; the official code would
            # crash on `directions.index((0, 0))`, which cannot occur for distance >= 1 from an
            # unoccupied destination, so this guard is never hit in practice.
            if action == (0, 0):
                continue
            if dest not in state.occupied_cells and move(my_pos, action, (w, h)) not in state.occupied_cells:
                all_dests.append(dest)
                all_actions.append(action)

        return all_dests, all_actions


class GreedyProbabilisticAgent(PursuitTeammate):
    """Barrett's PredatorGreedyProbabilistic: greedy destination, randomised path to it."""

    name = "greedy probabilistic"
    short = "GP"

    blocked_penalty = 3
    dimension_factor = 2.0    # +2 -> prefer larger dimension
    direction_factor = -2.0   # -2 -> prefer a shorter direction

    @staticmethod
    def _softmax2(x1, x2, factor):
        """Probability of x1 under a two-way softmax (rl_pursuit/src/common/Util.cpp)."""
        m = max(factor * x1, factor * x2)
        e1 = math.exp(factor * x1 - m)
        e2 = math.exp(factor * x2 - m)
        return e1 / (e1 + e2)

    def _greedy_desired_position(self, state):
        """getGreedyDesiredPosition: nearest free cell neighbouring the prey; the prey cell itself
        if already adjacent."""
        w, h = state.world_size
        my_pos = state.agents_positions[self.id]
        prey = state.prey_positions[0]
        occupied = state.occupied_cells
        min_dist, min_pos = None, None
        # Barrett's neighbour order is RIGHT, LEFT, UP(0,+1), DOWN(0,-1), which is the same
        # displacement order as TEAMSTER's (RIGHT, LEFT, DOWN(0,+1), UP(0,-1)).
        for d in self._action_space:
            pos = move(prey, d, (w, h))
            if pos == my_pos:
                return prey
            if pos not in occupied:
                dist = sum(distance(pos, my_pos, w, h))
                if min_dist is None or dist < min_dist:
                    min_dist, min_pos = dist, pos
        if min_pos is None:   # every neighbour taken by someone else (only in degenerate states)
            return prey
        return min_pos

    def policy(self, state):
        w, h = state.world_size
        my_pos = state.agents_positions[self.id]
        prey = state.prey_positions[0]
        desired = self._greedy_desired_position(state)

        # dists[0]: distance going in the positive direction, dists[1]: in the negative one
        fwd = [(desired[0] - my_pos[0]) % w, (desired[1] - my_pos[1]) % h]
        bwd = [(my_pos[0] - desired[0]) % w, (my_pos[1] - desired[1]) % h]
        min_x = min(fwd[0], bwd[0])
        min_y = min(fwd[1], bwd[1])

        # adjust the distances to account for obstacles (the prey does not count as one)
        occupied = state.occupied_cells
        for mv in self._action_space:
            pos = move(my_pos, mv, (w, h))
            if pos in occupied and pos != prey:
                if mv[0] > 0: fwd[0] += self.blocked_penalty
                elif mv[0] < 0: bwd[0] += self.blocked_penalty
                elif mv[1] > 0: fwd[1] += self.blocked_penalty
                elif mv[1] < 0: bwd[1] += self.blocked_penalty

        prob_min_x = self._softmax2(min_x, min_y, self.dimension_factor)
        policy = np.zeros(4)
        prob = self._softmax2(fwd[0], bwd[0], self.direction_factor)
        policy[0] = prob_min_x * prob                    # (+1, 0)
        policy[1] = prob_min_x * (1.0 - prob)            # (-1, 0)
        prob = self._softmax2(fwd[1], bwd[1], self.direction_factor)
        policy[2] = (1.0 - prob_min_x) * prob            # (0, +1)
        policy[3] = (1.0 - prob_min_x) * (1.0 - prob)    # (0, -1)
        return policy / policy.sum()


class RandomAgent(PursuitTeammate):
    """Dev-only teammate: uniform random movement."""

    name = "random"
    short = "RN"

    def policy(self, state):
        return random_policy(self._num_actions)


class EpsGreedyAgent(PursuitTeammate):
    """Dev-only teammate: epsilon-greedy chase (eps=0.3)."""

    name = "epsilon greedy"
    short = "EG"
    eps = 0.3

    def __init__(self, id, world_size, eps=0.3):
        super().__init__(id, world_size)
        self.eps = float(eps)
        self._greedy = GreedyAgent(id, world_size)

    def policy(self, state):
        self._greedy._id = self._id
        return (1.0 - self.eps) * self._greedy.policy(state) + self.eps * random_policy(self._num_actions)


class LazyAgent(PursuitTeammate):
    """Dev-only teammate: chases greedily when prey is within radius r, else moves randomly."""

    name = "lazy"
    short = "LZ"
    radius = 2

    def __init__(self, id, world_size, radius=2):
        super().__init__(id, world_size)
        self.radius = int(radius)
        self._greedy = GreedyAgent(id, world_size)

    def policy(self, state):
        my_pos = state.agents_positions[self.id]
        if any(in_window(my_pos, prey, state.world_size, self.radius) for prey in state.prey_positions):
            self._greedy._id = self._id
            return self._greedy.policy(state)
        return random_policy(self._num_actions)


class SweeperAgent(PursuitTeammate):
    """Dev-only teammate: deterministic boustrophedon (snake) patrol over the grid."""

    name = "sweeper"
    short = "SW"

    def policy(self, state):
        w, h = state.world_size
        my_pos = state.agents_positions[self.id]
        x, y = my_pos
        if y % 2 == 0:
            desired = (1, 0) if x < w - 1 else (0, 1)
        else:
            desired = (-1, 0) if x > 0 else (0, 1)

        nxt = move(my_pos, desired, (w, h))
        if nxt not in set(state.agents_positions):
            return policy_from_action(self._action_space.index(desired), self._num_actions)

        occupied = state.occupied_cells
        policy = np.zeros((self._num_actions,))
        for idx, d in enumerate(self._action_space):
            if move(my_pos, d, (w, h)) not in occupied:
                policy[idx] = 1.0
        total = float(policy.sum())
        return (policy / total) if total > 0.0 else random_policy(self._num_actions)


class _WaitingTeammateBase(PursuitTeammate):
    """GPL (Rahman et al., ICML 2021, App. B.4.1) waiting-based Pursuit heuristic.

    Chases greedily/teammate-awarely from afar, waits (uniform random move) once
    inside `wait_radius` if no teammate is yet inside `wait_radius` of the prey,
    and engages as soon as at least one other predator enters `wait_radius`.
    """

    _base_cls = None

    def __init__(self, id, world_size, wait_radius=None):
        super().__init__(id, world_size)
        w, h = tuple(world_size)
        self.wait_radius = (
            max(1, min(w, h) // 4) if wait_radius is None else int(wait_radius)
        )
        self._base = self._base_cls(id, world_size)

    def _should_wait(self, state):
        w, h = state.world_size
        agents = state.agents_positions
        my_pos = agents[self.id]
        closest_prey, my_d = None, None
        for prey in state.prey_positions:
            d = manhattan_distance(my_pos, prey, w, h)
            if my_d is None or d < my_d:
                closest_prey, my_d = prey, d
        if closest_prey is None or my_d > self.wait_radius:
            return False
        for idx, pos in enumerate(agents):
            if idx != self.id and manhattan_distance(pos, closest_prey, w, h) <= self.wait_radius:
                return False
        return True

    def policy(self, state):
        if self._should_wait(state):
            return random_policy(self._num_actions)
        self._base._id = self._id
        return self._base.policy(state)


class GreedyWaitingAgent(_WaitingTeammateBase):
    """GPL H7 heuristic: greedy pursuit outside waiting zone, wait if alone inside."""

    name = "greedy_waiting"
    short = "H7"
    _base_cls = GreedyAgent


class TeammateAwareWaitingAgent(_WaitingTeammateBase):
    """GPL H9 heuristic: teammate-aware pursuit outside waiting zone, wait if alone inside."""

    name = "teammate_aware_waiting"
    short = "H9"
    _base_cls = TeammateAwareAgent


_TORUS_PREY_BFS_CACHE = {}


def _torus_prey_bfs(world_size):
    """Cached shortest-path distance tables on a w x h torus treating ONLY prey at (0, 0) as obstacle.

    Returns a tuple of 4 2D int lists (ordered as agent_directions(): R, L, D, U), where
    table[d_idx][dx][dy] is the shortest path length from relative cell (dx, dy) to neighbor d_idx
    of (0, 0). Cell (0, 0) itself has distance 10**9.
    """
    ws = (int(world_size[0]), int(world_size[1]))
    hit = _TORUS_PREY_BFS_CACHE.get(ws)
    if hit is not None:
        return hit
    w, h = ws
    inf = 10 ** 9
    dirs = agent_directions()
    tables = []
    for dx0, dy0 in dirs:
        dist = [[inf] * h for _ in range(w)]
        sx, sy = dx0 % w, dy0 % h
        dist[sx][sy] = 0
        q = deque([(sx, sy)])
        while q:
            x, y = q.popleft()
            nd = dist[x][y] + 1
            for mx, my in dirs:
                nx, ny = (x + mx) % w, (y + my) % h
                if nx == 0 and ny == 0:
                    continue
                if nd < dist[nx][ny]:
                    dist[nx][ny] = nd
                    q.append((nx, ny))
        tables.append(dist)
    hit = tuple(tables)
    _TORUS_PREY_BFS_CACHE[ws] = hit
    return hit


class FixedGapAgent(PursuitTeammate):
    """Diagnostic fixed-gap rule: three teammates surround prey leaving `gap_dir_idx` open.

    Direction index order matches agent_directions(): 0=RIGHT, 1=LEFT, 2=DOWN, 3=UP.
    Sorting key matches the reference C implementation exactly:
        w * ((y - y_p) % h) + ((x - x_p) % w)   ascending
    Tie-breaking takes the FIRST minimum-total-distance permutation in itertools.permutations order.
    """

    gap_dir_idx = 0
    check_order = (0, 1, 2, 3)

    def _mate_ids(self, agents):
        if len(agents) >= 4 and self.id in (1, 2, 3):
            return [1, 2, 3]
        if self.id != 0:
            return [i for i in range(len(agents)) if i != 0]
        return [i for i in range(min(3, len(agents)))]

    def _assigned_target(self, state):
        w, h = state.world_size
        prey = state.prey_positions[0]
        px, py = prey
        agents = state.agents_positions

        target_dirs = [d for d in range(4) if d != self.gap_dir_idx]
        bfs = _torus_prey_bfs((w, h))

        mate_ids = self._mate_ids(agents)
        sorted_mates = sorted(
            ((mid, agents[mid]) for mid in mate_ids),
            key=lambda item: (w * ((item[1][1] - py) % h) + ((item[1][0] - px) % w), item[0]),
        )
        n_m = len(sorted_mates)
        costs = [
            [bfs[target_dirs[j]][(pos[0] - px) % w][(pos[1] - py) % h] for j in range(len(target_dirs))]
            for _, pos in sorted_mates
        ]

        best_cost = None
        best_perm = None
        for perm in itertools.permutations(range(len(target_dirs)), n_m):
            tot = 0
            for i in range(n_m):
                tot += costs[i][perm[i]]
            if best_cost is None or tot < best_cost:
                best_cost = tot
                best_perm = perm

        my_rank = next(i for i, (mid, _) in enumerate(sorted_mates) if mid == self.id)
        t_dir = target_dirs[best_perm[my_rank]]
        t_cell = move(prey, self._action_space[t_dir], (w, h))
        return t_dir, t_cell, bfs

    def policy(self, state):
        w, h = state.world_size
        prey = state.prey_positions[0]
        px, py = prey
        my_pos = state.agents_positions[self.id]

        t_dir, t_cell, bfs = self._assigned_target(state)

        if my_pos == t_cell:
            act = tuple(direction(my_pos, prey, w, h))
            return policy_from_action(self._action_space.index(act), self._num_actions)

        cur_d = bfs[t_dir][(my_pos[0] - px) % w][(my_pos[1] - py) % h]
        occupied = state.occupied_cells
        for a in self.check_order:
            nxt = move(my_pos, self._action_space[a], (w, h))
            if nxt not in occupied and bfs[t_dir][(nxt[0] - px) % w][(nxt[1] - py) % h] < cur_d:
                return policy_from_action(a, self._num_actions)
        return random_policy(self._num_actions)


class FixedGapUniformAgent(FixedGapAgent):
    """Dev-only same-gap, different-path rule (pure behavior shift vs FX*/FY*):
    uses the exact same torus BFS assignment as FixedGapAgent, then chooses
    uniformly at random among all unblocked BFS-shortest-path moves.
    """

    def policy(self, state):
        w, h = state.world_size
        prey = state.prey_positions[0]
        px, py = prey
        my_pos = state.agents_positions[self.id]

        t_dir, t_cell, bfs = self._assigned_target(state)

        if my_pos == t_cell:
            act = tuple(direction(my_pos, prey, w, h))
            return policy_from_action(self._action_space.index(act), self._num_actions)

        cur_d = bfs[t_dir][(my_pos[0] - px) % w][(my_pos[1] - py) % h]
        occupied = state.occupied_cells
        good = [
            a for a in range(self._num_actions)
            if (nxt := move(my_pos, self._action_space[a], (w, h))) not in occupied
            and bfs[t_dir][(nxt[0] - px) % w][(nxt[1] - py) % h] < cur_d
        ]
        if not good:
            return random_policy(self._num_actions)
        p = np.zeros((self._num_actions,))
        prob = 1.0 / len(good)
        for a in good:
            p[a] = prob
        return p


class FixedGapFMRAgent(FixedGapUniformAgent):
    name = "fixed gap FMR (dev same-gap uniform)"
    short = "FMR"
    gap_dir_idx = 0


class FixedGapFMLAgent(FixedGapUniformAgent):
    name = "fixed gap FML (dev same-gap uniform)"
    short = "FML"
    gap_dir_idx = 1


class FixedGapFMDAgent(FixedGapUniformAgent):
    name = "fixed gap FMD (dev same-gap uniform)"
    short = "FMD"
    gap_dir_idx = 2


class FixedGapFMUAgent(FixedGapUniformAgent):
    name = "fixed gap FMU (dev same-gap uniform)"
    short = "FMU"
    gap_dir_idx = 3


class FixedGapFXRAgent(FixedGapAgent):
    name = "fixed gap FXR"
    short = "FXR"
    gap_dir_idx = 0
    check_order = (0, 1, 2, 3)


class FixedGapFXLAgent(FixedGapAgent):
    name = "fixed gap FXL"
    short = "FXL"
    gap_dir_idx = 1
    check_order = (0, 1, 2, 3)


class FixedGapFXDAgent(FixedGapAgent):
    name = "fixed gap FXD"
    short = "FXD"
    gap_dir_idx = 2
    check_order = (0, 1, 2, 3)


class FixedGapFXUAgent(FixedGapAgent):
    name = "fixed gap FXU"
    short = "FXU"
    gap_dir_idx = 3
    check_order = (0, 1, 2, 3)


class FixedGapFYRAgent(FixedGapAgent):
    name = "fixed gap FYR"
    short = "FYR"
    gap_dir_idx = 0
    check_order = (2, 3, 0, 1)


class FixedGapFYLAgent(FixedGapAgent):
    name = "fixed gap FYL"
    short = "FYL"
    gap_dir_idx = 1
    check_order = (2, 3, 0, 1)


class FixedGapFYUAgent(FixedGapAgent):
    name = "fixed gap FYU"
    short = "FYU"
    gap_dir_idx = 3
    check_order = (2, 3, 0, 1)


class _NearGapAgent(PursuitTeammate):
    """Motivation-only teammate: GR when own Manhattan distance to prey > 2, else FixedGap (3-teammate joint assign)."""

    _fg_cls = None
    switch_dist = 2

    def __init__(self, id, world_size):
        super().__init__(id, world_size)
        self._greedy = GreedyAgent(id, world_size)
        self._fg = self._fg_cls(id, world_size)

    def policy(self, state):
        w, h = state.world_size
        my_pos = state.agents_positions[self.id]
        prey = state.prey_positions[0]
        if manhattan_distance(my_pos, prey, w, h) > self.switch_dist:
            self._greedy._id = self._id
            return self._greedy.policy(state)
        self._fg._id = self._id
        return self._fg.policy(state)


class NearGapRAgent(_NearGapAgent):
    name = "near gap NGR (motivation only)"
    short = "NGR"
    _fg_cls = FixedGapFXRAgent


class NearGapLAgent(_NearGapAgent):
    name = "near gap NGL (motivation only)"
    short = "NGL"
    _fg_cls = FixedGapFXLAgent


TEAMMATE_CLASSES = {
    "TA": TeammateAwareAgent,
    "GR": GreedyAgent,
    "PD": ProbabilisticDestinationsAgent,
    "GP": GreedyProbabilisticAgent,
    "H7": GreedyWaitingAgent,
    "H9": TeammateAwareWaitingAgent,
    "RN": RandomAgent,
    "EG": EpsGreedyAgent,
    "LZ": LazyAgent,
    "SW": SweeperAgent,
    "FXR": FixedGapFXRAgent,
    "FXL": FixedGapFXLAgent,
    "FXD": FixedGapFXDAgent,
    "FXU": FixedGapFXUAgent,
    "FYR": FixedGapFYRAgent,
    "FYL": FixedGapFYLAgent,
    "FYU": FixedGapFYUAgent,
    "FMR": FixedGapFMRAgent,
    "FML": FixedGapFMLAgent,
    "FMD": FixedGapFMDAgent,
    "FMU": FixedGapFMUAgent,
    "NGR": NearGapRAgent,
    "NGL": NearGapLAgent,
}

TEAMMATE_VIEWS = ("global", "local", "local_mem")


def in_window(own, pos, world_size, view_radius):
    """Same visibility test as env/pursuit/local_obs.py: inside the (2r+1) x (2r+1) window, with wrap-around."""
    w, h = world_size
    return abs(_wrapped_delta(own[0], pos[0], w)) <= view_radius and \
        abs(_wrapped_delta(own[1], pos[1], h)) <= view_radius


class _LocalView:
    """The part of a PursuitState that the rules read, restricted to what one teammate sees."""

    __slots__ = ("agents_positions", "prey_positions", "world_size", "_occupied")

    def __init__(self, agents_positions, prey_positions, world_size):
        self.agents_positions = agents_positions
        self.prey_positions = prey_positions
        self.world_size = world_size
        self._occupied = set(agents_positions) | set(prey_positions)

    @property
    def occupied_cells(self):
        return self._occupied

    def cornered_position(self, position):
        for neighbor in neighbors(position, self.world_size):
            if neighbor not in self._occupied:
                return False
        return True


class LocalViewTeammate(PursuitTeammate):
    """A hand-coded rule applied to the teammate's local view (views `local` / `local_mem`, module docstring)."""

    def __init__(self, base_cls, id, world_size, view_radius, memory=False):
        super().__init__(id, world_size)
        self.base = base_cls(id, world_size)
        self.name = f"{base_cls.name} ({'local, memory' if memory else 'local'})"
        self.short = base_cls.short
        self.view_radius = int(view_radius)
        self.memory = bool(memory)
        self.stateful = self.memory
        self._mem = None

    def reset(self):
        self._mem = None

    def _see(self, state):
        """-> (visible predators incl. self, own index among them, prey cell used by the rule or None, new memory)."""
        ws, r = tuple(state.world_size), self.view_radius
        own = state.agents_positions[self.id]
        agents, idx = [], None
        for i, p in enumerate(state.agents_positions):
            if i == self.id:
                idx = len(agents)
                agents.append(p)
            elif in_window(own, p, ws, r):
                agents.append(p)
        prey = state.prey_positions[0]
        if in_window(own, prey, ws, r):
            target = mem = prey
        else:
            mem = self._mem if self.memory else None
            if mem is not None and in_window(own, mem, ws, r):     # the remembered cell is in view, prey not there
                mem = None
            target = mem
        return tuple(agents), idx, target, (mem if self.memory else None)

    def policy(self, state):
        agents, idx, target, _ = self._see(state)
        if target is None:
            return random_policy(self._num_actions)
        self.base._id = idx
        return self.base.policy(_LocalView(agents, (target,), tuple(state.world_size)))

    def observe(self, state, action=None):
        """Commit the step's observation (memory update); call once per real step, after policy(state)."""
        if self.memory:
            self._mem = self._see(state)[3]


def make_teammate(type_name, id, world_size, view="global", view_radius=1):
    """A hand-coded type (TA / GR / PD / GP) under the given view, or a frozen MARL policy "M:<run>/<checkpoint>"
    (env/pursuit/teammates/learned.py; always its own local view, whatever `view` says)."""
    if type_name.startswith("M:"):
        from env.pursuit.teammates.learned import LearnedTeammate
        return LearnedTeammate(type_name[2:], id, tuple(world_size))
    if view == "global":
        return TEAMMATE_CLASSES[type_name](id, world_size)
    if view in ("local", "local_mem"):
        return LocalViewTeammate(TEAMMATE_CLASSES[type_name], id, tuple(world_size), view_radius,
                                 memory=(view == "local_mem"))
    raise ValueError(f"teammate view {view!r} not in {TEAMMATE_VIEWS}")
