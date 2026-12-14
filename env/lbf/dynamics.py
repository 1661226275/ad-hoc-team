"""Transition of Level-Based Foraging, ported from ForagingEnv.step of lb-foraging.

Rules kept exactly as in the original, including two quirks:
  * an action that is not valid for the agent (moving off the grid or into a food cell, loading
    with no adjacent food) is replaced by NONE;
  * agents that want to enter the same cell all stay; an agent that stays (NONE / LOAD) blocks its
    own cell. Because an agent whose move fails does not re-block its cell, two agents can end up
    on the same cell (A moves into B's cell while B's own move is cancelled by a third agent).
Loading: the agents adjacent to a food that chose LOAD load it iff their levels sum to at least
the food level; each gets level_i * food / (sum of loader levels * total food spawned).
The transition is deterministic given the joint action.
"""
from env.lbf.state import LbfState, NONE, NORTH, SOUTH, WEST, EAST, LOAD, MOVES, NUM_ACTIONS


def adjacent_food(field, r, c):
    rows, cols = field.shape
    return (field[max(r - 1, 0), c] + field[min(r + 1, rows - 1), c]
            + field[r, max(c - 1, 0)] + field[r, min(c + 1, cols - 1)])


def adjacent_food_location(field, r, c):
    rows, cols = field.shape
    if r > 1 and field[r - 1, c] > 0:
        return r - 1, c
    if r < rows - 1 and field[r + 1, c] > 0:
        return r + 1, c
    if c > 1 and field[r, c - 1] > 0:
        return r, c - 1
    if c < cols - 1 and field[r, c + 1] > 0:
        return r, c + 1
    return None


def is_valid(field, r, c, action):
    rows, cols = field.shape
    if action == NONE:
        return True
    if action == NORTH:
        return r > 0 and field[r - 1, c] == 0
    if action == SOUTH:
        return r < rows - 1 and field[r + 1, c] == 0
    if action == WEST:
        return c > 0 and field[r, c - 1] == 0
    if action == EAST:
        return c < cols - 1 and field[r, c + 1] == 0
    if action == LOAD:
        return adjacent_food(field, r, c) > 0
    raise ValueError(action)


def valid_actions(state, agent):
    r, c, _ = state.agents[agent]
    f = state.field
    return [a for a in range(NUM_ACTIONS) if is_valid(f, r, c, a)]


def transition(state, joint):
    """-> (next_state, per-agent rewards). `joint`: one action per agent."""
    field = state.field
    n = len(state.agents)
    acts = [int(a) if is_valid(field, state.agents[i][0], state.agents[i][1], int(a)) else NONE
            for i, a in enumerate(joint)]
    wants = {}
    loading = []
    for i, a in enumerate(acts):
        r, c, _ = state.agents[i]
        if a in MOVES:
            dr, dc = MOVES[a]
            wants.setdefault((r + dr, c + dc), []).append(i)
        else:
            wants.setdefault((r, c), []).append(i)
            if a == LOAD:
                loading.append(i)
    pos = [(a[0], a[1]) for a in state.agents]
    for cell, who in wants.items():
        if len(who) == 1:
            pos[who[0]] = cell
    rewards = [0.0] * n
    foods = [list(f) for f in state.foods]
    field = field.copy()
    pending = set(loading)
    for i in loading:                                   # the outcome does not depend on the order:
        if i not in pending:                            # an agent is never adjacent to two foods
            continue
        loc = adjacent_food_location(field, *pos[i])
        if loc is None:
            pending.discard(i)
            continue
        fr, fc = loc
        food = int(field[fr, fc])
        group = [j for j in range(n) if (j in pending or j == i)
                 and ((abs(pos[j][0] - fr) == 1 and pos[j][1] == fc) or (abs(pos[j][1] - fc) == 1 and pos[j][0] == fr))]
        pending -= set(group)
        pending.discard(i)
        level = sum(state.agents[j][2] for j in group)
        if level < food:
            continue
        for j in group:
            rewards[j] = float(state.agents[j][2] * food) / float(level * state.food_total)
        field[fr, fc] = 0
        for f in foods:
            if (f[0], f[1]) == (fr, fc):
                f[2] = 0
    agents = [(pos[i][0], pos[i][1], state.agents[i][2]) for i in range(n)]
    return LbfState(agents, foods, state.food_total, state.world_size), rewards
