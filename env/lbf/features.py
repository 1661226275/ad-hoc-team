"""Input of a teammate model in LBF: phi_n(x), the state as seen from agent n (design doc 2, section 2.2).

Two versions (LBF plan of 2026-11-28, decision D5; the separability pre-check picks one by its threshold delta):

raw (`rel_agent`, the provisional proposal of docs/lbf_model_adaptation.md), 3 + 3 (A - 1) + 4 F values:
    own row, col (scaled to [0, 1]; the grid has borders, so the absolute position matters), level
    every other agent in index order:  d_row, d_col (scaled), level
    every food item:                   present, d_row, d_col (scaled), level

enriched (`phi`), 3 + 5 + 4 (A - 1) + 6 F values (38 for 4 agents and 3 food items); derived geometric
quantities of the full state only, the same for every type:
    own row, col (/ (size - 1)), level (/ level_scale)
    validity of NORTH, SOUTH, WEST, EAST (inside the grid, not a food cell) and LOAD (a food is adjacent)
    every other agent in index order:  d_row, d_col (/ (size - 1)), level, Manhattan distance (/ (rows + cols - 2))
    every food item:                   present, d_row, d_col, level (/ food_scale), Manhattan distance, adjacent
    (a loaded food item is all zeros)
No "inside a teammate's sight" flags: that would write the H1-H4 sight radius into the input.

sort_food=True (2026-11-28, LBF config pre-check A3', design doc 3 section 9.3): the food blocks are ordered by
(present first, Manhattan distance from agent n, food index) -- the counterpart of TEAMSTER ordering the teammates
by distance in Pursuit. Same values, only the order of the food blocks changes.
"""
import numpy as np

from env.lbf.dynamics import is_valid
from env.lbf.local_obs import LEVEL_SCALE, FOOD_SCALE
from env.lbf.state import NORTH, SOUTH, WEST, EAST, LOAD


def feature_dim(num_agents=4, num_food=3):
    return 3 + 3 * (num_agents - 1) + 4 * num_food


def phi_dim(num_agents=4, num_food=3):
    return 3 + 5 + 4 * (num_agents - 1) + 6 * num_food


def level_scales(params, num_agents):
    """(player level scale, food level scale) of a configuration: the largest possible values."""
    pmax = float(params.get("max_player_level", 2))
    mx = params.get("max_food_level")
    if mx is None:
        fmax = 3 * pmax
    elif mx == "all":
        fmax = num_agents * pmax
    else:
        fmax = float(mx)
    return pmax, fmax


def rel_agent(key, agent, world_size, num_food):
    rows, cols = world_size
    n_agents = (len(key) - 1 - 3 * num_food) // 3
    r, c, lvl = key[3 * agent:3 * agent + 3]
    out = [r / (rows - 1), c / (cols - 1), lvl / LEVEL_SCALE]
    for i in range(n_agents):
        if i != agent:
            pr, pc, pl = key[3 * i:3 * i + 3]
            out += [(pr - r) / (rows - 1), (pc - c) / (cols - 1), pl / LEVEL_SCALE]
    base = 3 * n_agents
    for j in range(num_food):
        fr, fc, fl = key[base + 3 * j:base + 3 * j + 3]
        out += [1.0, (fr - r) / (rows - 1), (fc - c) / (cols - 1), fl / FOOD_SCALE] if fl > 0 else [0.0, 0.0, 0.0, 0.0]
    return np.asarray(out, dtype=np.float32)


def food_field(key, world_size, num_food, n_agents):
    f = np.zeros(world_size, dtype=np.int32)
    base = 3 * n_agents
    for j in range(num_food):
        fr, fc, fl = key[base + 3 * j:base + 3 * j + 3]
        if fl > 0:
            f[fr, fc] = fl
    return f


def phi(key, agent, world_size, num_food, level_scale=2.0, food_scale=8.0, field=None, sort_food=False):
    """Enriched phi_agent(x) as a float32 vector (see the module docstring)."""
    rows, cols = world_size
    n_agents = (len(key) - 1 - 3 * num_food) // 3
    if field is None:
        field = food_field(key, world_size, num_food, n_agents)
    sr, sc, sd = float(rows - 1), float(cols - 1), float(rows + cols - 2)
    r, c, lvl = key[3 * agent:3 * agent + 3]
    out = [r / sr, c / sc, lvl / level_scale]
    out += [1.0 if is_valid(field, r, c, a) else 0.0 for a in (NORTH, SOUTH, WEST, EAST, LOAD)]
    for i in range(n_agents):
        if i != agent:
            pr, pc, pl = key[3 * i:3 * i + 3]
            out += [(pr - r) / sr, (pc - c) / sc, pl / level_scale, (abs(pr - r) + abs(pc - c)) / sd]
    base = 3 * n_agents
    blocks = []
    for j in range(num_food):
        fr, fc, fl = key[base + 3 * j:base + 3 * j + 3]
        if fl > 0:
            d = abs(fr - r) + abs(fc - c)
            blocks.append(((0, d, j), [1.0, (fr - r) / sr, (fc - c) / sc, fl / food_scale, d / sd, 1.0 if d == 1 else 0.0]))
        else:
            blocks.append(((1, 0, j), [0.0] * 6))
    if sort_food:
        blocks.sort(key=lambda b: b[0])
    for _, b in blocks:
        out += b
    return np.asarray(out, dtype=np.float32)
