"""Local observation g(x) of the ad hoc agent in LBF (design doc 3, section 2.2).

The flat observation of lb-foraging fills the visible teammates into the first slots and pads the
rest with -1, so a slot does not identify a teammate. Here every teammate and every food item has
its own fixed slot, as in the Pursuit observation:
    [own_row, own_col, own_level]                 position scaled to [0, 1], level / max level
    for each teammate n = 1..N:  [visible, d_row, d_col, level]
    for each food item j:        [visible, d_row, d_col, level]
An entity is visible iff it lies inside the (2r+1) x (2r+1) window centred on the agent (no
wrap-around); offsets are divided by r; a loaded food item is never visible.
"""
import numpy as np

LEVEL_SCALE = 2.0          # player levels are 1..2 in the default configuration
FOOD_SCALE = 6.0           # food level <= sum of three player levels


def obs_dim(num_teammates=3, num_food=3):
    return 3 + 4 * num_teammates + 4 * num_food


def local_obs_from_key(key, world_size, view_radius, num_food, agent_id=0, level_scale=LEVEL_SCALE,
                       food_scale=FOOD_SCALE):
    """`level_scale` / `food_scale`: divisors of the levels (defaults: the original configuration; the LBF port of
    2026-11-28 passes the largest possible levels of the configuration, env.lbf.features.level_scales)."""
    rows, cols = world_size
    n_agents = (len(key) - 1 - 3 * num_food) // 3
    ar, ac, al = key[3 * agent_id:3 * agent_id + 3]
    out = np.zeros(3 + 4 * (n_agents - 1) + 4 * num_food, dtype=np.float32)
    out[0], out[1], out[2] = ar / (rows - 1), ac / (cols - 1), al / level_scale
    slot = 3
    for i in range(n_agents):
        if i == agent_id:
            continue
        r, c, lvl = key[3 * i:3 * i + 3]
        dr, dc = r - ar, c - ac
        if abs(dr) <= view_radius and abs(dc) <= view_radius:
            out[slot:slot + 4] = (1.0, dr / view_radius, dc / view_radius, lvl / level_scale)
        slot += 4
    base = 3 * n_agents
    for j in range(num_food):
        r, c, lvl = key[base + 3 * j:base + 3 * j + 3]
        dr, dc = r - ar, c - ac
        if lvl > 0 and abs(dr) <= view_radius and abs(dc) <= view_radius:
            out[slot:slot + 4] = (1.0, dr / view_radius, dc / view_radius, lvl / food_scale)
        slot += 4
    return out


def local_obs(state, view_radius=2, agent_id=0, level_scale=LEVEL_SCALE, food_scale=FOOD_SCALE):
    return local_obs_from_key(state.key, state.world_size, view_radius, len(state.foods), agent_id, level_scale,
                              food_scale)
