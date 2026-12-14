"""Local observation of the ad hoc agent in the CMU navigation domains (our addition; TEAMSTER is fully observable).
    [own_x / (cols - 1), own_y / (rows - 1)]
    for each teammate n = 1..N (fixed slot):  [visible, dx / r, dy / r]
visible iff the teammate lies inside the (2r+1) x (2r+1) window centred on the agent (no wrap-around). The map and
its exits are fixed and known, so they are not part of the observation."""
import numpy as np


def obs_dim(num_teammates):
    return 2 + 3 * num_teammates


def local_obs_from_key(key, world_size, view_radius, agent_id=0):
    rows, cols = world_size
    n_agents = len(key) // 2
    ax, ay = key[2 * agent_id], key[2 * agent_id + 1]
    out = np.zeros(2 + 3 * (n_agents - 1), dtype=np.float32)
    out[0], out[1] = ax / (cols - 1), ay / (rows - 1)
    slot = 2
    for i in range(n_agents):
        if i == agent_id:
            continue
        dx, dy = key[2 * i] - ax, key[2 * i + 1] - ay
        if abs(dx) <= view_radius and abs(dy) <= view_radius:
            out[slot:slot + 3] = (1.0, dx / view_radius, dy / view_radius)
        slot += 3
    return out
