"""Local observation g(x) of the ad hoc agent (design doc 3, section 2.1).

Layout (2 + 3 * (N + 1) values, 14 for N = 3 teammates):
    [own_x, own_y]                       own absolute position, scaled to [0, 1]
    for each teammate n = 1..N:          one fixed slot per teammate
        [visible, dx, dy]                dx, dy in {-r..r} / r (0 when not visible)
    prey:
        [visible, dx, dy]
An entity is visible iff it lies inside the (2r+1) x (2r+1) window centred on the agent,
with wrap-around (torus). r = 1 gives the 3x3 view of the main configuration.

`g` is a deterministic function of the full state, known to the agent, so the same
function masks imagined states (design doc 2, section 2.7).
"""
import numpy as np


def _wrapped_delta(a, b, size):
    """Signed shortest displacement from a to b on a ring of length `size`."""
    d = (b - a) % size
    if d > size // 2:
        d -= size
    return d


def obs_dim(num_teammates=3):
    return 2 + 3 * (num_teammates + 1)


def local_obs_from_key(key, world_size, view_radius=1, agent_id=0):
    """key: flat tuple (x0, y0, ..., x_prey, y_prey). Returns float32 vector."""
    w, h = world_size
    n_agents = (len(key) - 2) // 2
    ax, ay = key[2 * agent_id], key[2 * agent_id + 1]
    out = np.zeros(2 + 3 * n_agents, dtype=np.float32)
    out[0] = ax / (w - 1)
    out[1] = ay / (h - 1)
    slot = 0
    for e in range(n_agents + 1):          # agents then prey
        if e == agent_id:
            continue
        dx = _wrapped_delta(ax, key[2 * e], w)
        dy = _wrapped_delta(ay, key[2 * e + 1], h)
        if abs(dx) <= view_radius and abs(dy) <= view_radius:
            base = 2 + 3 * slot
            out[base] = 1.0
            out[base + 1] = dx / view_radius
            out[base + 2] = dy / view_radius
        slot += 1
    return out


def local_obs(state, view_radius=1, agent_id=0):
    return local_obs_from_key(state.key, state.world_size, view_radius, agent_id)
