"""Batched Pursuit model in torch (GPU), for imagination and the n-step targets of Q_L.

The same computations as the numpy simulator used by the planners, on R states at once:
  * state keys [R, 10] long: (x0, y0, x1, y1, x2, y2, x3, y3, xp, yp), agents 0..3 then the prey;
  * features   == FastSim.rel_agent / rel_prey / transition_features (signed torus displacement with
                  exact ties -> 0, teammates sorted by L1 distance, stable);
  * local obs  == env.pursuit.local_obs.local_obs_from_key (its own wrapped delta: d > size // 2 -> d - size);
  * step       == FrozenEnvModel.step with sample=True: per-entity direction by inverse CDF on the
                  softmax of the movement network, moves applied on the torus, collisions rolled back in a
                  random order (FastSim.remove_collisions / _roll_back), terminal from the reward network;
                  reward 1 on a (predicted) terminal next state, else 0;
  * teammates  == TeamSim.sample: inverse CDF on each teammate model, action index clipped to 3.
Random numbers can be passed in (uniforms, permutation keys), which is how the tests compare it with
the numpy code and how the n-step targets share random numbers across the ad hoc agent's actions.
Distributions match the numpy simulator; random streams do not (torch generator).
"""
import copy

import torch

NUM_AGENTS = 4
NUM_ENTITIES = 5
NUM_ACTIONS = 4
# STAY, RIGHT, LEFT, DOWN, UP (env.pursuit.utils.prey_directions)
DIRECTIONS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
VACANT = -10_000


def _delta_table(size):
    """T[a, b] = FastSim delta: fwd if fwd < bwd, -bwd if bwd < fwd, 0 on exact ties."""
    a = torch.arange(size)[:, None]
    b = torch.arange(size)[None, :]
    fwd = (b - a) % size
    bwd = (a - b) % size
    return torch.where(fwd < bwd, fwd, torch.where(bwd < fwd, -bwd, torch.zeros_like(fwd)))


def _obs_delta_table(size):
    """local_obs._wrapped_delta: d = (b - a) % size, d - size if d > size // 2."""
    a = torch.arange(size)[:, None]
    b = torch.arange(size)[None, :]
    d = (b - a) % size
    return torch.where(d > size // 2, d - size, d)


def frozen_copy(module, device):
    m = copy.deepcopy(module).to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


_RC_COMPILED = None


def _remove_collisions(keys, positions, order):
    """FastSim.remove_collisions with the processing order `order` [R, 5] (a permutation per row):
    an entity that shares its cell with another is rolled back to its old cell, and whoever now
    sits there is rolled back first, recursively (the first such entity in index order).
    One-hot masks and element-wise operations only (no indexed writes, no host synchronisation)."""
    old = keys.reshape(-1, NUM_ENTITIES, 2)
    P = positions.clone()
    onehot = torch.nn.functional.one_hot(order, NUM_ENTITIES).bool()            # [R, 5 (step), 5 (entity)]
    for i in range(NUM_ENTITIES):
        cm = onehot[:, i]                                                      # current chain member [R, 5]
        pt = (P * cm[..., None]).sum(1)                                        # its cell [R, 2]
        active = ((P == pt[:, None, :]).all(-1) & ~cm).any(1)                  # it collides
        chain = torch.zeros_like(cm)
        for _ in range(NUM_ENTITIES):
            step = cm & active[:, None]
            chain |= step
            P = torch.where(step[..., None], VACANT, P)
            oc = (old * cm[..., None]).sum(1)                                  # old cell of the member
            match = (P == oc[:, None, :]).all(-1) & ~cm & active[:, None]
            first = match & (match.cumsum(1) == 1)                             # first such entity
            active = active & match.any(1)
            cm = torch.where(active[:, None], first, cm)
        P = torch.where(chain[..., None], old, P)
    return P.reshape(-1, 10)



class TorchPursuitSim:
    num_actions = NUM_ACTIONS
    key_len = 10

    def __init__(self, world_size, view_radius, device="cpu", compile=True):
        self.compile = bool(compile)
        self.w, self.h = int(world_size[0]), int(world_size[1])
        self.r = int(view_radius)
        self.device = torch.device(device)
        dev = self.device
        self.dx = _delta_table(self.w).to(dev)
        self.dy = _delta_table(self.h).to(dev)
        self.odx = _obs_delta_table(self.w).to(dev)
        self.ody = _obs_delta_table(self.h).to(dev)
        self.dirs = torch.tensor(DIRECTIONS, dtype=torch.long, device=dev)          # [5, 2]
        self.others = torch.tensor([[i for i in range(NUM_AGENTS) if i != a] for a in range(NUM_AGENTS)],
                                   dtype=torch.long, device=dev)                  # [4, 3]
        self.move_net = None
        self.reward_net = None

    # ------------------------------------------------------------------ models
    def set_env_model(self, env_model):
        """Copy the movement / reward networks of a PursuitEnvModel (torch MLPs) to the device."""
        self.move_net = frozen_copy(env_model.move_net, self.device)
        self.reward_net = frozen_copy(env_model.reward_net, self.device) if env_model.learn_reward else None

    def keys_tensor(self, keys):
        return torch.as_tensor(keys, dtype=torch.long, device=self.device).reshape(-1, 10)

    # ---------------------------------------------------------------- features
    def rel_prey(self, keys):
        """[R, 10] -> [R, 8] long: (dx, dy) of agents 0..3 relative to the prey (FastSim.rel_prey)."""
        px, py = keys[:, 8], keys[:, 9]
        ax, ay = keys[:, 0:8:2], keys[:, 1:8:2]                                   # [R, 4]
        dx = self.dx[px[:, None], ax]
        dy = self.dy[py[:, None], ay]
        return torch.stack([dx, dy], -1).reshape(-1, 8)

    def rel_agent(self, keys, agent):
        """[R, 10] -> [R, 8] long: the other three agents sorted by L1 distance (stable), then the prey,
        relative to `agent` (FastSim.rel_agent)."""
        ax, ay = keys[:, 2 * agent], keys[:, 2 * agent + 1]
        others = [i for i in range(NUM_AGENTS) if i != agent]
        ox = keys[:, [2 * i for i in others]]
        oy = keys[:, [2 * i + 1 for i in others]]
        dx = self.dx[ax[:, None], ox]                                             # [R, 3]
        dy = self.dy[ay[:, None], oy]
        dist = dx.abs() + dy.abs()
        order = torch.sort(dist, dim=1, stable=True).indices
        dx = dx.gather(1, order)
        dy = dy.gather(1, order)
        pdx = self.dx[ax, keys[:, 8]]
        pdy = self.dy[ay, keys[:, 9]]
        mates = torch.stack([dx, dy], -1).reshape(-1, 6)
        return torch.cat([mates, pdx[:, None], pdy[:, None]], 1)

    def rel_agents(self, keys):
        """rel_agent for all four agents at once: [R, 10] -> [R, 4, 8] long."""
        ax, ay = keys[:, 0:8:2], keys[:, 1:8:2]                                   # [R, 4]
        ox = ax[:, self.others]                                                    # [R, 4, 3]
        oy = ay[:, self.others]
        dx = self.dx[ax[:, :, None], ox]
        dy = self.dy[ay[:, :, None], oy]
        order = torch.sort(dx.abs() + dy.abs(), dim=2, stable=True).indices
        dx = dx.gather(2, order)
        dy = dy.gather(2, order)
        pdx = self.dx[ax, keys[:, 8:9]]                                            # [R, 4]
        pdy = self.dy[ay, keys[:, 9:10]]
        mates = torch.stack([dx, dy], -1).reshape(-1, NUM_AGENTS, 6)
        return torch.cat([mates, pdx[..., None], pdy[..., None]], 2)

    # names of the domain interface (algos/common/domain.py); the same computations
    def teammate_feats(self, keys):
        return self.rel_agents(keys)

    def value_feats(self, keys):
        return self.rel_prey(keys)

    def draw_noise(self, prefix, generator=None):
        """Random numbers of one step, drawn exactly as the n-step targets always did: the direction uniforms
        [*prefix, 5], then the collision order (argsort of uniforms) [*prefix, 5]."""
        prefix = tuple(prefix)
        ud = torch.rand(*prefix, NUM_ENTITIES, device=self.device, generator=generator)
        order = torch.argsort(torch.rand(*prefix, NUM_ENTITIES, device=self.device, generator=generator), dim=-1)
        return ud, order

    def transition_features(self, keys, joint):
        """[R, 10], joint [R, 4] -> [R, 5, 29] float (FastSim.transition_features)."""
        R = keys.shape[0]
        X = torch.zeros(R, NUM_ENTITIES, NUM_ENTITIES + 8 + NUM_AGENTS * NUM_ACTIONS, device=self.device)
        eye = torch.eye(NUM_ENTITIES, device=self.device)
        X[:, :, :NUM_ENTITIES] = eye
        X[:, :NUM_AGENTS, 5:13] = self.rel_agents(keys).float()
        X[:, NUM_AGENTS, 5:13] = self.rel_prey(keys).float()
        onehot = torch.nn.functional.one_hot(joint.long(), NUM_ACTIONS).float().reshape(R, -1)   # [R, 16]
        X[:, :, 13:] = onehot[:, None, :]
        return X

    def local_obs(self, keys):
        """[R, 10] -> [R, 14] float, == local_obs_from_key(key, world, r, agent_id=0)."""
        R = keys.shape[0]
        out = torch.zeros(R, 2 + 3 * NUM_AGENTS, device=self.device)
        ax, ay = keys[:, 0], keys[:, 1]
        out[:, 0] = ax.float() / (self.w - 1)
        out[:, 1] = ay.float() / (self.h - 1)
        ex = keys[:, 2::2]                                                         # agents 1..3, prey: [R, 4]
        ey = keys[:, 3::2]
        dx = self.odx[ax[:, None], ex]
        dy = self.ody[ay[:, None], ey]
        vis = (dx.abs() <= self.r) & (dy.abs() <= self.r)
        v = vis.float()
        out[:, 2::3] = v
        out[:, 3::3] = v * dx.float() / self.r
        out[:, 4::3] = v * dy.float() / self.r
        return out

    # -------------------------------------------------------------- simulation
    @torch.no_grad()
    def move_probs(self, keys, joint):
        X = self.transition_features(keys, joint)
        return torch.softmax(self.move_net(X.reshape(-1, X.shape[-1])), -1).reshape(-1, NUM_ENTITIES, 5)

    @torch.no_grad()
    def terminal(self, keys):
        if self.reward_net is None:
            return self.is_terminal(keys)
        s = self.reward_net(self.rel_prey(keys).float())
        return s[:, 1] > s[:, 0]

    def is_terminal(self, keys):
        """True iff the prey's four neighbours are all occupied (FastSim.is_terminal)."""
        px, py = keys[:, 8], keys[:, 9]
        pos = keys[:, :8].reshape(-1, 4, 2)
        out = torch.ones(keys.shape[0], dtype=torch.bool, device=self.device)
        for mx, my in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = (px + mx) % self.w, (py + my) % self.h
            occ = ((pos[:, :, 0] == nx[:, None]) & (pos[:, :, 1] == ny[:, None])).any(1)
            out &= occ
        return out

    def apply_directions(self, keys, dirs):
        """Move every entity by its direction index (no collision handling) -> positions [R, 5, 2]."""
        pos = keys.reshape(-1, NUM_ENTITIES, 2)
        d = self.dirs[dirs]                                                        # [R, 5, 2]
        nx = (pos[..., 0] + d[..., 0]) % self.w
        ny = (pos[..., 1] + d[..., 1]) % self.h
        return torch.stack([nx, ny], -1)

    def remove_collisions(self, keys, positions, order):
        """FastSim.remove_collisions (see _remove_collisions); compiled with torch.compile on CUDA, where the
        ~300 small element-wise operations would otherwise dominate (exactly the same result)."""
        global _RC_COMPILED
        if self.device.type == "cuda" and self.compile:
            if _RC_COMPILED is None:
                _RC_COMPILED = torch.compile(_remove_collisions, dynamic=True)
            return _RC_COMPILED(keys, positions, order)
        return _remove_collisions(keys, positions, order)

    @torch.no_grad()
    def step(self, keys, joint, u_dir=None, order=None, generator=None):
        """keys [R, 10], joint [R, 4] (own action first) -> (next keys [R, 10], reward [R], terminal [R]).
        u_dir [R, 5] uniforms for the directions, order [R, 5] permutation for the collisions."""
        R = keys.shape[0]
        if u_dir is None:
            u_dir = torch.rand(R, NUM_ENTITIES, device=self.device, generator=generator)
        if order is None:
            order = torch.argsort(torch.rand(R, NUM_ENTITIES, device=self.device, generator=generator), dim=1)
        cum = torch.cumsum(self.move_probs(keys, joint), -1)
        dirs = (cum < u_dir[..., None]).sum(-1).clamp(max=4)
        nxt = self.remove_collisions(keys, self.apply_directions(keys, dirs), order)
        term = self.terminal(nxt)
        return nxt, term.float(), term


class TorchTeam:
    """Teammate models on the device: the entries' policy networks (same architecture) stacked, so that every
    row's teammate is evaluated by a gather instead of a loop over entries (no host synchronisation).
    `sample(keys, entry_idx [R, N], u [R, N])` -> teammate actions [R, N] (TeamSim.sample)."""

    def __init__(self, sim, nets):
        self.sim = sim
        self.num_actions = int(getattr(sim, "num_actions", NUM_ACTIONS))
        self.nets = [frozen_copy(n, sim.device) for n in nets]
        layers = [[m for m in net.net if isinstance(m, torch.nn.Linear)] for net in self.nets]
        shapes = {tuple(tuple(l.weight.shape) for l in ls) for ls in layers}
        self.stacked = len(shapes) == 1
        if self.stacked:
            self.W = [torch.stack([ls[k].weight.t() for ls in layers]) for k in range(len(layers[0]))]   # [E, in, out]
            self.b = [torch.stack([ls[k].bias for ls in layers]) for k in range(len(layers[0]))]         # [E, out]

    @torch.no_grad()
    def _logits_all(self, X):
        """X [P, 8] -> logits of every entry [E, P, A]."""
        h = X[None].expand(len(self.W[0]), -1, -1)
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.bmm(h, W) + b[:, None, :]
            if k < len(self.W) - 1:
                h = torch.relu(h)
        return h

    @torch.no_grad()
    def probs(self, keys, entry_idx):
        """-> [R, N, 4] action probabilities of teammate n (agent n + 1) under its entry's model."""
        R, N = entry_idx.shape
        feats = self.sim.teammate_feats(keys)[:, 1:N + 1].float()                                   # [R, N, phi]
        if self.stacked:
            lg = self._logits_all(feats.reshape(R * N, -1))                                         # [E, R*N, A]
            idx = entry_idx.reshape(1, R * N, 1).expand(1, R * N, lg.shape[-1])
            return torch.softmax(lg.gather(0, idx)[0], -1).reshape(R, N, -1)
        out = torch.zeros(R, N, self.num_actions, device=self.sim.device)
        for n in range(N):
            col = entry_idx[:, n]
            for e in torch.unique(col).tolist():
                m = col == e
                out[m, n] = torch.softmax(self.nets[e](feats[m, n]), -1)
        return out

    @torch.no_grad()
    def sample(self, keys, entry_idx, u=None, generator=None):
        p = self.probs(keys, entry_idx)
        if u is None:
            u = torch.rand(p.shape[:2], device=self.sim.device, generator=generator)
        cum = torch.cumsum(p, -1)
        return (cum < u[..., None]).sum(-1).clamp(max=self.num_actions - 1)
