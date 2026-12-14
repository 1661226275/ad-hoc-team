"""Batched Level-Based Foraging model in torch (GPU), for imagination and the n-step targets of Q_L.

The same computations as the numpy simulator used by the planners (algos/common/lbf_model.py), on R states at once:
  * features   == LbfFastSim.teammate_features (env.lbf.features.phi): computed in float64 and rounded to float32,
                  as numpy does (python floats -> float32), so they are bit-identical;
  * local obs  == env.lbf.local_obs.local_obs_from_key (same rounding);
  * step       == FrozenLbfEnvModel.step with sample=True: movement class by inverse CDF on the movement head,
                  the fixed post-processing (off-grid / food cell -> stay; simultaneous roll-back of movers sharing
                  a cell), candidate foods (present, an adjacent agent chose LOAD), loaded iff u_load < p_loaded;
                  reward = loaded level / food_total; terminal = no food left;
  * teammates  through TorchTeam (algos/common/torch_sim.py), which reads `teammate_feats`.
Uniforms can be passed in (u_move [R, A], u_load [R, F]); `draw_noise` draws them in that order.
"""
import torch

from algos.common.torch_sim import frozen_copy

NUM_ACTIONS = 6
LOAD = 5
MOVE_DIRS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


class TorchLbfSim:
    num_actions = NUM_ACTIONS

    def __init__(self, world_size, num_food, num_agents, view_radius, level_scale, food_scale, sort_food=False,
                 device="cpu"):
        self.rows, self.cols = int(world_size[0]), int(world_size[1])
        self.sort_food = bool(sort_food)
        self.F, self.A, self.r = int(num_food), int(num_agents), int(view_radius)
        self.ls, self.fsc = float(level_scale), float(food_scale)
        self.key_len = 3 * self.A + 3 * self.F + 1
        self.device = dev = torch.device(device)
        self.dirs = torch.tensor(MOVE_DIRS, dtype=torch.long, device=dev)                   # [5, 2]
        self.others = torch.tensor([[i for i in range(self.A) if i != a] for a in range(self.A)],
                                   dtype=torch.long, device=dev)                             # [A, A-1]
        self.eye = torch.eye(self.A, dtype=torch.bool, device=dev)
        self.move_net = self.load_net = None

    def set_env_model(self, env_model):
        self.move_net = frozen_copy(env_model.move_net, self.device)
        self.load_net = frozen_copy(env_model.load_net, self.device)

    def keys_tensor(self, keys):
        return torch.as_tensor(keys, dtype=torch.long, device=self.device).reshape(-1, self.key_len)

    # ------------------------------------------------------------------ parts of a key
    def _split(self, keys):
        A, F = self.A, self.F
        ag = keys[:, :3 * A].reshape(-1, A, 3)
        fd = keys[:, 3 * A:3 * A + 3 * F].reshape(-1, F, 3)
        return ag, fd, keys[:, -1]

    def _food_at(self, fd, rr, cc):
        """Is a present food at (rr, cc)? rr, cc [R, ...] -> bool [R, ...]."""
        present = fd[..., 2] > 0                                                            # [R, F]
        shape = rr.shape
        r2, c2 = rr.reshape(shape[0], -1, 1), cc.reshape(shape[0], -1, 1)
        hit = (fd[:, None, :, 0] == r2) & (fd[:, None, :, 1] == c2) & present[:, None, :]
        return hit.any(-1).reshape(shape)

    # ---------------------------------------------------------------- features
    def teammate_feats(self, keys):
        """phi_a(x) of every agent: [R, A, phi_dim] float32 (env.lbf.features.phi)."""
        ag, fd, _ = self._split(keys)
        R, A, F = keys.shape[0], self.A, self.F
        sr, sc, sd = float(self.rows - 1), float(self.cols - 1), float(self.rows + self.cols - 2)
        r, c, lvl = ag[..., 0], ag[..., 1], ag[..., 2]                                       # [R, A]
        parts = [r.double()[..., None] / sr, c.double()[..., None] / sc, lvl.double()[..., None] / self.ls]
        for d in (1, 2, 3, 4):                                                               # N, S, W, E
            tr, tc = r + MOVE_DIRS[d][0], c + MOVE_DIRS[d][1]
            inside = (tr >= 0) & (tr < self.rows) & (tc >= 0) & (tc < self.cols)
            parts.append((inside & ~self._food_at(fd, tr, tc)).double()[..., None])
        present = fd[..., 2] > 0                                                             # [R, F]
        dfr = fd[:, None, :, 0] - r[..., None]                                               # [R, A, F]
        dfc = fd[:, None, :, 1] - c[..., None]
        dist = dfr.abs() + dfc.abs()
        adj = (dist == 1) & present[:, None, :]
        parts.append(adj.any(-1).double()[..., None])                                        # LOAD valid
        orr, occ, ol = r[:, self.others], c[:, self.others], lvl[:, self.others]             # [R, A, A-1]
        dr, dc = orr - r[..., None], occ - c[..., None]
        oth = torch.stack([dr.double() / sr, dc.double() / sc, ol.double() / self.ls,
                           (dr.abs() + dc.abs()).double() / sd], -1).reshape(R, A, -1)
        pm = present[:, None, :].double()
        food = torch.stack([pm.expand(R, A, F), dfr.double() / sr * pm, dfc.double() / sc * pm,
                            (fd[:, None, :, 2].double() / self.fsc * pm).expand(R, A, F), dist.double() / sd * pm,
                            adj.double()], -1)                                                   # [R, A, F, 6]
        if self.sort_food:          # (present first, distance, index), as env.lbf.features.phi(sort_food=True)
            idx = torch.arange(F, device=self.device)
            key = torch.where(present[:, None, :], dist * (F + 1) + idx, 1_000_000 + idx)
            order = torch.argsort(key, dim=-1)
            food = food.gather(2, order[..., None].expand(R, A, F, food.shape[-1]))
        return torch.cat(parts + [oth, food.reshape(R, A, -1)], -1).float()

    def value_feats(self, keys):
        return self.teammate_feats(keys)[:, 0]

    def local_obs(self, keys):
        """[R, 3 + 4 N + 4 F] float32 == local_obs_from_key(key, world, r, F, 0, level_scale, food_scale)."""
        ag, fd, _ = self._split(keys)
        R = keys.shape[0]
        ar, ac, al = ag[:, 0, 0], ag[:, 0, 1], ag[:, 0, 2]
        own = torch.stack([ar.double() / (self.rows - 1), ac.double() / (self.cols - 1), al.double() / self.ls], -1)
        dr, dc = ag[:, 1:, 0] - ar[:, None], ag[:, 1:, 1] - ac[:, None]
        vis = ((dr.abs() <= self.r) & (dc.abs() <= self.r)).double()
        mates = torch.stack([vis, vis * dr.double() / self.r, vis * dc.double() / self.r,
                             vis * ag[:, 1:, 2].double() / self.ls], -1).reshape(R, -1)
        fr, fc, fl = fd[..., 0] - ar[:, None], fd[..., 1] - ac[:, None], fd[..., 2]
        fv = ((fl > 0) & (fr.abs() <= self.r) & (fc.abs() <= self.r)).double()
        foods = torch.stack([fv, fv * fr.double() / self.r, fv * fc.double() / self.r,
                             fv * fl.double() / self.fsc], -1).reshape(R, -1)
        return torch.cat([own, mates, foods], -1).float()

    def transition_features(self, keys, joint):
        """[R, A, A + phi_dim + 6 A] (LbfFastSim.transition_features)."""
        R, A = keys.shape[0], self.A
        ph = self.teammate_feats(keys)
        eye = torch.eye(A, device=self.device)[None].expand(R, A, A)
        oh = torch.nn.functional.one_hot(joint.long(), NUM_ACTIONS).float().reshape(R, 1, -1).expand(R, A, -1)
        return torch.cat([eye, ph, oh], -1)

    def load_inputs(self, keys, joint):
        """-> (candidate [R, F] bool, X [R, F, 2 + 3 A] float32, zero rows for non-candidates)."""
        ag, fd, total = self._split(keys)
        R, A, F = keys.shape[0], self.A, self.F
        present = fd[..., 2] > 0
        adj = ((fd[:, None, :, 0] - ag[..., 0:1]).abs() + (fd[:, None, :, 1] - ag[..., 1:2]).abs()) == 1   # [R, A, F]
        ld = (joint.long() == LOAD)                                                          # [R, A]
        cand = present & (adj & ld[..., None]).any(1)                                        # [R, F]
        fl = fd[..., 2].double()
        tot = total.clamp(min=1).double()[:, None]
        per = torch.stack([adj.transpose(1, 2).double(), ld[:, None, :].expand(R, F, A).double(),
                           (ag[..., 2].double() / self.ls)[:, None, :].expand(R, F, A)], -1).reshape(R, F, -1)
        X = torch.cat([(fl / self.fsc)[..., None], (fl / tot)[..., None], per], -1)
        X = torch.where(cand[..., None], X, torch.zeros_like(X))
        return cand, X.float()

    # -------------------------------------------------------------- simulation
    @torch.no_grad()
    def move_probs(self, keys, joint):
        X = self.transition_features(keys, joint)
        return torch.softmax(self.move_net(X.reshape(-1, X.shape[-1])), -1).reshape(-1, self.A, 5)

    @torch.no_grad()
    def load_probs(self, keys, joint):
        cand, X = self.load_inputs(keys, joint)
        p1 = torch.softmax(self.load_net(X.reshape(-1, X.shape[-1])), -1)[:, 1].reshape(-1, self.F)
        return cand, torch.where(cand, p1, torch.zeros_like(p1))

    def apply_moves(self, keys, classes):
        """LbfFastSim.apply_moves on a batch: [R, L], classes [R, A] -> positions [R, A, 2]."""
        ag, fd, _ = self._split(keys)
        pos = ag[..., :2]
        tgt = pos + self.dirs[classes]
        inside = (tgt[..., 0] >= 0) & (tgt[..., 0] < self.rows) & (tgt[..., 1] >= 0) & (tgt[..., 1] < self.cols)
        stay = (classes == 0) | ~inside | self._food_at(fd, tgt[..., 0], tgt[..., 1])
        new = torch.where(stay[..., None], pos, tgt)
        for _ in range(self.A):
            moved = (new != pos).any(-1)
            same = (new[:, :, None, :] == new[:, None, :, :]).all(-1) & ~self.eye
            conflict = moved & same.any(-1)
            new = torch.where(conflict[..., None], pos, new)
        return new

    def is_terminal(self, keys):
        _, fd, _ = self._split(keys)
        return (fd[..., 2] == 0).all(-1)

    def draw_noise(self, prefix, generator=None):
        prefix = tuple(prefix)
        u_move = torch.rand(*prefix, self.A, device=self.device, generator=generator)
        u_load = torch.rand(*prefix, self.F, device=self.device, generator=generator)
        return u_move, u_load

    @torch.no_grad()
    def step(self, keys, joint, u_move=None, u_load=None, generator=None):
        """keys [R, L], joint [R, A] (own action first) -> (next keys [R, L], reward [R], terminal [R])."""
        R = keys.shape[0]
        if u_move is None:
            u_move, u_load = self.draw_noise((R,), generator)
        cum = torch.cumsum(self.move_probs(keys, joint), -1)
        classes = (cum < u_move[..., None]).sum(-1).clamp(max=4)
        new = self.apply_moves(keys, classes)
        cand, p1 = self.load_probs(keys, joint)
        loaded = cand & (u_load < p1)
        ag, fd, total = self._split(keys)
        lvl = fd[..., 2]
        reward = ((lvl * loaded).sum(-1).double() / total.clamp(min=1).double()).float()
        nfd = torch.cat([fd[..., :2], torch.where(loaded, torch.zeros_like(lvl), lvl)[..., None]], -1)
        nag = torch.cat([new, ag[..., 2:]], -1)
        nxt = torch.cat([nag.reshape(R, -1), nfd.reshape(R, -1), total[:, None]], 1)
        return nxt, reward, (nfd[..., 2] == 0).all(-1)
