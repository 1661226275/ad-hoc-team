"""Batched model of the CMU navigation domains in torch (GPU), for imagination and the n-step targets of Q_L.

The same computations as algos/common/cmu_model.py on R states at once: features (float64 then float32, as numpy),
local observation, movement classes by inverse CDF on the movement head, the true rules applied to the predicted
moves (absorbing solved state, agents on exits stay, blocked cells, index-order collisions), reward 1 / terminal on
reaching the solved state. Uniforms can be passed in (u_move [R, A]); `draw_noise` draws them.
"""
import torch

from algos.common.torch_sim import frozen_copy
from env.cmu import layouts
from env.cmu.dynamics import NUM_ACTIONS, DELTA

DIRS = tuple(DELTA[a] for a in range(NUM_ACTIONS))


class TorchCmuSim:
    num_actions = NUM_ACTIONS

    def __init__(self, layout_name, view_radius, num_agents, device="cpu"):
        self.layout = layouts.load(layout_name)
        self.rows, self.cols = self.layout.shape
        self.r, self.A = int(view_radius), int(num_agents)
        self.key_len = 2 * self.A
        self.device = dev = torch.device(device)
        self.blocked = torch.as_tensor(self.layout == layouts.BLOCKED, device=dev)
        self.goal = torch.as_tensor(self.layout == layouts.GOAL, device=dev)
        self.dirs = torch.tensor(DIRS, dtype=torch.long, device=dev)
        self.others = torch.tensor([[i for i in range(self.A) if i != a] for a in range(self.A)], dtype=torch.long,
                                   device=dev)
        self.move_net = None

    def set_env_model(self, env_model):
        self.move_net = frozen_copy(env_model.move_net, self.device)

    def keys_tensor(self, keys):
        return torch.as_tensor(keys, dtype=torch.long, device=self.device).reshape(-1, self.key_len)

    def _pos(self, keys):
        return keys.reshape(-1, self.A, 2)

    def teammate_feats(self, keys):
        pos = self._pos(keys).double()
        scale = torch.tensor([self.cols - 1, self.rows - 1], dtype=torch.float64, device=self.device)
        p = pos / scale                                                   # [R, A, 2]
        others = p[:, self.others]                                        # [R, A, A-1, 2]
        return torch.cat([p, others.reshape(p.shape[0], self.A, -1)], -1).float()

    def value_feats(self, keys):
        return self.teammate_feats(keys)[:, 0]

    def local_obs(self, keys):
        pos = self._pos(keys)
        R = pos.shape[0]
        own = torch.stack([pos[:, 0, 0].double() / (self.cols - 1), pos[:, 0, 1].double() / (self.rows - 1)], -1)
        d = pos[:, 1:] - pos[:, :1]                                       # [R, N, 2]
        vis = ((d[..., 0].abs() <= self.r) & (d[..., 1].abs() <= self.r)).double()
        mates = torch.stack([vis, vis * d[..., 0].double() / self.r, vis * d[..., 1].double() / self.r], -1)
        return torch.cat([own, mates.reshape(R, -1)], -1).float()

    def transition_features(self, keys, joint):
        R, A = keys.shape[0], self.A
        ph = self.teammate_feats(keys)
        eye = torch.eye(A, device=self.device)[None].expand(R, A, A)
        oh = torch.nn.functional.one_hot(joint.long(), NUM_ACTIONS).float().reshape(R, 1, -1).expand(R, A, -1)
        return torch.cat([eye, ph, oh], -1)

    @torch.no_grad()
    def move_probs(self, keys, joint):
        X = self.transition_features(keys, joint)
        return torch.softmax(self.move_net(X.reshape(-1, X.shape[-1])), -1).reshape(-1, self.A, NUM_ACTIONS)

    def is_terminal(self, keys):
        pos = self._pos(keys)
        on_goal = self.goal[pos[..., 1], pos[..., 0]].all(-1)
        same = (pos[:, :, None, :] == pos[:, None, :, :]).all(-1)
        distinct = (same.sum(-1) == 1).all(-1)
        return on_goal & distinct

    def apply_moves(self, keys, classes):
        pos = self._pos(keys).clone()
        done = self.is_terminal(keys)
        for i in range(self.A):
            cur = pos[:, i]
            d = self.dirs[classes[:, i]]
            nx = (cur[:, 0] + d[:, 0]).clamp(0, self.cols - 1)
            ny = (cur[:, 1] + d[:, 1]).clamp(0, self.rows - 1)
            tgt = torch.stack([nx, ny], -1)
            stay = done | self.goal[cur[:, 1], cur[:, 0]] | self.blocked[ny, nx]
            others = [j for j in range(self.A) if j != i]
            stay = stay | (pos[:, others] == tgt[:, None, :]).all(-1).any(-1)
            pos[:, i] = torch.where(stay[:, None], cur, tgt)
        return pos

    def draw_noise(self, prefix, generator=None):
        return (torch.rand(*tuple(prefix), self.A, device=self.device, generator=generator),)

    @torch.no_grad()
    def step(self, keys, joint, u_move=None, generator=None):
        R = keys.shape[0]
        if u_move is None:
            (u_move,) = self.draw_noise((R,), generator)
        cum = torch.cumsum(self.move_probs(keys, joint), -1)
        classes = (cum < u_move[..., None]).sum(-1).clamp(max=NUM_ACTIONS - 1)
        nxt = self.apply_moves(keys, classes).reshape(R, -1)
        term = self.is_terminal(nxt)
        return nxt, term.float(), term
