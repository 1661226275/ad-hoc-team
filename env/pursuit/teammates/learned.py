"""Frozen MARL policies as Pursuit teammates (protocol M, design doc 3, section 1.0, 2026-12-08).

Type name "M:<run>/<checkpoint>", e.g. "M:qmix_s0/c2" -> <pool>/qmix_s0/c2.pt as written by algos/marl/train.py.
The pool directory is $AHT_MARL_POOL, else <experiment1>/results_zs/marl_runs.

The teammate reads only its own local observation, the layout of env/pursuit/local_obs.py for its own index with
the other predators in index order (training permuted the slots per episode, so no slot carries an identity),
plus the one-hot of its previous action. Its memory is the GRU state, a deterministic function of its own
observation-action history (design doc 1, section 5.3). Value-based checkpoints act greedily (one-hot of the
argmax), PPO checkpoints sample from their softmax. Stateful: reset() at episode start, policy(state) is pure,
observe(state, action) commits the step with the action actually taken.
"""
import os

import numpy as np
import torch

from env.pursuit.local_obs import local_obs_from_key
from env.pursuit.teammates.handcoded import PursuitTeammate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_NETS = {}


def pool_dir():
    return os.environ.get("AHT_MARL_POOL", os.path.join(ROOT, "results_zs", "marl_runs"))


def load_policy(name):
    """name '<run>/<checkpoint>' -> (frozen agent network on the CPU, metadata)."""
    path = os.path.join(pool_dir(), name + ".pt")
    hit = _NETS.get(path)
    if hit is None:
        from algos.marl.nets import Agent
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        net = Agent(18, 4, meta["hidden"], meta["recurrent"])
        net.load_state_dict(ck["agent"])
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        hit = _NETS[path] = (net, meta)
    return hit


class LearnedTeammate(PursuitTeammate):

    stateful = True

    def __init__(self, name, id, world_size):
        super().__init__(id, world_size)
        self.net, self.meta = load_policy(name)
        if tuple(self.meta["world_size"]) != tuple(world_size):
            raise ValueError(f"{name} was trained on {self.meta['world_size']}, not {tuple(world_size)}")
        self.short = "M:" + name
        self.name = f"learned {name} ({self.meta['algo']})"
        self.view_radius = int(self.meta["view_radius"])
        self.greedy = self.meta["act"] == "greedy"
        self.reset()

    def reset(self):
        self._h = self.net.init_hidden(1)
        self._prev = -1
        self._pending = None

    def _input(self, key):
        o = local_obs_from_key(key, self.world_size, self.view_radius, self.id)
        onehot = np.zeros(4, dtype=np.float32)
        if self._prev >= 0:
            onehot[self._prev] = 1.0
        return torch.from_numpy(np.concatenate([o, onehot]))

    def _forward(self, state):
        key = tuple(state.key)
        if self._pending is not None and self._pending[0] == key:
            return self._pending[1], self._pending[2]
        with torch.no_grad():
            logits, h = self.net(self._input(key).unsqueeze(0), self._h)
        self._pending = (key, logits[0], h)
        return logits[0], h

    def policy(self, state):
        logits, _ = self._forward(state)
        if self.greedy:
            p = np.zeros(4)
            p[int(torch.argmax(logits))] = 1.0
            return p
        p = torch.softmax(logits.double(), -1).numpy()
        return p / p.sum()

    def observe(self, state, action):
        _, h = self._forward(state)
        self._h = h
        self._prev = int(action)
        self._pending = None
