"""CMU navigation domains (NTU, ISR, Pentagon): numpy fast simulator on flat state keys and the learned environment
model (2026-11-30; TEAMSTER section 5.1; design doc 2, section 2.7).

State key: (x0, y0, ..., xN, yN), agent 0 = ad hoc agent. Actions UP, DOWN, LEFT, RIGHT, STAY.
Teammate-model input phi_n(x): agent n's position, then the other agents' positions in index order, each scaled to
[0, 1] by (cols - 1, rows - 1) (the map is fixed, so absolute positions determine the distances to the exits).
Environment model, decomposed by agent as TEAMSTER's:
  movement head  one row per agent: [onehot(agent); phi_agent(x); onehot(joint action)] -> 5 classes of the actual
                 displacement (up, down, left, right, stay); MLP
  fixed post-processing = the true rules applied to the predicted moves: a solved state is absorbing; an agent on an
                 exit stays; a move into a blocked cell stays; agents processed in index order, a move into a cell
                 currently occupied by another agent stays
  reward / end   1 on reaching the solved state (every agent on an exit, no two on one cell), else 0 (planner scale,
                 as Pursuit's capture); computed, not learned
sample=True: inverse CDF on the movement head (our method); False: most likely class (TEAMSTER).
The batched torch version is algos/common/torch_cmu_sim.py (tests/test_cmu_sim.py checks them against each other).
"""
import numpy as np
import torch
import torch.nn.functional as F

from core.nets import MLP, NumpyMLP, np_softmax
from env.cmu import layouts
from env.cmu.dynamics import NUM_ACTIONS, DELTA, STAY
from env.cmu.local_obs import local_obs_from_key

DIR_CLASS = {v: k for k, v in DELTA.items()}                     # displacement -> class (= action index)


class CmuFastSim:
    num_actions = NUM_ACTIONS

    def __init__(self, layout_name, view_radius, num_agents):
        self.layout_name, self.r, self.A = layout_name, int(view_radius), int(num_agents)
        self.layout = layouts.load(layout_name)
        self.rows, self.cols = self.layout.shape
        self.world_size = (self.rows, self.cols)
        self.goals = layouts.goals(self.layout)
        self.goal_set = set(self.goals)
        self.blocked = self.layout == layouts.BLOCKED
        self.key_len = 2 * self.A
        self.phi_dim = self.vphi_dim = 2 * self.A
        self.feat_scale = 1.0
        self.trans_dim = self.A + self.phi_dim + self.A * NUM_ACTIONS
        self._phi, self._obs = {}, {}

    def params(self):
        return (self.layout_name, self.r, self.A)

    def _check(self, cache):
        if len(cache) > 2_000_000:
            cache.clear()

    def teammate_features(self, key, n):
        ck = (key, n)
        out = self._phi.get(ck)
        if out is None:
            self._check(self._phi)
            sx, sy = float(self.cols - 1), float(self.rows - 1)
            vals = [key[2 * n] / sx, key[2 * n + 1] / sy]
            for i in range(self.A):
                if i != n:
                    vals += [key[2 * i] / sx, key[2 * i + 1] / sy]
            out = self._phi[ck] = np.asarray(vals, dtype=np.float32)
        return out

    def value_features(self, key):
        return self.teammate_features(key, 0)

    rel_agent = teammate_features
    rel_prey = value_features

    def local_obs(self, key):
        out = self._obs.get(key)
        if out is None:
            self._check(self._obs)
            out = self._obs[key] = local_obs_from_key(key, self.world_size, self.r)
        return out

    def positions(self, key):
        return [(key[2 * i], key[2 * i + 1]) for i in range(len(key) // 2)]

    def is_terminal(self, key):
        pos = self.positions(key)
        return len(set(pos)) == len(pos) and all(p in self.goal_set for p in pos)

    def transition_features(self, key, joint):
        A = self.A
        X = np.zeros((A, self.trans_dim), dtype=np.float32)
        for a in range(A):
            X[a, a] = 1.0
            X[a, A:A + self.phi_dim] = self.teammate_features(key, a)
        for i, act in enumerate(joint):
            X[:, A + self.phi_dim + i * NUM_ACTIONS + int(act)] = 1.0
        return X

    def movement_labels(self, key, next_key):
        return [DIR_CLASS[(next_key[2 * a] - key[2 * a], next_key[2 * a + 1] - key[2 * a + 1])] for a in range(self.A)]

    def apply_moves(self, key, classes):
        """The true rules applied to the predicted displacements (module docstring)."""
        pos = self.positions(key)
        if self.is_terminal(key):
            return pos
        for i in range(self.A):
            x, y = pos[i]
            if (x, y) in self.goal_set:
                continue
            dx, dy = DELTA[int(classes[i])]
            nx, ny = min(max(x + dx, 0), self.cols - 1), min(max(y + dy, 0), self.rows - 1)
            if self.blocked[ny, nx] or any(j != i and pos[j] == (nx, ny) for j in range(self.A)):
                continue
            pos[i] = (nx, ny)
        return pos


class FrozenCmuEnvModel:

    def __init__(self, sim_params, move_net, sample):
        self.sim_params = sim_params
        self.fs = CmuFastSim(*sim_params)
        self.move_net, self.sample = move_net, sample
        self._move_cache = {}

    def __getstate__(self):
        return {"sim_params": self.sim_params, "move_net": self.move_net, "sample": self.sample}

    def __setstate__(self, d):
        self.__init__(d["sim_params"], d["move_net"], d["sample"])

    def clear_cache(self):
        self._move_cache.clear()

    def movement(self, key, joint):
        ck = (key, joint)
        out = self._move_cache.get(ck)
        if out is None:
            if len(self._move_cache) > 1_000_000:
                self._move_cache.clear()
            scores = self.move_net(self.fs.transition_features(key, joint).astype(np.float64))
            out = np.cumsum(np_softmax(scores), axis=1) if self.sample else scores.argmax(axis=1).tolist()
            self._move_cache[ck] = out
        return out

    def step(self, key, joint, rng, u_move=None):
        fs = self.fs
        mv = self.movement(key, joint)
        if self.sample:
            if u_move is None:
                u_move = rng.random(fs.A)
            classes = [int(np.searchsorted(mv[a], u_move[a])) if u_move[a] < mv[a][-1] else STAY for a in range(fs.A)]
        else:
            classes = mv
        pos = fs.apply_moves(key, classes)
        nxt = tuple(v for p in pos for v in p)
        term = fs.is_terminal(nxt)
        return nxt, (1.0 if term else 0.0), term


class CmuEnvModel:
    """Trainable model; the schedule of PursuitEnvModel (every real step: remember, 32 transitions -> one epoch of
    minibatches of 32 on the movement head)."""

    def __init__(self, sim_params, lr=1e-3, layers=(256, 256), batch_size=32, memory_size=15000, sample=False,
                 stale_cache=False, seed=0):
        self.sim_params = sim_params
        self.fs = CmuFastSim(*sim_params)
        self.batch_size, self.memory_size, self.sample, self.stale_cache = batch_size, memory_size, sample, stale_cache
        self.rng = np.random.default_rng(seed)
        self.move_net = MLP([self.fs.trans_dim, *layers, 5])
        self.move_opt = torch.optim.Adam(self.move_net.parameters(), lr=lr)
        L = self.fs.key_len
        self._keys = np.zeros((memory_size, L), dtype=np.int16)
        self._joint = np.zeros((memory_size, self.fs.A), dtype=np.int16)
        self._next = np.zeros((memory_size, L), dtype=np.int16)
        self._size = self._ptr = 0
        self._frozen = None
        self.num_updates = 0
        self.learn_reward = False

    def remember(self, key, joint, next_key, terminal=None):
        self._keys[self._ptr] = key
        self._joint[self._ptr] = joint
        self._next[self._ptr] = next_key
        self._ptr = (self._ptr + 1) % self.memory_size
        self._size = min(self._size + 1, self.memory_size)

    def replay_fit(self, key, joint, next_key, terminal):
        self.remember(key, joint, next_key, terminal)
        return self.replay()

    def replay(self):
        idx = self.rng.choice(self._size, size=min(self._size, self.batch_size), replace=False)
        X, Y = [], []
        for i in idx:
            key = tuple(int(v) for v in self._keys[i])
            joint = tuple(int(v) for v in self._joint[i])
            nxt = tuple(int(v) for v in self._next[i])
            X.append(self.fs.transition_features(key, joint))
            Y.extend(self.fs.movement_labels(key, nxt))
        X = torch.as_tensor(np.concatenate(X), dtype=torch.float32)
        Y = torch.as_tensor(Y, dtype=torch.long)
        perm = torch.as_tensor(self.rng.permutation(len(X)))
        losses = []
        self.move_net.train()
        for start in range(0, len(X), self.batch_size):
            b = perm[start:start + self.batch_size]
            loss = F.cross_entropy(self.move_net(X[b]), Y[b])
            self.move_opt.zero_grad()
            loss.backward()
            self.move_opt.step()
            losses.append(loss.item())
        self.num_updates += 1
        if not self.stale_cache:
            self._frozen = None
        elif self._frozen is not None:
            mc = self._frozen._move_cache
            self._frozen = None
            self.frozen()._move_cache = mc
        return {"move_loss": float(np.mean(losses))}

    def frozen(self):
        if self._frozen is None:
            self._frozen = self.snapshot()
        return self._frozen

    def snapshot(self, sample=None):
        return FrozenCmuEnvModel(self.sim_params, NumpyMLP.from_torch(self.move_net),
                                 self.sample if sample is None else sample)

    def movement_accuracy(self, n=256):
        if self._size == 0:
            return float("nan")
        idx = self.rng.choice(self._size, size=min(self._size, n), replace=False)
        fz = self.snapshot(sample=False)
        hit = tot = 0
        for i in idx:
            key = tuple(int(v) for v in self._keys[i])
            joint = tuple(int(v) for v in self._joint[i])
            nxt = tuple(int(v) for v in self._next[i])
            hit += sum(int(p == l) for p, l in zip(fz.movement(key, joint), self.fs.movement_labels(key, nxt)))
            tot += self.fs.A
        return hit / tot
