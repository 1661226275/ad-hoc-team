"""Level-Based Foraging: numpy fast simulator on flat state keys and the learned environment model
(LBF plan of 2026-11-28, docs/LBF实验方案_2026-11-28.md section 3.3; design doc 2, section 2.7).

State key: (r_a, c_a, level_a) for the A agents (agent 0 = ad hoc agent), (r_f, c_f, level_f) for the F food items
(level 0 = loaded), food_total (the food level spawned in the episode). Actions: NONE, NORTH, SOUTH, WEST, EAST, LOAD.

Environment model, decomposed by entity as TEAMSTER's:
  movement head  one row per agent: [onehot(agent) ; phi_agent(x) ; onehot(joint action)] -> 5 classes of the actual
                 displacement (stay, N, S, W, E); MLP 256-256
  fixed post-processing (the counterpart of Pursuit's collision roll-back): a move off the grid or onto a food cell
                 becomes stay; movers that end on the same cell as another agent are rolled back to their old cell,
                 repeated until consistent (simultaneous, no random order). The rare original quirk that leaves two
                 agents on one cell is not represented.
  load head      one row per CANDIDATE food (present and an adjacent agent chose LOAD; no other food can be loaded,
                 by the definition of LOAD): [level / food_scale, level / food_total, then per agent: adjacent to the
                 food, chose LOAD, level / level_scale] -> 2 classes (stays, loaded); balanced training batches
  reward         sum of the loaded levels / food_total;  terminal = every food loaded (both computed, not learned)
sample=True: both heads sampled by inverse CDF (our method); sample=False: most likely class (TEAMSTER).
The batched torch version is algos/common/torch_lbf_sim.py (tests/test_lbf_sim.py checks them against each other).
"""
import numpy as np
import torch
import torch.nn.functional as F

from core.nets import MLP, NumpyMLP, np_softmax
from env.lbf.features import phi, phi_dim, food_field
from env.lbf.local_obs import local_obs_from_key

NUM_ACTIONS = 6
NONE, LOAD = 0, 5
MOVE_DIRS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))        # class = action index for NONE, N, S, W, E
DIR_CLASS = {d: i for i, d in enumerate(MOVE_DIRS)}


class LbfFastSim:
    """Features, local observation and the rule parts of the model on flat keys (cached)."""
    num_actions = NUM_ACTIONS

    def __init__(self, world_size, num_food, num_agents, view_radius, level_scale, food_scale, sort_food=False):
        self.world_size = tuple(int(v) for v in world_size)
        self.sort_food = bool(sort_food)              # food blocks of phi ordered by distance (env.lbf.features)
        self.rows, self.cols = self.world_size
        self.F, self.A, self.r = int(num_food), int(num_agents), int(view_radius)
        self.ls, self.fsc = float(level_scale), float(food_scale)
        self.key_len = 3 * self.A + 3 * self.F + 1
        self.phi_dim = self.vphi_dim = phi_dim(self.A, self.F)
        self.feat_scale = 1.0
        self.trans_dim = self.A + self.phi_dim + self.A * NUM_ACTIONS
        self.load_dim = 2 + 3 * self.A
        self._phi, self._obs = {}, {}

    def params(self):
        return (self.world_size, self.F, self.A, self.r, self.ls, self.fsc, self.sort_food)

    # ---------------------------------------------------------------- features
    def _check(self, cache):
        if len(cache) > 2_000_000:
            cache.clear()

    def teammate_features(self, key, n):
        """phi_n(x) (env.lbf.features.phi), float32 [phi_dim]; do not modify the returned array."""
        ck = (key, n)
        out = self._phi.get(ck)
        if out is None:
            self._check(self._phi)
            out = self._phi[ck] = phi(key, n, self.world_size, self.F, self.ls, self.fsc, sort_food=self.sort_food)
        return out

    def value_features(self, key):
        return self.teammate_features(key, 0)

    rel_agent = teammate_features            # the names the Pursuit FastSim uses
    rel_prey = value_features

    def local_obs(self, key):
        out = self._obs.get(key)
        if out is None:
            self._check(self._obs)
            out = self._obs[key] = local_obs_from_key(key, self.world_size, self.r, self.F, 0, self.ls, self.fsc)
        return out

    def is_terminal(self, key):
        base = 3 * self.A
        return all(key[base + 3 * j + 2] == 0 for j in range(self.F))

    # --------------------------------------------------------- model inputs / labels
    def transition_features(self, key, joint):
        """[A, A + phi_dim + 6 A] float32: onehot(agent), phi_agent(x), onehot of the joint action."""
        A = self.A
        X = np.zeros((A, self.trans_dim), dtype=np.float32)
        for a in range(A):
            X[a, a] = 1.0
            X[a, A:A + self.phi_dim] = self.teammate_features(key, a)
        for i, act in enumerate(joint):
            X[:, A + self.phi_dim + i * NUM_ACTIONS + int(act)] = 1.0
        return X

    def load_inputs(self, key, joint):
        """-> (candidate flags [F] bool, X [F, 2 + 3 A] float32; rows of non-candidates are zero)."""
        A, base = self.A, 3 * self.A
        total = max(int(key[-1]), 1)
        cand = np.zeros(self.F, dtype=bool)
        X = np.zeros((self.F, self.load_dim), dtype=np.float32)
        for j in range(self.F):
            fr, fc, fl = key[base + 3 * j:base + 3 * j + 3]
            if fl <= 0:
                continue
            row = [fl / self.fsc, fl / total]
            any_load = False
            for a in range(A):
                r, c, lvl = key[3 * a:3 * a + 3]
                adj = abs(r - fr) + abs(c - fc) == 1
                ld = int(joint[a]) == LOAD
                any_load |= adj and ld
                row += [1.0 if adj else 0.0, 1.0 if ld else 0.0, lvl / self.ls]
            if any_load:
                cand[j] = True
                X[j] = row
        return cand, X

    def movement_labels(self, key, next_key):
        return [DIR_CLASS[(next_key[3 * a] - key[3 * a], next_key[3 * a + 1] - key[3 * a + 1])] for a in range(self.A)]

    def load_labels(self, key, next_key):
        base = 3 * self.A
        return [int(key[base + 3 * j + 2] > 0 and next_key[base + 3 * j + 2] == 0) for j in range(self.F)]

    # ------------------------------------------------------------------ rule parts
    def apply_moves(self, key, classes):
        """Positions after the predicted displacements and the fixed post-processing (module docstring)."""
        A, rows, cols = self.A, self.rows, self.cols
        field = food_field(key, self.world_size, self.F, A)
        old = [(key[3 * a], key[3 * a + 1]) for a in range(A)]
        new = []
        for a in range(A):
            dr, dc = MOVE_DIRS[int(classes[a])]
            r, c = old[a][0] + dr, old[a][1] + dc
            if (dr, dc) == (0, 0) or not (0 <= r < rows and 0 <= c < cols) or field[r, c] > 0:
                new.append(old[a])
            else:
                new.append((r, c))
        for _ in range(A):
            conflict = [new[i] != old[i] and any(new[j] == new[i] for j in range(A) if j != i) for i in range(A)]
            if not any(conflict):
                break
            new = [old[i] if conflict[i] else new[i] for i in range(A)]
        return new

    def next_key(self, key, positions, loaded):
        A, base = self.A, 3 * self.A
        out = list(key)
        for a, (r, c) in enumerate(positions):
            out[3 * a], out[3 * a + 1] = int(r), int(c)
        for j in range(self.F):
            if loaded[j]:
                out[base + 3 * j + 2] = 0
        return tuple(out)

    def load_reward(self, key, loaded):
        base = 3 * self.A
        s = sum(key[base + 3 * j + 2] for j in range(self.F) if loaded[j])
        return s / max(int(key[-1]), 1) if s else 0.0


class FrozenLbfEnvModel:
    """Numpy-only, picklable snapshot used by planners and evaluation workers (FrozenEnvModel's interface)."""

    def __init__(self, sim_params, move_net, load_net, sample):
        self.sim_params = sim_params
        self.fs = LbfFastSim(*sim_params)
        self.move_net, self.load_net, self.sample = move_net, load_net, sample
        self._move_cache, self._load_cache = {}, {}

    def __getstate__(self):
        return {"sim_params": self.sim_params, "move_net": self.move_net, "load_net": self.load_net,
                "sample": self.sample}

    def __setstate__(self, d):
        self.__init__(d["sim_params"], d["move_net"], d["load_net"], d["sample"])

    def clear_cache(self):
        self._move_cache.clear()
        self._load_cache.clear()

    def movement(self, key, joint):
        """Cumulative probabilities [A, 5] if sampling, else the arg-max classes."""
        ck = (key, joint)
        out = self._move_cache.get(ck)
        if out is None:
            if len(self._move_cache) > 1_000_000:
                self._move_cache.clear()
            scores = self.move_net(self.fs.transition_features(key, joint).astype(np.float64))
            out = np.cumsum(np_softmax(scores), axis=1) if self.sample else scores.argmax(axis=1).tolist()
            self._move_cache[ck] = out
        return out

    def loading(self, key, joint):
        """-> (candidate flags [F], probability of 'loaded' [F]) (zero for non-candidates)."""
        ck = (key, joint)
        out = self._load_cache.get(ck)
        if out is None:
            if len(self._load_cache) > 1_000_000:
                self._load_cache.clear()
            cand, X = self.fs.load_inputs(key, joint)
            p1 = np.zeros(self.fs.F)
            if cand.any():
                p1[cand] = np_softmax(self.load_net(X[cand].astype(np.float64)))[:, 1]
            out = self._load_cache[ck] = (cand, p1)
        return out

    def step(self, key, joint, rng, u_move=None, u_load=None):
        """Simulated transition -> (next_key, reward, terminal). Sampling draws u_move [A] then u_load [F] from
        `rng` unless given (food j is loaded iff it is a candidate and u_load[j] < p_loaded[j])."""
        fs = self.fs
        mv = self.movement(key, joint)
        if self.sample:
            if u_move is None:
                u_move = rng.random(fs.A)
            if u_load is None:
                u_load = rng.random(fs.F)
            classes = [int(np.searchsorted(mv[a], u_move[a])) if u_move[a] < mv[a][-1] else 4 for a in range(fs.A)]
        else:
            classes = mv
        pos = fs.apply_moves(key, classes)
        cand, p1 = self.loading(key, joint)
        if self.sample:
            loaded = [bool(cand[j] and u_load[j] < p1[j]) for j in range(fs.F)]
        else:
            loaded = [bool(cand[j] and p1[j] > 0.5) for j in range(fs.F)]
        nxt = fs.next_key(key, pos, loaded)
        return nxt, fs.load_reward(key, loaded), fs.is_terminal(nxt)


class LbfEnvModel:
    """Trainable LBF environment model; the training schedule of algos/common/env_model.PursuitEnvModel:
    every real step remember the transition, draw 32 transitions (-> 32 A movement rows) and run one epoch of
    minibatches of 32; the load head takes one step on a balanced batch of up to 16 loaded + 16 kept candidates."""

    def __init__(self, sim_params, lr=1e-3, layers=(256, 256), load_layers=(64,), load_lr=0.01, batch_size=32,
                 memory_size=15000, sample=False, stale_cache=False, seed=0):
        self.sim_params = sim_params
        self.fs = LbfFastSim(*sim_params)
        self.batch_size, self.memory_size, self.sample = batch_size, memory_size, sample
        self.stale_cache = stale_cache
        self.rng = np.random.default_rng(seed)
        self.move_net = MLP([self.fs.trans_dim, *layers, 5])
        self.move_opt = torch.optim.Adam(self.move_net.parameters(), lr=lr)
        self.load_net = MLP([self.fs.load_dim, *load_layers, 2])
        self.load_opt = torch.optim.Adam(self.load_net.parameters(), lr=load_lr)
        L = self.fs.key_len
        self._keys = np.zeros((memory_size, L), dtype=np.int16)
        self._joint = np.zeros((memory_size, self.fs.A), dtype=np.int16)
        self._next = np.zeros((memory_size, L), dtype=np.int16)
        self._size = self._ptr = 0
        self.load_pos, self.load_neg = [], []
        self._frozen = None
        self.num_updates = 0
        self.learn_reward = True                    # interface of PursuitEnvModel (TorchSim.set_env_model)

    def remember(self, key, joint, next_key, terminal=None):
        self._keys[self._ptr] = key
        self._joint[self._ptr] = joint
        self._next[self._ptr] = next_key
        self._ptr = (self._ptr + 1) % self.memory_size
        self._size = min(self._size + 1, self.memory_size)
        key, nxt = tuple(int(v) for v in key), tuple(int(v) for v in next_key)
        cand, X = self.fs.load_inputs(key, tuple(int(v) for v in joint))
        lab = self.fs.load_labels(key, nxt)
        for j in np.flatnonzero(cand):
            (self.load_pos if lab[j] else self.load_neg).append(X[j])

    def replay_fit(self, key, joint, next_key, terminal):
        self.remember(key, joint, next_key, terminal)
        return self.replay()

    def replay(self):
        info = {"load_loss": self._update_load()}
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
        info["move_loss"] = float(np.mean(losses))
        self.num_updates += 1
        if not self.stale_cache:
            self._frozen = None
        elif self._frozen is not None:
            mc, lc = self._frozen._move_cache, self._frozen._load_cache
            self._frozen = None
            self.frozen()._move_cache, self._frozen._load_cache = mc, lc
        return info

    def _update_load(self):
        n_pos, n_neg = len(self.load_pos), len(self.load_neg)
        if n_pos == 0 and n_neg == 0:
            return None
        half = self.batch_size // 2
        kp = min(half, n_pos)
        kn = min(max(kp, 1) if n_pos else half, n_neg)
        pi = self.rng.choice(n_pos, size=kp, replace=False) if kp else []
        ni = self.rng.choice(n_neg, size=kn, replace=False) if kn else []
        X = [self.load_pos[i] for i in pi] + [self.load_neg[i] for i in ni]
        y = [1] * kp + [0] * kn
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        loss = F.cross_entropy(self.load_net(X), y)
        self.load_opt.zero_grad()
        loss.backward()
        self.load_opt.step()
        return loss.item()

    def frozen(self):
        if self._frozen is None:
            self._frozen = self.snapshot()
        return self._frozen

    def snapshot(self, sample=None):
        return FrozenLbfEnvModel(self.sim_params, NumpyMLP.from_torch(self.move_net),
                                 NumpyMLP.from_torch(self.load_net), self.sample if sample is None else sample)

    def movement_accuracy(self, n=256):
        """Diagnostic: arg-max accuracy of both heads on replayed transitions (movement per agent)."""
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

    def load_accuracy(self, n=512):
        """Diagnostic: arg-max accuracy of the load head on (up to n) stored loaded and kept candidates each."""
        out = {}
        net = NumpyMLP.from_torch(self.load_net)
        for name, rows, lab in (("loaded", self.load_pos, 1), ("kept", self.load_neg, 0)):
            if not rows:
                out[name] = float("nan")
                continue
            idx = self.rng.choice(len(rows), size=min(len(rows), n), replace=False)
            s = net(np.asarray([rows[i] for i in idx], dtype=np.float64))
            out[name] = float(np.mean((s[:, 1] > s[:, 0]) == bool(lab)))
        return out
