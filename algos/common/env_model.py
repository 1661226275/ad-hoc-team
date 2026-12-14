"""Learned environment model, ported from TEAMSTER
(models/IndependentStochasticEnvironmentModel.py + PursuitEnvironmentModel.py + ReplayMemoryModel.py).

Structure (unchanged): one network predicts, for each of the 5 entities, which of the 5
directions it moves (input: entity one-hot + relative features + joint-action one-hot);
a second network classifies whether the next state is terminal (reward model); colliding
entities are rolled back (`remove_collisions`).

Training (unchanged): every real step, remember the transition, draw 32 transitions from
the replay memory (-> 160 rows) and run one epoch of minibatches of 32; the reward model
takes one step on a balanced batch of up to 16 terminal + 16 non-terminal next states.

Two usage modes:
  * sample=False  official behaviour, most likely direction per entity (TEAMSTER baseline);
  * sample=True   each entity's direction is sampled from the predicted distribution
                  (our method: x' ~ P_hat, design doc 2 section 2.7 / 4.4).

Deviation from the official code, on purpose: the official movement-prediction cache is
never invalidated after the network is updated (predictions stay frozen at their first
value). Here caches are cleared after every update unless `stale_cache=True`.
"""
import numpy as np
import torch
import torch.nn.functional as F

from algos.common.fastsim import FastSim, NUM_ENTITIES
from core.nets import MLP, NumpyMLP, np_softmax


class FrozenEnvModel:
    """Numpy-only, picklable snapshot used by planners and evaluation workers."""

    def __init__(self, world_size, move_net, reward_net, sample):
        self.world_size = tuple(world_size)
        self.move_net = move_net            # NumpyMLP or None
        self.reward_net = reward_net        # NumpyMLP or None
        self.sample = sample
        self.fs = FastSim(self.world_size)
        self._move_cache = {}
        self._term_cache = {}

    def __getstate__(self):
        return {"world_size": self.world_size, "move_net": self.move_net, "reward_net": self.reward_net,
                "sample": self.sample}

    def __setstate__(self, d):
        self.__init__(d["world_size"], d["move_net"], d["reward_net"], d["sample"])

    def clear_cache(self):
        self._move_cache.clear()
        self._term_cache.clear()

    def movement(self, key, joint):
        """Per-entity direction: probabilities [5, 5] if sampling, else argmax indices [5]."""
        ck = (key, joint)
        out = self._move_cache.get(ck)
        if out is None:
            scores = self.move_net(self.fs.transition_features(key, joint))
            out = np.cumsum(np_softmax(scores), axis=1) if self.sample else scores.argmax(axis=1).tolist()
            self._move_cache[ck] = out
        return out

    def predict_terminal(self, key):
        out = self._term_cache.get(key)
        if out is None:
            if self.reward_net is None:
                out = self.fs.is_terminal(key)
            else:
                scores = self.reward_net(np.asarray(self.fs.rel_prey(key), dtype=np.float64))
                out = bool(scores[1] > scores[0])
            self._term_cache[key] = out
        return out

    def step(self, key, joint, rng):
        """Simulated transition -> (next_key, reward in {0, 1}, terminal). Reward follows the official
        MCTS normalisation: 1 when the next state is predicted terminal, 0 otherwise."""
        mv = self.movement(key, joint)
        if self.sample:
            u = rng.random(NUM_ENTITIES)
            dirs = [int(np.searchsorted(mv[e], u[e])) if u[e] < mv[e][-1] else 4 for e in range(NUM_ENTITIES)]
        else:
            dirs = mv
        nxt = self.fs.remove_collisions(key, self.fs.apply_directions(key, dirs), rng)
        term = self.predict_terminal(nxt)
        return nxt, (1.0 if term else 0.0), term


class PursuitEnvModel:

    def __init__(self, world_size, lr=1e-3, layers=(256, 256), batch_size=32, memory_size=15000,
                 learn_reward=True, sample=False, stale_cache=False, seed=0):
        self.world_size = tuple(world_size)
        self.fs = FastSim(self.world_size)
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.sample = sample
        self.stale_cache = stale_cache
        self.rng = np.random.default_rng(seed)
        in_dim = NUM_ENTITIES + 8 + 16
        self.move_net = MLP([in_dim, *layers, 5])
        self.move_opt = torch.optim.Adam(self.move_net.parameters(), lr=lr)
        self.learn_reward = learn_reward
        if learn_reward:
            self.reward_net = MLP([8, 64, 2])
            self.reward_opt = torch.optim.Adam(self.reward_net.parameters(), lr=0.01)
            self.terminal_states = []
            self.non_terminal_states = []
        # replay memory (ring buffer of keys / joint actions / next keys)
        self._keys = np.zeros((memory_size, 10), dtype=np.int16)
        self._joint = np.zeros((memory_size, 4), dtype=np.int16)
        self._next = np.zeros((memory_size, 10), dtype=np.int16)
        self._size = 0
        self._ptr = 0
        self._frozen = None
        self.num_updates = 0

    # ---------------------------------------------------------------- training

    def remember(self, key, joint, next_key, terminal):
        self._keys[self._ptr] = key
        self._joint[self._ptr] = joint
        self._next[self._ptr] = next_key
        self._ptr = (self._ptr + 1) % self.memory_size
        self._size = min(self._size + 1, self.memory_size)
        if self.learn_reward:
            feats = self.fs.rel_prey(tuple(int(v) for v in next_key))
            (self.terminal_states if terminal else self.non_terminal_states).append(feats)

    def replay_fit(self, key, joint, next_key, terminal):
        """Official `replay_fit`: remember, then one replay update."""
        self.remember(key, joint, next_key, terminal)
        return self.replay()

    def replay(self):
        info = {}
        if self.learn_reward:
            info["reward_loss"] = self._update_reward()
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
        for start in range(0, len(X), self.batch_size):          # one epoch, minibatches of 32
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
        elif self._frozen is not None:                              # official behaviour: weights move, cache stays
            cache = self._frozen._move_cache
            self._frozen = None
            self.frozen()._move_cache = cache
        return info

    def _update_reward(self):
        n_term = len(self.terminal_states)
        if n_term == 0:
            return None
        half = self.batch_size // 2
        k_t = min(half, n_term)
        k_n = min(k_t, len(self.non_terminal_states))
        ti = self.rng.choice(n_term, size=k_t, replace=False)
        ni = self.rng.choice(len(self.non_terminal_states), size=k_n, replace=False) if k_n > 0 else []
        X = [self.terminal_states[i] for i in ti] + [self.non_terminal_states[i] for i in ni]
        y = [1] * k_t + [0] * k_n
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        loss = F.cross_entropy(self.reward_net(X), y)
        self.reward_opt.zero_grad()
        loss.backward()
        self.reward_opt.step()
        return loss.item()

    # --------------------------------------------------------------- inference

    def frozen(self):
        """Shared numpy snapshot of the current weights (rebuilt lazily after each update)."""
        if self._frozen is None:
            self._frozen = self.snapshot()
        return self._frozen

    def snapshot(self, sample=None):
        """New, independent numpy snapshot (own caches); used for evaluation actors."""
        return FrozenEnvModel(self.world_size, NumpyMLP.from_torch(self.move_net),
                              NumpyMLP.from_torch(self.reward_net) if self.learn_reward else None,
                              self.sample if sample is None else sample)

    def movement_accuracy(self, n=256):
        """Diagnostic: argmax accuracy of the movement network on replayed transitions."""
        if self._size == 0:
            return float("nan")
        idx = self.rng.choice(self._size, size=min(self._size, n), replace=False)
        fz = self.snapshot(sample=False)
        hit = tot = 0
        for i in idx:
            key = tuple(int(v) for v in self._keys[i])
            joint = tuple(int(v) for v in self._joint[i])
            nxt = tuple(int(v) for v in self._next[i])
            pred = fz.movement(key, joint)
            lab = self.fs.movement_labels(key, nxt)
            hit += sum(int(p == l) for p, l in zip(pred, lab))
            tot += NUM_ENTITIES
        return hit / tot
