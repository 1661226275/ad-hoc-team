"""Teammate behaviour model: phi_n(x) (8 relative features) -> action distribution.

Network size follows TEAMSTER's teammates model (two hidden layers of 48 ReLU units),
trained by maximum likelihood (cross-entropy on the observed action).
"""
import numpy as np
import torch
import torch.nn.functional as F

from core.nets import MLP, NumpyMLP, np_softmax

FEATURE_DIM = 8
NUM_ACTIONS = 4


class PolicyModel:

    def __init__(self, layers=(48, 48), lr=1e-3, feature_dim=FEATURE_DIM, num_actions=NUM_ACTIONS):
        self.layers = tuple(layers)
        self.lr = lr
        self.feature_dim, self.num_actions = feature_dim, num_actions
        self.net = MLP([feature_dim, *layers, num_actions])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._frozen = None

    def fit_batch(self, X, y):
        """One gradient step on a batch (X [B, 8] float, y [B] int)."""
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        loss = F.cross_entropy(self.net(X), y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self._frozen = None
        return loss.item()

    def frozen(self):
        if self._frozen is None:
            self._frozen = NumpyMLP.from_torch(self.net)
        return self._frozen

    def clone(self):
        """Independent copy (weights and optimiser state)."""
        other = PolicyModel(self.layers, self.lr, self.feature_dim, self.num_actions)
        other.net.load_state_dict(self.net.state_dict())
        other.opt.load_state_dict(self.opt.state_dict())
        return other


def probs(frozen_net, X):
    """Action probabilities of a frozen model on features X ([8] or [B, 8])."""
    return np_softmax(frozen_net(np.asarray(X, dtype=np.float64)))


def smoothed_log_likelihood(frozen_net, X, y, eps=1e-2):
    """Per-sample log pi(a | x) with epsilon-smoothing ((1-eps) pi + eps / |A|) so that a single
    confident mistake does not dominate an average."""
    p = probs(frozen_net, X)
    p = (1.0 - eps) * p[np.arange(len(y)), np.asarray(y)] + eps / p.shape[-1]
    return np.log(p)


class TeamSim:
    """Frozen per-position teammate models used inside planners: nets[n-1] models teammate n."""

    def __init__(self, nets, fs):
        self.nets = list(nets)
        self.fs = fs                                   # FastSim / LbfFastSim (domain interface)
        self.num_actions = int(getattr(fs, "num_actions", NUM_ACTIONS))
        self._cache = {}

    def policies(self, key):
        out = self._cache.get(key)
        if out is None:
            out = [np_softmax(net(np.asarray(self.fs.teammate_features(key, n + 1), dtype=np.float64)))
                   for n, net in enumerate(self.nets)]
            self._cache[key] = out
        return out

    def cumulative(self, key):
        ck = ("c", key)
        out = self._cache.get(ck)
        if out is None:
            out = [np.cumsum(p) for p in self.policies(key)]
            self._cache[ck] = out
        return out

    def sample(self, key, rng):
        cum = self.cumulative(key)
        u = rng.random(len(cum))
        return tuple(min(int(np.searchsorted(c, x)), self.num_actions - 1) for c, x in zip(cum, u))

    def likelihood(self, key, mates):
        """Product over teammates of pi_n(a_n | x) (TEAMSTER / PLASTIC team likelihood)."""
        pol = self.policies(key)
        out = 1.0
        for n, a in enumerate(mates):
            out *= pol[n][a]
        return float(out)
