"""Generated PursuitTeammate wrapper driven by a frozen NumpyRecGlobalDecoder at latent z."""
import numpy as np

from algos.common.fastsim import FastSim
from algos.dual_latent.env_ensemble import teammate_features_np
from core.nets import np_softmax
from env.pursuit.teammates.handcoded import PursuitTeammate


class SharedZetaEpisode:
    """Shared decoder state & feature cache across all N teammate slots of one episode."""

    def __init__(self, ndec, z, world_size, view_radius, feat_scale=0.25):
        self.ndec = ndec
        self.zdec = ndec.at(z)
        self.fs = FastSim(tuple(int(v) for v in world_size))
        self.w = int(world_size[0])
        self.h = int(world_size[1])
        self.r = int(view_radius)
        self.N = int(ndec.N)
        self.A = int(ndec.A)
        self.feat_scale = float(feat_scale)
        self.s = None
        self._feat_cache = None
        self._prob_cache = None
        self.reset()

    def reset(self):
        self.s = self.zdec.zero()
        self._feat_cache = None
        self._prob_cache = None

    def _tm_feats(self, state):
        key = tuple(state.key)
        if self._feat_cache is None or self._feat_cache[0] != key:
            feats = teammate_features_np(
                self.fs, key, self.w, self.h, self.r, self.N, self.feat_scale,
            )
            self._feat_cache = (key, feats)
        return self._feat_cache[1]

    def slot_probs(self, state, slot):
        key = tuple(state.key)
        if self._prob_cache is None or self._prob_cache[0] != key:
            feats = self._tm_feats(state)
            logits = self.zdec.logits(self.s, feats)
            probs = np_softmax(logits)
            self._prob_cache = (key, probs)
        p = self._prob_cache[1][slot].astype(np.float64, copy=True)
        p = np.maximum(p, 0.0)
        s = p.sum()
        if not np.isfinite(s) or s <= 0.0:
            p[:] = 1.0 / self.A
        else:
            p /= s
        return p

    def observe_slot(self, state, slot, action):
        """Order-independent single-slot GRU advance."""
        feats = self._tm_feats(state)[slot:slot + 1]
        oh = np.zeros((1, self.A), dtype=np.float64)
        oh[0, int(action)] = 1.0
        nd = self.ndec
        x = np.maximum(
            feats @ nd.Wi_tm + oh @ nd.Wi_a + self.zdec.in_bias[slot:slot + 1],
            0.0,
        )
        self.s[slot:slot + 1] = nd.gru(x, self.s[slot:slot + 1])
        self._prob_cache = None


class GeneratedDecoderTeammate(PursuitTeammate):
    """One generated teammate occupying agent id `1..N`, backed by a SharedZetaEpisode."""

    stateful = True
    short = "GEN"

    def __init__(self, shared, id, world_size):
        super().__init__(id, world_size)
        self.shared = shared
        self.slot = int(id) - 1
        self.name = f"generated decoder teammate slot {self.slot}"

    def reset(self):
        # Safe if called once per teammate by env.reset(); idempotent.
        self.shared.reset()

    def policy(self, state):
        return self.shared.slot_probs(state, self.slot)

    def observe(self, state, action):
        self.shared.observe_slot(state, self.slot, action)


def make_generated_team(ndec, z, world_size, view_radius, feat_scale=0.25):
    shared = SharedZetaEpisode(ndec, z, world_size, view_radius, feat_scale=feat_scale)
    return tuple(
        GeneratedDecoderTeammate(shared, i + 1, world_size)
        for i in range(int(ndec.N))
    )
