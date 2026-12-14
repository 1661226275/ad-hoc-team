"""Recurrent teammate models and team decoder (design doc 2, section 10; switch ours_z.recurrent, 2026-12-08).

One convention for every recurrent model here: s_t is the state BEFORE step t (s_0 = 0), the output at t reads
(s_t, current input), and s_{t+1} = GRU(s_t, [current input; what the teammate did at t]).

  RecPolicyNet     member model pi_k(a_{n,t} | phi_n(x_{0:t}), a_{n,0:t-1}) (section 10.1):
                   head([s_t; phi_t * scale]) -> logits, s_{t+1} = GRU(s_t, [phi_t * scale; onehot(a_t)])
  RecTeamDecoder   pi_theta(a_{n,t} | s^dec_{n,t}, kappa_{n,t}, zeta, n) (section 10.2):
                   head([s_t; kappa_t; zeta; onehot(n)]) -> logits,
                   s_{t+1} = GRU(s_t, [kappa_t; 1_{C_t}; zeta; onehot(n)])
                   kappa = [coords * scale; visibility flags] (local_channel.py); the full context is [phi; 1 ... 1];
                   1_C the multi-hot compatible-action set: onehot(a_t) in the global channel, C(e) in the local one,
                   all ones when nothing was seen
  numpy copies     NumpyRecPolicy, NumpyRecDecoder / ZetaDecoder: step-wise use inside the UCT planner (CPU, picklable)
  RecTeamSim       planner team of member models; DecTeamSim: the decoder at a latent drives the teammates;
                   SdecTracker: the decoder state s^dec under the planner's condition (input of V_G)
  TorchRecTeam     batched member models on the device with hidden states (imagination, n-step targets)
  TorchDecTeam     batched decoder-driven teammates (latent variants) and s^dec sequences
  VGRec            V_G([phi(x); zeta; s^dec_1..N]) by concatenation (section 10.3)
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import flops as _flops
from core.nets import MLP, NumpyMLP, np_softmax


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyGRU:
    """Frozen numpy copy of a one-layer torch GRU (gate order r, z, n)."""

    def __init__(self, gru):
        self.H = gru.hidden_size
        self.Wi = gru.weight_ih_l0.detach().cpu().numpy().T.astype(np.float64).copy()      # [in, 3H]
        self.bi = gru.bias_ih_l0.detach().cpu().numpy().astype(np.float64).copy()
        self.Wh = gru.weight_hh_l0.detach().cpu().numpy().T.astype(np.float64).copy()      # [H, 3H]
        self.bh = gru.bias_hh_l0.detach().cpu().numpy().astype(np.float64).copy()

    def gates_in(self, x):
        return x @ self.Wi + self.bi

    def step_from_gi(self, gi, h):
        H = self.H
        if _flops.ENABLED:
            _flops.add(2 * self.Wh.size * (h.shape[0] if h.ndim > 1 else 1))
        gh = h @ self.Wh + self.bh
        r = _sig(gi[..., :H] + gh[..., :H])
        z = _sig(gi[..., H:2 * H] + gh[..., H:2 * H])
        n = np.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
        return (1.0 - z) * n + z * h

    def __call__(self, x, h):
        if _flops.ENABLED:
            _flops.add(2 * self.Wi.size * (x.shape[0] if x.ndim > 1 else 1))
        return self.step_from_gi(self.gates_in(x), h)


# --------------------------------------------------------------------------------------------- member model

class RecPolicyNet(nn.Module):

    def __init__(self, feature_dim, num_actions, gru_hidden=32, layers=(48, 48), feat_scale=1.0):
        super().__init__()
        self.F, self.A, self.H = int(feature_dim), int(num_actions), int(gru_hidden)
        self.feat_scale = float(feat_scale)
        self.gru = nn.GRU(self.F + self.A, self.H, batch_first=True)
        self.head = MLP([self.H + self.F, *layers, self.A])

    def seq(self, phi, act, h0=None):
        """phi [B, T, F] (raw features), act [B, T] long (the action taken at t; any value on padding) ->
        (logits [B, T, A], states [B, T + 1, H]); states[:, t] = s_t, the state before step t."""
        x = phi * self.feat_scale
        out, _ = self.gru(torch.cat([x, F.one_hot(act, self.A).float()], -1), None if h0 is None else h0[None])
        s0 = torch.zeros(phi.shape[0], 1, self.H, device=phi.device) if h0 is None else h0[:, None]
        states = torch.cat([s0, out], 1)
        return self.head(torch.cat([states[:, :-1], x], -1)), states


class RecPolicyModel:
    """Trainable member model (maximum likelihood on whole episodes, cross-entropy on every step)."""

    def __init__(self, feature_dim, num_actions, gru_hidden=32, layers=(48, 48), lr=1e-3, feat_scale=1.0,
                 device="cpu"):
        self.args = (feature_dim, num_actions, gru_hidden, tuple(layers), lr, feat_scale)
        self.device = torch.device(device)
        self.feature_dim, self.num_actions = int(feature_dim), int(num_actions)
        self.lr = lr
        self.net = RecPolicyNet(feature_dim, num_actions, gru_hidden, layers, feat_scale).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._frozen = None

    def _pad(self, episodes):
        """episodes: list of (X [T, F], y [T]) -> phi [B, T, F], act [B, T], mask [B, T] on the device."""
        T = max(len(y) for _, y in episodes)
        B = len(episodes)
        phi = np.zeros((B, T, self.feature_dim), dtype=np.float32)
        act = np.zeros((B, T), dtype=np.int64)
        mask = np.zeros((B, T), dtype=np.float32)
        for i, (X, y) in enumerate(episodes):
            n = len(y)
            phi[i, :n], act[i, :n], mask[i, :n] = X, y, 1.0
        d = self.device
        return torch.as_tensor(phi, device=d), torch.as_tensor(act, device=d), torch.as_tensor(mask, device=d)

    def fit_episodes(self, episodes):
        phi, act, mask = self._pad(episodes)
        lg, _ = self.net.seq(phi, act)
        ce = F.cross_entropy(lg.reshape(-1, self.num_actions), act.reshape(-1), reduction="none").reshape(mask.shape)
        loss = (ce * mask).sum() / mask.sum()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self._frozen = None
        return loss.item()

    @torch.no_grad()
    def seq_probs(self, episodes):
        """-> list of [T_i, A] numpy probabilities on each episode (teacher forcing on the recorded actions)."""
        if not episodes:
            return []
        phi, act, _ = self._pad(episodes)
        p = torch.softmax(self.net.seq(phi, act)[0], -1).cpu().numpy()
        return [p[i, :len(y)] for i, (_, y) in enumerate(episodes)]

    def seq_loglik(self, episodes, eps):
        """Smoothed per-step log-likelihood of the recorded actions, concatenated over the episodes."""
        out = []
        for p, (_, y) in zip(self.seq_probs(episodes), episodes):
            q = p[np.arange(len(y)), np.asarray(y)]
            out.append(np.log((1.0 - eps) * q + eps / self.num_actions))
        return np.concatenate(out) if out else np.zeros(0)

    def frozen(self):
        if self._frozen is None:
            self._frozen = NumpyRecPolicy(self.net)
        return self._frozen

    def clone(self):
        other = RecPolicyModel(*self.args, device=self.device)
        other.net.load_state_dict(self.net.state_dict())
        other.opt.load_state_dict(self.opt.state_dict())
        return other


class NumpyRecPolicy:
    """Frozen numpy copy of a RecPolicyNet; rows = independent streams (slots, candidates)."""

    def __init__(self, net):
        self.F, self.A, self.H, self.scale = net.F, net.A, net.H, net.feat_scale
        self.gru = NumpyGRU(net.gru)
        self.head = NumpyMLP.from_torch(net.head)

    def zero(self, n=1):
        return np.zeros((n, self.H))

    def logits(self, h, phi):
        return self.head(np.concatenate([h, np.asarray(phi, dtype=np.float64) * self.scale], -1))

    def probs(self, h, phi):
        return np_softmax(self.logits(h, phi))

    def advance(self, h, phi, a):
        x = np.asarray(phi, dtype=np.float64) * self.scale
        oh = np.zeros((x.shape[0], self.A))
        oh[np.arange(x.shape[0]), np.asarray(a, dtype=np.int64)] = 1.0
        return self.gru(np.concatenate([x, oh], -1), h)

    def seq_probs(self, X, y):
        """One episode X [T, F], y [T] -> [T, A] (step-wise; tests compare it with the torch sequence)."""
        h = self.zero(1)
        out = []
        for t in range(len(y)):
            out.append(self.probs(h, X[t][None])[0])
            h = self.advance(h, X[t][None], [y[t]])
        return np.asarray(out)


def rec_seq_delta(inst_model, other_model, episodes, eps):
    """Delta(i -> j) on held-out episodes (library.delta for recurrent models)."""
    return float(np.mean(inst_model.seq_loglik(episodes, eps) - other_model.seq_loglik(episodes, eps)))


# ------------------------------------------------------------------------------------------- team decoder

class RecTeamDecoder(nn.Module):

    def __init__(self, latent_dim=16, num_slots=3, hidden=(64, 64), gru_hidden=32, feat_scale=0.25,
                 feature_dim=8, num_actions=4):
        super().__init__()
        self.N, self.D, self.F, self.A = int(num_slots), int(latent_dim), int(feature_dim), int(num_actions)
        self.Hd = int(gru_hidden)
        self.feat_scale = float(feat_scale)
        self.ctx_flags = self.N + 1
        self.ctx_input_dim = self.F + self.ctx_flags
        self.gru = nn.GRU(self.ctx_input_dim + self.A + self.D + self.N, self.Hd, batch_first=True)
        self.head = MLP([self.Hd + self.ctx_input_dim + self.D + self.N, *hidden, self.A])

    def scale_ctx(self, ctx):
        return torch.cat([ctx[..., :self.F] * self.feat_scale, ctx[..., self.F:]], -1)

    def full_ctx(self, phi):
        return torch.cat([phi, torch.ones(*phi.shape[:-1], self.ctx_flags, dtype=phi.dtype, device=phi.device)], -1)

    def seq(self, ctx, C, zeta, slot, h0=None):
        """ctx [B, T, ctx] (raw coordinates), C [B, T, A] float, zeta [B, D], slot [B] long ->
        (logits [B, T, A], states [B, T + 1, Hd])."""
        B, T = ctx.shape[:2]
        xc = self.scale_ctx(ctx)
        zt = zeta[:, None, :].expand(B, T, self.D)
        oh = F.one_hot(slot, self.N).float()[:, None, :].expand(B, T, self.N)
        out, _ = self.gru(torch.cat([xc, C, zt, oh], -1), None if h0 is None else h0[None].contiguous())
        s0 = torch.zeros(B, 1, self.Hd, device=ctx.device) if h0 is None else h0[:, None]
        states = torch.cat([s0, out], 1)
        return self.head(torch.cat([states[:, :-1], xc, zt, oh], -1)), states

    def step_logits(self, s, ctx, zeta, slot):
        """s [P, Hd], ctx [P, ctx], zeta [P, D], slot [P] -> logits [P, A]."""
        oh = F.one_hot(slot, self.N).float()
        return self.head(torch.cat([s, self.scale_ctx(ctx), zeta, oh], -1))

    def step_state(self, s, ctx, C, zeta, slot):
        oh = F.one_hot(slot, self.N).float()
        out, _ = self.gru(torch.cat([self.scale_ctx(ctx), C, zeta, oh], -1)[:, None], s[None].contiguous())
        return out[:, 0]


class NumpyRecDecoder:
    """Frozen numpy copy of a RecTeamDecoder; `at(zeta)` -> ZetaDecoder (zeta parts precomputed)."""

    def __init__(self, dec):
        self.N, self.D, self.F, self.A, self.Hd = dec.N, dec.D, dec.F, dec.A, dec.Hd
        self.scale, self.cf = dec.feat_scale, dec.ctx_flags
        self.gru = NumpyGRU(dec.gru)
        self.head = NumpyMLP.from_torch(dec.head)
        c = self.F + self.cf
        Wi = self.gru.Wi                                   # rows: ctx | C | zeta | slot
        self.Wi_ctx, self.Wi_C = Wi[:c], Wi[c:c + self.A]
        self.Wi_z, self.Wi_s = Wi[c + self.A:c + self.A + self.D], Wi[c + self.A + self.D:]
        W0, b0 = self.head.weights[0]                      # rows: state | ctx | zeta | slot
        self.W0_s, self.W0_ctx = W0[:self.Hd], W0[self.Hd:self.Hd + c]
        self.W0_z, self.W0_n = W0[self.Hd + c:self.Hd + c + self.D], W0[self.Hd + c + self.D:]
        self.b0 = b0

    def at(self, zeta):
        return ZetaDecoder(self, np.asarray(zeta, dtype=np.float64))


class ZetaDecoder:
    """The decoder at one latent, all N slots at once (rows = slots)."""

    def __init__(self, nd, zeta):
        self.nd = nd
        self.N, self.A, self.Hd = nd.N, nd.A, nd.Hd
        self.zeta = zeta
        eye = np.eye(nd.N)
        self.gi0 = zeta @ nd.Wi_z + eye @ nd.Wi_s + nd.gru.bi          # [N, 3H]
        self.h0 = zeta @ nd.W0_z + eye @ nd.W0_n + nd.b0                # [N, hidden]
        self.rest = nd.head.weights[1:]

    def zero(self):
        return np.zeros((self.N, self.Hd))

    def _ctx(self, phis):
        x = np.asarray(phis, dtype=np.float64) * self.nd.scale
        return np.concatenate([x, np.ones((x.shape[0], self.nd.cf))], -1)

    def logits(self, s, phis):
        """Full context: phis [N, F] (teammate features of the N slots), s [N, Hd] -> [N, A]."""
        nd = self.nd
        if _flops.ENABLED:
            _flops.add(2 * (nd.W0_s.size + nd.W0_ctx.size + sum(W.size for W, _ in self.rest)) * self.N)
        h = s @ nd.W0_s + self._ctx(phis) @ nd.W0_ctx + self.h0
        for W, b in self.rest:
            np.maximum(h, 0.0, out=h)
            h = h @ W + b
        return h

    def probs(self, s, phis):
        return np_softmax(self.logits(s, phis))

    def advance(self, s, phis, mates):
        nd = self.nd
        if _flops.ENABLED:
            _flops.add(2 * (nd.Wi_ctx.size + nd.Wi_C.size) * self.N)
        oh = np.zeros((self.N, self.A))
        oh[np.arange(self.N), np.asarray(mates, dtype=np.int64)] = 1.0
        gi = self._ctx(phis) @ nd.Wi_ctx + oh @ nd.Wi_C + self.gi0
        return nd.gru.step_from_gi(gi, s)


# ------------------------------------------------------------------------------------- planner team models

def _phis(fs, key, N):
    return np.asarray([fs.teammate_features(key, n + 1) for n in range(N)], dtype=np.float64)


class RecTeamSim:
    """Member models of the planner's team (one per slot); state = [N, H] (row n: slot n's model)."""

    def __init__(self, nets, fs):
        self.nets, self.fs, self.N = list(nets), fs, len(nets)
        self.num_actions = nets[0].A

    def zero(self):
        return np.stack([net.zero(1)[0] for net in self.nets])

    def probs(self, key, state):
        ph = _phis(self.fs, key, self.N)
        return np.stack([net.probs(state[n:n + 1], ph[n:n + 1])[0] for n, net in enumerate(self.nets)])

    def advance(self, key, state, mates):
        ph = _phis(self.fs, key, self.N)
        return np.stack([net.advance(state[n:n + 1], ph[n:n + 1], [mates[n]])[0] for n, net in enumerate(self.nets)])


class DecTeamSim:
    """The decoder at a latent drives all N teammates (full context): latent variants (section 10.5)."""

    def __init__(self, zdec, fs):
        self.zdec, self.fs, self.N = zdec, fs, zdec.N
        self.num_actions = zdec.A

    def zero(self):
        return self.zdec.zero()

    def probs(self, key, state):
        return self.zdec.probs(state, _phis(self.fs, key, self.N))

    def advance(self, key, state, mates):
        return self.zdec.advance(state, _phis(self.fs, key, self.N), mates)


class SdecTracker(DecTeamSim):
    """s^dec of the planner's condition: the decoder state at zeta^G along the (real or simulated) history."""


# ----------------------------------------------------------------------------------- batched device teams

def _frozen(module, device):
    m = copy.deepcopy(module).to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class TorchRecTeam:
    """Member models of several entries on the device, rows with their own hidden states. Every entry is evaluated
    on every row and the row's entry gathered (E is small). Same architecture for every entry."""

    def __init__(self, sim, nets):
        self.sim = sim
        dev = sim.device
        self.nets = [_frozen(n, dev) for n in nets]
        self.A, self.H, self.F = self.nets[0].A, self.nets[0].H, self.nets[0].F
        self.scale = self.nets[0].feat_scale
        st = lambda f: torch.stack([f(n) for n in self.nets])
        self.Wi = st(lambda n: n.gru.weight_ih_l0.t())            # [E, in, 3H]
        self.bi = st(lambda n: n.gru.bias_ih_l0)
        self.Wh = st(lambda n: n.gru.weight_hh_l0.t())
        self.bh = st(lambda n: n.gru.bias_hh_l0)
        lin = [[m for m in n.head.net if isinstance(m, nn.Linear)] for n in self.nets]
        self.HW = [torch.stack([ls[k].weight.t() for ls in lin]) for k in range(len(lin[0]))]
        self.Hb = [torch.stack([ls[k].bias for ls in lin]) for k in range(len(lin[0]))]

    def zero(self, R, N):
        return torch.zeros(R, N, self.H, device=self.sim.device)

    @staticmethod
    def _gather(allv, e):
        """allv [E, P, k], e [P] -> [P, k]."""
        return allv.gather(0, e.reshape(1, -1, 1).expand(1, -1, allv.shape[-1]))[0]

    def _phi(self, keys, N):
        return self.sim.teammate_feats(keys)[:, 1:N + 1].float() * self.scale            # [R, N, F]

    @torch.no_grad()
    def probs(self, keys, eidx, h):
        R, N = eidx.shape
        x = torch.cat([h, self._phi(keys, N)], -1).reshape(R * N, -1)
        e = eidx.reshape(-1)
        z = x[None].expand(len(self.HW[0]), -1, -1)
        for k, (W, b) in enumerate(zip(self.HW, self.Hb)):
            z = torch.bmm(z, W) + b[:, None, :]
            if k < len(self.HW) - 1:
                z = torch.relu(z)
        return torch.softmax(self._gather(z, e), -1).reshape(R, N, self.A)

    @torch.no_grad()
    def advance(self, keys, eidx, h, mates):
        R, N = eidx.shape
        x = torch.cat([self._phi(keys, N), F.one_hot(mates, self.A).float()], -1).reshape(R * N, -1)
        hh = h.reshape(R * N, self.H)
        e = eidx.reshape(-1)
        E = self.Wi.shape[0]
        gi = self._gather(torch.bmm(x[None].expand(E, -1, -1), self.Wi) + self.bi[:, None], e)
        gh = self._gather(torch.bmm(hh[None].expand(E, -1, -1), self.Wh) + self.bh[:, None], e)
        H = self.H
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        return ((1 - z) * n + z * hh).reshape(R, N, H)

    @torch.no_grad()
    def sample(self, keys, eidx, h, u=None, generator=None):
        p = self.probs(keys, eidx, h)
        if u is None:
            u = torch.rand(p.shape[:2], device=self.sim.device, generator=generator)
        return (torch.cumsum(p, -1) < u[..., None]).sum(-1).clamp(max=self.A - 1)

    @torch.no_grad()
    def states_seq(self, keys, mates, eidx):
        """keys [B, T + 1, L] long, mates [B, T, N] long (padding any), eidx [B, N] -> states [B, T + 1, N, H]
        (state before each step, teacher forcing on the recorded actions); one cuDNN call per entry."""
        B, T1 = keys.shape[:2]
        N = eidx.shape[1]
        T = T1 - 1
        out = torch.zeros(B, T1, N, self.H, device=self.sim.device)
        if T == 0:
            return out
        phi = self.sim.teammate_feats(keys[:, :T].reshape(B * T, -1))[:, 1:N + 1].float().reshape(B, T, N, -1)
        for e in torch.unique(eidx).tolist():
            bb, nn_ = (eidx == e).nonzero(as_tuple=True)
            _, st = self.nets[e].seq(phi[bb, :, nn_], mates[bb, :, nn_])
            out[bb, :, nn_] = st
        return out


class TorchDecTeam:
    """Decoder-driven teammates on the device (full context), one latent per row (latent variants), and the s^dec
    sequences of V_G / the n-step tail."""

    def __init__(self, sim, decoder):
        self.sim = sim
        self.dec = _frozen(decoder, sim.device)
        self.N, self.A, self.Hd = self.dec.N, self.dec.A, self.dec.Hd

    def zero(self, R):
        return torch.zeros(R, self.N, self.Hd, device=self.sim.device)

    def _ctx(self, keys):
        return self.dec.full_ctx(self.sim.teammate_feats(keys)[:, 1:self.N + 1].float())          # [R, N, ctx]

    def _slots(self, R):
        return torch.arange(self.N, device=self.sim.device).repeat(R)

    @torch.no_grad()
    def probs(self, keys, z, s):
        R = keys.shape[0]
        ctx = self._ctx(keys).reshape(R * self.N, -1)
        zz = z[:, None, :].expand(R, self.N, z.shape[-1]).reshape(R * self.N, -1)
        lg = self.dec.step_logits(s.reshape(R * self.N, -1), ctx, zz, self._slots(R))
        return torch.softmax(lg, -1).reshape(R, self.N, self.A)

    @torch.no_grad()
    def advance(self, keys, z, s, mates):
        R = keys.shape[0]
        ctx = self._ctx(keys).reshape(R * self.N, -1)
        zz = z[:, None, :].expand(R, self.N, z.shape[-1]).reshape(R * self.N, -1)
        C = F.one_hot(mates.reshape(-1), self.A).float()
        return self.dec.step_state(s.reshape(R * self.N, -1), ctx, C, zz, self._slots(R)).reshape(R, self.N, -1)

    @torch.no_grad()
    def sample(self, keys, z, s, u=None, generator=None):
        p = self.probs(keys, z, s)
        if u is None:
            u = torch.rand(p.shape[:2], device=self.sim.device, generator=generator)
        return (torch.cumsum(p, -1) < u[..., None]).sum(-1).clamp(max=self.A - 1)

    @torch.no_grad()
    def sdec_seq(self, keys, mates, z):
        """keys [B, T + 1, L], mates [B, T, N], z [B, D] -> s^dec [B, T + 1, N, Hd] (full context, recorded actions)."""
        return sdec_seq(self.dec, self.sim, keys, mates, z)


def sdec_seq(dec, sim, keys, mates, z):
    """s^dec of every slot along recorded episodes under the latent z (one per episode); differentiable in dec."""
    B, T1 = keys.shape[:2]
    N = dec.N
    T = T1 - 1
    if T == 0:
        return torch.zeros(B, 1, N, dec.Hd, device=keys.device)
    phi = sim.teammate_feats(keys[:, :T].reshape(B * T, -1))[:, 1:N + 1].float().reshape(B, T, N, -1)
    ctx = dec.full_ctx(phi).permute(0, 2, 1, 3).reshape(B * N, T, -1)
    C = F.one_hot(mates, dec.A).float().permute(0, 2, 1, 3).reshape(B * N, T, -1)
    zz = z[:, None, :].expand(B, N, z.shape[-1]).reshape(B * N, -1)
    slot = torch.arange(N, device=keys.device).repeat(B)
    _, st = dec.seq(ctx, C, zz, slot)
    return st.reshape(B, N, T1, -1).permute(0, 2, 1, 3)


# ----------------------------------------------------------------------------------------------------- V_G

class VGRec(nn.Module):
    """V_G([phi(x) * scale; zeta; s^dec_1..N]): trunk + plain MLP head, head width as the concat V_G (nets.VG)."""

    def __init__(self, key_dim, feat_dim=8, hidden=64, head_hidden=32, hyper_hidden=64, feat_scale=0.25, sdec_dim=96):
        super().__init__()
        self.feat_dim, self.key_dim, self.sdec_dim = int(feat_dim), int(key_dim), int(sdec_dim)
        self.feat_scale = float(feat_scale)
        n_hyper = key_dim * hyper_hidden + hyper_hidden * (hidden * head_hidden + head_hidden)
        width = max(head_hidden, int(n_hyper / (hidden + 1)))
        self.trunk = MLP([self.feat_dim + self.key_dim + self.sdec_dim, hidden, hidden])
        self.head = MLP([hidden, width, 1])

    def forward(self, feats, z, sdec):
        """feats [..., F], z [..., D], sdec [..., N * Hd] (same leading shape)."""
        x = torch.cat([feats * self.feat_scale, z, sdec], -1)
        return self.head(F.relu(self.trunk(x))).squeeze(-1)

    def numpy(self):
        return FrozenVGRec(NumpyMLP.from_torch(self.trunk), NumpyMLP.from_torch(self.head), self.feat_scale,
                           self.feat_dim, self.key_dim)


class FrozenVGRec:
    """Numpy V_G for the planner's leaves: set_cond(zeta) once per search, then v = V(feats, s^dec)."""

    def __init__(self, trunk, head, feat_scale, feat_dim, key_dim):
        self.trunk, self.head = trunk, head
        self.feat_scale, self.feat_dim, self.key_dim = feat_scale, feat_dim, key_dim
        self.zpart = None

    def set_cond(self, zeta):
        W0, b0 = self.trunk.weights[0]
        self.zpart = np.asarray(zeta, dtype=np.float64) @ W0[self.feat_dim:self.feat_dim + self.key_dim] + b0

    def __call__(self, feats, sdec):
        W0, _ = self.trunk.weights[0]
        f, k = self.feat_dim, self.key_dim
        if _flops.ENABLED:
            _flops.add(2 * (W0.size - k * W0.shape[1] + sum(W.size for W, _ in self.trunk.weights[1:])
                            + sum(W.size for W, _ in self.head.weights)))
        h = np.asarray(feats, dtype=np.float64) * self.feat_scale @ W0[:f] + np.asarray(sdec).reshape(-1) @ W0[f + k:] \
            + self.zpart
        for W, b in self.trunk.weights[1:]:
            np.maximum(h, 0.0, out=h)
            h = h @ W + b
        np.maximum(h, 0.0, out=h)
        for i, (W, b) in enumerate(self.head.weights):
            h = h @ W + b
            if i < len(self.head.weights) - 1:
                np.maximum(h, 0.0, out=h)
        return float(h[0])
