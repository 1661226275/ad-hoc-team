"""Local channel with the recurrent team decoder (design doc 2, sections 10.2, 10.4; ours_z.recurrent).

Per transition tau and teammate n the decoder reads the masked context kappa_{n,tau} (zeros when n is not visible at
tau) and the compatible-action set C_{n,tau} = C(e) of its event (local_channel.LocalGeometry.events), all ones when
there is no event. Under row r (latent zeta_r) its state s_{n,tau}(r) summarises those inputs, and

    L_r(h_t) = sum_{tau < t} sum_n 1[event] log sum_{a in C(e_{n,tau})} pi~_theta(a | s_{n,tau}(r), kappa_{n,tau}, zeta_r, n)

is the chain (partial) log-likelihood of the event sequence (section 10.2). Every row is stepped at every transition.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_inputs(geom, obs0, obs1):
    """Consecutive observations [..., D] -> (ctx [..., N, ctx], C [..., N, A] float, has [..., N] bool, cand)."""
    has, cand, kappa, _ = geom.events(obs0, obs1)
    _, vis0, _ = geom.decode(obs0)
    v = vis0[..., :geom.N]
    ctx = kappa * v[..., None].float()
    C = torch.where(has[..., None], cand.float(), torch.ones_like(cand, dtype=torch.float32))
    return ctx, C, has, cand


def seq_masked_inputs(geom, obs, steps):
    """obs [B, T + 1, D] padded, steps [B] -> ctx [B, T, N, ctx], C [B, T, N, A], has [B, T, N] (False after the end)."""
    ctx, C, has, _ = masked_inputs(geom, obs[:, :-1], obs[:, 1:])
    T = obs.shape[1] - 1
    valid = torch.arange(T, device=has.device)[None, :] < steps.to(has.device)[:, None]
    return ctx, C, has & valid[..., None]


def _ll(logits, cand, eps):
    p = torch.softmax(logits, -1)
    p = (1.0 - eps) * p + eps / p.shape[-1]
    return torch.log((p * cand).sum(-1).clamp_min(1e-30))


@torch.no_grad()
def sequence_L_rec(geom, decoder, obs, steps, Z, eps, budget=1 << 20):
    """obs [B, T + 1, D] (padded), steps [B] -> L [B, T + 1, R] (sequence_L of local_channel.py, recurrent decoder)."""
    B, T1 = obs.shape[0], obs.shape[1]
    R, N = Z.shape[0], geom.N
    L = torch.zeros(B, T1, R, device=Z.device)
    if T1 < 2 or R == 0:
        return L
    T = T1 - 1
    ctx, C, has = seq_masked_inputs(geom, obs, steps)
    ctx, C, has = ctx.to(Z.device), C.to(Z.device), has.to(Z.device)
    cs = ctx.permute(0, 2, 1, 3)                                          # [B, N, T, ctx]
    Cs = C.permute(0, 2, 1, 3)
    hs = has.permute(0, 2, 1).float()                                     # [B, N, T]
    per = torch.zeros(B, T, R, device=Z.device)
    Rc = max(1, budget // max(1, B * N * T))
    for r0 in range(0, R, Rc):
        Zc = Z[r0:r0 + Rc]
        rc = len(Zc)
        ce = cs[:, None].expand(B, rc, N, T, cs.shape[-1]).reshape(B * rc * N, T, -1)
        Ce = Cs[:, None].expand(B, rc, N, T, Cs.shape[-1]).reshape(B * rc * N, T, -1)
        zz = Zc[None, :, None, :].expand(B, rc, N, Z.shape[1]).reshape(B * rc * N, -1)
        sl = torch.arange(N, device=Z.device).repeat(B * rc)
        lg, _ = decoder.seq(ce, Ce, zz, sl)
        ll = _ll(lg, Ce, eps).reshape(B, rc, N, T) * hs[:, None]
        per[:, :, r0:r0 + rc] = ll.sum(2).permute(0, 2, 1)
    L[:, 1:] = per.cumsum(1)
    return L


class RecLocalChannel:
    """Step-wise channel for execution: state S [B, R, N, Hd] per row and slot, advanced at every transition."""

    def __init__(self, geom, decoder, eps):
        self.geom, self.decoder, self.eps = geom, decoder, float(eps)
        self.N, self.Hd = geom.N, decoder.Hd

    def zero(self, B, R, device):
        return torch.zeros(B, R, self.N, self.Hd, device=device)

    @torch.no_grad()
    def advance(self, ev, Z, S):
        """ev = (ctx [B, N, ctx], C [B, N, A], has [B, N]) -> (ll [B, R], S')."""
        ctx, C, has = ev
        B, R, N = S.shape[0], Z.shape[0], self.N
        if R == 0:
            return torch.zeros(B, 0, device=Z.device), S
        ce = ctx[:, None].expand(B, R, N, ctx.shape[-1]).reshape(B * R * N, -1)
        Ce = C[:, None].expand(B, R, N, C.shape[-1]).reshape(B * R * N, -1)
        zz = Z[None, :, None, :].expand(B, R, N, Z.shape[1]).reshape(B * R * N, -1)
        sl = torch.arange(N, device=Z.device).repeat(B * R)
        s = S.reshape(B * R * N, -1)
        ll = _ll(self.decoder.step_logits(s, ce, zz, sl), Ce, self.eps).reshape(B, R, N)
        ll = (ll * has[:, None, :].float()).sum(-1)
        return ll, self.decoder.step_state(s, ce, Ce, zz, sl).reshape(B, R, N, -1)

    @torch.no_grad()
    def step(self, obs0, obs1, Z, S):
        ctx, C, has, _ = masked_inputs(self.geom, obs0, obs1)
        ev = (ctx.to(Z.device), C.to(Z.device), has.to(Z.device))
        ll, S = self.advance(ev, Z, S)
        return ll, S, ev

    @torch.no_grad()
    def replay(self, hist, Z, B):
        S = self.zero(B, Z.shape[0], Z.device)
        L = torch.zeros(B, Z.shape[0], device=Z.device)
        for ev in hist:
            ll, S = self.advance(ev, Z, S)
            L = L + ll
        return L, S


def rec_channel_macs(decoder, n_rows, n_slots):
    """Multiply-adds per execution step: every row and slot steps the decoder's head and GRU."""
    lin = [m for m in decoder.head.net if isinstance(m, nn.Linear)]
    head = sum(m.in_features * m.out_features for m in lin)
    g = decoder.gru
    gru = 3 * (g.input_size * g.hidden_size + g.hidden_size * g.hidden_size)
    return int(n_rows) * int(n_slots) * (head + gru)
