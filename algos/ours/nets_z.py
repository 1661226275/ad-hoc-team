"""Local networks of the team-anchor design (design doc 2, revised 2026-11-26 evening; sections 3.1, 3.2, 5).

  AnchorPosterior  q_psi(c | h): GRU_q over [psi_q(o_t); onehot(a_{t-1})] -> u_t; every team anchor c is scored
                   g(u_t, zeta_c) = a(u_t) . b(zeta_c) + beta(zeta_c), p(c | h) = softmax_c g. The score is nonlinear
                   in zeta (MLP towers), so the posterior over compositions is joint (not a product over slots),
                   and new anchors need no new parameters.
  Q_L              algos.ours.nets.QLocal with the team latent as condition (hypernetwork head)
  LocalActorZ      execution: c^(m) ~ q_psi(. | h_t), z^(m) = zeta_{c^(m)} + sigma eps,
                   a_0 = argmax_a (1/M) sum_m Q_L(h_t, z^(m), a)   (zero_cond: ablation L0, condition 0, no q_psi)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.nets import MLP


class AnchorPosterior(nn.Module):
    """lam_init (local channel, design doc 2, revised 2026-12-01): the scores become lam * L_c + g_psi(u, zeta_c),
    L_c the local channel's log-likelihood of the teammate events seen so far (a fixed input, no gradient),
    lam = softplus(.) learned by the cross-entropy. None: g_psi only (design of 2026-11-26, no extra parameter)."""

    def __init__(self, obs_dim, num_actions, latent_dim, hidden=128, embed=64, lam_init=None):
        super().__init__()
        self.psi = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRU(hidden + num_actions, hidden, batch_first=True)
        self.a = MLP([hidden, embed, embed])
        self.b = MLP([latent_dim, embed, embed + 1])
        self.embed = embed
        if lam_init is not None:
            self.lam_raw = nn.Parameter(torch.tensor(float(np.log(np.expm1(float(lam_init))))))

    def lam(self):
        return F.softplus(self.lam_raw) if hasattr(self, "lam_raw") else None

    def forward(self, obs, prev_a, h0=None):
        """-> (u [B, T, H], h_T)."""
        x = torch.cat([F.relu(self.psi(obs)), prev_a], dim=-1)
        return self.gru(x, h0)

    def anchor_embed(self, Z):
        """Z [A, D] -> (Bm [A, E], beta [A]); computed once per anchor table."""
        e = self.b(Z)
        return e[:, :self.embed], e[:, self.embed]

    def logits(self, u, emb, bias=None):
        """bias: the local channel's L_c [..., A] (same leading shape as the scores) -> + lam * L_c."""
        Bm, beta = emb
        out = self.a(u) @ Bm.t() + beta
        if bias is not None:
            out = out + self.lam() * bias
        return out

    @torch.no_grad()
    def sample(self, u, emb, M, u_c=None, generator=None, bias=None):
        """u [R, H] -> anchor indices [R, M] drawn from softmax(logits); u_c [R, M] uniforms (optional, CRN)."""
        p = torch.softmax(self.logits(u, emb, bias), -1)
        if u_c is None:
            u_c = torch.rand(u.shape[0], M, device=u.device, generator=generator)
        cum = torch.cumsum(p, -1)
        return (cum[:, None, :] < u_c[..., None]).sum(-1).clamp(max=p.shape[-1] - 1)


def q_gru_seq(q_net, obs, prev_a, h0=None):
    """GRU outputs of a QLocal over a sequence: [B, T, H]."""
    x = torch.cat([F.relu(q_net.psi(obs)), prev_a], dim=-1)
    return q_net.gru(x, h0)


def q_head(q_net, u, c):
    """Q_L head on recurrent states u [..., H] with condition c [..., D] (same leading shape)."""
    if q_net.condition == "hyper":
        return q_net.head(u, c)
    return q_net.head(torch.cat([u, c], dim=-1))


def q_avg(q_net, u, z):
    """u [R, H], z [R, M, D] -> (1/M) sum_m Q_L(h, z^(m), .)  [R, A]."""
    R, M = z.shape[:2]
    q = q_head(q_net, u[:, None, :].expand(-1, M, -1).reshape(R * M, -1), z.reshape(R * M, -1))
    return q.reshape(R, M, -1).mean(1)


class LocalActorZ:
    """Step-wise execution of (q_psi, Q_L) over B parallel episodes (design doc 2, section 5). Needs the anchor
    table Z [A, D] (frozen with the parameters) and sigma; not the library models."""

    def __init__(self, q_post, q_net, Z, sigma, num_actions, device, M=16, zero_cond=False, generator=None,
                 channel=None):
        self.q_post, self.q_net = q_post, q_net
        self.A, self.device, self.M, self.zero_cond = num_actions, torch.device(device), int(M), bool(zero_cond)
        self.sigma = float(sigma)
        self.generator = generator
        # local channel (algos/ours/local_channel.py): L_c accumulated over the episode from the teammate events
        self.channel = channel if (channel is not None and not self.zero_cond) else None
        self.L, self.prev_obs, self.hist = None, None, []
        self.Zq = None          # q_cond_sched (2026-12-06): Q_L's condition table, row-aligned with Z (None: Z itself)
        self.set_table(Z, sigma)
        self.hq = self.hQ = None

    def set_table(self, Z, sigma):
        """New anchor table (and sigma); the recurrent states are kept. With the local channel, L_c is recomputed
        for the new table from the episode's events so far."""
        self.sigma = float(sigma)
        self.Z = torch.as_tensor(Z, dtype=torch.float32, device=self.device)
        self.Zq = None
        self.D = self.Z.shape[1]
        self.emb = None
        if not self.zero_cond and len(self.Z):
            with torch.no_grad():
                self.emb = self.q_post.anchor_embed(self.Z)
        if self.channel is not None and self.L is not None:
            with torch.no_grad():
                L = torch.zeros(self.L.shape[0], len(self.Z), device=self.device)
                for has, cand, kappa in self.hist:
                    L += self.channel.rows_loglik(has, cand, kappa, self.Z)
            self.L = L

    def reset(self, batch=1):
        self.hq = self.hQ = None
        self.prev = torch.zeros(batch, 1, self.A, device=self.device)
        if self.channel is not None:
            self.L = torch.zeros(batch, len(self.Z), device=self.device)
            self.prev_obs, self.hist = None, []

    def keep(self, idx):
        idx = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        if self.hq is not None:
            self.hq = self.hq[:, idx]
        self.hQ = self.hQ[:, idx]
        self.prev = self.prev[idx]
        if self.channel is not None:
            self.L = self.L[idx]
            if self.prev_obs is not None:
                self.prev_obs = self.prev_obs[idx]
            self.hist = [(h[idx], c[idx], k[idx]) for h, c, k in self.hist]

    @torch.no_grad()
    def _channel_step(self, o):
        """o [B, D]: add the log-likelihoods of the events between the previous and this observation."""
        if self.prev_obs is not None and len(self.Z):
            ll, ev = self.channel.step_loglik(self.prev_obs, o, self.Z)
            self.L = self.L + ll
            self.hist.append(ev)
        self.prev_obs = o

    @torch.no_grad()
    def q_values(self, obs, z_override=None):
        """obs [B, obs_dim] -> Q-bar [B, A] (tensor); advances both recurrent states.
        z_override [B, D]: condition from outside (diagnostic GL), no sampling."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(1)
        uQ, self.hQ = q_gru_seq(self.q_net, o, self.prev, self.hQ)
        uQ = uQ[:, 0]
        B = uQ.shape[0]
        if z_override is not None:
            return q_head(self.q_net, uQ, torch.as_tensor(z_override, dtype=torch.float32, device=self.device))
        if self.zero_cond or self.emb is None:
            return q_head(self.q_net, uQ, torch.zeros(B, self.D, device=self.device))
        bias = None
        if self.channel is not None:
            self._channel_step(o[:, 0])
            bias = self.L
        uq, self.hq = self.q_post(o, self.prev, self.hq)
        c = self.q_post.sample(uq[:, 0], self.emb, self.M, generator=self.generator, bias=bias)   # [B, M]
        Zq = self.Z if self.Zq is None else self.Zq
        z = Zq[c] + self.sigma * torch.randn(B, self.M, self.D, device=self.device, generator=self.generator)
        return q_avg(self.q_net, uQ, z)

    def set_actions(self, actions):
        a = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        self.prev = F.one_hot(a, self.A).float().unsqueeze(1)


def local_flops(q_post, q_net, M, n_anchors, obs_dim, num_actions, zero_cond=False, channel_macs=0):
    """FLOPs (2 x multiply-adds of the matrix products) of one execution step of LocalActorZ, from the module
    shapes: both GRUs, the query tower a(u), the scores of all anchors (their embeddings b(zeta) are fixed at
    execution and not counted per step) and M hypernetwork heads. Element-wise operations, sampling and the
    final mean / argmax are not counted."""
    def gru(in_dim, h):
        return 3 * (in_dim * h + h * h)

    def mlp(m):
        return sum(l.in_features * l.out_features for l in m.net if isinstance(l, nn.Linear))
    macs = 0
    HQ = q_net.psi.out_features
    macs += obs_dim * HQ + gru(HQ + num_actions, HQ)
    hd = q_net.head
    if q_net.condition == "hyper":
        per = hd.body[0].in_features * hd.body[0].out_features + hd.out.in_features * hd.out.out_features \
            + hd.in_dim * hd.hidden + hd.hidden * hd.out_dim
    else:
        per = mlp(hd)
    if zero_cond:
        return 2 * (macs + per)
    H = q_post.psi.out_features
    macs += obs_dim * H + gru(H + num_actions, H) + mlp(q_post.a) + n_anchors * q_post.embed
    macs += M * per
    macs += int(channel_macs)                 # local channel (local_channel.channel_macs), 0 when off
    return 2 * macs
