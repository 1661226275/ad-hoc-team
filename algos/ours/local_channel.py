"""Local channel of the team decoder (design doc 2, revised 2026-12-01: sections 2.3, 3.5, 6.9).

The same team latent explains both observations:
  global channel  pi_theta(a | kappa_full(x), zeta_c, n),  kappa_full = [phi_n(x); 1 1 1 1]
  local channel   pi_theta(a | kappa_n(o_t), zeta_c, n):   teammate n's context as the ad hoc agent sees it
Everything in this module is computed from the ad hoc agent's local observations only (Pursuit layout of
env/pursuit/local_obs.py: own absolute position, per teammate [visible, dx, dy], prey [visible, dx, dy]), so
training (stored observation sequences) and execution (the observation stream) use the same computation.

Context kappa (2 N + 2 coordinates first, then N + 1 visibility flags; 12 numbers for N = 3):
  the other N predators (the ad hoc agent, always visible, and the other teammates) and the prey, relative to
  teammate n with the FastSim convention (signed shortest torus displacement, exact ties -> 0). Visible
  predators are sorted by L1 distance, stable in index order (ad hoc agent, then the other teammates), as
  FastSim.rel_agent sorts them; invisible predators are zero-padded after them; the prey comes last (zeros
  when invisible). With everything visible kappa == [phi_n(x); 1 ... 1] (tests/test_local_channel.py).

Events: one per teammate n visible at t, with the consistent action set C(e) over (RIGHT, LEFT, DOWN, UP):
  visible at t+1, moved d != 0   -> {d}                                                          (kind 1)
  visible at t+1, did not move   -> blockable directions: the target cell is occupied at t or at t+1
                                    by a visible entity (the ad hoc agent and the prey included), or it is
                                    not observable at t or at t+1                               (kind 2)
  not visible at t+1             -> moves whose result lies outside the view at t+1, plus the blockable
                                    directions when staying put is also outside the view at t+1  (kind 3)
Both instants are checked because Pursuit resolves moves in a random order: the blocker may have been in the
target cell at t, or may have moved in just before the teammate's turn (seen only at t+1).
Likelihood of an event under anchor c: sum_{a in C(e)} pi~_theta(a | kappa, zeta_c, n), pi~ = (1-eps) pi + eps/A:
no blocking model (the blocking probability cancels in the posterior when it is the same for the candidates and
does not depend on the team), ambiguity summed over (never a random pick), "left the view" a consistent set (not
an output class of the decoder); when in doubt a direction is included (design doc 2, section 6.9).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))            # RIGHT, LEFT, DOWN, UP (agent actions 0..3)
KIND_MOVE, KIND_STAY, KIND_LEFT = 1, 2, 3


class LocalGeometry:
    """Events and contexts from consecutive local observations (Pursuit, torus, square view of radius r)."""

    def __init__(self, world_size, view_radius, num_teammates, device="cpu"):
        self.w, self.h = int(world_size[0]), int(world_size[1])
        self.r = int(view_radius)
        self.N = int(num_teammates)
        self.device = torch.device(device)
        self.moves = torch.tensor(MOVES, dtype=torch.long, device=self.device)        # [4, 2]
        self.ctx_dim = 2 * self.N + 2 + self.N + 1
        self.num_flags = self.N + 1

    def to(self, device):
        return LocalGeometry((self.w, self.h), self.r, self.N, device)

    # ------------------------------------------------------------------ conventions
    @staticmethod
    def _obs_wrap1(d, size):
        """local_obs._wrapped_delta: d % size, minus size when > size // 2."""
        m = torch.remainder(d, size)
        return torch.where(m > size // 2, m - size, m)

    @staticmethod
    def _fs_wrap1(d, size):
        """FastSim delta: forward if shorter, -backward if shorter, 0 on exact ties."""
        fwd = torch.remainder(d, size)
        bwd = torch.remainder(-d, size)
        return torch.where(fwd < bwd, fwd, torch.where(bwd < fwd, -bwd, torch.zeros_like(fwd)))

    def owrap(self, v):
        return torch.stack([self._obs_wrap1(v[..., 0], self.w), self._obs_wrap1(v[..., 1], self.h)], -1)

    def fwrap(self, v):
        return torch.stack([self._fs_wrap1(v[..., 0], self.w), self._fs_wrap1(v[..., 1], self.h)], -1)

    def inside(self, v):
        """v relative to the ad hoc agent (local_obs convention) -> inside the view."""
        return (v[..., 0].abs() <= self.r) & (v[..., 1].abs() <= self.r)

    # ---------------------------------------------------------------------- decode
    def decode(self, obs):
        """obs [..., 2 + 3 (N + 1)] -> own position [..., 2] long, visible [..., N + 1] bool, relative position
        [..., N + 1, 2] long (teammates 1..N, then the prey; relative to the ad hoc agent, zero if invisible)."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        own = torch.stack([torch.round(obs[..., 0] * (self.w - 1)), torch.round(obs[..., 1] * (self.h - 1))], -1).long()
        ent = obs[..., 2:2 + 3 * (self.N + 1)].reshape(*obs.shape[:-1], self.N + 1, 3)
        vis = ent[..., 0] > 0.5
        rel = torch.round(ent[..., 1:] * self.r).long() * vis[..., None].long()
        return own, vis, rel

    def _entities(self, vis, rel):
        """Positions relative to the ad hoc agent: index 0 the ad hoc agent (0, 0), 1..N the teammates, N + 1
        the prey; with visibility flags (the ad hoc agent always visible)."""
        lead = vis.shape[:-1]
        pos = torch.cat([torch.zeros(*lead, 1, 2, dtype=torch.long, device=rel.device), rel], -2)
        pv = torch.cat([torch.ones(*lead, 1, dtype=torch.bool, device=vis.device), vis], -1)
        return pos, pv

    # --------------------------------------------------------------------- context
    def contexts(self, vis, rel):
        """-> kappa [..., N, ctx_dim] float for every teammate slot (meaningful where vis[..., n])."""
        N = self.N
        lead = vis.shape[:-1]
        pos, pv = self._entities(vis, rel)
        out = []
        for n in range(1, N + 1):
            others = [i for i in range(N + 1) if i != n]              # predators: ad hoc agent, other teammates
            d = self.fwrap(pos[..., others, :] - pos[..., n:n + 1, :])                     # [..., N, 2]
            v = pv[..., others]                                                           # [..., N]
            key = torch.where(v, d.abs().sum(-1), torch.full_like(d[..., 0], 1 << 20))
            order = torch.sort(key, dim=-1, stable=True).indices
            d = torch.gather(d, -2, order[..., None].expand(*order.shape, 2))
            v = torch.gather(v, -1, order)
            d = d * v[..., None].long()
            pd = self.fwrap(pos[..., N + 1, :] - pos[..., n, :]) * pv[..., N + 1, None].long()
            coords = torch.cat([d.reshape(*lead, 2 * N), pd], -1).float()
            flags = torch.cat([v, pv[..., N + 1:N + 2]], -1).float()
            out.append(torch.cat([coords, flags], -1))
        return torch.stack(out, -2)

    def full_context(self, phi):
        """kappa of the global channel: [phi; 1 ... 1]."""
        return torch.cat([phi, torch.ones(*phi.shape[:-1], self.num_flags, dtype=phi.dtype, device=phi.device)], -1)

    # ---------------------------------------------------------------------- events
    def events(self, obs0, obs1):
        """Consecutive observations [..., D] -> (has [..., N] bool, cand [..., N, 4] bool, kappa [..., N, ctx]
        float, kind [..., N] long): one event per teammate visible in obs0 (module docstring)."""
        own0, vis0, rel0 = self.decode(obs0)
        own1, vis1, rel1 = self.decode(obs1)
        N = self.N
        disp = self.owrap(own1 - own0)                                          # own displacement [..., 2]
        kappa = self.contexts(vis0, rel0)
        pos0, pv0 = self._entities(vis0, rel0)                                  # [..., N + 2, 2], [..., N + 2]
        pos1, pv1 = self._entities(vis1, rel1)
        mv = self.moves
        cands, kinds = [], []
        for n in range(N):
            p0 = rel0[..., n, :]
            X0 = self.owrap(p0[..., None, :] + mv)                              # target cells, frame t [..., 4, 2]
            X1 = self.owrap(X0 - disp[..., None, :])                            # the same cells, frame t+1
            occ0 = ((X0[..., :, None, :] == pos0[..., None, :, :]).all(-1) & pv0[..., None, :]).any(-1)
            occ1 = ((X1[..., :, None, :] == pos1[..., None, :, :]).all(-1) & pv1[..., None, :]).any(-1)
            blockable = occ0 | occ1 | ~self.inside(X0) | ~self.inside(X1)        # [..., 4]
            v1 = vis1[..., n]
            d = self.owrap(rel1[..., n, :] - p0 + disp)                          # teammate displacement
            moved = (d != 0).any(-1)
            match = (d[..., None, :] == mv).all(-1)                              # [..., 4]
            stay_out = ~self.inside(self.owrap(p0 - disp))
            left = ~self.inside(X1) | (blockable & stay_out[..., None])
            c = torch.where((v1 & moved)[..., None], match, torch.where(v1[..., None], blockable, left))
            k = torch.where(v1 & moved, torch.full_like(d[..., 0], KIND_MOVE),
                            torch.where(v1, torch.full_like(d[..., 0], KIND_STAY), torch.full_like(d[..., 0], KIND_LEFT)))
            cands.append(c)
            kinds.append(k)
        cand = torch.stack(cands, -2)
        kind = torch.stack(kinds, -1)
        has = vis0[..., :N] & cand.any(-1)
        kind = torch.where(has, kind, torch.zeros_like(kind))
        return has, cand, kappa, kind


# --------------------------------------------------------------------------- likelihoods

def event_loglik(decoder, kappa, slot, cand, Z, eps, chunk_rows=1 << 18):
    """kappa [E, ctx], slot [E] long (0-based), cand [E, A] bool, Z [C, D] -> [E, C]:
    log sum_{a in C(e)} pi~_theta(a | kappa_e, zeta_c, slot_e). The decoder's first layer is split so that the
    zeta part is computed once per anchor (as at execution, design doc 2, section 5)."""
    E, C = kappa.shape[0], Z.shape[0]
    if E == 0 or C == 0:
        return torch.zeros(E, C, device=Z.device)
    lin = [m for m in decoder.net.net if isinstance(m, nn.Linear)]
    W0, b0 = lin[0].weight, lin[0].bias
    Fc, D = decoder.ctx_input_dim, Z.shape[1]
    a_part = decoder.scale_ctx(kappa) @ W0[:, :Fc].t() + F.one_hot(slot, decoder.N).float() @ W0[:, Fc + D:].t() + b0
    z_part = Z @ W0[:, Fc:Fc + D].t()
    candf = cand.float()
    out = []
    step = max(1, int(chunk_rows) // max(C, 1))
    for s in range(0, E, step):
        h = torch.relu(a_part[s:s + step, None, :] + z_part[None])
        for k, m in enumerate(lin[1:]):
            h = m(h)
            if k < len(lin) - 2:
                h = torch.relu(h)
        p = torch.softmax(h, -1)
        p = (1.0 - eps) * p + eps / p.shape[-1]
        out.append(torch.log((p * candf[s:s + step, None, :]).sum(-1)))
    return torch.cat(out)


@torch.no_grad()
def sequence_L(geom, decoder, obs, steps, Z, eps):
    """obs [B, T+1, D] (padded), steps [B] valid transitions -> L [B, T+1, C], L[:, t] = sum of the event
    log-likelihoods of the transitions tau < t (what the ad hoc agent has seen when it acts at t)."""
    B, T1 = obs.shape[0], obs.shape[1]
    C = Z.shape[0]
    L = torch.zeros(B, T1, C, device=Z.device)
    if T1 < 2 or C == 0:
        return L
    has, cand, kappa, _ = geom.events(obs[:, :-1], obs[:, 1:])
    valid = has & (torch.arange(T1 - 1, device=has.device)[None, :] < steps.to(has.device)[:, None])[..., None]
    idx = valid.nonzero()
    if len(idx) == 0:
        return L
    ll = event_loglik(decoder, kappa[idx[:, 0], idx[:, 1], idx[:, 2]], idx[:, 2], cand[idx[:, 0], idx[:, 1], idx[:, 2]],
                      Z, eps)
    per = torch.zeros(B, T1 - 1, C, device=Z.device)
    per.index_put_((idx[:, 0].to(Z.device), idx[:, 1].to(Z.device)), ll, accumulate=True)
    L[:, 1:] = per.cumsum(1)
    return L


class LocalChannel:
    """What a local actor needs for the channel: geometry, the (frozen) team decoder, the smoothing eps."""

    def __init__(self, geom, decoder, eps):
        self.geom, self.decoder, self.eps = geom, decoder, float(eps)

    def step_loglik(self, obs0, obs1, Z):
        """Observations [B, D] at t-1 and t -> (per-row sum of the event log-likelihoods [B, C], events)."""
        has, cand, kappa, kind = self.geom.events(obs0, obs1)
        return self.rows_loglik(has, cand, kappa, Z), (has, cand, kappa)

    def rows_loglik(self, has, cand, kappa, Z):
        B = has.shape[0]
        out = torch.zeros(B, Z.shape[0], device=Z.device)
        idx = has.nonzero()
        if len(idx) and Z.shape[0]:
            ll = event_loglik(self.decoder, kappa[idx[:, 0], idx[:, 1]], idx[:, 1], cand[idx[:, 0], idx[:, 1]], Z,
                              self.eps)
            out.index_add_(0, idx[:, 0].to(Z.device), ll)
        return out


def channel_macs(decoder, n_anchors, n_events):
    """Multiply-adds of the local channel per execution step (matrix products only): per event the context part
    of the first layer, then per anchor the rest of the decoder (the zeta part is fixed per anchor table)."""
    lin = [m for m in decoder.net.net if isinstance(m, nn.Linear)]
    first_ctx = (decoder.ctx_input_dim + decoder.N) * lin[0].out_features
    rest = sum(m.in_features * m.out_features for m in lin[1:])
    return int(n_events) * (first_ctx + int(n_anchors) * rest)
