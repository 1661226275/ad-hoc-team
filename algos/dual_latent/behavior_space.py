"""Part 1: Dual Auto-Decoder Behavior Space Z (Section 5 & Section 8.6 of theory doc v0.2).

Components:
  - GlobalBehaviorDecoder (D_G): per-teammate recurrent GRU policy decoder with
    s_t BEFORE step t (s_0 = 0), logits_t = head(s_t, tm_feats_t, z, slot),
    s_{t+1} = GRU(s_t, [tm_feats_t, a_{j,t}, z, slot]).
  - NumpyRecGlobalDecoder / ZetaGlobalDecoder / DualLatentTeamSim: fast picklable
    CPU copies plugged directly into RecUCTPlanner as both team model and s^G tracker.
  - LocalBehaviorDecoder (D_L): factored teammate policy decoder conditioned on h_id and z.
  - RecTeamDecoder / RecLocalChannel integration for visible-teammate event likelihood L_k(h_t).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.dual_latent.env_ensemble import teammate_features_np
from algos.ours.recurrent_models import NumpyGRU, RecTeamDecoder
from core import flops as _flops
from core.nets import MLP, NumpyMLP, np_softmax


class GlobalBehaviorDecoder(nn.Module):
    """Recurrent D_G(a_{-i, t} | s^G_{-i, t}, tm_feats_t, z): per-teammate GRU across slots j = 0..N-1.

    Timing convention matches RecPolicyNet/RecTeamDecoder:
      s_t is the state BEFORE step t (s_0 = 0);
      logits_t = head([s_t, tm_feats_t, z, onehot(j)]);
      s_{t+1} = GRU(s_t, fc_in([tm_feats_t, onehot(a_{j,t}), z, onehot(j)])).
    """

    def __init__(self, tm_feat_dim, z_dim, num_teammates, num_actions, gru_hidden=64):
        super().__init__()
        self.tm_feat_dim = int(tm_feat_dim)
        self.z_dim = int(z_dim)
        self.N = int(num_teammates)
        self.A = int(num_actions)
        self.gru_hidden = int(gru_hidden)

        in_dim = self.tm_feat_dim + self.A + self.z_dim + self.N
        self.fc_in = nn.Linear(in_dim, self.gru_hidden)
        self.gru = nn.GRU(self.gru_hidden, self.gru_hidden, batch_first=True)
        head_in = self.gru_hidden + self.tm_feat_dim + self.z_dim + self.N
        self.head = MLP([head_in, self.gru_hidden, self.A])
        self.register_buffer("slot_eye", torch.eye(self.N, dtype=torch.float32))

    def zero_state(self, batch_size, device=None):
        dev = self.slot_eye.device if device is None else device
        return torch.zeros(int(batch_size), self.N, self.gru_hidden, dtype=torch.float32, device=dev)

    def _expand_z_oh(self, z, lead_shape):
        # Returns (z_exp, oh_exp) matching (*lead_shape, N, .)
        oh = self.slot_eye
        for _ in lead_shape:
            oh = oh.unsqueeze(0)
        oh_exp = oh.expand(*lead_shape, self.N, self.N)
        if z.dim() == len(lead_shape) + 1:
            z_exp = z.unsqueeze(-2).expand(*lead_shape, self.N, self.z_dim)
        elif z.dim() == len(lead_shape) + 2:
            z_exp = z
        elif len(lead_shape) == 2 and z.dim() == 2:
            z_exp = z[:, None, None, :].expand(*lead_shape, self.N, self.z_dim)
        else:
            z_exp = z.reshape(lead_shape[0], *([1] * (len(lead_shape) - 1)), 1, self.z_dim).expand(
                *lead_shape, self.N, self.z_dim
            )
        return z_exp, oh_exp

    def forward_seq(self, tm_feats, mates_oh, z, h0=None):
        """tm_feats [B, T, N, tm_feat_dim], mates_oh [B, T, N, A], z [B, z_dim]
        -> (logits [B, T, N, A], states [B, T + 1, N, H_dg], h_last [B, N, H_dg]).
        `states[:, t]` is the state BEFORE step t (`states[:, 0] = h0 or 0`)."""
        B, T, N, _ = tm_feats.shape
        z_exp, oh_exp = self._expand_z_oh(z, (B, T))
        inp = torch.cat([tm_feats, mates_oh, z_exp, oh_exp], dim=-1)
        inp_bn = inp.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        x = F.relu(self.fc_in(inp_bn))
        if h0 is not None:
            h_init = h0.reshape(1, B * N, self.gru_hidden).contiguous()
            s0 = h0.reshape(B, 1, N, self.gru_hidden)
        else:
            h_init = None
            s0 = torch.zeros(B, 1, N, self.gru_hidden, dtype=tm_feats.dtype, device=tm_feats.device)
        out, h_n = self.gru(x, h_init)  # [B * N, T, H], [1, B * N, H]
        out_seq = out.reshape(B, N, T, self.gru_hidden).permute(0, 2, 1, 3).contiguous()
        states = torch.cat([s0, out_seq], dim=1)  # [B, T + 1, N, H]
        head_in = torch.cat([states[:, :-1], tm_feats, z_exp, oh_exp], dim=-1)
        logits = self.head(head_in)
        h_last = h_n[0].reshape(B, N, self.gru_hidden)
        return logits, states, h_last

    def logits_step(self, tm_feats_t, s_t, z):
        """tm_feats_t [B, N, tm_feat_dim], s_t [B, N, H_dg] (or None), z [B, z_dim] -> logits [B, N, A]."""
        B = tm_feats_t.shape[0]
        if s_t is None:
            s_t = self.zero_state(B, device=tm_feats_t.device)
        z_exp, oh_exp = self._expand_z_oh(z, (B,))
        return self.head(torch.cat([s_t, tm_feats_t, z_exp, oh_exp], dim=-1))

    def advance_step(self, tm_feats_t, mates_oh_t, z, s_t=None):
        """tm_feats_t [B, N, tm_feat_dim], mates_oh_t [B, N, A], z [B, z_dim], s_t [B, N, H_dg]
        -> s_next [B, N, H_dg]."""
        B, N, _ = tm_feats_t.shape
        if s_t is None:
            s_t = self.zero_state(B, device=tm_feats_t.device)
        z_exp, oh_exp = self._expand_z_oh(z, (B,))
        inp = torch.cat([tm_feats_t, mates_oh_t, z_exp, oh_exp], dim=-1).reshape(B * N, 1, -1)
        x = F.relu(self.fc_in(inp))
        h_in = s_t.reshape(1, B * N, self.gru_hidden).contiguous()
        _, h_n = self.gru(x, h_in)
        return h_n[0].reshape(B, N, self.gru_hidden)

    @torch.no_grad()
    def sample_from_state(self, tm_feats_t, s_t, z, u=None, generator=None):
        """Sample teammate actions BEFORE advancing state -> (actions [B, N], probs [B, N, A])."""
        logits = self.logits_step(tm_feats_t, s_t, z)
        p = torch.softmax(logits, dim=-1)
        cum = torch.cumsum(p, dim=-1)
        if u is None:
            u = torch.rand(p.shape[:-1], device=p.device, generator=generator)
        actions = (cum < u[..., None]).sum(-1).clamp(max=self.A - 1)
        return actions, p

    def numpy(self):
        return NumpyRecGlobalDecoder(self)


class NumpyRecGlobalDecoder:
    """Frozen picklable numpy copy of GlobalBehaviorDecoder; `.at(zeta)` returns a ZetaGlobalDecoder."""

    def __init__(self, dec):
        self.tm_feat_dim = dec.tm_feat_dim
        self.z_dim = dec.z_dim
        self.N = dec.N
        self.A = dec.A
        self.Hd = dec.gru_hidden

        W_fc = dec.fc_in.weight.detach().cpu().numpy().T.astype(np.float64).copy()
        self.b_fc = dec.fc_in.bias.detach().cpu().numpy().astype(np.float64).copy()
        f, a, d = self.tm_feat_dim, self.A, self.z_dim
        self.Wi_tm = W_fc[:f]
        self.Wi_a = W_fc[f:f + a]
        self.Wi_z = W_fc[f + a:f + a + d]
        self.Wi_n = W_fc[f + a + d:]

        self.gru = NumpyGRU(dec.gru)
        self.head = NumpyMLP.from_torch(dec.head)
        W0, b0 = self.head.weights[0]
        h = self.Hd
        self.W0_s = W0[:h]
        self.W0_tm = W0[h:h + f]
        self.W0_z = W0[h + f:h + f + d]
        self.W0_n = W0[h + f + d:]
        self.b0 = b0
        self.head_rest = self.head.weights[1:]

    def at(self, zeta):
        return ZetaGlobalDecoder(self, np.asarray(zeta, dtype=np.float64))


class ZetaGlobalDecoder:
    """GlobalBehaviorDecoder specialized at a fixed behavior code `zeta`, all N slots in parallel."""

    def __init__(self, nd, zeta):
        self.nd = nd
        self.N = nd.N
        self.A = nd.A
        self.Hd = nd.Hd
        self.zeta = np.asarray(zeta, dtype=np.float64)
        eye = np.eye(nd.N, dtype=np.float64)
        self.in_bias = self.zeta @ nd.Wi_z + eye @ nd.Wi_n + nd.b_fc
        self.h0 = self.zeta @ nd.W0_z + eye @ nd.W0_n + nd.b0
        self.rest = nd.head_rest

    def zero(self):
        return np.zeros((self.N, self.Hd), dtype=np.float64)

    def logits(self, s, tm_feats):
        """s [N, Hd], tm_feats [N, F] -> logits [N, A]."""
        nd = self.nd
        if _flops.ENABLED:
            _flops.add(2 * (nd.W0_s.size + nd.W0_tm.size + sum(W.size for W, _ in self.rest)) * self.N)
        h = s @ nd.W0_s + np.asarray(tm_feats, dtype=np.float64) @ nd.W0_tm + self.h0
        for W, b in self.rest:
            np.maximum(h, 0.0, out=h)
            h = h @ W + b
        return h

    def probs(self, s, tm_feats):
        return np_softmax(self.logits(s, tm_feats))

    def advance(self, s, tm_feats, mates):
        """s [N, Hd], tm_feats [N, F], mates [N] -> next_s [N, Hd]."""
        nd = self.nd
        if _flops.ENABLED:
            _flops.add(2 * (nd.Wi_tm.size + nd.Wi_a.size) * self.N)
        oh = np.zeros((self.N, self.A), dtype=np.float64)
        oh[np.arange(self.N), np.asarray(mates, dtype=np.int64)] = 1.0
        x = np.maximum(np.asarray(tm_feats, dtype=np.float64) @ nd.Wi_tm + oh @ nd.Wi_a + self.in_bias, 0.0)
        return nd.gru(x, s)


class DualLatentTeamSim:
    """Adapter wrapping ZetaGlobalDecoder for RecUCTPlanner as BOTH `team` and `tracker`."""

    def __init__(self, zdec, fs, world_size, view_radius, feat_scale, env_name="pursuit"):
        self.zdec = zdec
        self.fs = fs
        self.w, self.h = int(world_size[0]), int(world_size[1])
        self.r = int(view_radius)
        self.N = zdec.N
        self.num_actions = zdec.A
        self.feat_scale = float(feat_scale)
        self.env_name = env_name
        self._tm_cache = {}

    def _tm_feats(self, key):
        if not isinstance(key, tuple):
            key = tuple(int(v) for v in key)
        out = self._tm_cache.get(key)
        if out is None:
            if self.env_name == "pursuit":
                out = teammate_features_np(self.fs, key, self.w, self.h, self.r, self.N, self.feat_scale)
            else:
                out = np.asarray(
                    [self.fs.teammate_features(key, n + 1) for n in range(self.N)], dtype=np.float64
                ) * self.feat_scale
            if len(self._tm_cache) > 200_000:
                self._tm_cache.clear()
            self._tm_cache[key] = out
        return out

    def zero(self):
        return self.zdec.zero()

    def probs(self, key, state):
        return self.zdec.probs(state, self._tm_feats(key))

    def advance(self, key, state, mates):
        return self.zdec.advance(state, self._tm_feats(key), mates)


class LocalBehaviorDecoder(nn.Module):
    """D_L(a_{-i} | h_id, z): factored across teammates j = 0..N-1."""

    def __init__(self, id_hidden, z_dim, num_teammates, num_actions, hidden=(64, 64), obs_dim=0):
        super().__init__()
        self.id_hidden = int(id_hidden)
        self.z_dim = int(z_dim)
        self.N = int(num_teammates)
        self.A = int(num_actions)
        self.obs_dim = int(obs_dim)
        self.net = MLP([self.id_hidden + self.z_dim, *hidden, self.N * self.A])
        self.obs_net = (
            MLP([self.id_hidden + self.z_dim, *hidden, self.N * self.obs_dim])
            if self.obs_dim > 0
            else None
        )

    def forward(self, h_id, z):
        """h_id [..., id_hidden], z [..., z_dim] -> logits [..., N, A]."""
        lead = h_id.shape[:-1]
        x = torch.cat([h_id, z], dim=-1).reshape(-1, self.id_hidden + self.z_dim)
        out = self.net(x)
        return out.reshape(*lead, self.N, self.A)

    def predict_obs(self, h_id, z):
        """h_id [..., id_hidden], z [..., z_dim] -> predicted local obs [..., N, obs_dim]."""
        if self.obs_net is None:
            raise ValueError("LocalBehaviorDecoder.obs_net is not initialized (obs_dim=0)")
        lead = h_id.shape[:-1]
        x = torch.cat([h_id, z], dim=-1).reshape(-1, self.id_hidden + self.z_dim)
        out = self.obs_net(x)
        return out.reshape(*lead, self.N, self.obs_dim)


def teammates_local_obs_from_keys(keys, world_size, view_radius, num_teammates):
    """Vectorized Pursuit local observations o_{-i,t} [..., N, 2 + 3*(N+1)] from flat state keys."""
    w, h = int(world_size[0]), int(world_size[1])
    r = int(view_radius)
    n = int(num_teammates)
    n_entities = n + 2
    k = torch.round(keys).long()
    lead = k.shape[:-1]
    k_xy = k.reshape(*lead, n_entities, 2)
    ex = k_xy[..., 0]
    ey = k_xy[..., 1]
    obs_per_mate = []
    for agent_id in range(1, n + 1):
        ax = ex[..., agent_id]
        ay = ey[..., agent_id]
        feats = [ax.float() / float(max(1, w - 1)), ay.float() / float(max(1, h - 1))]
        for e in range(n_entities):
            if e == agent_id:
                continue
            dx = (ex[..., e] - ax) % w
            dx = torch.where(dx > w // 2, dx - w, dx)
            dy = (ey[..., e] - ay) % h
            dy = torch.where(dy > h // 2, dy - h, dy)
            vis = ((dx.abs() <= r) & (dy.abs() <= r)).float()
            scale = float(max(1, r))
            feats.extend([vis, vis * dx.float() / scale, vis * dy.float() / scale])
        obs_per_mate.append(torch.stack(feats, dim=-1))
    return torch.stack(obs_per_mate, dim=-2)


class BehaviorSpace(nn.Module):
    """Shared behavior codebook Z_real + recurrent global decoder D_G + local decoder D_L + local event decoder."""

    def __init__(self, num_real_teams, tm_feat_dim, id_hidden, z_dim, num_teammates,
                 num_actions, dg_gru_hidden=64, dl_hidden=(64, 64),
                 use_local_channel=False, local_ch_gru_hidden=32, phi_dim=8, feat_scale=0.25,
                 dl_obs_dim=0):
        super().__init__()
        self.K_r = int(num_real_teams)
        self.z_dim = int(z_dim)
        self.N = int(num_teammates)
        self.A = int(num_actions)
        self.Z_real = nn.Parameter(torch.randn(self.K_r, self.z_dim) * 0.1)
        self.D_G = GlobalBehaviorDecoder(tm_feat_dim, self.z_dim, self.N, self.A, gru_hidden=dg_gru_hidden)
        self.D_L = LocalBehaviorDecoder(
            id_hidden, self.z_dim, self.N, self.A, dl_hidden, obs_dim=dl_obs_dim,
        )
        self.use_local_channel = bool(use_local_channel)
        self.D_loc_ev = (
            RecTeamDecoder(
                latent_dim=self.z_dim,
                num_slots=self.N,
                hidden=(64, 64),
                gru_hidden=int(local_ch_gru_hidden),
                feat_scale=float(feat_scale),
                feature_dim=int(phi_dim),
                num_actions=self.A,
            )
            if self.use_local_channel
            else None
        )

    def prior_sigma(self):
        """Empirical RMS scale of Z_real, clamped to [0.1, 2.0]."""
        with torch.no_grad():
            rms = float(torch.sqrt((self.Z_real.detach() ** 2).mean()).item())
            return max(0.1, min(2.0, rms))

    def log_prior(self, z, sigma0=None):
        """Isotropic Gaussian log-density log p_0(z) for z [..., z_dim]."""
        s = self.prior_sigma() if sigma0 is None else float(sigma0)
        var = s * s
        sq = (z ** 2).sum(dim=-1)
        return -0.5 * sq / var - 0.5 * self.z_dim * math.log(2.0 * math.pi * var)

    def coupled_code(self, team_ids, beta=0.0):
        """Return Z_real[team_ids] with gradient wrt Z_real scaled by beta (Rule 7)."""
        z = self.Z_real[team_ids]
        b = float(beta)
        if b <= 0.0:
            return z.detach()
        if b >= 1.0:
            return z
        return b * z + (1.0 - b) * z.detach()

    def loss_dg_seq(self, tm_feats, mates, team_ids, mask, lambda_z=1e-3, anchor_z=None, anchor_weight=0.0,
                    z_override=None):
        """Sequence auto-decoder loss for recurrent D_G (timing: s_t before step t, mates_t fed to advance s_{t+1})."""
        B, T, _, _ = tm_feats.shape
        z = self.Z_real[team_ids] if z_override is None else z_override
        mates_oh = F.one_hot(mates, self.A).float()
        logits, _, _ = self.D_G.forward_seq(tm_feats, mates_oh, z)  # [B, T, N, A]
        ce = F.cross_entropy(logits.reshape(-1, self.A), mates.reshape(-1), reduction="none")
        ce = ce.reshape(B, T, self.N).sum(dim=-1)  # [B, T]
        denom = mask.sum().clamp_min(1.0)
        ce_mean = (ce * mask).sum() / denom
        reg = float(lambda_z) * (z ** 2).sum(dim=-1).mean()
        if anchor_z is not None and float(anchor_weight) > 0.0:
            reg = reg + float(anchor_weight) * ((self.Z_real - anchor_z.detach()) ** 2).sum(dim=-1).mean()
        with torch.no_grad():
            acc = (((logits.argmax(dim=-1) == mates).float().mean(dim=-1)) * mask).sum() / denom
        return ce_mean + reg, ce_mean.detach(), acc.detach()

    def loss_local_channel(self, phi_full, mates, mask_full, ctx_m, C_m, has_m, z_codes, lam_masked=1.0):
        """Train D_loc_ev on detached z_codes with BOTH full-context & masked local-context observations."""
        if self.D_loc_ev is None:
            dev = phi_full.device
            return torch.zeros((), device=dev), 0.0, 0.0
        B, T, N, _ = phi_full.shape
        dec = self.D_loc_ev
        z_sg = z_codes.detach()
        slot = torch.arange(N, device=phi_full.device).repeat(B)
        zz = z_sg[:, None, :].expand(B, N, self.z_dim).reshape(B * N, self.z_dim)

        # Full global context supervision
        ctx_f = dec.full_ctx(phi_full).permute(0, 2, 1, 3).reshape(B * N, T, -1)
        C_f = F.one_hot(mates, self.A).float().permute(0, 2, 1, 3).reshape(B * N, T, -1)
        lg_f, _ = dec.seq(ctx_f, C_f, zz, slot)
        mates_bn = mates.permute(0, 2, 1).reshape(-1)
        mask_bn = mask_full[:, None, :].expand(B, N, T).reshape(-1)
        ce_f_all = F.cross_entropy(lg_f.reshape(-1, self.A), mates_bn, reduction="none")
        loss_full = (ce_f_all * mask_bn).sum() / mask_bn.sum().clamp_min(1.0)

        # Masked local observation supervision (exact compatible-action partial log-likelihood + CE on unambiguous)
        ctx_bn = ctx_m.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        C_bn = C_m.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        lg_m, _ = dec.seq(ctx_bn, C_bn, zz, slot)
        has_bn = has_m.permute(0, 2, 1).reshape(-1).float()
        ce_m_all = F.cross_entropy(lg_m.reshape(-1, self.A), mates_bn, reduction="none")
        loss_masked = (ce_m_all * has_bn).sum() / has_bn.sum().clamp_min(1.0)

        total = loss_full + float(lam_masked) * loss_masked
        return total, float(loss_full.item()), float(loss_masked.item())

    def loss_dl(self, h_id, z_code, mates, mask, weights=None, mates_obs=None, obs_weight=0.0):
        """L_DL = E_{t}[-sum_j log D_L^(j)(a_{j,t} | h_t, z) + obs_weight * MSE(D_L^obs, o_{-i,t})]."""
        B, T, _ = h_id.shape
        z_exp = z_code[:, None, :].expand(B, T, self.z_dim)
        logits = self.D_L(h_id, z_exp)  # [B, T, N, A]
        ce = F.cross_entropy(logits.reshape(-1, self.A), mates.reshape(-1), reduction="none")
        ce = ce.reshape(B, T, self.N).sum(dim=-1)  # [B, T]
        w = mask if weights is None else (mask * weights)
        denom = w.sum().clamp_min(1.0)
        loss = (ce * w).sum() / denom
        if mates_obs is not None and float(obs_weight) > 0.0 and self.D_L.obs_net is not None:
            pred_obs = self.D_L.predict_obs(h_id, z_exp)  # [B, T, N, obs_dim]
            obs_mse = ((pred_obs - mates_obs) ** 2).mean(dim=-1).sum(dim=-1)  # [B, T]
            loss = loss + float(obs_weight) * ((obs_mse * w).sum() / denom)
        return loss


_PURSUIT_MOVE_TO_ACTION = {
    (1, 0): 0,
    (-1, 0): 1,
    (0, 1): 2,
    (0, -1): 3,
}


def _wrapped_delta_int(a, b, size):
    d = (b - a) % size
    if d > size // 2:
        d -= size
    return d


def extract_visible_actions(o_prev, o_cur, env_name, world_size, view_radius, num_teammates):
    """Extract unambiguous (teammate_idx, action) pairs from consecutive local observations ONLY."""
    if o_prev is None or o_cur is None or env_name != "pursuit":
        return []
    w, h = int(world_size[0]), int(world_size[1])
    r = int(view_radius)
    ax0 = int(round(float(o_prev[0]) * (w - 1)))
    ay0 = int(round(float(o_prev[1]) * (h - 1)))
    ax1 = int(round(float(o_cur[0]) * (w - 1)))
    ay1 = int(round(float(o_cur[1]) * (h - 1)))
    out = []
    for j in range(int(num_teammates)):
        base = 2 + 3 * j
        if o_prev[base] > 0.5 and o_cur[base] > 0.5:
            x0 = (ax0 + int(round(float(o_prev[base + 1]) * r))) % w
            y0 = (ay0 + int(round(float(o_prev[base + 2]) * r))) % h
            x1 = (ax1 + int(round(float(o_cur[base + 1]) * r))) % w
            y1 = (ay1 + int(round(float(o_cur[base + 2]) * r))) % h
            dx = _wrapped_delta_int(x0, x1, w)
            dy = _wrapped_delta_int(y0, y1, h)
            act = _PURSUIT_MOVE_TO_ACTION.get((dx, dy))
            if act is not None:
                out.append((j, act))
    return out
