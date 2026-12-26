"""Module 1 main ablation: Context Encoding (`dual_latent.context_only = true`).

Removes behavior codes z_k, global behavior decoder D_G, local visible-event decoder D_loc_ev,
inference posterior s_net/w_t, and imagination entirely. Instead:
  1. ContextEncoder (GRU) reads (obs_t, prev_a_t) at every step and outputs context c_t.
  2. ResponseCritic Q_omega(s_t, a; c_t) reads global state only during training.
  3. 1-step env_model lookahead over ego's A actions uses REAL teammate actions from the
     recorded trajectory; the TD loss jointly trains BOTH Q_omega and ContextEncoder.
  4. At execution (strictly local), c_t is evaluated in Q_omega over fixed reference states
     sf_ref (stored during training, default N_ref=64) to produce a dynamic response code y(c_t),
     which conditions Q_L(h_c, y(c_t)) without ever touching the current global state.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.dual_latent.control import encode_q_seq
from algos.ours.nets_z import q_head
from core.agent_api import EvalActor


class ContextEncoder(nn.Module):
    """Per-step GRU context encoder: (obs_t, prev_a_t) -> c_t in R^{ctx_dim}."""

    def __init__(self, obs_dim, num_actions, hidden=64, ctx_dim=16):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.A = int(num_actions)
        self.hidden = int(hidden)
        self.ctx_dim = int(ctx_dim)
        self.fc_in = nn.Linear(self.obs_dim + self.A, self.hidden)
        self.gru = nn.GRU(self.hidden, self.hidden, batch_first=True)
        self.out = nn.Linear(self.hidden, self.ctx_dim)

    def forward_seq(self, obs, prev_a, h0=None):
        """obs [B, T, O], prev_a [B, T, A] -> (c_seq [B, T, ctx_dim], h_seq [B, T, H], h_n [1, B, H])."""
        x = F.relu(self.fc_in(torch.cat([obs, prev_a], dim=-1)))
        h_seq, h_n = self.gru(x, h0)
        return self.out(h_seq), h_seq, h_n

    def step(self, obs_t, prev_a_t, h_in=None):
        """obs_t [B, O], prev_a_t [B, A], h_in [1, B, H] or None -> (c_t [B, ctx_dim], h_out [1, B, H])."""
        x = F.relu(self.fc_in(torch.cat([obs_t, prev_a_t], dim=-1))).unsqueeze(1)
        h_seq, h_out = self.gru(x, h_in)
        return self.out(h_seq[:, 0]), h_out


class ContextResponseSpace:
    """SVD response basis over fixed reference global states sf_ref for Q_omega(s_ref, .; c_t)."""

    def __init__(self, ctx_dim, d_y, num_actions, device, svd_energy_thresh=0.98, use_target=True):
        self.ctx_dim = int(ctx_dim)
        self.d_y = int(d_y)
        self.A = int(num_actions)
        self.device = torch.device(device)
        self.svd_energy_thresh = float(svd_energy_thresh)
        self.use_target = bool(use_target)

        self.sf_ref = None
        self.V_d = None
        self.a_bar = None
        self.q_scale = 1.0
        self.d_eff = 0
        self.basis_frozen = False
        self.last_refit_step = 0
        self.svd_refits = 0
        self.last_svd_energy = 1.0
        self.last_rel_residual = 0.0
        self.last_y_disp_rel = 0.0
        self.last_y_disp_abs = 0.0
        self.last_sigma_y = 0.05

    @torch.no_grad()
    def _raw_advantage_profiles(self, Q_omega, C_codes, sf_ref=None, use_target=None):
        ref = self.sf_ref if sf_ref is None else sf_ref
        ut = self.use_target if use_target is None else bool(use_target)
        M = int(C_codes.shape[0])
        N_ref = int(ref.shape[0])
        sf_dim = int(ref.shape[1])
        sf_exp = ref[None, :, :].expand(M, N_ref, sf_dim).reshape(M * N_ref, sf_dim)
        c_exp = C_codes[:, None, :].expand(M, N_ref, self.ctx_dim).reshape(M * N_ref, self.ctx_dim)
        Q_omega.eval()
        q_val = (
            Q_omega.forward_target(sf_exp, None, c_exp)
            if ut
            else Q_omega(sf_exp, None, c_exp)
        ).reshape(M, N_ref, self.A)
        adv = q_val - q_val.mean(dim=-1, keepdim=True)
        return adv.reshape(M, N_ref * self.A) / math.sqrt(float(N_ref * self.A))

    @torch.no_grad()
    def fit_svd(self, Q_omega, C_codes, sf_ref=None, reset_scale=True, global_step=0):
        if sf_ref is not None:
            self.sf_ref = sf_ref.detach().to(self.device)
        if self.sf_ref is None or C_codes.shape[0] < 2:
            return None
        raw = self._raw_advantage_profiles(Q_omega, C_codes.detach(), self.sf_ref)
        if reset_scale:
            self.q_scale = max(float(raw.std().item() * math.sqrt(float(raw.shape[1]))), 1e-2)
        profiles = raw / self.q_scale
        a_bar = profiles.mean(dim=0)
        diffs = profiles - a_bar[None, :]
        M = diffs.shape[0]
        A_mat = diffs / math.sqrt(float(M))

        _, S, Vh = torch.linalg.svd(A_mat, full_matrices=False)
        energy = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
        cum = torch.cumsum(energy, dim=0)
        rank = int((cum < self.svd_energy_thresh).sum().item()) + 1
        d_eff = max(1, min(self.d_y, rank, Vh.shape[0]))
        V_eff = Vh[:d_eff].T  # [N_ref * A, d_eff]

        if self.V_d is not None and self.V_d.shape[0] == V_eff.shape[0] and self.d_eff > 0:
            d_common = min(d_eff, self.d_eff)
            M_al = self.V_d[:, :d_common].T @ V_eff[:, :d_common]
            U_p, _, Vh_p = torch.linalg.svd(M_al, full_matrices=False)
            Q_align = (U_p @ Vh_p).T
            if d_eff == d_common:
                V_eff = V_eff @ Q_align
            else:
                V_eff = V_eff.clone()
                V_eff[:, :d_common] = V_eff[:, :d_common] @ Q_align
                for c in range(d_common, d_eff):
                    v = V_eff[:, c]
                    v = v - V_eff[:, :c] @ (V_eff[:, :c].T @ v)
                    V_eff[:, c] = v / v.norm().clamp_min(1e-8)

        V_padded = torch.zeros((V_eff.shape[0], self.d_y), dtype=torch.float32, device=self.device)
        V_padded[:, :d_eff] = V_eff

        self.V_d = V_padded.detach()
        self.a_bar = a_bar.detach()
        self.d_eff = d_eff
        self.basis_frozen = True
        self.last_refit_step = int(global_step)
        self.svd_refits += 1

        Y = diffs @ self.V_d
        recon = Y @ self.V_d.T
        rel_res = (diffs - recon).norm(dim=-1) / diffs.norm(dim=-1).clamp_min(1e-6)
        self.last_svd_energy = float(cum[d_eff - 1].item())
        self.last_rel_residual = float(rel_res.max().item())
        self.last_sigma_y = self.sigma_y(Y)
        return Y

    @torch.no_grad()
    def refresh_basis(self, Q_omega, C_codes, ema_alpha=0.1, energy_loss_thresh=0.4,
                      cooldown=50000, global_step=0, periodic_refit=True,
                      refit_every=50000, recenter_a_bar=True):
        if self.sf_ref is None or self.V_d is None or C_codes.shape[0] < 2:
            return False
        raw = self._raw_advantage_profiles(Q_omega, C_codes.detach(), self.sf_ref)
        profiles = raw / self.q_scale
        if recenter_a_bar:
            a_bar_cur = profiles.mean(dim=0)
            self.a_bar = (1.0 - float(ema_alpha)) * self.a_bar + float(ema_alpha) * a_bar_cur
        diffs = profiles - self.a_bar[None, :]
        Y = diffs @ self.V_d
        recon = Y @ self.V_d.T
        rel_res = (diffs - recon).norm(dim=-1) / diffs.norm(dim=-1).clamp_min(1e-6)
        self.last_rel_residual = float(rel_res.max().item())
        total_var = float((diffs ** 2).sum().item())
        resid_var = float(((diffs - recon) ** 2).sum().item())
        energy_loss = resid_var / max(total_var, 1e-8)
        self.last_svd_energy = 1.0 - energy_loss
        self.last_sigma_y = self.sigma_y(Y)

        elapsed = int(global_step) - self.last_refit_step
        should_refit = (
            (bool(periodic_refit) and elapsed >= int(refit_every))
            or (energy_loss > float(energy_loss_thresh) and elapsed >= int(cooldown))
        )
        if should_refit:
            self.fit_svd(Q_omega, C_codes, sf_ref=None, reset_scale=False, global_step=global_step)
            return True
        return False

    @torch.no_grad()
    def project(self, Q_omega, C_codes, use_target=None):
        """C_codes [..., ctx_dim] -> Y [..., d_y]."""
        if self.sf_ref is None or self.V_d is None or self.a_bar is None:
            return torch.zeros((*C_codes.shape[:-1], self.d_y), dtype=torch.float32, device=C_codes.device)
        lead = C_codes.shape[:-1]
        c_flat = C_codes.reshape(-1, self.ctx_dim)
        raw = self._raw_advantage_profiles(Q_omega, c_flat, self.sf_ref, use_target=use_target)
        profiles = raw / self.q_scale
        diffs = profiles - self.a_bar[None, :]
        Y = diffs @ self.V_d
        return Y.reshape(*lead, self.d_y)

    @torch.no_grad()
    def sigma_y(self, Y_samples, sigma_frac=0.1, sigma0=0.05):
        if Y_samples is None or Y_samples.shape[0] < 2:
            return float(sigma0)
        d = torch.cdist(Y_samples.detach(), Y_samples.detach())
        d.fill_diagonal_(float("inf"))
        nn_d = d.min(dim=-1).values
        med = float(torch.median(nn_d).item())
        return max(float(sigma0), float(sigma_frac) * med) if med > 1e-6 else float(sigma0)


class ContextEncEvalActor(EvalActor):
    """Strictly local execution actor for context_only ablation.

    Ignores current global `key`. Evaluates c_t -> Q_omega(sf_ref, c_t) -> y(c_t) -> Q_L(uQ, y(c_t))
    using precomputed first-layer reference state projection (fast CPU single-step, ~0.08 ms at N_ref=64).
    """

    condition = "L"
    episode_independent = True

    def __init__(self, ctx_enc, q_omega_net, Q_L, sf_ref, V_d, a_bar, q_scale, num_actions, cond_dim=12):
        self.ctx_enc = ctx_enc
        self.Q_L = Q_L
        self.A = int(num_actions)
        self.q_scale = float(q_scale)

        if sf_ref is not None and V_d is not None and a_bar is not None:
            self.ready = True
            self.V_d = V_d.detach().cpu().float()
            self.a_bar = a_bar.detach().cpu().float()
            sf_t = sf_ref.detach().cpu().float()
            sf_dim = sf_t.shape[1]
            lins = [m for m in q_omega_net.net if isinstance(m, nn.Linear)]
            with torch.no_grad():
                W0 = lins[0].weight.detach().cpu().float()
                b0 = lins[0].bias.detach().cpu().float()
                self.sf_h = sf_t @ W0[:, :sf_dim].t() + b0   # [N_ref, H0]
                self.W0_c = W0[:, sf_dim:].t().contiguous()   # [ctx_dim, H0]
                self.rest_w = [m.weight.detach().cpu().float().t().contiguous() for m in lins[1:]]
                self.rest_b = [m.bias.detach().cpu().float().contiguous() for m in lins[1:]]
            self.d_y = int(self.V_d.shape[1])
        else:
            self.ready = False
            self.V_d = None
            self.a_bar = None
            self.sf_h = None
            self.W0_c = None
            self.rest_w = []
            self.rest_b = []
            self.d_y = int(cond_dim)

    def reset_team(self, seed):
        pass

    def reset_episode(self):
        self.h_ctx = None
        self.h_c = None
        self.prev_a = torch.zeros(1, 1, self.A, dtype=torch.float32)

    @torch.no_grad()
    def project_single(self, c_vec):
        """c_vec [1, ctx_dim] -> y [1, d_y] via precomputed reference projection."""
        if not self.ready:
            return torch.zeros(1, self.d_y, dtype=torch.float32)
        h = torch.relu(self.sf_h + c_vec @ self.W0_c)
        n_rest = len(self.rest_w)
        for i in range(n_rest):
            h = h @ self.rest_w[i] + self.rest_b[i]
            if i < n_rest - 1:
                h = torch.relu(h)
        # h: [N_ref, A]
        adv = (h - h.mean(dim=-1, keepdim=True)).reshape(-1)
        prof = adv / (math.sqrt(float(h.numel())) * self.q_scale)
        y = (prof - self.a_bar) @ self.V_d
        return y.unsqueeze(0)

    @torch.no_grad()
    def act(self, key, obs, eps=0.0, rng=None):
        # Strictly local: ignore `key` completely.
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        c_t, self.h_ctx = self.ctx_enc.step(o[:, 0], self.prev_a[:, 0], self.h_ctx)
        y_t = self.project_single(c_t)
        uQ, self.h_c = encode_q_seq(self.Q_L, o, self.prev_a, self.h_c)
        q_vals = q_head(self.Q_L, uQ[:, 0], y_t)
        a = int(q_vals[0].argmax().item())
        if float(eps) > 0.0:
            r_val = rng.random() if rng is not None else np.random.random()
            if r_val < float(eps):
                a = int(rng.integers(self.A) if rng is not None else np.random.randint(self.A))
        self.prev_a = F.one_hot(torch.tensor([[a]]), self.A).float()
        return a
