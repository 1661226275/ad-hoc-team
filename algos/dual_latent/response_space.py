"""Part 2: Response Space Y — Global Value V_G, n-step MVE ResponseCritic Q_Omega,
Stage-Frozen Procrustes-Aligned Weighted SVD, g_omega, and Regret-Guided Imagined Expansion
(Sections 6 & 7 of theory doc v0.2 + MCTS/V_G upgrade).

Rules enforced:
  - Rule 1: L_Omega never backprops to M_hat or D_G.
  - Rule 2: L_Omega never backprops to behavior codes z_k / z_tilde.
  - Global constant scaling q_scale for Q_Omega profiles (never per-state standardization, §6.6).
  - Weighted SVD guarantees Propositions 1-3; stage-freezing prevents basis thrashing.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.ours.recurrent_models import VGRec
from core.nets import MLP, hard_update, pad_sequences


class GlobalValueNet:
    """Wrapper around VGRec(phi(s), z, s^G) + target network + FrozenVGRec for MCTS planning leaves."""

    def __init__(self, z_dim, vphi_dim, dg_mem_dim, hidden=64, head_hidden=32,
                 hyper_hidden=64, feat_scale=0.25, lr=1e-3, target_update=200, device="cpu"):
        self.device = torch.device(device)
        self.target_update = int(target_update)
        self.vg = VGRec(
            z_dim, feat_dim=vphi_dim, hidden=hidden, head_hidden=head_hidden,
            hyper_hidden=hyper_hidden, feat_scale=feat_scale, sdec_dim=dg_mem_dim,
        ).to(self.device)
        self.vg_target = copy.deepcopy(self.vg).to(self.device)
        self.vg_target.eval()
        for p in self.vg_target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.vg.parameters(), lr=float(lr))
        self.updates = 0
        self._frozen = None

    def train(self):
        self.vg.train()

    def eval(self):
        self.vg.eval()

    def value(self, feats, z, sdec):
        return self.vg(feats, z, sdec)

    @torch.no_grad()
    def value_target(self, feats, z, sdec):
        return self.vg_target(feats, z, sdec)

    def step_loss(self, loss):
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.vg.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        self._frozen = None
        if self.updates % self.target_update == 0:
            hard_update(self.vg_target, self.vg)

    def numpy(self):
        if self._frozen is None:
            self._frozen = self.vg.numpy()
        return self._frozen


class ResponseCritic(nn.Module):
    """Q_Omega(s, s^G, a; z): all-action model-based response calculator with n-step MVE (Section 6.3)."""

    def __init__(self, state_feat_dim, dg_mem_dim, z_dim, num_actions, hidden=(128, 128)):
        super().__init__()
        self.state_feat_dim = int(state_feat_dim)
        self.dg_mem_dim = int(dg_mem_dim)
        self.z_dim = int(z_dim)
        self.A = int(num_actions)
        in_dim = self.state_feat_dim + self.dg_mem_dim + self.z_dim
        self.net = MLP([in_dim, *hidden, self.A])
        self.target = copy.deepcopy(self.net)
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

    def _cat_in(self, state_feats, h_dg, z):
        if self.dg_mem_dim <= 0:
            return torch.cat([state_feats, z], dim=-1)
        if h_dg is None:
            h_flat = torch.zeros((*state_feats.shape[:-1], self.dg_mem_dim),
                                 dtype=state_feats.dtype, device=state_feats.device)
        else:
            h_flat = h_dg.reshape(*state_feats.shape[:-1], self.dg_mem_dim)
        return torch.cat([state_feats, h_flat, z], dim=-1)

    def forward(self, state_feats, h_dg, z):
        """state_feats [..., sf], h_dg [..., N*H_dg] or None, z [..., z_dim] -> Q [..., A]."""
        return self.net(self._cat_in(state_feats, h_dg, z))

    @torch.no_grad()
    def forward_target(self, state_feats, h_dg, z):
        return self.target(self._cat_in(state_feats, h_dg, z))

    @torch.no_grad()
    def value_target(self, state_feats, h_dg, z):
        """V_Omega(s, s^G; z) = max_a Q^-_Omega(s, s^G, a; z)."""
        return self.forward_target(state_feats, h_dg, z).max(dim=-1).values

    @torch.no_grad()
    def polyak_update(self, tau=0.02):
        for tp, p in zip(self.target.parameters(), self.net.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def _warmup_episodes(self, env_model, D_G, eps, z_of_ep, return_mates=False):
        """Warm up D_G states along episode prefixes -> (keys_seq, lengths, s_seq, z_ep[, mates_seq])."""
        dev = z_of_ep.device
        A = self.A
        keys_arr, lengths = pad_sequences([e["keys"][:-1] for e in eps], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in eps], dtype=np.int64)
        keys_seq = torch.as_tensor(keys_arr, dtype=torch.long, device=dev)
        mates_seq = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
        mates_oh = F.one_hot(mates_seq, A).float()
        D_G.eval()
        tm_feats_seq = env_model.teammate_features(keys_seq)
        _, s_seq, _ = D_G.forward_seq(tm_feats_seq, mates_oh, z_of_ep.detach())  # [E_b, T + 1, N, H_dg]
        if return_mates:
            return keys_seq, lengths, s_seq, z_of_ep.detach(), mates_seq
        return keys_seq, lengths, s_seq, z_of_ep.detach()

    def train_step(self, env_model, D_G, Z_all, ep_pools, p_w, opt,
                   gamma=0.95, reward_scale=0.01, reward_mode="capture",
                   batch_size=128, ep_batch=16, n_step=5, n_mc=4, tau_ema=0.02,
                   target_mode="mve", mcts_weight=0.5, plan_eps=None, generator=None,
                   use_real_mates=False):
        """Model-based Bellman backup for Q_Omega:
        target_mode='mve'      -> n-step Model Value Expansion with CRN across A actions
        target_mode='mcts_root'-> MSE against MCTS root Q estimates on planning episodes
        target_mode='hybrid'   -> weighted blend of n-step MVE and MCTS root Q targets
        """
        dev = Z_all.device
        A = self.A
        N = env_model.N
        key_len = env_model.key_len
        H_dg = D_G.gru_hidden

        loss_total = None
        use_mve = target_mode in ("mve", "hybrid") or not plan_eps
        use_mcts = target_mode in ("mcts_root", "hybrid") and bool(plan_eps)

        loss_mve = None
        if use_mve:
            K = Z_all.shape[0]
            valid_ks = [k for k in range(K) if k < len(ep_pools) and len(ep_pools[k]) > 0]
            if valid_ks:
                pw_np = p_w.detach().cpu().numpy()[valid_ks]
                pw_np = np.maximum(pw_np, 1e-6)
                pw_np = 0.5 * (pw_np / pw_np.sum()) + 0.5 / len(valid_ks)
                sampled_ks = np.random.choice(valid_ks, size=ep_batch, replace=True, p=pw_np)

                eps, k_ep = [], []
                for k in sampled_ks:
                    pool = ep_pools[int(k)]
                    ep = pool[int(np.random.randint(len(pool)))]
                    if len(ep["mates"]) > 0:
                        eps.append(ep)
                        k_ep.append(int(k))
                if eps:
                    with torch.no_grad():
                        k_ep_t = torch.as_tensor(k_ep, dtype=torch.long, device=dev)
                        if use_real_mates:
                            keys_seq, lengths, s_seq, z_ep, mates_seq = self._warmup_episodes(
                                env_model, D_G, eps, Z_all[k_ep_t], return_mates=True,
                            )
                        else:
                            keys_seq, lengths, s_seq, z_ep = self._warmup_episodes(
                                env_model, D_G, eps, Z_all[k_ep_t],
                            )
                            mates_seq = None
                        E_b = len(eps)
                        ep_idx_np = np.random.randint(E_b, size=batch_size)
                        t_idx_np = np.array([int(np.random.randint(int(lengths[i]))) for i in ep_idx_np], dtype=np.int64)
                        ep_idx_t = torch.as_tensor(ep_idx_np, dtype=torch.long, device=dev)
                        t_idx_t = torch.as_tensor(t_idx_np, dtype=torch.long, device=dev)

                        keys_b = keys_seq[ep_idx_t, t_idx_t]
                        s_b = s_seq[ep_idx_t, t_idx_t]
                        z_b = z_ep[ep_idx_t]
                        mates_b = mates_seq[ep_idx_t, t_idx_t] if use_real_mates else None
                        is_real_b = (
                            torch.as_tensor([bool(e.get("is_real", True)) for e in eps], dtype=torch.bool, device=dev)[ep_idx_t]
                            if use_real_mates
                            else None
                        )

                        B = keys_b.shape[0]
                        BM = B * n_mc
                        R = BM * A
                        rep = lambda x: x[:, None].expand(B, n_mc, *x.shape[1:]).reshape(BM, *x.shape[1:])[
                            :, None
                        ].expand(BM, A, *x.shape[1:]).reshape(R, *x.shape[1:])
                        crn = lambda x: x[:, None].expand(BM, A, *x.shape[1:]).reshape(R, *x.shape[1:])

                        cur = rep(keys_b)
                        s_cur = rep(s_b)
                        z_rep = rep(z_b)
                        ret = torch.zeros(R, dtype=torch.float32, device=dev)
                        alive = torch.ones(R, dtype=torch.bool, device=dev)
                        disc = 1.0

                        self.eval()
                        for j in range(max(1, int(n_step))):
                            if j == 0:
                                a_cur = torch.arange(A, device=dev).repeat(BM)
                            else:
                                sf_cur = env_model.state_features(cur)
                                a_cur = self.forward(sf_cur, s_cur, z_rep).argmax(dim=-1)

                            tm_cur = env_model.teammate_features(cur)
                            if use_real_mates and j == 0:
                                mates_real = rep(mates_b)
                                if is_real_b.all():
                                    mates = mates_real
                                else:
                                    um = crn(torch.rand(BM, N, device=dev, generator=generator))
                                    mates_dg, _ = D_G.sample_from_state(tm_cur, s_cur, z_rep, u=um, generator=generator)
                                    mates = torch.where(rep(is_real_b)[:, None], mates_real, mates_dg)
                            else:
                                um = crn(torch.rand(BM, N, device=dev, generator=generator))
                                mates, _ = D_G.sample_from_state(tm_cur, s_cur, z_rep, u=um, generator=generator)
                            s_cur = D_G.advance_step(tm_cur, F.one_hot(mates, A).float(), z_rep, s_cur)

                            u_dir, order = env_model.draw_noise((BM,), generator=generator)
                            mem_e = int(torch.randint(env_model.E, (1,), device=dev, generator=generator).item())
                            u_rep = crn(u_dir) if u_dir is not None else None
                            ord_rep = crn(order) if order is not None else None

                            nxt, r_step, tm_step, _ = env_model.step(
                                cur,
                                torch.cat([a_cur[:, None], mates], dim=-1),
                                reward_scale=reward_scale,
                                reward_mode=reward_mode,
                                member_idx=mem_e,
                                u_dir=u_rep,
                                order=ord_rep,
                                return_disagreement=False,
                                generator=generator,
                            )
                            ret += disc * r_step * alive.float()
                            alive &= ~tm_step
                            disc *= float(gamma)
                            cur = nxt

                        sf_nxt = env_model.state_features(cur)
                        a_star = self.forward(sf_nxt, s_cur, z_rep).argmax(dim=-1, keepdim=True)
                        v_nxt = self.forward_target(sf_nxt, s_cur, z_rep).gather(-1, a_star).squeeze(-1)
                        if reward_mode == "capture":
                            v_nxt = v_nxt.clamp(0.0, 1.0)
                        target_all = ret + disc * alive.float() * v_nxt
                        target_q = target_all.reshape(B, n_mc, A).mean(dim=1)  # [B, A]

                    self.net.train()
                    sf_b = env_model.state_features(keys_b)
                    pred_q = self.forward(sf_b, s_b.detach(), z_b.detach())
                    loss_mve = ((pred_q - target_q) ** 2).mean()

        loss_mcts = None
        if use_mcts:
            with_q = [e for e in plan_eps if "q_root" in e and len(e["q_root"]) > 0]
            if with_q:
                pick = np.random.randint(len(with_q), size=min(ep_batch, len(with_q)))
                peps = [with_q[int(i)] for i in pick]
                with torch.no_grad():
                    z_p = Z_all[torch.as_tensor([int(e["anchor_idx"]) for e in peps], dtype=torch.long, device=dev)]
                    keys_p_seq, len_p, s_p_seq, z_p_sg = self._warmup_episodes(env_model, D_G, peps, z_p)
                    q_arr, _ = pad_sequences([e["q_root"] for e in peps])
                    q_seq = torch.as_tensor(q_arr, dtype=torch.float32, device=dev)
                    ep_idx_p = np.random.randint(len(peps), size=batch_size)
                    t_idx_p = np.array([int(np.random.randint(int(len_p[i]))) for i in ep_idx_p], dtype=np.int64)
                    ei_t = torch.as_tensor(ep_idx_p, dtype=torch.long, device=dev)
                    ti_t = torch.as_tensor(t_idx_p, dtype=torch.long, device=dev)
                    kp_b = keys_p_seq[ei_t, ti_t]
                    sp_b = s_p_seq[ei_t, ti_t]
                    zp_b = z_p_sg[ei_t]
                    qp_tgt = q_seq[ei_t, ti_t]
                self.net.train()
                pred_p = self.forward(env_model.state_features(kp_b), sp_b.detach(), zp_b.detach())
                loss_mcts = ((pred_p - qp_tgt) ** 2).mean()

        if loss_mve is not None and loss_mcts is not None:
            w = float(mcts_weight)
            loss_total = (1.0 - w) * loss_mve + w * loss_mcts
        elif loss_mcts is not None and target_mode == "mcts_root":
            loss_total = loss_mcts
        elif loss_mve is not None:
            loss_total = loss_mve

        if loss_total is None:
            return float("nan")

        opt.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        opt.step()
        self.polyak_update(tau_ema)
        return float(loss_total.item())


class ResponseProjector(nn.Module):
    """g_omega(z): differentiable approximator of z -> y (Section 6.6)."""

    def __init__(self, z_dim, d_y, hidden=(64, 64)):
        super().__init__()
        self.z_dim = int(z_dim)
        self.d_y = int(d_y)
        self.net = MLP([self.z_dim, *hidden, self.d_y])

    def forward(self, z):
        return self.net(z)

    def train_steps(self, Z_codes, Y_targets, opt, n_steps=100, batch_size=64, generator=None):
        n = Z_codes.shape[0]
        if n == 0:
            return float("nan")
        Z_in = Z_codes.detach()
        Y_tg = Y_targets.detach()
        bs = min(n, int(batch_size))
        losses = []
        self.net.train()
        for _ in range(int(n_steps)):
            idx = torch.randint(n, (bs,), device=Z_in.device, generator=generator)
            pred = self.net(Z_in[idx])
            loss = ((pred - Y_tg[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            opt.step()
            losses.append(float(loss.item()))
        return float(np.mean(losses))


def _pairwise_l2(a, b):
    """Exact pairwise L2 distance avoiding mm cancellation on high-dim profiles."""
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def _slerp(z1, z2, alpha):
    """Spherical interpolation / mild extrapolation in Z (Section 7.2)."""
    n1 = z1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n2 = z2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u1, u2 = z1 / n1, z2 / n2
    dot = (u1 * u2).sum(dim=-1, keepdim=True).clamp(-0.999, 0.999)
    omega = torch.acos(dot)
    sin_o = torch.sin(omega).clamp_min(1e-4)
    small = omega.abs() < 1e-3
    slerp_u = torch.where(
        small,
        (1.0 - alpha) * u1 + alpha * u2,
        (torch.sin((1.0 - alpha) * omega) / sin_o) * u1 + (torch.sin(alpha * omega) / sin_o) * u2,
    )
    mag = ((1.0 - alpha) * n1 + alpha * n2).clamp_min(1e-4)
    return slerp_u / slerp_u.norm(dim=-1, keepdim=True).clamp_min(1e-6) * mag


class ResponseSpace:
    """Manages stage-frozen Procrustes-aligned weighted SVD basis, EMA labels, and regret-guided expansion."""

    def __init__(self, K_r, z_dim, d_y, device, svd_energy_thresh=0.98, w_img_max=0.4,
                 use_target_for_svd=False):
        self.K_r = int(K_r)
        self.z_dim = int(z_dim)
        self.d_y = int(d_y)
        self.device = torch.device(device)
        self.svd_energy_thresh = float(svd_energy_thresh)
        self.w_img_max = min(0.5, float(w_img_max))
        self.use_target_for_svd = bool(use_target_for_svd)

        self.Z_img = torch.zeros((0, self.z_dim), dtype=torch.float32, device=self.device)
        self.img_counts = []
        self.S_ref = None
        self.V_d = None
        self.a_bar = None
        self.q_scale = 1.0
        self.d_eff = min(self.d_y, max(1, self.K_r - 1))
        self.basis_frozen = False
        self.basis_permanently_frozen = False
        self.last_refit_step = 0
        self.svd_refits = 0

        self.p_w = torch.full((self.K_r,), 1.0 / max(1, self.K_r), dtype=torch.float32, device=self.device)
        self.Y_exact = torch.zeros((self.K_r, self.d_y), dtype=torch.float32, device=self.device)
        self.Y_bar = torch.zeros((self.K_r, self.d_y), dtype=torch.float32, device=self.device)
        self.last_svd_energy = 1.0
        self.last_rel_residual = 0.0
        self.last_y_disp_rel = 0.0
        self.last_y_disp_abs = 0.0

    @property
    def K_g(self):
        return int(self.Z_img.shape[0])

    @property
    def K(self):
        return self.K_r + self.K_g

    def all_codes(self, Z_real):
        z_r = Z_real.detach()
        if self.K_g == 0:
            return z_r
        return torch.cat([z_r, self.Z_img], dim=0)

    def record_imagined_episodes(self, anchor_idxs):
        """Increment training episode counts for generated imagined anchor rollouts."""
        for ai in anchor_idxs:
            if ai >= self.K_r:
                idx = int(ai) - self.K_r
                if 0 <= idx < len(self.img_counts):
                    self.img_counts[idx] += 1

    def mature_indices(self, min_episodes=64):
        """Indices into Z_all / Y_exact that are mature enough to join local execution."""
        keep = list(range(self.K_r))
        thr = int(min_episodes)
        for i, c in enumerate(self.img_counts):
            if c >= thr:
                keep.append(self.K_r + i)
        return torch.as_tensor(keep, dtype=torch.long, device=self.device)

    def mature_count(self, min_episodes=64):
        thr = int(min_episodes)
        return sum(1 for c in self.img_counts if c >= thr)

    def sigma_y(self, sigma_frac=0.1, sigma0=0.05):
        """Median nearest-neighbor distance * sigma_frac in response space Y (jitter scale for Q_L)."""
        Y = self.Y_exact.detach()
        if Y.shape[0] < 2:
            return float(sigma0)
        d = torch.cdist(Y, Y)
        d.fill_diagonal_(float("inf"))
        nn = d.min(dim=-1).values
        med = float(torch.median(nn).item())
        return max(float(sigma0), float(sigma_frac) * med) if med > 1e-6 else float(sigma0)

    def update_prior_weights(self, ramp=1.0):
        """Deployment prior p_w (Section 7.5): real vs imagined group, imagined total <= w_img_max <= 0.5."""
        r = max(0.0, min(1.0, float(ramp)))
        K_r, K_g = self.K_r, self.K_g
        if K_g == 0:
            self.p_w = torch.full((K_r,), 1.0 / K_r, dtype=torch.float32, device=self.device)
            return self.p_w
        alpha_img = r * min(self.w_img_max, float(K_g) / float(K_r + K_g))
        w_real = torch.full((K_r,), (1.0 - alpha_img) / K_r, dtype=torch.float32, device=self.device)
        w_img = torch.full((K_g,), alpha_img / K_g, dtype=torch.float32, device=self.device)
        self.p_w = torch.cat([w_real, w_img], dim=0)
        return self.p_w

    @staticmethod
    def build_ref_episodes(ep_list, max_steps=512, num_actions=4, num_teammates=3, device="cpu"):
        """Pack a fixed list of reference episodes into S_ref dict for recurrent D_G & Q_Omega."""
        selected = []
        total_steps = 0
        for ep in ep_list:
            L = len(ep["mates"])
            if L <= 0:
                continue
            selected.append(ep)
            total_steps += L
            if total_steps >= max_steps:
                break
        if not selected:
            return None
        keys_arr, lengths = pad_sequences([e["keys"][:-1] for e in selected], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in selected], dtype=np.int64)
        R_ep, T_ref = mates_arr.shape[:2]
        dev = torch.device(device)
        keys_t = torch.as_tensor(keys_arr, dtype=torch.long, device=dev)
        mates_t = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
        mates_oh = F.one_hot(mates_t, num_actions).float()
        lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=dev)
        mask = torch.arange(T_ref, device=dev)[None, :] < lengths_t[:, None]
        return {"keys": keys_t, "mates_oh": mates_oh, "mask": mask}

    @staticmethod
    def build_step_balanced_ref(team_ep_lists, max_steps=512, max_recent_eps_per_team=32,
                                num_actions=4, num_teammates=3, device="cpu", rng=None):
        """Sample equal numbers of steps per team from recent episodes (prefix-trimmed for GRU).

        Returns `(S_ref, ref_raw_eps)`. `S_ref["mask"]` is True ONLY at exact sampled `(row, t)` steps.
        """
        r_gen = np.random.default_rng() if rng is None else rng
        valid_by_k = [
            [e for e in eps if len(e.get("mates", ())) > 0]
            for eps in team_ep_lists
        ]
        active_ks = [k for k, eps in enumerate(valid_by_k) if len(eps) > 0]
        if not active_ks:
            return None, []

        max_steps = max(1, int(max_steps))
        max_recent = max(1, int(max_recent_eps_per_team))
        n_active = len(active_ks)
        base = max_steps // n_active
        rem = max_steps % n_active
        want = {k: base + (1 if pos < rem else 0) for pos, k in enumerate(active_ks)}

        recent_by_k = {}
        avail_by_k = {}
        for k in active_ks:
            chosen_eps = []
            tot_steps = 0
            for ep in reversed(valid_by_k[k]):
                chosen_eps.append(ep)
                tot_steps += len(ep["mates"])
                if len(chosen_eps) >= max_recent and tot_steps >= want[k]:
                    break
            recent_by_k[k] = chosen_eps
            avail_by_k[k] = tot_steps

        if all(avail_by_k[k] >= want[k] for k in active_ks):
            n_take = want
        else:
            min_avail = min(avail_by_k[k] for k in active_ks)
            common = max(1, min(base, min_avail)) if base > 0 else max(1, min_avail)
            n_take = {k: common for k in active_ks}

        selected_eps = []
        selected_ts = []
        selected_tids = []
        raw_by_k = []
        for k in active_ks:
            eps_k = recent_by_k[k]
            pairs = [(ei, t) for ei, ep in enumerate(eps_k) for t in range(len(ep["mates"]))]
            nk = min(n_take[k], len(pairs))
            picks = r_gen.choice(len(pairs), size=nk, replace=False)
            by_ep = {}
            for ci in picks:
                ei, t = pairs[int(ci)]
                by_ep.setdefault(ei, []).append(t)
            raw_k = []
            for ei in sorted(by_ep.keys()):
                ts = by_ep[ei]
                ep = eps_k[ei]
                l_trim = max(ts) + 1
                selected_eps.append({
                    "keys": ep["keys"][:l_trim],
                    "mates": ep["mates"][:l_trim],
                })
                selected_ts.append(ts)
                selected_tids.append(k)
                raw_k.append({"keys": ep["keys"], "mates": ep["mates"]})
            raw_by_k.append(raw_k)

        if not selected_eps:
            return None, []

        keys_arr, _ = pad_sequences([e["keys"] for e in selected_eps], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in selected_eps], dtype=np.int64)
        R_ep, T_ref = mates_arr.shape[:2]
        dev = torch.device(device)
        keys_t = torch.as_tensor(keys_arr, dtype=torch.long, device=dev)
        mates_t = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
        mates_oh = F.one_hot(mates_t, num_actions).float()
        mask = torch.zeros((R_ep, T_ref), dtype=torch.bool, device=dev)
        for row_i, ts in enumerate(selected_ts):
            for t in ts:
                mask[row_i, t] = True
        team_ids_t = torch.as_tensor(selected_tids, dtype=torch.long, device=dev)

        ref_raw_eps = []
        max_len = max((len(lst) for lst in raw_by_k), default=0)
        for idx in range(max_len):
            for lst in raw_by_k:
                if idx < len(lst):
                    ref_raw_eps.append(lst[idx])
                    if len(ref_raw_eps) >= 64:
                        break
            if len(ref_raw_eps) >= 64:
                break

        return {"keys": keys_t, "mates_oh": mates_oh, "mask": mask, "team_ids": team_ids_t}, ref_raw_eps

    @staticmethod
    def _nov_scale(raw_real):
        """Unit-RMS normalization scale computed solely on real anchors Z_real."""
        if raw_real.numel() == 0:
            return 1e-2
        return max(float(raw_real.std(unbiased=False).item() * math.sqrt(float(raw_real.shape[1]))), 1e-2)

    @torch.no_grad()
    def full_advantage_profiles(self, Q_omega, D_G, env_model, Z_codes, scale=None, S_ref=None, chunk=16):
        """Compute full pre-SVD normalized advantage profiles on S_ref (or override)."""
        ref = self.S_ref if S_ref is None else S_ref
        raw = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_codes, ref, chunk=chunk)
        s = float(self.q_scale) if scale is None else max(float(scale), 1e-6)
        return raw / s

    @torch.no_grad()
    def _raw_advantage_profiles(self, Q_omega, D_G, env_model, Z_codes, S_ref, chunk=16):
        """Compute unscaled centered advantage profiles a[Q_Omega(., s^G(., z); z)] on S_ref."""
        Q_omega.eval()
        D_G.eval()
        keys = S_ref["keys"]           # [R_ep, T_ref, key_len]
        mates_oh = S_ref["mates_oh"]   # [R_ep, T_ref, N, A]
        mask = S_ref["mask"]           # [R_ep, T_ref] bool
        R_ep, T_ref, _ = keys.shape
        N, A = env_model.N, Q_omega.A

        sf_all = env_model.state_features(keys)        # [R_ep, T_ref, sf]
        sf_valid = sf_all[mask]                        # [N_valid, sf]
        tm_all = env_model.teammate_features(keys)     # [R_ep, T_ref, N, tm_feat]
        N_valid = int(sf_valid.shape[0])
        H_dg = D_G.gru_hidden

        out = []
        K_c = Z_codes.shape[0]
        for s in range(0, K_c, chunk):
            zc = Z_codes[s:s + chunk].detach()
            kc = zc.shape[0]
            tm_exp = tm_all[None].expand(kc, R_ep, T_ref, N, env_model.tm_feat_dim).reshape(kc * R_ep, T_ref, N, -1)
            mo_exp = mates_oh[None].expand(kc, R_ep, T_ref, N, A).reshape(kc * R_ep, T_ref, N, A)
            z_exp = zc[:, None, :].expand(kc, R_ep, self.z_dim).reshape(kc * R_ep, self.z_dim)
            _, states_seq, _ = D_G.forward_seq(tm_exp, mo_exp, z_exp)
            # states_seq[:, :T_ref] is s_t BEFORE step t
            s_seq = states_seq[:, :T_ref].reshape(kc, R_ep, T_ref, N, H_dg)
            s_valid = s_seq[:, mask].reshape(kc * N_valid, N * H_dg)

            sf_exp = sf_valid[None].expand(kc, N_valid, sf_valid.shape[-1]).reshape(kc * N_valid, -1)
            z_q = zc[:, None, :].expand(kc, N_valid, self.z_dim).reshape(kc * N_valid, self.z_dim)
            q_val = (
                Q_omega.forward_target(sf_exp, s_valid, z_q)
                if self.use_target_for_svd
                else Q_omega(sf_exp, s_valid, z_q)
            ).reshape(kc, N_valid, A)
            adv = q_val - q_val.mean(dim=-1, keepdim=True)
            prof = adv.reshape(kc, N_valid * A) / math.sqrt(float(N_valid * A))
            out.append(prof)
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def fit_svd(self, Q_omega, D_G, env_model, Z_all, p_w, S_ref,
                reset_scale=True, global_step=0, freeze_basis=False):
        """Compute weighted SVD of centered advantage profiles with Procrustes alignment."""
        if Z_all.shape[0] < 2:
            k_n = int(Z_all.shape[0])
            self.S_ref = S_ref
            self.V_d = None
            self.a_bar = None
            self.d_eff = 0
            self.p_w = torch.ones(k_n, dtype=torch.float32, device=self.device) / float(max(1, k_n))
            self.Y_exact = torch.zeros((k_n, self.d_y), dtype=torch.float32, device=self.device)
            self.Y_bar = self.Y_exact.clone()
            self.basis_frozen = True
            self.basis_permanently_frozen = True
            self.last_refit_step = int(global_step)
            self.last_svd_energy = 1.0
            self.last_rel_residual = 0.0
            return self.Y_exact, torch.zeros(k_n, dtype=torch.float32, device=self.device)
        raw = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_all, S_ref)
        if reset_scale:
            self.q_scale = max(float(raw.std(unbiased=False).item() * math.sqrt(float(raw.shape[1]))), 1e-2)
        profiles = raw / self.q_scale

        p_w = p_w.to(self.device)
        a_bar = (p_w[:, None] * profiles).sum(dim=0)
        diffs = profiles - a_bar[None, :]
        A_mat = torch.sqrt(p_w)[:, None] * diffs

        _, S, Vh = torch.linalg.svd(A_mat, full_matrices=False)
        energy = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
        cum = torch.cumsum(energy, dim=0)
        rank = int((cum < self.svd_energy_thresh).sum().item()) + 1
        d_eff = max(1, min(self.d_y, rank, Vh.shape[0]))
        V_eff = Vh[:d_eff].T  # [N_valid * A, d_eff]

        if self.V_d is not None and min(d_eff, self.d_eff) > 0:
            d_common = min(d_eff, self.d_eff)
            Y_old = self.Y_bar[:self.K_r, :d_common]
            M = None
            if self.Y_bar.shape[0] >= self.K_r and diffs.shape[0] >= self.K_r and float(Y_old.norm().item()) > 1e-6:
                Y_new_r = diffs[:self.K_r] @ V_eff[:, :d_common]
                M = Y_old.T @ Y_new_r
            elif self.V_d.shape[0] == V_eff.shape[0]:
                V_old = self.V_d[:, :d_common]
                M = V_old.T @ V_eff[:, :d_common]
            if M is not None:
                U_p, _, Vh_p = torch.linalg.svd(M, full_matrices=False)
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

        had_basis = (self.V_d is not None)
        Y_old_real = self.Y_bar[:self.K_r].detach().clone()
        self.S_ref = S_ref
        self.V_d = V_padded.detach()
        self.a_bar = a_bar.detach()
        self.d_eff = d_eff
        self.p_w = p_w.detach().clone()
        self.basis_frozen = True
        if freeze_basis:
            self.basis_permanently_frozen = True
        self.last_refit_step = int(global_step)

        Y = diffs @ self.V_d
        recon = Y @ self.V_d.T
        rel_res = (diffs - recon).norm(dim=-1) / diffs.norm(dim=-1).clamp_min(1e-6)
        if had_basis and Y_old_real.shape == Y[:self.K_r].shape and float(Y_old_real.norm().item()) > 1e-6:
            disp_vec = Y[:self.K_r] - Y_old_real
            self.last_y_disp_rel = float(disp_vec.norm().item() / max(float(Y_old_real.norm().item()), 1e-8))
            self.last_y_disp_abs = float(disp_vec.norm(dim=-1).mean().item())
        self.Y_exact = Y.detach()
        self.Y_bar = Y.detach().clone()
        self.last_svd_energy = float(cum[d_eff - 1].item())
        self.last_rel_residual = float(rel_res.max().item())
        return self.Y_exact, rel_res

    @torch.no_grad()
    def project(self, Q_omega, D_G, env_model, Z_codes):
        """Project arbitrary Z_codes onto the frozen (S_ref, V_d, a_bar) basis."""
        raw = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_codes, self.S_ref)
        profiles = raw / self.q_scale
        diffs = profiles - self.a_bar[None, :]
        Y = diffs @ self.V_d
        recon = Y @ self.V_d.T
        rel_res = (diffs - recon).norm(dim=-1) / diffs.norm(dim=-1).clamp_min(1e-6)
        return Y.detach(), rel_res.detach()

    @torch.no_grad()
    def refresh_labels(self, Q_omega, D_G, env_model, Z_all, ema_alpha=0.1,
                       energy_loss_thresh=0.20, cooldown=100000, global_step=0,
                       periodic_refit=False, refit_every=50000, recenter_a_bar=False):
        """Re-project anchors onto frozen basis; never refit once basis_permanently_frozen=True."""
        if self.S_ref is None or self.V_d is None:
            return False
        raw = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_all, self.S_ref)
        profiles = raw / self.q_scale
        if recenter_a_bar:
            p_w = self.p_w.to(self.device)
            a_bar_cur = (p_w[:, None] * profiles).sum(dim=0)
            self.a_bar = (1.0 - float(ema_alpha)) * self.a_bar + float(ema_alpha) * a_bar_cur
        diffs = profiles - self.a_bar[None, :]
        Y_new = diffs @ self.V_d
        recon = Y_new @ self.V_d.T
        rel_res = (diffs - recon).norm(dim=-1) / diffs.norm(dim=-1).clamp_min(1e-6)
        self.last_rel_residual = float(rel_res.max().item())
        total_var = float((diffs ** 2).sum().item())
        resid_var = float(((diffs - recon) ** 2).sum().item())
        energy_loss = resid_var / max(total_var, 1e-8)
        self.last_svd_energy = 1.0 - energy_loss

        elapsed = int(global_step) - self.last_refit_step
        should_refit = (
            (bool(periodic_refit) and elapsed >= int(refit_every))
            or (energy_loss > float(energy_loss_thresh) and elapsed >= int(cooldown))
        )
        if (not self.basis_permanently_frozen) and should_refit:
            self.fit_svd(Q_omega, D_G, env_model, Z_all, self.p_w, self.S_ref,
                         reset_scale=False, global_step=global_step, freeze_basis=False)
            self.svd_refits += 1
            return True

        self.Y_exact = Y_new.detach()
        if self.Y_bar.shape == Y_new.shape:
            self.Y_bar = (1.0 - ema_alpha) * self.Y_bar + ema_alpha * self.Y_exact
        else:
            self.Y_bar = self.Y_exact.clone()
        return False

    @torch.no_grad()
    def _model_support_and_entropy(self, env_model, D_G, Z_cand, init_keys, horizon=5, generator=None):
        """Evaluate mean ensemble disagreement u_bar(z) and action entropy over short recurrent rollouts."""
        C = Z_cand.shape[0]
        M = init_keys.shape[0]
        if C == 0 or M == 0:
            return torch.zeros(C, device=self.device), torch.zeros(C, device=self.device)
        dev = self.device
        keys = init_keys[None, :, :].expand(C, M, env_model.key_len).reshape(C * M, env_model.key_len)
        zc = Z_cand[:, None, :].expand(C, M, self.z_dim).reshape(C * M, self.z_dim)
        u_sum = torch.zeros(C * M, device=dev)
        ent_sum = torch.zeros(C * M, device=dev)
        A = env_model.num_actions
        s_dg = D_G.zero_state(C * M, device=dev)
        D_G.eval()
        for _ in range(horizon):
            tm_feats = env_model.teammate_features(keys)
            mates, probs = D_G.sample_from_state(tm_feats, s_dg, zc, generator=generator)
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean(dim=-1)
            ent_sum += ent
            s_dg = D_G.advance_step(tm_feats, F.one_hot(mates, A).float(), zc, s_dg)
            a_learn = torch.randint(A, (C * M, 1), device=dev, generator=generator)
            joint = torch.cat([a_learn, mates], dim=-1)
            keys, _, _, u = env_model.step(keys, joint, reward_mode="capture", generator=generator)
            u_sum += u
        u_bar = (u_sum / horizon).reshape(C, M).mean(dim=-1)
        ent_bar = (ent_sum / horizon).reshape(C, M).mean(dim=-1) / math.log(float(A))
        return u_bar, ent_bar

    def _reverse_candidates(self, g_omega, Y_cur, Z_cur, sigma0, n_targets=16, opt_steps=40,
                            lambda_p=0.01, generator=None):
        """Algorithm B (§7.3): target gaps in Y and invert via differentiable g_omega."""
        if Y_cur.shape[0] < 2 or n_targets <= 0:
            return torch.zeros((0, self.z_dim), device=self.device)
        dev = self.device
        K = Y_cur.shape[0]
        i1 = torch.randint(K, (n_targets,), device=dev, generator=generator)
        i2 = torch.randint(K, (n_targets,), device=dev, generator=generator)
        alpha = torch.rand((n_targets, 1), device=dev, generator=generator) * 1.4 - 0.2
        y_tgt = (1.0 - alpha) * Y_cur[i1] + alpha * Y_cur[i2]
        y_tgt = y_tgt + 0.05 * torch.randn(y_tgt.shape, device=dev, generator=generator)

        z_opt = (Z_cur[i1].detach() + 0.1 * sigma0 * torch.randn(
            (n_targets, self.z_dim), device=dev, generator=generator)).clone().requires_grad_(True)
        opt = torch.optim.Adam([z_opt], lr=0.05)
        g_omega.eval()
        for p in g_omega.parameters():
            p.requires_grad_(False)
        for _ in range(opt_steps):
            pred = g_omega(z_opt)
            loss = ((pred - y_tgt) ** 2).sum(-1).mean() + lambda_p * (z_opt ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        for p in g_omega.parameters():
            p.requires_grad_(True)
        return z_opt.detach()

    @torch.no_grad()
    def _rollout_pool_episodes(self, env_model, D_G, z_code, init_keys, n_roll, horizon=15,
                               policy="random", Q_omega=None, q_eps=0.15, u_trunc=None, generator=None):
        """Roll out `n_roll` episodes in M_hat under z_code for an anchor start pool."""
        n_roll = int(n_roll)
        if n_roll <= 0 or init_keys.shape[0] == 0:
            return []
        dev = self.device
        A = env_model.num_actions
        rk = init_keys[torch.randint(init_keys.shape[0], (n_roll,), device=dev, generator=generator)]
        zs = z_code.reshape(1, self.z_dim).expand(n_roll, self.z_dim)
        s_dg = D_G.zero_state(n_roll, device=dev)
        key_hist = [rk.cpu().numpy()]
        mates_hist = []
        alive = np.ones(n_roll, dtype=bool)
        alive_len = np.zeros(n_roll, dtype=np.int64)
        D_G.eval()
        if policy == "q_omega" and Q_omega is not None:
            Q_omega.eval()
        for t in range(int(horizon)):
            tm_f = env_model.teammate_features(rk)
            mates, _ = D_G.sample_from_state(tm_f, s_dg, zs, generator=generator)
            if policy == "q_omega" and Q_omega is not None:
                sf = env_model.state_features(rk)
                greedy_a = Q_omega(sf, s_dg.reshape(n_roll, -1), zs).argmax(dim=-1)
                rand_a = torch.randint(A, (n_roll,), device=dev, generator=generator)
                do_rand = torch.rand(n_roll, device=dev, generator=generator) < float(q_eps)
                a_l = torch.where(do_rand, rand_a, greedy_a)[:, None]
            else:
                a_l = torch.randint(A, (n_roll, 1), device=dev, generator=generator)
            s_dg = D_G.advance_step(tm_f, F.one_hot(mates, A).float(), zs, s_dg)
            nxt_rk, _, term, u_step = env_model.step(
                rk, torch.cat([a_l, mates], dim=-1),
                reward_mode="capture", return_disagreement=(u_trunc is not None), generator=generator,
            )
            if u_trunc is not None and t >= 1:
                high_u = u_step.cpu().numpy() > float(u_trunc)
            else:
                high_u = np.zeros(n_roll, dtype=bool)
            step_valid = alive & (~high_u)
            mates_hist.append(mates.cpu().numpy())
            key_hist.append(nxt_rk.cpu().numpy())
            alive_len += step_valid.astype(np.int64)
            alive = step_valid & (~term.cpu().numpy())
            rk = nxt_rk
            if not alive.any():
                break
        out = []
        for b in range(n_roll):
            L = int(alive_len[b])
            if L > 0:
                out.append({
                    "keys": np.stack([key_hist[t][b] for t in range(L + 1)], axis=0),
                    "mates": np.stack([mates_hist[t][b] for t in range(L)], axis=0),
                })
        return out

    @torch.no_grad()
    def build_anchor_start_pool(self, env_model, D_G, Q_omega, z_code, init_keys,
                                ref_eps=None, own_img_eps=None, pool_size=64,
                                q_eps=0.15, q_horizon=25, u_trunc=None,
                                include_q_omega=True, generator=None):
        """Build a 4-source mixed start pool for an imagined anchor:
        1) S_ref / real states; 2) own img_episodes; 3) Q_Omega eps-greedy rollouts; 4) random rollouts."""
        pool_size = max(4, int(pool_size))
        n_ref = int(round(0.25 * pool_size))
        n_own = int(round(0.25 * pool_size))
        n_q = int(round(0.35 * pool_size))
        n_rand = max(1, pool_size - n_ref - n_own - n_q)

        def _sample_trimmed(src, n_take):
            if not src or n_take <= 0:
                return []
            valid = [e for e in src if len(e.get("mates", ())) > 0]
            if not valid:
                return []
            idx = torch.randint(len(valid), (n_take,), device=self.device, generator=generator).tolist()
            return [{"keys": valid[i]["keys"], "mates": valid[i]["mates"]} for i in idx]

        pool = []
        ref_got = _sample_trimmed(ref_eps, n_ref)
        own_got = _sample_trimmed(own_img_eps, n_own)
        pool.extend(ref_got)
        pool.extend(own_got)
        shortfall = (n_ref - len(ref_got)) + (n_own - len(own_got))
        if include_q_omega and Q_omega is not None:
            add_q = int(round(0.7 * shortfall))
            n_q += add_q
            n_rand += shortfall - add_q
        else:
            n_rand += n_q + shortfall
            n_q = 0

        if n_q > 0:
            pool.extend(self._rollout_pool_episodes(
                env_model, D_G, z_code, init_keys, n_q, horizon=q_horizon,
                policy="q_omega", Q_omega=Q_omega, q_eps=q_eps, u_trunc=u_trunc, generator=generator,
            ))
        if n_rand > 0:
            pool.extend(self._rollout_pool_episodes(
                env_model, D_G, z_code, init_keys, n_rand, horizon=15,
                policy="random", u_trunc=u_trunc, generator=generator,
            ))
        return pool

    def reaudit_and_prune(self, env_model, D_G, Q_omega, g_omega, Z_real, init_keys, g_opt, cfg, generator=None):
        """Re-audit existing Z_img against updated Q_Omega & support thresholds, pruning stale/redundant codes."""
        if self.K_g == 0:
            return [], {}, 0
        dev = self.device
        with torch.no_grad():
            support_sample = init_keys[:min(16, init_keys.shape[0])]
            u_real, ent_real = self._model_support_and_entropy(
                env_model, D_G, Z_real.detach(), support_sample, horizon=4, generator=generator,
            )
            u_thresh = max(0.05, float(cfg.get("support_u_mult", 2.0)) * float(u_real.max().item()))
            u_img, ent_img = self._model_support_and_entropy(
                env_model, D_G, self.Z_img, support_sample, horizon=4, generator=generator,
            )
            ent_cap = float(cfg.get("max_entropy_ratio", 0.995))
            ent_mult = float(cfg.get("max_entropy_mult", 0.0))
            if ent_mult > 0.0 and ent_real.numel() > 0:
                ent_cap = min(ent_cap, ent_mult * float(ent_real.max().item()))

            Z_all = self.all_codes(Z_real)
            metric = cfg.get("imagine_metric", "response")
            use_full = bool(cfg.get("imagine_full_profile", True)) and (self.S_ref is not None)
            raw_all = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_all, self.S_ref)
            profiles_all = raw_all / float(self.q_scale)
            diffs_all = profiles_all - self.a_bar[None, :]
            Y_all = (diffs_all @ self.V_d).detach()
            prune_thr = float(cfg.get("prune_nov_ratio", 0.5)) * float(cfg.get("imagine_eps", 0.05))

            if metric == "behavior":
                kept_feats = Z_real.detach()
                img_feats = self.Z_img
            elif use_full:
                nov_scale = self._nov_scale(raw_all[:self.K_r])
                P_all = raw_all / nov_scale
                kept_feats = P_all[:self.K_r]
                img_feats = P_all[self.K_r:]
            else:
                kept_feats = Y_all[:self.K_r]
                img_feats = Y_all[self.K_r:]
            kept = []
            for m in range(self.K_g):
                ok_support = (float(u_img[m].item()) <= u_thresh) and (float(ent_img[m].item()) <= ent_cap)
                feat_m = img_feats[m:m + 1]
                nov = float(_pairwise_l2(feat_m, kept_feats).min().item()) if kept_feats.shape[0] > 0 else float("inf")
                if ok_support and nov >= prune_thr:
                    kept.append(m)
                    kept_feats = torch.cat([kept_feats, feat_m], dim=0)

        n_pruned = self.K_g - len(kept)
        old_to_new = {self.K_r + old_m: self.K_r + new_m for new_m, old_m in enumerate(kept)}
        if n_pruned == 0:
            self.Y_exact = Y_all.detach()
            return kept, old_to_new, 0

        if kept:
            kept_t = torch.as_tensor(kept, dtype=torch.long, device=dev)
            self.Z_img = self.Z_img[kept_t].detach()
        else:
            self.Z_img = torch.zeros((0, self.z_dim), dtype=torch.float32, device=dev)
        self.img_counts = [self.img_counts[m] for m in kept]

        keep_all = list(range(self.K_r)) + [self.K_r + m for m in kept]
        keep_all_t = torch.as_tensor(keep_all, dtype=torch.long, device=dev)
        self.Y_exact = Y_all[keep_all_t].detach()
        if self.Y_bar.shape[0] == Y_all.shape[0]:
            self.Y_bar = self.Y_bar[keep_all_t].detach()
        else:
            self.Y_bar = self.Y_exact.clone()
        self.update_prior_weights()

        Z_all_kept = self.all_codes(Z_real)
        sigma0 = max(0.1, float(torch.sqrt((Z_real.detach() ** 2).mean()).item()))
        with torch.no_grad():
            z_pr = sigma0 * torch.randn((32, self.z_dim), device=dev, generator=generator)
            y_pr, _ = self.project(Q_omega, D_G, env_model, z_pr)
        g_omega.train_steps(
            torch.cat([Z_all_kept, z_pr], dim=0),
            torch.cat([self.Y_exact, y_pr], dim=0),
            g_opt, n_steps=int(cfg.get("g_omega_steps", 60)), generator=generator,
        )
        return kept, old_to_new, n_pruned

    def expand_imagined_teams(self, env_model, D_G, Q_omega, g_omega, Z_real, ep_pools,
                              init_keys, q_opt, g_opt, cfg, regret_fn=None,
                              ref_eps=None, u_trunc=None, generator=None):
        """Expand imagined anchors up to max_imagined using plausibility + novelty + optional regret ranking."""
        max_img = int(cfg.get("max_imagined", 12))
        if self.K_g >= max_img:
            return 0
        dev = self.device
        Z_cur = self.all_codes(Z_real).detach()
        Y_cur = self.Y_exact.detach()
        sigma0 = max(0.1, float(torch.sqrt((Z_real.detach() ** 2).mean()).item()))
        mode = cfg.get("imagine_mode", "forward")
        metric = cfg.get("imagine_metric", "response")

        cands = []
        is_orbit_list = []
        use_d4_equiv = bool(cfg.get("dg_d4_equiv", False))
        if use_d4_equiv and Z_real.shape[0] > 0:
            from algos.dual_latent.d4_symmetry import d4_orbit_codes
            z_orb = d4_orbit_codes(Z_real.detach())
            cands.append(z_orb)
            is_orbit_list.append(torch.ones(z_orb.shape[0], dtype=torch.bool, device=dev))
        n_cand = int(cfg.get("imagine_candidates", 64))
        n_pert = n_cand // 3
        n_slerp = n_cand // 3
        n_prior = max(4, n_cand - n_pert - n_slerp)
        K_cur = Z_cur.shape[0]
        if K_cur > 0:
            idx1 = torch.randint(K_cur, (n_pert,), device=dev, generator=generator)
            c_pert = Z_cur[idx1] + 0.4 * sigma0 * torch.randn((n_pert, self.z_dim), device=dev, generator=generator)
            cands.append(c_pert)
            is_orbit_list.append(torch.zeros(c_pert.shape[0], dtype=torch.bool, device=dev))
        if K_cur >= 2:
            i1 = torch.randint(K_cur, (n_slerp,), device=dev, generator=generator)
            i2 = torch.randint(K_cur, (n_slerp,), device=dev, generator=generator)
            al = torch.rand((n_slerp, 1), device=dev, generator=generator) * 1.5 - 0.25
            c_sl = _slerp(Z_cur[i1], Z_cur[i2], al)
            cands.append(c_sl)
            is_orbit_list.append(torch.zeros(c_sl.shape[0], dtype=torch.bool, device=dev))
        c_pr = sigma0 * torch.randn((n_prior, self.z_dim), device=dev, generator=generator)
        cands.append(c_pr)
        is_orbit_list.append(torch.zeros(c_pr.shape[0], dtype=torch.bool, device=dev))
        if mode in ("reverse", "both"):
            c_rev = self._reverse_candidates(g_omega, Y_cur, Z_cur, sigma0, n_targets=max(8, n_cand // 4),
                                             generator=generator)
            cands.append(c_rev)
            is_orbit_list.append(torch.zeros(c_rev.shape[0], dtype=torch.bool, device=dev))
        Z_cand = torch.cat(cands, dim=0)
        is_orbit = torch.cat(is_orbit_list, dim=0)

        with torch.no_grad():
            max_real_norm = float(Z_real.detach().norm(dim=-1).max().item()) if Z_real.numel() > 0 else 1.0
            norm_cap = max(3.0 * sigma0 * math.sqrt(self.z_dim), 2.5 * max_real_norm, 1.0)
            norms = Z_cand.norm(dim=-1)
            mask = (norms <= norm_cap) & (norms >= 1e-3)
            Z_cand = Z_cand[mask]
            is_orbit = is_orbit[mask]
            if Z_cand.shape[0] == 0:
                return 0

            support_sample = init_keys[:min(16, init_keys.shape[0])]
            u_real, ent_real = self._model_support_and_entropy(env_model, D_G, Z_real.detach(), support_sample,
                                                               horizon=4, generator=generator)
            u_thresh = max(0.05, float(cfg.get("support_u_mult", 2.0)) * float(u_real.max().item()))
            u_cand, ent_cand = self._model_support_and_entropy(env_model, D_G, Z_cand, support_sample,
                                                               horizon=4, generator=generator)
            ent_cap = float(cfg.get("max_entropy_ratio", 0.995))
            ent_mult = float(cfg.get("max_entropy_mult", 0.0))
            if ent_mult > 0.0 and ent_real.numel() > 0:
                ent_cap = min(ent_cap, ent_mult * float(ent_real.max().item()))
            ok = (u_cand <= u_thresh) & (ent_cand <= ent_cap)
            Z_cand = Z_cand[ok]
            is_orbit = is_orbit[ok]
            if Z_cand.shape[0] == 0:
                return 0

            eps = float(cfg.get("imagine_eps", 0.05))
            batch_add = min(int(cfg.get("imagine_per_round", 4)), max_img - self.K_g)
            use_full = bool(cfg.get("imagine_full_profile", True)) and (self.S_ref is not None)
            if metric == "behavior":
                cand_feat = Z_cand
                anchor_feat = Z_cur
            elif use_full:
                raw_cur = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_cur, self.S_ref)
                raw_cand = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_cand, self.S_ref)
                nov_scale = self._nov_scale(raw_cur[:self.K_r])
                anchor_feat = raw_cur / nov_scale
                cand_feat = raw_cand / nov_scale
            else:
                g_omega.eval()
                cand_feat = g_omega(Z_cand)
                anchor_feat = Y_cur

            regrets = None
            if regret_fn is not None:
                regrets = torch.as_tensor(regret_fn(Z_cand), dtype=torch.float32, device=dev)

            min_dists = _pairwise_l2(cand_feat, anchor_feat).min(dim=-1).values
            use_d4_orb = use_d4_equiv and bool(is_orbit.any().item())
            if use_d4_orb:
                z_min_dists = _pairwise_l2(Z_cand, Z_cur).min(dim=-1).values
            selected_idx = []
            for _ in range(batch_add):
                valid = min_dists > eps
                if use_d4_orb:
                    valid = valid | (is_orbit & (z_min_dists > 0.15))
                if not valid.any():
                    break
                if regrets is not None:
                    scores = torch.where(valid, regrets, torch.full_like(regrets, -1e9))
                    best_i = int(scores.argmax().item())
                else:
                    score_d = torch.where(valid, min_dists, torch.full_like(min_dists, -1e9))
                    best_i = int(score_d.argmax().item())
                selected_idx.append(best_i)
                d_new = _pairwise_l2(cand_feat, cand_feat[best_i:best_i + 1]).squeeze(-1)
                min_dists = torch.minimum(min_dists, d_new)
                if use_d4_orb:
                    dz_new = _pairwise_l2(Z_cand, Z_cand[best_i:best_i + 1]).squeeze(-1)
                    z_min_dists = torch.minimum(z_min_dists, dz_new)
            if not selected_idx:
                return 0
            Z_sel = Z_cand[selected_idx].detach()

            # Build initial start pools in M_hat for selected imagined candidates
            n_sel = Z_sel.shape[0]
            init_pool_sz = min(32, int(cfg.get("img_pool_size", 64)))
            new_pools = [
                self.build_anchor_start_pool(
                    env_model, D_G, Q_omega, Z_sel[si], init_keys,
                    ref_eps=ref_eps, own_img_eps=None, pool_size=init_pool_sz,
                    u_trunc=u_trunc, include_q_omega=False, generator=generator,
                )
                for si in range(n_sel)
            ]

        temp_pools = list(ep_pools) + new_pools
        Z_temp = torch.cat([Z_cur, Z_sel], dim=0)
        temp_pw = torch.full((Z_temp.shape[0],), 1.0 / Z_temp.shape[0], device=dev)
        q_steps = int(cfg.get("imagine_q_steps", 30))
        gamma = float(cfg.get("gamma", 0.95))
        r_scale = float(cfg.get("reward_scale", 0.01))
        for _ in range(q_steps):
            Q_omega.train_step(
                env_model, D_G, Z_temp, temp_pools, temp_pw, q_opt,
                gamma=gamma, reward_scale=r_scale, reward_mode=cfg.get("reward_mode", "capture"),
                batch_size=int(cfg.get("q_omega_batch", 128)),
                ep_batch=int(cfg.get("q_omega_ep_batch", 16)),
                n_step=int(cfg.get("q_omega_nstep", 5)),
                n_mc=int(cfg.get("q_omega_mc", 4)),
                tau_ema=float(cfg.get("q_omega_tau", 0.02)),
                target_mode="mve",
                generator=generator,
            )

        with torch.no_grad():
            if metric == "behavior":
                cur_feats = Z_cur
                sel_feats = Z_sel
            elif use_full:
                raw_temp = self._raw_advantage_profiles(Q_omega, D_G, env_model, Z_temp, self.S_ref)
                nov_scale = self._nov_scale(raw_temp[:self.K_r])
                P_temp = raw_temp / nov_scale
                cur_feats = P_temp[:Z_cur.shape[0]]
                sel_feats = P_temp[Z_cur.shape[0]:]
            else:
                Y_sel, _ = self.project(Q_omega, D_G, env_model, Z_sel)
                cur_feats = Y_cur
                sel_feats = Y_sel
            accepted_z = []
            accepted_pools = []
            full_pool_sz = int(cfg.get("img_pool_size", 64))
            q_eps = float(cfg.get("img_pool_q_eps", 0.15))
            q_horizon = int(cfg.get("img_pool_q_horizon", 25))
            for i in range(n_sel):
                if not new_pools[i]:
                    continue
                feat_i = sel_feats[i:i + 1]
                true_nov = float(_pairwise_l2(feat_i, cur_feats).min().item())
                if true_nov >= 0.7 * eps:
                    accepted_z.append(Z_sel[i:i + 1])
                    accepted_pools.append(self.build_anchor_start_pool(
                        env_model, D_G, Q_omega, Z_sel[i], init_keys,
                        ref_eps=ref_eps, own_img_eps=None, pool_size=full_pool_sz,
                        q_eps=q_eps, q_horizon=q_horizon, u_trunc=u_trunc,
                        include_q_omega=True, generator=generator,
                    ))
                    cur_feats = torch.cat([cur_feats, feat_i], dim=0)

        if not accepted_z:
            return 0

        self.Z_img = torch.cat([self.Z_img] + accepted_z, dim=0).detach()
        self.img_counts.extend([0] * len(accepted_z))
        ep_pools.extend(accepted_pools)
        self.update_prior_weights()
        Z_all = self.all_codes(Z_real)
        Y_new, _ = self.project(Q_omega, D_G, env_model, Z_all)
        self.Y_exact = Y_new.detach()
        self.Y_bar = torch.cat([self.Y_bar, self.Y_exact[-len(accepted_z):]], dim=0).detach()

        with torch.no_grad():
            z_pr = sigma0 * torch.randn((32, self.z_dim), device=dev, generator=generator)
            y_pr, _ = self.project(Q_omega, D_G, env_model, z_pr)
        g_omega.train_steps(
            torch.cat([Z_all, z_pr], dim=0),
            torch.cat([self.Y_exact, y_pr], dim=0),
            g_opt, n_steps=int(cfg.get("g_omega_steps", 60)), generator=generator,
        )
        return len(accepted_z)
