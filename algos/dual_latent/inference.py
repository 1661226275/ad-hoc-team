"""Part 3: Local Inference Module — Posterior in Behavior Space Z, Expectation in Response Space Y
(Sections 8 & 9 of theory doc v0.2 + Normalized Embeddings + Anchor CE + RecLocalChannel).

Components:
  - LikelihoodRatioNet (GRU_id + L2-normalized s_theta(h, z) = <u(h), v(z)> / tau + optional lam * L_k).
  - posterior_expectation / posterior_weights: behavior posterior w_t -> response expectation & cov diag.
  - compute_inf_loss: supervised anchor CE L_ce + optional InfoNCE L_id + response L_Y + auxiliary L_DL.
  - calibrate_temperature & calibrate_ood_threshold + refine_particles.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.dual_latent.behavior_space import extract_visible_actions
from core.nets import MLP


class LikelihoodRatioNet(nn.Module):
    """GRU_id + L2-normalized score s_theta(h, z) = <u(h), v(z)> / tau (+ lam * L_k)."""

    def __init__(self, obs_dim, num_actions, z_dim, d_y, id_hidden=64, score_dim=64,
                 tau_init=0.25, use_direct_head=False, use_local_channel=False, lam_init=1.0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.A = int(num_actions)
        self.z_dim = int(z_dim)
        self.d_y = int(d_y)
        self.id_hidden = int(id_hidden)
        self.score_dim = int(score_dim)
        self.use_local_channel = bool(use_local_channel)

        self.fc_in = nn.Linear(self.obs_dim + self.A, self.id_hidden)
        self.gru = nn.GRU(self.id_hidden, self.id_hidden, batch_first=True)
        self.u_net = MLP([self.id_hidden, self.score_dim, self.score_dim])
        self.v_net = MLP([self.z_dim, self.score_dim, self.score_dim])
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(tau_init)), dtype=torch.float32))
        if self.use_local_channel:
            self.lam_raw = nn.Parameter(
                torch.tensor(math.log(math.expm1(max(float(lam_init), 1e-3))), dtype=torch.float32)
            )
        self.direct_head = MLP([self.id_hidden, 128, self.d_y]) if use_direct_head else None

    def tau(self):
        return torch.exp(self.log_tau).clamp(0.05, 2.0)

    def lam(self):
        return F.softplus(self.lam_raw) if hasattr(self, "lam_raw") else None

    def encode_history(self, obs, prev_a, h0=None):
        """obs [B, T, O], prev_a [B, T, A] -> h_id [B, T, id_hidden], h_n [1, B, id_hidden]."""
        x = F.relu(self.fc_in(torch.cat([obs, prev_a], dim=-1)))
        return self.gru(x, h0)

    def embed_u(self, h_id):
        return F.normalize(self.u_net(h_id), dim=-1)

    def embed_v(self, z):
        return F.normalize(self.v_net(z), dim=-1)

    def score_candidates(self, u, v_cand, bias=None):
        """u [..., score_dim], v_cand [C, score_dim], bias [..., C] -> logits [..., C]."""
        out = torch.matmul(u, v_cand.t()) / self.tau()
        if bias is not None and hasattr(self, "lam_raw"):
            out = out + self.lam() * bias
        return out

    def score(self, h_id, z, v_z=None, bias=None):
        """h_id [..., id_hidden], z [C, z_dim] (if v_z is None) or matching leading shape."""
        u = self.embed_u(h_id)
        v = self.embed_v(z) if v_z is None else v_z
        if v.dim() == 2 and h_id.shape[:-1] != v.shape[:-1]:
            return self.score_candidates(u, v, bias=bias)
        return (u * v).sum(dim=-1) / self.tau()


def posterior_weights(s_net, h_id, Z_anc, p_w, bias=None, v_anc=None):
    """Fast behavior-space posterior w [..., K] over anchors (with optional local-channel bias)."""
    u = s_net.embed_u(h_id)
    v_a = s_net.embed_v(Z_anc) if v_anc is None else v_anc
    s_anc = s_net.score_candidates(u, v_a, bias=bias)
    log_pw = torch.log(p_w.clamp_min(1e-12))
    return torch.softmax(log_pw + s_anc, dim=-1)


def posterior_expectation(s_net, h_id, Z_anc, Y_anc, p_w,
                          particles=None, Y_part=None, log_imp=None,
                          kappa=0.0, infer_mode="response_expectation", v_anc=None, bias=None):
    """Compute behavior-space posterior w_t and push forward to response space expectation.

    Returns (y_hat [..., out_dim], sigma_diag [..., out_dim], w [..., C]).
    """
    if infer_mode == "direct_regression":
        assert s_net.direct_head is not None, "direct_head required for direct_regression"
        y_hat = s_net.direct_head(h_id)
        sigma_diag = torch.zeros_like(y_hat)
        w_shape = h_id.shape[:-1] + (Z_anc.shape[0],)
        w = p_w.expand(*w_shape)
        return y_hat, sigma_diag, w

    u = s_net.embed_u(h_id)
    v_a = s_net.embed_v(Z_anc) if v_anc is None else v_anc
    s_anc = s_net.score_candidates(u, v_a, bias=bias)  # [..., K]
    log_pw = torch.log(p_w.clamp_min(1e-12))

    use_part = (particles is not None and particles.shape[0] > 0 and float(kappa) > 0.0)
    if use_part:
        M = particles.shape[0]
        v_p = s_net.embed_v(particles)
        s_part = s_net.score_candidates(u, v_p, bias=None)  # [..., M]
        logits_anc = math.log(max(1.0 - float(kappa), 1e-8)) + log_pw + s_anc
        imp = torch.zeros(M, device=h_id.device) if log_imp is None else log_imp
        logits_part = math.log(float(kappa) / float(M)) + imp + s_part
        logits = torch.cat([logits_anc, logits_part], dim=-1)
        if infer_mode == "behavior_mean":
            Y_all = torch.cat([Z_anc, particles], dim=0)
        else:
            Y_all = torch.cat([Y_anc, Y_part], dim=0)
    else:
        logits = log_pw + s_anc
        Y_all = Z_anc if infer_mode == "behavior_mean" else Y_anc

    w = torch.softmax(logits, dim=-1)       # [..., C]
    y_hat = torch.matmul(w, Y_all)          # [..., out_dim]
    diff = Y_all - y_hat.unsqueeze(-2)      # [..., C, out_dim]
    sigma_diag = (w.unsqueeze(-1) * (diff ** 2)).sum(dim=-2)
    return y_hat, sigma_diag, w


def compute_inf_loss(s_net, behavior, batch, Z_anc, Y_bar, p_w, neg_pool,
                     m_neg=32, lam_ce=1.0, lam_nce=0.2, lam_y=0.1, lam_dl=0.5, dual_beta=0.0,
                     infer_mode="response_expectation", L_bias=None, generator=None,
                     train_prior_t=None, neg_weights=None):
    """Compute Zone-3 inference loss:
    lam_ce * L_ce (anchor classification) + lam_nce * L_id (InfoNCE) + lam_y * L_Y + lam_dl * L_DL.

    Strictly obeys Rules 3, 4, 6, 7:
      - Z_anc, Y_bar, positive/negative z_codes, and L_bias are all detached.
      - Only D_L on real episodes receives beta-scaled gradient wrt Z_real (Rule 7).
    """
    dev = Z_anc.device
    obs = batch["obs"]              # [B, T, O]
    prev_a = batch["prev_a"]        # [B, T, A]
    mates = batch["mates"]          # [B, T, N]
    mask = batch["mask"]            # [B, T]
    step_w = batch["step_weights"]  # [B, T]
    z_codes = batch["z_codes"]      # [B, z_dim]
    anchor_idx = batch["anchor_idx"]  # [B] long (-1 for non-anchor prior codes)
    team_ids = batch["team_ids"]    # [B] long (-1 for imagined episodes)

    B, T, _ = obs.shape
    weights = mask * step_w
    w_sum = weights.sum().clamp_min(1.0)

    h_id, _ = s_net.encode_history(obs, prev_a)

    Z_anc_sg = Z_anc.detach()
    Y_bar_sg = Y_bar.detach()
    z_pos = z_codes.detach()
    L_sg = None if L_bias is None else L_bias.detach()

    # L_DL (with Rule 7 beta-coupled gradient on real episodes only)
    is_real = team_ids >= 0
    z_dl = z_pos.clone()
    if is_real.any():
        z_dl[is_real] = behavior.coupled_code(team_ids[is_real], beta=dual_beta)
    loss_dl = behavior.loss_dl(h_id, z_dl, mates, mask, weights=step_w)

    has_anc = anchor_idx >= 0
    if infer_mode == "direct_regression":
        if has_anc.any():
            pred_y = s_net.direct_head(h_id[has_anc])
            tgt_y = Y_bar_sg[anchor_idx[has_anc]][:, None, :].expand_as(pred_y)
            w_anc = weights[has_anc]
            loss_y = (((pred_y - tgt_y) ** 2).sum(dim=-1) * w_anc).sum() / w_anc.sum().clamp_min(1.0)
        else:
            loss_y = torch.zeros((), device=dev)
        loss_ce = torch.zeros((), device=dev)
        loss_id = torch.zeros((), device=dev)
        total = loss_y + float(lam_dl) * loss_dl
        return total, {"loss_ce": 0.0, "loss_id": 0.0, "loss_y": float(loss_y.item()), "loss_dl": float(loss_dl.item())}

    u = s_net.embed_u(h_id)             # [B, T, D_s]
    v_anc = s_net.embed_v(Z_anc_sg)     # [K, D_s]
    if train_prior_t is not None:
        pt = torch.as_tensor(train_prior_t, dtype=torch.float32, device=dev)
        if pt.dim() == 1:
            pt = pt[None, :].expand(T, -1)
        else:
            pt = pt[:T]
        pt_norm = pt / pt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        log_prior_anc = torch.where(
            pt > 0.0,
            torch.log(pt_norm.clamp_min(1e-12)),
            torch.full_like(pt_norm, -1e9),
        ).unsqueeze(0).detach()  # [1, T, K]
    else:
        log_prior_anc = torch.log(p_w.clamp_min(1e-12)).detach()

    # Supervised anchor cross-entropy (exact posterior calibration + learns tau & channel lambda)
    if has_anc.any():
        B_a = int(has_anc.sum().item())
        L_anc = None if L_sg is None else L_sg[has_anc]
        logits_anc = log_prior_anc + s_net.score_candidates(u[has_anc], v_anc, bias=L_anc)  # [B_a, T, K]
        if train_prior_t is not None:
            pos_prior = log_prior_anc.expand(B_a, T, -1).gather(
                -1, anchor_idx[has_anc][:, None, None].expand(B_a, T, 1),
            ).squeeze(-1)
            pos_ok = (pos_prior > -1e8).float()
        else:
            pos_ok = torch.ones((B_a, T), dtype=torch.float32, device=dev)
        w_anc = weights[has_anc] * pos_ok
    else:
        logits_anc = None
        w_anc = None

    if float(lam_ce) > 0.0 and has_anc.any():
        tgt_idx = anchor_idx[has_anc][:, None].expand(B_a, T).reshape(-1)
        ce_anc = F.cross_entropy(logits_anc.reshape(-1, Z_anc_sg.shape[0]), tgt_idx, reduction="none").reshape(B_a, T)
        ce_anc = torch.where(pos_ok > 0.0, ce_anc, torch.zeros_like(ce_anc))
        loss_ce = (ce_anc * w_anc).sum() / w_anc.sum().clamp_min(1.0)
    else:
        loss_ce = torch.zeros((), device=dev)

    # Lightweight InfoNCE for continuous generalization across non-anchor / particle z_codes
    if float(lam_nce) > 0.0 and neg_pool is not None and neg_pool.shape[0] > 0:
        v_pos = s_net.embed_v(z_pos)
        v_pool = s_net.embed_v(neg_pool.detach())
        tau = s_net.tau()
        s_pos = (u * v_pos[:, None, :]).sum(dim=-1) / tau
        dots_pool = torch.einsum("btd,pd->btp", u, v_pool) / tau  # [B, T, P]
        if neg_weights is not None:
            nw = torch.as_tensor(neg_weights, dtype=torch.float32, device=dev)[:T].clamp_min(0.0)
            bad = nw.sum(dim=-1, keepdim=True) <= 1e-12
            nw = torch.where(bad, torch.full_like(nw, 1.0 / max(1, nw.shape[-1])), nw)
            neg_idx = torch.multinomial(
                nw, B * int(m_neg), replacement=True, generator=generator,
            ).reshape(T, B, int(m_neg)).permute(1, 0, 2)  # [B, T, m_neg]
        else:
            neg_idx = torch.randint(neg_pool.shape[0], (B, T, int(m_neg)), device=dev, generator=generator)
        s_neg = torch.gather(dots_pool, dim=-1, index=neg_idx)
        logits_nce = torch.cat([s_pos.unsqueeze(-1), s_neg], dim=-1)
        ce_nce = -F.log_softmax(logits_nce, dim=-1)[..., 0]
        loss_id = (ce_nce * weights).sum() / w_sum
    else:
        loss_id = torch.zeros((), device=dev)

    # Response-weighted loss L_Y (anchor episodes only, kappa=0, using matching training prior q * omega_t)
    if float(lam_y) > 0.0 and has_anc.any():
        w_y = torch.softmax(logits_anc, dim=-1)
        y_hat = torch.matmul(w_y, Y_bar_sg)
        tgt_y = Y_bar_sg[anchor_idx[has_anc]][:, None, :].expand_as(y_hat)
        mse_y = ((y_hat - tgt_y) ** 2).sum(dim=-1)
        loss_y = (mse_y * w_anc).sum() / w_anc.sum().clamp_min(1.0)
    else:
        loss_y = torch.zeros((), device=dev)

    total = float(lam_ce) * loss_ce + float(lam_nce) * loss_id + float(lam_y) * loss_y + float(lam_dl) * loss_dl
    return total, {
        "loss_ce": float(loss_ce.item()),
        "loss_id": float(loss_id.item()),
        "loss_y": float(loss_y.item()),
        "loss_dl": float(loss_dl.item()),
    }


def calibrate_temperature(s_net, episodes, Z_anc, p_w, num_actions, device, steps=50, L_fn=None):
    """Optimize scalar temperature tau on anchor episodes (network weights frozen), bounded in [0.05, 2.0]."""
    anc_eps = [e for e in episodes if e.get("anchor_idx", -1) >= 0]
    if len(anc_eps) < 4:
        return float(s_net.tau().item())

    from core.nets import pad_sequences
    obs_arr, lengths = pad_sequences([e["obs"][:-1] for e in anc_eps])
    act_arr, _ = pad_sequences([e["act"] for e in anc_eps], dtype=np.int64)
    B, T = act_arr.shape
    obs = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
    act = torch.as_tensor(act_arr, dtype=torch.long, device=device)
    prev_a = torch.zeros((B, T, num_actions), dtype=torch.float32, device=device)
    if T > 1:
        prev_a[:, 1:] = F.one_hot(act[:, :-1], num_actions).float()
    mask = (torch.arange(T, device=device)[None, :] < torch.as_tensor(lengths, device=device)[:, None]).float()
    targets = torch.as_tensor([e["anchor_idx"] for e in anc_eps], dtype=torch.long, device=device)
    log_pw = torch.log(p_w.clamp_min(1e-12)).detach()

    s_net.eval()
    with torch.no_grad():
        h_id, _ = s_net.encode_history(obs, prev_a)
        u = s_net.embed_u(h_id)
        v = s_net.embed_v(Z_anc.detach())
        dots = torch.matmul(u, v.t())
        bias = L_fn(anc_eps)[:, :T] if L_fn is not None and s_net.lam() is not None else None
        lam_bias = (s_net.lam().detach() * bias) if bias is not None else 0.0

    log_tau_opt = nn.Parameter(s_net.log_tau.detach().clone())
    opt = torch.optim.Adam([log_tau_opt], lr=0.05)
    t_exp = targets[:, None].expand(B, T)
    for _ in range(int(steps)):
        tau = torch.exp(log_tau_opt).clamp(0.05, 2.0)
        logits = log_pw + dots / tau + lam_bias
        ce = F.cross_entropy(logits.reshape(B * T, -1), t_exp.reshape(-1), reduction="none").reshape(B, T)
        loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_tau_opt.clamp_(math.log(0.05), math.log(2.0))

    with torch.no_grad():
        s_net.log_tau.copy_(log_tau_opt.detach())
    return float(s_net.tau().item())


@torch.no_grad()
def calibrate_ood_threshold(s_net, behavior, episodes, Z_anc, p_w, env_name, world_size,
                            view_radius, num_teammates, num_actions, device, quantile=0.95):
    """Calibrate D_L posterior predictive NLL threshold on in-distribution episodes (§8.4, §8.6)."""
    if not episodes or env_name != "pursuit":
        return 5.0
    s_net.eval()
    behavior.D_L.eval()
    v_anc = s_net.embed_v(Z_anc.detach())
    log_pw = torch.log(p_w.clamp_min(1e-12)).detach()
    nlls = []
    K = Z_anc.shape[0]
    for ep in episodes[-min(len(episodes), 64):]:
        obs_seq = ep["obs"]
        act_seq = ep["act"]
        T = len(act_seq)
        if T < 2:
            continue
        obs_t = torch.as_tensor(obs_seq[:-1], dtype=torch.float32, device=device)[None]
        act_t = torch.as_tensor(act_seq, dtype=torch.long, device=device)
        prev_a = torch.zeros((1, T, num_actions), dtype=torch.float32, device=device)
        if T > 1:
            prev_a[0, 1:] = F.one_hot(act_t[:-1], num_actions).float()
        h_id, _ = s_net.encode_history(obs_t, prev_a)
        u = s_net.embed_u(h_id[0])
        w_all = torch.softmax(log_pw + s_net.score_candidates(u, v_anc), dim=-1)
        for t in range(1, T):
            vis = extract_visible_actions(obs_seq[t - 1], obs_seq[t], env_name, world_size,
                                          view_radius, num_teammates)
            if not vis:
                continue
            h_rep = h_id[0, t - 1:t].expand(K, -1)
            dl_probs = torch.softmax(behavior.D_L(h_rep, Z_anc.detach()), dim=-1)
            w_t = w_all[t - 1]
            for j, a_vis in vis:
                p_mix = (w_t * dl_probs[:, j, a_vis]).sum().clamp_min(1e-8)
                nlls.append(float(-torch.log(p_mix).item()))
    if len(nlls) < 10:
        return 5.0
    return float(np.quantile(nlls, quantile)) * 1.1


def refine_particles(particles, w_all, h_id, Z_anc, behavior, s_net,
                     n_steps=5, step_size=0.1, jitter_std=0.15, sigma_prop=0.25,
                     generator=None):
    """Test-time gradient ascent refinement on temporary particles (§8.4 & §10.8)."""
    M, z_dim = particles.shape
    dev = particles.device
    C_all = torch.cat([Z_anc.detach(), particles.detach()], dim=0)
    sigma0 = behavior.prior_sigma()

    with torch.no_grad():
        w_flat = w_all.reshape(-1).clamp_min(1e-8)
        w_flat = w_flat / w_flat.sum()
        idx = torch.multinomial(w_flat, M, replacement=True, generator=generator)
        z_init = C_all[idx] + jitter_std * torch.randn((M, z_dim), device=dev, generator=generator)
        u_fixed = s_net.embed_u(h_id.detach().reshape(1, -1))[0]
        tau = float(s_net.tau().item())

    z_cur = z_init.clone().detach().requires_grad_(True)
    for _ in range(int(n_steps)):
        v = s_net.embed_v(z_cur)
        s_val = torch.matmul(v, u_fixed) / tau
        lp = behavior.log_prior(z_cur, sigma0=sigma0)
        obj = (s_val + lp).sum()
        (grad_z,) = torch.autograd.grad(obj, z_cur, create_graph=False)
        with torch.no_grad():
            z_cur = (z_cur + step_size * grad_z).detach().requires_grad_(True)

    with torch.no_grad():
        centers = z_cur.detach()
        comp = torch.randint(M, (M,), device=dev, generator=generator)
        z_new = centers[comp] + sigma_prop * torch.randn((M, z_dim), device=dev, generator=generator)
        diff = z_new[:, None, :] - centers[None, :, :]
        var = sigma_prop * sigma_prop
        log_comp = -0.5 * (diff ** 2).sum(dim=-1) / var - 0.5 * z_dim * math.log(2.0 * math.pi * var)
        log_r = torch.logsumexp(log_comp, dim=-1) - math.log(float(M))
        log_p0 = behavior.log_prior(z_new, sigma0=sigma0)
        log_imp = (log_p0 - log_r).clamp(-10.0, 10.0)
    return z_new, log_imp
