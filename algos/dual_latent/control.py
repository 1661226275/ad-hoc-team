"""Part 4: Local Control Module — QLocal (HyperHead), CRN n-step Lookahead Targets,
Posterior Q-Averaging Execution Actor, and Optional GL/G Diagnostic Actors.

Rules enforced:
  - Rule 5: Q_L reads sg[y_k] / sg[w_t] and uses its own GRU_c (independent of GRU_id).
  - Execution actor (DualLatentEvalActor) is strictly local (ignores global key) and picklable.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.dual_latent.behavior_space import DualLatentTeamSim, extract_visible_actions
from algos.dual_latent.inference import (
    posterior_expectation,
    posterior_weights,
    refine_particles,
)
from algos.ours.nets import HyperHead, QLocal
from algos.ours.nets_z import q_avg, q_gru_seq, q_head
from algos.ours.planner_rec import RecUCTPlanner
from core.agent_api import EvalActor
from core.nets import MLP


class SharedLocalQNet(nn.Module):
    """Q_L sharing input projection (fc_in) and recurrent backbone (gru) with LikelihoodRatioNet."""

    def __init__(self, fc_in, gru, num_actions, key_dim, hidden=64, head_hidden=32,
                 hyper_hidden=64, condition="hyper"):
        super().__init__()
        self.fc_in = fc_in
        self.gru = gru
        self.A = int(num_actions)
        self.condition = condition
        if condition == "hyper":
            self.head = HyperHead(key_dim, hidden, head_hidden, num_actions, hyper_hidden)
        else:
            n_hyper = key_dim * hyper_hidden + hyper_hidden * (hidden * head_hidden + head_hidden * num_actions)
            width = max(32, int(n_hyper / (hidden + key_dim + num_actions)))
            self.head = MLP([hidden + key_dim, width, num_actions])

    def encode_history(self, obs, prev_a, h0=None):
        x = F.relu(self.fc_in(torch.cat([obs, prev_a], dim=-1)))
        return self.gru(x, h0)

    def forward(self, obs, prev_a, c_hat, h0=None):
        u, h = self.encode_history(obs, prev_a, h0)
        return q_head(self, u, c_hat.detach()), h


def encode_q_seq(q_net, obs, prev_a, h0=None):
    """Run recurrent encoder of either QLocal or SharedLocalQNet."""
    if hasattr(q_net, "encode_history"):
        return q_net.encode_history(obs, prev_a, h0)
    return q_gru_seq(q_net, obs, prev_a, h0)


def q_posterior_exact(q_net, uQ, Y_all, w):
    """Exact posterior-averaged Q expectation: sum_c w_{b,c} * Q_L(uQ_b, Y_all[c]) -> [B, A]."""
    B, C = w.shape
    u_exp = uQ[:, None, :].expand(B, C, -1).reshape(B * C, -1)
    y_exp = Y_all[None, :, :].expand(B, C, -1).reshape(B * C, -1)
    q_all = q_head(q_net, u_exp, y_exp).reshape(B, C, -1)
    return (w.unsqueeze(-1) * q_all).sum(dim=1)


def q_posterior_sample(q_net, uQ, Y_all, w, M, sigma=0.0, u_c=None, eps_noise=None, generator=None):
    """Sample M conditions per row from w [R, C] (CRN-friendly) -> (1/M) sum_m Q_L(uQ, y^(m))."""
    R, C = w.shape
    if u_c is None:
        u_c = torch.rand(R, int(M), device=uQ.device, generator=generator)
    cum = torch.cumsum(w, dim=-1)
    idx = (cum[:, None, :] < u_c[..., None]).sum(-1).clamp(max=C - 1)  # [R, M]
    y_sel = Y_all[idx]  # [R, M, D_c]
    if float(sigma) > 0.0:
        if eps_noise is None:
            eps_noise = torch.randn(y_sel.shape, device=uQ.device, generator=generator)
        y_sel = y_sel + float(sigma) * eps_noise
    return q_avg(q_net, uQ, y_sel)


@torch.no_grad()
def compute_nstep_lookahead_targets(
    Q_L_target, s_net, V_G, env_model, D_G, batch, valid,
    Z_exec, Y_exec, p_w_exec, sigma_y=0.05, gamma=0.95, n_step=5,
    K=4, M_cont=4, chunk=256, local_channel_L=None, zero_cond=False,
    u_trunc=None, reward_mode="capture", true_cond=None,
    reward_scale=0.01, tail_source="vg", real_taken_action=False,
    shaping_weight=0.0, Q_omega=None, generator=None,
    use_real_mates=False, K_r=None, post_img_max=1.0,
):
    """All-action n-step model lookahead targets with local-policy continuation, configurable tail
    ('vg' | 'ql'), optional real-trajectory taken-action n-step return, and optional potential shaping.

    Returns target Q [len(valid), A] aligned with `valid` [(b_idx, t_idx)].
    """
    dev = batch["obs_full"].device
    A = env_model.num_actions
    N = env_model.N
    D_c = Y_exec.shape[-1]
    if len(valid) == 0:
        return torch.zeros((0, A), dtype=torch.float32, device=dev)

    Q_L_target.eval()
    s_net.eval()
    V_G.eval()
    D_G.eval()
    sw = float(shaping_weight)
    use_shaping = (sw > 0.0) and (Q_omega is not None)
    if use_shaping:
        Q_omega.eval()
    do_clamp = (reward_mode == "capture") and (not use_shaping)

    bi, ti = valid[:, 0], valid[:, 1]
    uQt, _ = encode_q_seq(Q_L_target, batch["obs_full"], batch["prev_a_full"])  # [B, T+1, H_c]
    h_id_all, _ = s_net.encode_history(batch["obs_full"], batch["prev_a_full"])  # [B, T+1, H_id]

    tm_seq = env_model.teammate_features(batch["keys_full"][:, :-1])
    mates_oh = F.one_hot(batch["mates"], A).float()
    _, s_dg_all, _ = D_G.forward_seq(tm_seq, mates_oh, batch["z_codes"].detach())  # [B, T+1, N, H_dg]

    v_anc = None if (zero_cond or true_cond is not None) else s_net.embed_v(Z_exec.detach())
    Z_exec_sg = Z_exec.detach()
    Y_exec_sg = Y_exec.detach()
    p_w_sg = p_w_exec.detach()

    def _eval_ql(uQ_step, h_id_step, Lb_step, tc_step, crn_fn=None, S_cur=0):
        if zero_cond:
            return q_head(Q_L_target, uQ_step, torch.zeros(uQ_step.shape[0], D_c, device=dev))
        if tc_step is not None:
            return q_head(Q_L_target, uQ_step, tc_step)
        w = posterior_weights(
            s_net, h_id_step, Z_exec_sg, p_w_sg, bias=Lb_step, v_anc=v_anc,
            K_r=K_r, post_img_max=post_img_max,
        )
        if crn_fn is not None:
            uc = crn_fn(torch.rand(S_cur, int(K), int(M_cont), device=dev, generator=generator))
            eps_n = (
                crn_fn(torch.randn(S_cur, int(K), int(M_cont), D_c, device=dev, generator=generator))
                if float(sigma_y) > 0.0
                else None
            )
        else:
            uc = torch.rand(uQ_step.shape[0], int(M_cont), device=dev, generator=generator)
            eps_n = (
                torch.randn(uQ_step.shape[0], int(M_cont), D_c, device=dev, generator=generator)
                if float(sigma_y) > 0.0
                else None
            )
        return q_posterior_sample(
            Q_L_target, uQ_step, Y_exec_sg, w, int(M_cont),
            sigma=float(sigma_y), u_c=uc, eps_noise=eps_n,
        )

    out = []
    for s0 in range(0, len(bi), int(chunk)):
        sb = bi[s0:s0 + int(chunk)]
        st = ti[s0:s0 + int(chunk)]
        S = len(sb)
        R = S * int(K) * A
        rep = lambda x: x.repeat_interleave(int(K) * A, 0)
        crn = lambda x: x.reshape(S * int(K), *x.shape[2:]).repeat_interleave(A, 0)

        cur = rep(batch["keys_full"][sb, st])
        z_ep = rep(batch["z_codes"][sb].detach())
        s_dg = rep(s_dg_all[sb, st])
        h_id = rep(h_id_all[sb, st])[None].contiguous()
        hQ = rep(uQt[sb, st])[None].contiguous()
        Lb = rep(local_channel_L[sb, st]) if local_channel_L is not None else None
        tc_rep = rep(true_cond[sb].detach()) if true_cond is not None else None
        if use_real_mates:
            is_real_b = batch["is_real"] if "is_real" in batch else (batch["team_ids"] >= 0)
            is_real_0 = rep(is_real_b[sb].bool())
            mates_real_0 = rep(batch["mates"][sb, st])
        else:
            is_real_0 = None
            mates_real_0 = None

        phi_cur = (
            Q_omega.value_target(env_model.state_features(cur), s_dg.reshape(R, -1), z_ep)
            if use_shaping
            else None
        )

        a_prev = torch.arange(A, device=dev).repeat(S * int(K))
        ret = torch.zeros(R, dtype=torch.float32, device=dev)
        alive = torch.ones(R, dtype=torch.bool, device=dev)
        trunc_next = torch.zeros(R, dtype=torch.bool, device=dev)
        disc = 1.0

        for j in range(int(n_step)):
            if not alive.any():
                break
            v_ql = None
            if j > 0:
                o = env_model.local_obs(cur)[:, None]
                pv = F.one_hot(a_prev, A).float()[:, None]
                uQ, hQ = encode_q_seq(Q_L_target, o, pv, hQ)
                if zero_cond or tc_rep is not None:
                    qv = _eval_ql(uQ[:, 0], None, None, tc_rep)
                else:
                    h_id_step, h_id = s_net.encode_history(o, pv, h_id)
                    qv = _eval_ql(uQ[:, 0], h_id_step[:, 0], Lb, None, crn_fn=crn, S_cur=S)
                v_ql = qv.max(dim=-1).values
                if do_clamp:
                    v_ql = v_ql.clamp(0.0, 1.0)
                if u_trunc is not None and trunc_next.any():
                    boot_prev = alive & trunc_next
                    ret += disc * boot_prev.float() * v_ql
                    alive = alive & (~boot_prev)
                    trunc_next = torch.zeros(R, dtype=torch.bool, device=dev)
                    if not alive.any():
                        break
                a_prev = qv.argmax(dim=-1)

            um = crn(torch.rand(S, int(K), N, device=dev, generator=generator))
            u_dir, order = env_model.draw_noise((S, int(K)), generator=generator)
            mem_e = int(torch.randint(env_model.E, (1,), device=dev, generator=generator).item())
            u_rep = crn(u_dir) if u_dir is not None else None
            ord_rep = crn(order) if order is not None else None

            tm_f = env_model.teammate_features(cur)
            if use_real_mates and j == 0:
                if is_real_0.all():
                    mates = mates_real_0
                else:
                    mates_dg, _ = D_G.sample_from_state(tm_f, s_dg, z_ep, u=um, generator=generator)
                    mates = torch.where(is_real_0[:, None], mates_real_0, mates_dg)
            else:
                mates, _ = D_G.sample_from_state(tm_f, s_dg, z_ep, u=um, generator=generator)
            s_dg = D_G.advance_step(tm_f, F.one_hot(mates, A).float(), z_ep, s_dg)
            nxt, r_step, tm_step, u_step = env_model.step(
                cur, torch.cat([a_prev[:, None], mates], dim=-1),
                reward_scale=reward_scale, reward_mode=reward_mode,
                member_idx=mem_e, u_dir=u_rep, order=ord_rep,
                return_disagreement=(u_trunc is not None), generator=generator,
            )
            if use_shaping:
                phi_nxt_raw = Q_omega.value_target(env_model.state_features(nxt), s_dg.reshape(R, -1), z_ep)
                phi_nxt = torch.where(tm_step, torch.zeros_like(phi_cur), phi_nxt_raw)
                r_eff = r_step + sw * (float(gamma) * phi_nxt - phi_cur)
            else:
                phi_nxt = None
                r_eff = r_step

            if u_trunc is not None:
                if j == 0:
                    ret += disc * r_eff * alive.float()
                    alive &= ~tm_step
                    trunc_next = alive & (u_step > float(u_trunc))
                else:
                    high_u = alive & (u_step > float(u_trunc))
                    if high_u.any():
                        ret += disc * high_u.float() * v_ql
                        alive &= ~high_u
                    ret += disc * r_eff * alive.float()
                    alive &= ~tm_step
            else:
                ret += disc * r_eff * alive.float()
                alive &= ~tm_step
            cur = nxt
            disc *= float(gamma)
            if use_shaping:
                phi_cur = phi_nxt

        if tail_source == "ql":
            o_end = env_model.local_obs(cur)[:, None]
            pv_end = F.one_hot(a_prev, A).float()[:, None]
            uQ_end, _ = encode_q_seq(Q_L_target, o_end, pv_end, hQ)
            if zero_cond or tc_rep is not None:
                qv_end = _eval_ql(uQ_end[:, 0], None, None, tc_rep)
            else:
                h_id_end, _ = s_net.encode_history(o_end, pv_end, h_id)
                qv_end = _eval_ql(uQ_end[:, 0], h_id_end[:, 0], Lb, None, crn_fn=crn, S_cur=S)
            v = qv_end.max(dim=-1).values
        else:
            v = V_G.value(env_model.value_features(cur), z_ep, s_dg.reshape(R, -1))
        if do_clamp:
            v = v.clamp(0.0, 1.0)
        if use_shaping and tail_source != "ql":
            v = v - sw * phi_cur
        ret += disc * alive.float() * v
        out.append(ret.reshape(S, int(K), A).mean(dim=1))

    targets = torch.cat(out, dim=0)

    if real_taken_action:
        is_real_b = batch["is_real"] if "is_real" in batch else (batch["team_ids"] >= 0)
        real_mask = is_real_b[bi]
        if real_mask.any():
            b_r = bi[real_mask]
            t_r = ti[real_mask]
            N_r = len(b_r)
            L_r = batch["lengths"][b_r]
            a_r = batch["act"][b_r, t_r]
            T_rew = batch["rew"].shape[1]

            r_ret = torch.zeros(N_r, dtype=torch.float32, device=dev)
            r_alive = torch.ones(N_r, dtype=torch.bool, device=dev)
            r_disc = torch.ones(N_r, dtype=torch.float32, device=dev)
            t_end = t_r.clone()
            for j in range(int(n_step)):
                t_j = t_r + j
                in_ep = t_j < L_r
                t_cl = t_j.clamp(max=T_rew - 1)
                r_j = batch["rew"][b_r, t_cl]
                tm_j = batch["term"][b_r, t_cl] > 0.5
                step_ok = r_alive & in_ep
                r_ret += r_disc * r_j * step_ok.float()
                r_disc = torch.where(step_ok, r_disc * float(gamma), r_disc)
                t_end = torch.where(step_ok, t_j + 1, t_end)
                r_alive = r_alive & (~(step_ok & tm_j))

            if tail_source == "ql":
                Lb_r = local_channel_L[b_r, t_end] if local_channel_L is not None else None
                tc_r = true_cond[b_r].detach() if true_cond is not None else None
                qv_r = _eval_ql(uQt[b_r, t_end], h_id_all[b_r, t_end], Lb_r, tc_r)
                v_boot = qv_r.max(dim=-1).values
            else:
                v_boot = V_G.value(
                    env_model.value_features(batch["keys_full"][b_r, t_end]),
                    batch["z_codes"][b_r].detach(),
                    s_dg_all[b_r, t_end].reshape(N_r, -1),
                )
            if do_clamp:
                v_boot = v_boot.clamp(0.0, 1.0)
            if use_shaping:
                phi_r0 = Q_omega.value_target(
                    env_model.state_features(batch["keys_full"][b_r, t_r]),
                    s_dg_all[b_r, t_r].reshape(N_r, -1),
                    batch["z_codes"][b_r].detach(),
                )
                phi_rend = Q_omega.value_target(
                    env_model.state_features(batch["keys_full"][b_r, t_end]),
                    s_dg_all[b_r, t_end].reshape(N_r, -1),
                    batch["z_codes"][b_r].detach(),
                )
                if tail_source == "ql":
                    v_boot = v_boot + sw * phi_rend
                r_ret = r_ret + r_disc * r_alive.float() * v_boot - sw * phi_r0
            else:
                r_ret = r_ret + r_disc * r_alive.float() * v_boot
            targets[real_mask, a_r] = r_ret

    return targets


class DualLatentEvalActor(EvalActor):
    """Strictly local execution actor (condition L): posterior Q expectation + optional RecLocalChannel."""
    condition = "L"
    episode_independent = True

    def __init__(self, s_net, D_L, g_omega, Q_L, Z_anc, Y_anc, p_w, sigma0,
                 ood_thresh, kappa, n_particles, infer_mode, ql_y_source,
                 env_name, world_size, view_radius, num_teammates, num_actions,
                 particle_steps=5, particle_lr=0.1, channel=None, shared_local_gru=False,
                 order_to_idx=None, K_r=None, post_img_max=1.0):
        self.s_net = s_net
        self.D_L = D_L
        self.g_omega = g_omega
        self.Q_L = Q_L
        self.Z_anc = Z_anc
        self.Y_anc = Y_anc
        self.p_w = p_w
        self.sigma0 = float(sigma0)
        self.ood_thresh = float(ood_thresh)
        self.kappa = float(kappa)
        self.n_particles = int(n_particles)
        self.infer_mode = infer_mode
        self.ql_y_source = ql_y_source
        self.env_name = env_name
        self.world_size = tuple(world_size)
        self.view_radius = int(view_radius)
        self.N = int(num_teammates)
        self.A = int(num_actions)
        self.particle_steps = int(particle_steps)
        self.particle_lr = float(particle_lr)
        self.channel = channel
        self.shared_local_gru = bool(shared_local_gru)
        self.order_to_idx = dict(order_to_idx) if order_to_idx else {}
        self.K_r = K_r
        self.post_img_max = float(post_img_max)
        self._oracle_idx = None
        self.refine_count = 0
        self.ood_checks = 0
        self.cond_dim = self.Y_anc.shape[-1]
        with torch.no_grad():
            self.v_anc = self.s_net.embed_v(self.Z_anc)

    def set_episode_team(self, order):
        if self.order_to_idx:
            self._oracle_idx = self.order_to_idx.get(tuple(sorted(order)), None)
        else:
            self._oracle_idx = None

    def reset_team(self, seed):
        self.gen = torch.Generator().manual_seed(int(seed) % (2 ** 31))

    def reset_episode(self):
        self.h_id = None
        self.h_c = None
        self.prev_a = torch.zeros(1, 1, self.A, dtype=torch.float32)
        self.prev_obs_np = None
        self.prev_obs_t = None
        self.ood_ema = 0.0
        self.steps_since_refine = 10
        self.refine_count = 0
        self.ood_checks = 0
        if self.channel is not None and len(self.Z_anc):
            self.L = torch.zeros(1, len(self.Z_anc), dtype=torch.float32)
            self.S = self.channel.zero(1, len(self.Z_anc), torch.device("cpu"))
        else:
            self.L = None
            self.S = None

        if self.kappa > 0.0 and self.n_particles > 0 and self.infer_mode in ("response_expectation", "behavior_mean"):
            z_dim = self.Z_anc.shape[-1]
            self.P = self.sigma0 * torch.randn((self.n_particles, z_dim), generator=self.gen)
            self.log_imp = torch.zeros(self.n_particles, dtype=torch.float32)
            with torch.no_grad():
                self.Y_part = self.P.clone() if self.infer_mode == "behavior_mean" else self.g_omega(self.P)
        else:
            self.P = None
            self.log_imp = None
            self.Y_part = None

    def _ood_nll(self, h_id_vec, obs, w):
        if self.prev_obs_np is None or self.env_name != "pursuit":
            return None
        vis = extract_visible_actions(self.prev_obs_np, obs, self.env_name,
                                      self.world_size, self.view_radius, self.N)
        if not vis:
            return None
        with torch.no_grad():
            C = torch.cat([self.Z_anc, self.P], dim=0) if self.P is not None else self.Z_anc
            h_rep = h_id_vec.expand(C.shape[0], -1)
            dl_probs = torch.softmax(self.D_L(h_rep, C), dim=-1)
            nlls = []
            for j, a_vis in vis:
                p_mix = (w * dl_probs[:, j, a_vis]).sum().clamp_min(1e-8)
                nlls.append(float(-torch.log(p_mix).item()))
        return float(np.mean(nlls))

    def _refine(self, h_id_vec, w):
        class _PriorHelper:
            def __init__(self, s0, zd):
                self._s0 = s0
                self._zd = zd
            def prior_sigma(self):
                return self._s0
            def log_prior(self, z, sigma0=None):
                var = self._s0 * self._s0
                return -0.5 * (z ** 2).sum(-1) / var - 0.5 * self._zd * np.log(2.0 * np.pi * var)

        helper = _PriorHelper(self.sigma0, self.Z_anc.shape[-1])
        self.P, self.log_imp = refine_particles(
            self.P, w, h_id_vec, self.Z_anc, helper, self.s_net,
            n_steps=self.particle_steps, step_size=self.particle_lr,
            generator=self.gen,
        )
        with torch.no_grad():
            self.Y_part = self.P.clone() if self.infer_mode == "behavior_mean" else self.g_omega(self.P)

    def act(self, key, obs, eps=0.0, rng=None):
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        with torch.no_grad():
            if self.channel is not None and len(self.Z_anc):
                if self.prev_obs_t is not None:
                    ll, self.S, _ = self.channel.step(self.prev_obs_t, o[:, 0], self.Z_anc, self.S)
                    self.L = self.L + ll
                self.prev_obs_t = o[:, 0]

            h_id, self.h_id = self.s_net.encode_history(o, self.prev_a, self.h_id)
            if self.shared_local_gru:
                uQ = h_id
            else:
                uQ, self.h_c = encode_q_seq(self.Q_L, o, self.prev_a, self.h_c)
            h_id_vec = h_id[0]
            y_hat, _, w = posterior_expectation(
                self.s_net, h_id_vec, self.Z_anc, self.Y_anc, self.p_w,
                particles=self.P, Y_part=self.Y_part, log_imp=self.log_imp,
                kappa=self.kappa, infer_mode=self.infer_mode, v_anc=self.v_anc, bias=self.L,
                K_r=self.K_r, post_img_max=self.post_img_max,
            )

        self.steps_since_refine += 1
        if self.P is not None and self.kappa > 0.0:
            nll = self._ood_nll(h_id_vec, obs, w[0])
            if nll is not None:
                self.ood_checks += 1
                self.ood_ema = 0.7 * self.ood_ema + 0.3 * nll
                if self.ood_ema > self.ood_thresh and self.steps_since_refine >= 3:
                    self._refine(h_id_vec, w[0])
                    self.refine_count += 1
                    self.steps_since_refine = 0
                    with torch.no_grad():
                        y_hat, _, w = posterior_expectation(
                            self.s_net, h_id_vec, self.Z_anc, self.Y_anc, self.p_w,
                            particles=self.P, Y_part=self.Y_part, log_imp=self.log_imp,
                            kappa=self.kappa, infer_mode=self.infer_mode, v_anc=self.v_anc, bias=self.L,
                            K_r=self.K_r, post_img_max=self.post_img_max,
                        )

        with torch.no_grad():
            if self.ql_y_source == "zero":
                q_vals = q_head(self.Q_L, uQ[:, 0], torch.zeros(1, self.cond_dim))
            elif self.ql_y_source == "true" and self._oracle_idx is not None:
                q_vals = q_head(self.Q_L, uQ[:, 0], self.Y_anc[self._oracle_idx:self._oracle_idx + 1])
            elif self.infer_mode == "direct_regression":
                q_vals = q_head(self.Q_L, uQ[:, 0], y_hat)
            else:
                Y_all = torch.cat([self.Y_anc, self.Y_part], dim=0) if self.P is not None and self.kappa > 0.0 else self.Y_anc
                q_vals = q_posterior_exact(self.Q_L, uQ[:, 0], Y_all, w)
            a = int(q_vals[0].argmax().item())

        if float(eps) > 0.0:
            r_val = rng.random() if rng is not None else np.random.random()
            if r_val < float(eps):
                a = int(rng.integers(self.A) if rng is not None else np.random.randint(self.A))

        self.prev_a = F.one_hot(torch.tensor([[a]]), self.A).float()
        self.prev_obs_np = np.asarray(obs, dtype=np.float32)
        return a

    def episode_stats(self):
        return {
            "particle_refines": int(self.refine_count),
            "ood_checks": int(self.ood_checks),
        }


class _GlobalDecoderBelief:
    """Tracks posterior belief over Z_real using NumpyRecGlobalDecoder on global transitions."""

    def _belief_init(self, ndec, Z_real, world_size, view_radius, feat_scale, env_name, N, eta=0.25):
        self.ndec = ndec
        self.Z_real_np = np.asarray(Z_real, dtype=np.float64)
        self.w, self.h = int(world_size[0]), int(world_size[1])
        self.r = int(view_radius)
        self.feat_scale = float(feat_scale)
        self.env_name = env_name
        self.N = int(N)
        self.eta = float(eta)
        self.K = len(self.Z_real_np)
        self.zdecs = [ndec.at(z) for z in self.Z_real_np]

    def _belief_reset_team(self):
        from algos.common.fastsim import FastSim
        self.fs = FastSim((self.w, self.h))
        self.teams = [
            DualLatentTeamSim(zd, self.fs, (self.w, self.h), self.r, self.feat_scale, self.env_name)
            for zd in self.zdecs
        ]
        self.belief = np.ones(self.K, dtype=np.float64) / max(1, self.K)

    def _belief_reset_episode(self):
        self.dec_states = [t.zero() for t in self.teams]

    def observe(self, key, action, mates, next_key):
        a = np.asarray(mates, dtype=np.int64)
        p_vec = np.empty(self.K, dtype=np.float64)
        for k, team in enumerate(self.teams):
            probs = team.probs(key, self.dec_states[k])
            p_joint = float(np.prod(probs[np.arange(self.N), a]))
            p_vec[k] = p_joint
            self.dec_states[k] = team.advance(key, self.dec_states[k], a)
        self.belief *= 1.0 - self.eta * (1.0 - np.clip(p_vec, 0.0, 1.0))
        s = self.belief.sum()
        self.belief = (self.belief / s) if s > 0 else np.ones(self.K) / self.K


class DualLatentGLActor(_GlobalDecoderBelief, EvalActor):
    """Diagnostic GL actor: global belief over Z_real + local Q_L."""
    condition = "GL"
    episode_independent = False

    def __init__(self, q_net, ndec, Z_real, Y_real, world_size, view_radius, feat_scale, env_name, N, A, eta=0.25):
        self.Q_L = q_net
        self.Y_real_t = torch.as_tensor(np.asarray(Y_real, dtype=np.float32))
        self.A = int(A)
        self._belief_init(ndec, Z_real, world_size, view_radius, feat_scale, env_name, N, eta=eta)

    def reset_team(self, seed):
        self._belief_reset_team()

    def reset_episode(self):
        self._belief_reset_episode()
        self.h_c = None
        self.prev_a = torch.zeros(1, 1, self.A, dtype=torch.float32)

    def act(self, key, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        w = torch.as_tensor(self.belief, dtype=torch.float32)[None]
        with torch.no_grad():
            uQ, self.h_c = encode_q_seq(self.Q_L, o, self.prev_a, self.h_c)
            q_vals = q_posterior_exact(self.Q_L, uQ[:, 0], self.Y_real_t, w)
            a = int(q_vals[0].argmax().item())
        self.prev_a = F.one_hot(torch.tensor([[a]]), self.A).float()
        return a


class DualLatentGActor(_GlobalDecoderBelief, EvalActor):
    """Diagnostic G actor: global belief over Z_real + RecUCTPlanner + FrozenVGRec."""
    condition = "G"
    episode_independent = False

    def __init__(self, env_snap, vg_frozen, ndec, Z_real, planner_cfg, world_size, view_radius, feat_scale, env_name, N, A, eta=0.25):
        self.env_snap = env_snap
        self.vg_frozen = vg_frozen
        self.planner_cfg = dict(planner_cfg)
        self.A = int(A)
        self._belief_init(ndec, Z_real, world_size, view_radius, feat_scale, env_name, N, eta=eta)

    def reset_team(self, seed):
        self.rng = np.random.default_rng(seed)
        self._belief_reset_team()
        self.planner = RecUCTPlanner(**self.planner_cfg)

    def reset_episode(self):
        self._belief_reset_episode()

    def act(self, key, obs):
        k = int(self.belief.argmax())
        team = self.teams[k]
        sd = self.dec_states[k]
        leaf = None
        if self.vg_frozen is not None:
            self.vg_frozen.set_cond(self.Z_real_np[k])
            fs, vg = self.fs, self.vg_frozen
            leaf = lambda st_key, st_sd: vg(fs.value_features(st_key), st_sd)
        a, _, _ = self.planner.search(tuple(int(v) for v in key), self.env_snap, team, sd, self.rng,
                                      leaf_value=leaf, tracker=team, root_sd=sd)
        return a
