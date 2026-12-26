"""Offline diagnostics for DualLatentAgent checkpoints (Section I.4 & Section II).

Usage:
    python -m scripts.diag_dual_latent --ckpt results_dl/odits_m/pursuit/diag_v3_ckpt/seed0/model_final.pt
    python -m scripts.diag_dual_latent --ckpt ... --eval-gl-g --n-eval 16 --out diag_report.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.control import compute_nstep_lookahead_targets, encode_q_seq, q_posterior_exact
from algos.dual_latent.inference import posterior_expectation, posterior_weights
from algos.dual_latent.response_space import ResponseSpace
from algos.ours.local_channel_rec import RecLocalChannel, sequence_L_rec
from algos.ours.nets_z import q_head
from core.nets import pad_sequences, to_cpu_copy
from core.protocol import eval_episode_seed, eval_teams, parse_team_label, resolve_split, stable_seed, team_types
from env.registry import make_env, spec_from_config


def load_agent_from_ckpt(ckpt_path, meta_path=None, spec=None, device="cpu"):
    """Load a DualLatentAgent and its ResponseSpace/S_ref state from `model_final.pt`."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if meta_path is None:
        cand = os.path.join(os.path.dirname(ckpt_path), "meta.json")
        if os.path.exists(cand):
            meta_path = cand
    meta = json.load(open(meta_path)) if (meta_path and os.path.exists(meta_path)) else {}

    cfg_full = meta.get("config", {})
    if spec is None:
        if "spec" in cfg_full and "env" in cfg_full:
            spec = spec_from_config(cfg_full)
        else:
            spec = spec_from_config({
                "env": "pursuit",
                "spec": {"world_size": [8, 8], "view_radius": 2, "max_steps": 150, "gamma": 0.95},
            })

    agent = DualLatentAgent(ckpt["cfg"], spec, int(ckpt.get("seed", 0)), device=device)
    train_labels = ckpt.get("train_labels", [])
    train_orders = {k: tuple(v) for k, v in ckpt.get("train_orders", {}).items()}
    if train_labels:
        agent.begin_training(train_labels, train_orders)

    if ckpt.get("context_only", False):
        agent.ctx_enc.load_state_dict(ckpt["ctx_enc"])
        agent.Q_omega.load_state_dict(ckpt["Q_omega"])
        agent.Q_L.load_state_dict(ckpt["Q_L"])
        agent.Q_L_target.load_state_dict(agent.Q_L.state_dict())
        for m, sd in zip(agent.env_model.move_nets, ckpt.get("env_move_nets", [])):
            m.load_state_dict(sd)
        for r, sd in zip(agent.env_model.reward_nets, ckpt.get("env_reward_nets", [])):
            r.load_state_dict(sd)
        cr = ckpt.get("ctx_response", {})
        agent.ctx_response.sf_ref = cr["sf_ref"].to(device) if cr.get("sf_ref") is not None else None
        agent.ctx_response.V_d = cr["V_d"].to(device) if cr.get("V_d") is not None else None
        agent.ctx_response.a_bar = cr["a_bar"].to(device) if cr.get("a_bar") is not None else None
        agent.ctx_response.q_scale = float(cr.get("q_scale", 1.0))
        agent.ctx_response.d_eff = int(cr.get("d_eff", 0))
        agent.ctx_response.svd_refits = int(cr.get("svd_refits", 0))
        agent.ctx_response.last_svd_energy = float(cr.get("last_svd_energy", 1.0))
        agent.ctx_response.last_rel_residual = float(cr.get("last_rel_residual", 0.0))
        agent.ctx_response.basis_frozen = agent.ctx_response.V_d is not None
        agent.total_steps = int(ckpt.get("total_steps", 0))
        agent.built = True
        for ep in ckpt.get("sample_real_eps", []):
            agent.real_buffer.add(ep, agent.rng)
        return agent, cfg_full, spec, meta

    agent.behavior.load_state_dict(ckpt["behavior"])
    agent.V_G.vg.load_state_dict(ckpt["V_G"])
    if "V_G_target" in ckpt:
        agent.V_G.vg_target.load_state_dict(ckpt["V_G_target"])
    agent.Q_omega.load_state_dict(ckpt["Q_omega"])
    agent.g_omega.load_state_dict(ckpt["g_omega"])
    agent.s_net.load_state_dict(ckpt["s_net"])
    if "s_net_slow" in ckpt:
        agent.s_net_slow.load_state_dict(ckpt["s_net_slow"])
    else:
        agent.s_net_slow.load_state_dict(agent.s_net.state_dict())
    agent.Q_L.load_state_dict(ckpt["Q_L"])
    agent.Q_L_target.load_state_dict(agent.Q_L.state_dict())
    for m, sd in zip(agent.env_model.move_nets, ckpt.get("env_move_nets", [])):
        m.load_state_dict(sd)
    for r, sd in zip(agent.env_model.reward_nets, ckpt.get("env_reward_nets", [])):
        r.load_state_dict(sd)

    resp = ckpt["response"]
    agent.response.Z_img = resp["Z_img"].to(device)
    agent.response.img_counts = list(resp.get("img_counts", []))
    agent.response.V_d = resp["V_d"].to(device) if resp["V_d"] is not None else None
    agent.response.a_bar = resp["a_bar"].to(device) if resp["a_bar"] is not None else None
    agent.response.q_scale = float(resp.get("q_scale", 1.0))
    agent.response.d_eff = int(resp.get("d_eff", 1))
    agent.response.p_w = resp["p_w"].to(device)
    agent.response.Y_exact = resp["Y_exact"].to(device)
    agent.response.Y_bar = resp["Y_bar"].to(device)
    agent.response.basis_frozen = bool(resp.get("basis_frozen", False))
    agent.response.basis_permanently_frozen = bool(resp.get("basis_permanently_frozen", False))
    agent.response.svd_refits = int(resp.get("svd_refits", 0))
    agent.response.last_svd_energy = float(resp.get("last_svd_energy", 1.0))
    agent.response.last_rel_residual = float(resp.get("last_rel_residual", 0.0))
    if resp.get("S_ref") is not None:
        agent.response.S_ref = {k: v.to(device) for k, v in resp["S_ref"].items()}

    agent.total_steps = int(ckpt.get("total_steps", 0))
    agent.built = True
    agent.u_trunc = float(ckpt.get("u_trunc", 0.35))
    agent.ood_thresh = float(ckpt.get("ood_thresh", 5.0))
    agent.imagination_active = bool(ckpt.get("imagination_active", False))
    agent._ref_raw_eps = list(ckpt.get("ref_raw_eps", []))
    for ep in ckpt.get("sample_real_eps", []):
        agent.real_buffer.add(ep, agent.rng)
        if ep.get("kind") != "plan":
            agent.inf_real_buffer.add(ep, agent.rng)
    if ckpt.get("init_keys") is not None:
        for row in ckpt["init_keys"]:
            agent.init_keys.append(row.clone())
    return agent, cfg_full, spec, meta


def _principal_angles_deg(V1, V2):
    """Return (cosines, angles_deg) between two orthonormal column matrices [D, d]."""
    d = min(V1.shape[1], V2.shape[1])
    if d == 0:
        return [], []
    _, s, _ = torch.linalg.svd(V1[:, :d].T @ V2[:, :d], full_matrices=False)
    cos = s.clamp(-1.0, 1.0)
    deg = torch.rad2deg(torch.acos(cos))
    return [round(float(x), 4) for x in cos], [round(float(x), 2) for x in deg]


def _subspace_energy(diffs, V):
    recon = (diffs @ V) @ V.T
    tot = float((diffs ** 2).sum().item())
    res = float(((diffs - recon) ** 2).sum().item())
    return 1.0 - res / max(tot, 1e-12)


@torch.no_grad()
def svd_energy_decomposition(agent, seed=0):
    """Offline Section II decomposition: (1) mean drift, (2) subspace drift/anchors, (3) noise & concentration."""
    resp = agent.response
    S_ref = resp.S_ref
    if S_ref is None and agent._ref_raw_eps:
        S_ref = ResponseSpace.build_ref_episodes(
            agent._ref_raw_eps, max_steps=int(agent.cfg.get("ref_size", 512)),
            num_actions=agent.dom.num_actions, num_teammates=agent.dom.N, device=agent.device,
        )
    if S_ref is None or resp.V_d is None:
        raise RuntimeError("Checkpoint has no S_ref or SVD basis V_d to diagnose.")

    Z_all = resp.all_codes(agent.behavior.Z_real).detach()
    p_w = resp.p_w.detach().to(agent.device)
    K_r, K_g = agent.K_r, resp.K_g
    K = Z_all.shape[0]
    N_valid = int(S_ref["mask"].sum().item())
    A = agent.dom.num_actions

    raw_net = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_all, S_ref)
    orig_net = agent.Q_omega.net
    try:
        agent.Q_omega.net = agent.Q_omega.target
        raw_tgt = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_all, S_ref)
    finally:
        agent.Q_omega.net = orig_net

    q_scale = float(resp.q_scale)
    profiles = raw_net / q_scale
    diffs_frozen = profiles - resp.a_bar[None, :]
    a_bar_cur = (p_w[:, None] * profiles).sum(dim=0)
    diffs_cur = profiles - a_bar_cur[None, :]

    # 1. Mean drift
    V_d = resp.V_d.detach()
    d_eff = int(resp.d_eff)
    e_frozen_raw = _subspace_energy(diffs_frozen, V_d)
    e_recentered_Vd = _subspace_energy(diffs_cur, V_d)
    tot_frozen = float((diffs_frozen ** 2).sum().item())
    tot_cur = float((diffs_cur ** 2).sum().item())
    mean_shift_frac = max(0.0, (tot_frozen - tot_cur) / max(tot_frozen, 1e-12))

    # 2. Subspace drift & anchor completeness
    e_real_in_frozen = _subspace_energy(diffs_cur[:K_r], V_d)
    e_img_in_frozen = _subspace_energy(diffs_cur[K_r:], V_d) if K_g > 0 else None

    A_mat = torch.sqrt(p_w)[:, None] * diffs_cur
    _, S_refit, Vh_refit = torch.linalg.svd(A_mat, full_matrices=False)
    e_spec = (S_refit ** 2) / (S_refit ** 2).sum().clamp_min(1e-12)
    cum_e = torch.cumsum(e_spec, dim=0)
    e_at_d = {}
    for d in sorted(set([1, 3, 5, 7, d_eff, min(resp.d_y, len(S_refit))])):
        if 1 <= d <= len(cum_e):
            e_at_d[str(d)] = round(float(cum_e[d - 1].item()), 4)

    V_refit_eff = Vh_refit[:d_eff].T
    pa_cos, pa_deg = _principal_angles_deg(V_d[:, :d_eff], V_refit_eff)

    e_img_in_real_span = None
    if K_g > 0:
        p_r = p_w[:K_r] / p_w[:K_r].sum().clamp_min(1e-12)
        a_r = (p_r[:, None] * profiles[:K_r]).sum(dim=0)
        A_r = torch.sqrt(p_r)[:, None] * (profiles[:K_r] - a_r[None, :])
        _, _, Vh_r = torch.linalg.svd(A_r, full_matrices=False)
        r_rank = min(max(1, K_r - 1), Vh_r.shape[0])
        V_real = Vh_r[:r_rank].T
        e_img_in_real_span = round(_subspace_energy(profiles[K_r:] - a_r[None, :], V_real), 4)

    # 3. Noise & state concentration
    rng = np.random.default_rng(seed)
    diffs_3d = diffs_cur.reshape(K, N_valid, A)
    gram_corrs, u_cos_mins, u_cos_means = [], [], []
    half = N_valid // 2
    tri = torch.triu_indices(K, K, offset=1)
    for _ in range(5):
        perm = rng.permutation(N_valid)
        idx_a = torch.as_tensor(perm[:half], dtype=torch.long, device=agent.device)
        idx_b = torch.as_tensor(perm[half:2 * half], dtype=torch.long, device=agent.device)
        A_a = (torch.sqrt(p_w)[:, None] * diffs_3d[:, idx_a, :].reshape(K, -1))
        A_b = (torch.sqrt(p_w)[:, None] * diffs_3d[:, idx_b, :].reshape(K, -1))
        G_a = (A_a @ A_a.T)[tri[0], tri[1]].cpu().numpy()
        G_b = (A_b @ A_b.T)[tri[0], tri[1]].cpu().numpy()
        if np.std(G_a) > 1e-12 and np.std(G_b) > 1e-12:
            gram_corrs.append(float(np.corrcoef(G_a, G_b)[0, 1]))
        U_a, _, _ = torch.linalg.svd(A_a, full_matrices=False)
        U_b, _, _ = torch.linalg.svd(A_b, full_matrices=False)
        c_ab, _ = _principal_angles_deg(U_a[:, :min(d_eff, U_a.shape[1])], U_b[:, :min(d_eff, U_b.shape[1])])
        if c_ab:
            u_cos_mins.append(min(c_ab))
            u_cos_means.append(float(np.mean(c_ab)))

    prof_tgt = raw_tgt / q_scale
    a_tgt = (p_w[:, None] * prof_tgt).sum(dim=0)
    diffs_tgt = prof_tgt - a_tgt[None, :]
    _, _, Vh_tgt = torch.linalg.svd(torch.sqrt(p_w)[:, None] * diffs_tgt, full_matrices=False)
    net_tgt_cos, net_tgt_deg = _principal_angles_deg(V_refit_eff, Vh_tgt[:d_eff].T)
    mse_net_tgt = float(((profiles - prof_tgt) ** 2).mean().item())
    snr_net_tgt = float((diffs_cur ** 2).mean().item()) / max(mse_net_tgt, 1e-12)

    state_var = (p_w[:, None, None] * (diffs_3d ** 2)).sum(dim=(0, 2)).sort(descending=True).values
    cum_sv = torch.cumsum(state_var, dim=0) / state_var.sum().clamp_min(1e-12)
    frac_50 = float((cum_sv < 0.50).sum().item() + 1) / float(max(1, N_valid))
    frac_80 = float((cum_sv < 0.80).sum().item() + 1) / float(max(1, N_valid))

    return {
        "K_r": K_r,
        "K_g": K_g,
        "N_valid": N_valid,
        "d_eff": d_eff,
        "svd_refits": int(resp.svd_refits),
        "test1_mean_drift": {
            "energy_frozen_raw": round(e_frozen_raw, 4),
            "energy_recentered_frozen_Vd": round(e_recentered_Vd, 4),
            "mean_shift_var_share": round(mean_shift_frac, 4),
        },
        "test2_subspace_drift": {
            "energy_real_in_frozen_Vd": round(e_real_in_frozen, 4),
            "energy_img_in_frozen_Vd": round(e_img_in_frozen, 4) if e_img_in_frozen is not None else None,
            "energy_img_in_real_span": e_img_in_real_span,
            "refit_cum_energy_at_d": e_at_d,
            "principal_angle_cos_frozen_vs_refit": pa_cos,
            "principal_angle_deg_frozen_vs_refit": pa_deg,
        },
        "test3_noise_and_concentration": {
            "split_half_gram_offdiag_corr": round(float(np.mean(gram_corrs)), 4) if gram_corrs else None,
            "split_half_U_min_cos": round(float(np.mean(u_cos_mins)), 4) if u_cos_mins else None,
            "split_half_U_mean_cos": round(float(np.mean(u_cos_means)), 4) if u_cos_means else None,
            "net_vs_tgt_principal_cos": net_tgt_cos,
            "net_vs_tgt_principal_deg": net_tgt_deg,
            "net_vs_tgt_snr": round(snr_net_tgt, 2),
            "state_frac_for_50pct_var": round(frac_50, 4),
            "state_frac_for_80pct_var": round(frac_80, 4),
        },
    }


def _diag_eval_context(cfg_full, spec, seed, meta=None):
    """Resolve (eval_pairs, types_of_fn) from manifest split, meta.json, or legacy protocol."""
    meta = meta or {}
    resolved = resolve_split(cfg_full)
    if resolved is not None:
        _, ev_pairs, tmap, split_entry = resolved
        tt_map = split_entry.get("_team_types_map", {})
        return ev_pairs, (lambda t: tuple(tt_map[t]) if t in tt_map else parse_team_label(t, tmap))
    if meta.get("team_types") and "eval_teams" in meta:
        tt_map = meta["team_types"]
        tr = list(meta.get("train_teams", []))
        seen_policies = set(p for t in tr for p in parse_team_label(t, meta.get("type_map")))
        ev_pairs = [(t, sum(1 for p in tt_map[t] if p not in seen_policies)) for t in meta["eval_teams"]]
        return ev_pairs, (lambda t: tuple(tt_map[t]))
    if meta.get("type_map") and "eval_teams" in meta:
        tr = list(meta.get("train_teams", []))
        seen_letters = set("".join(tr))
        tmap = dict(meta["type_map"])
        ev_pairs = [(t, sum(1 for c in t if c not in seen_letters)) for t in meta["eval_teams"]]
        return ev_pairs, (lambda t: tuple(tmap[c] for c in t))
    experiment = cfg_full.get("experiment", "odits_m")
    env_name = cfg_full.get("env", spec.env)
    ev_pairs = eval_teams(experiment, env_name, cfg_full.get("eval_set", "all"))
    return ev_pairs, (lambda t: team_types(experiment, env_name, seed, t))


def inference_quality_curve(agent, cfg_full, spec, seed, n_eval=16, max_t=40, meta=None):
    """Section I.4: E[||y_hat_t - y_k||^2], top-1 anchor acc, entropy, and img mass by step t."""
    _, types_of = _diag_eval_context(cfg_full, spec, seed, meta=meta)
    tr_labels = list(agent.train_labels)
    if not tr_labels:
        raise RuntimeError("Agent has no train_labels; cannot evaluate per-team inference curve.")

    with torch.no_grad():
        Z_exec, Y_exec, pw_exec = agent._exec_anchors()
        Z_exec = Z_exec.detach().cpu()
        Y_exec = Y_exec.detach().cpu()
        pw_exec = pw_exec.detach().cpu()
        s_net = to_cpu_copy(agent._ql_s_net())
        v_anc = s_net.embed_v(Z_exec)
    channel = agent._channel(cpu=True)
    actor = agent.make_eval_actor("L", None)

    y_err_t = [[] for _ in range(max_t)]
    top1_all_t = [[] for _ in range(max_t)]
    top1_real_t = [[] for _ in range(max_t)]
    ent_t = [[] for _ in range(max_t)]
    img_mass_t = [[] for _ in range(max_t)]
    per_team = {}

    K_r = agent.K_r
    for k, team_str in enumerate(tr_labels):
        t_types = types_of(team_str)
        y_true = Y_exec[k]
        rets, end_errs, end_accs = [], [], []
        for ep in range(int(n_eval)):
            ep_seed = eval_episode_seed(seed, team_str, ep)
            order_rng = np.random.default_rng(ep_seed)
            perm = order_rng.permutation(len(t_types))
            order = tuple(t_types[int(i)] for i in perm)
            env = make_env(spec, order, stable_seed(ep_seed, "env"))
            state = env.reset()
            actor.reset_team(stable_seed(seed, "actor", team_str, "L", ep))
            actor.reset_episode()

            h_id = None
            prev_a = torch.zeros(1, 1, agent.dom.num_actions, dtype=torch.float32)
            L_bias = torch.zeros(1, len(Z_exec), dtype=torch.float32) if channel is not None else None
            S_ch = channel.zero(1, len(Z_exec), torch.device("cpu")) if channel is not None else None
            prev_obs_t = None

            ep_ret = 0.0
            done = False
            t = 0
            last_err, last_acc = 0.0, 0.0
            while not done:
                obs = env.observe(state)
                with torch.no_grad():
                    o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
                    if channel is not None:
                        if prev_obs_t is not None:
                            ll, S_ch, _ = channel.step(prev_obs_t, o[:, 0], Z_exec, S_ch)
                            L_bias = L_bias + ll
                        prev_obs_t = o[:, 0]
                    h_out, h_id = s_net.encode_history(o, prev_a, h_id)
                    y_hat, _, w = posterior_expectation(
                        s_net, h_out[0], Z_exec, Y_exec, pw_exec,
                        kappa=0.0, infer_mode=agent.infer_mode, v_anc=v_anc, bias=L_bias,
                    )
                    w0 = w[0]
                    err = float(((y_hat[0] - y_true) ** 2).sum().item())
                    acc_all = float(int(w0.argmax().item()) == k)
                    acc_real = float(int(w0[:K_r].argmax().item()) == k)
                    ent = float(-(w0 * w0.clamp_min(1e-8).log()).sum().item())
                    im = float(w0[K_r:].sum().item()) if w0.shape[0] > K_r else 0.0
                if t < max_t:
                    y_err_t[t].append(err)
                    top1_all_t[t].append(acc_all)
                    top1_real_t[t].append(acc_real)
                    ent_t[t].append(ent)
                    img_mass_t[t].append(im)
                last_err, last_acc = err, acc_all

                a = actor.act(None, obs)
                prev_a = F.one_hot(torch.tensor([[a]]), agent.dom.num_actions).float()
                state, r, term, trunc, _ = env.step(a)
                ep_ret += float(r)
                done = term or trunc
                t += 1
            rets.append(ep_ret)
            end_errs.append(last_err)
            end_accs.append(last_acc)
        per_team[team_str] = {
            "mean_return": round(float(np.mean(rets)), 2),
            "y_err_end": round(float(np.mean(end_errs)), 4),
            "top1_end": round(float(np.mean(end_accs)), 4),
        }

    curve = {}
    for t in range(max_t):
        if y_err_t[t]:
            curve[str(t)] = {
                "n": len(y_err_t[t]),
                "y_err": round(float(np.mean(y_err_t[t])), 4),
                "top1_all": round(float(np.mean(top1_all_t[t])), 4),
                "top1_real": round(float(np.mean(top1_real_t[t])), 4),
                "entropy": round(float(np.mean(ent_t[t])), 4),
                "img_mass": round(float(np.mean(img_mass_t[t])), 4),
            }
    return {"per_team": per_team, "by_step": curve}


def action_gap_by_steps_to_capture(agent, cfg_full, spec, seed, n_eval=16):
    """Bucket Q_L(s, a1) - Q_L(s, a2) by remaining steps to capture on the 8 real training teams."""
    experiment = cfg_full.get("experiment", "odits_m")
    env_name = cfg_full.get("env", spec.env)
    tr_labels = list(agent.train_labels)
    if not tr_labels:
        raise RuntimeError("Agent has no train_labels; cannot run action gap diagnostic.")

    actor = agent.make_eval_actor("L", None)
    buckets = {
        "1-5": [], "6-15": [], "16-30": [], "31-50": [], "51-80": [], "81-150": [], "timeout": [],
    }

    def _bucket_name(rem):
        if rem <= 5:
            return "1-5"
        if rem <= 15:
            return "6-15"
        if rem <= 30:
            return "16-30"
        if rem <= 50:
            return "31-50"
        if rem <= 80:
            return "51-80"
        return "81-150"

    for team_str in tr_labels:
        t_types = team_types(experiment, env_name, seed, team_str)
        for ep in range(int(n_eval)):
            ep_seed = eval_episode_seed(seed, team_str, ep)
            perm = np.random.default_rng(ep_seed).permutation(len(t_types))
            order = tuple(t_types[int(i)] for i in perm)
            env = make_env(spec, order, stable_seed(ep_seed, "env"))
            state = env.reset()
            actor.reset_team(stable_seed(seed, "actor", team_str, "L", ep))
            if hasattr(actor, "set_episode_team"):
                actor.set_episode_team(order)
            actor.reset_episode()

            gaps = []
            done = False
            captured = False
            while not done:
                obs = env.observe(state)
                with torch.no_grad():
                    o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
                    L_cur = actor.L
                    if actor.channel is not None and len(actor.Z_anc):
                        if actor.prev_obs_t is not None:
                            ll, _, _ = actor.channel.step(actor.prev_obs_t, o[:, 0], actor.Z_anc, actor.S)
                            L_cur = actor.L + ll
                    h_id_step, _ = actor.s_net.encode_history(o, actor.prev_a, actor.h_id)
                    if actor.shared_local_gru:
                        uQ = h_id_step
                    else:
                        uQ, _ = encode_q_seq(actor.Q_L, o, actor.prev_a, actor.h_c)
                    if actor.ql_y_source == "zero":
                        q_vals = q_head(actor.Q_L, uQ[:, 0], torch.zeros(1, actor.cond_dim))
                    elif actor.ql_y_source == "true" and actor._oracle_idx is not None:
                        q_vals = q_head(actor.Q_L, uQ[:, 0], actor.Y_anc[actor._oracle_idx:actor._oracle_idx + 1])
                    elif actor.infer_mode == "direct_regression":
                        y_hat, _, _ = posterior_expectation(
                            actor.s_net, h_id_step[0], actor.Z_anc, actor.Y_anc, actor.p_w,
                            particles=actor.P, Y_part=actor.Y_part, log_imp=actor.log_imp,
                            kappa=actor.kappa, infer_mode=actor.infer_mode, v_anc=actor.v_anc, bias=L_cur,
                        )
                        q_vals = q_head(actor.Q_L, uQ[:, 0], y_hat)
                    else:
                        _, _, w = posterior_expectation(
                            actor.s_net, h_id_step[0], actor.Z_anc, actor.Y_anc, actor.p_w,
                            particles=actor.P, Y_part=actor.Y_part, log_imp=actor.log_imp,
                            kappa=actor.kappa, infer_mode=actor.infer_mode, v_anc=actor.v_anc, bias=L_cur,
                        )
                        Y_all = (
                            torch.cat([actor.Y_anc, actor.Y_part], dim=0)
                            if actor.P is not None and actor.kappa > 0.0
                            else actor.Y_anc
                        )
                        q_vals = q_posterior_exact(actor.Q_L, uQ[:, 0], Y_all, w)
                    q_sorted = torch.sort(q_vals[0], descending=True).values
                    gaps.append(float((q_sorted[0] - q_sorted[1]).item()))

                a = actor.act(None, obs)
                state, _, term, trunc, _ = env.step(a)
                captured = bool(term)
                done = term or trunc

            T_ep = len(gaps)
            if captured:
                for t_idx, g in enumerate(gaps):
                    buckets[_bucket_name(T_ep - t_idx)].append(g)
            else:
                buckets["timeout"].extend(gaps)

    summary = {}
    for bname, vals in buckets.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            summary[bname] = {
                "n": int(len(arr)),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
            }
        else:
            summary[bname] = {"n": 0, "mean": float("nan"), "median": float("nan")}
    return summary


@torch.no_grad()
def reward_scale_consistency_check(agent, max_states=64):
    """Compare V_G, Q_Omega, and Q_L target value scales on a shared real sample batch."""
    eps = agent.real_buffer.recent_list(8)
    if not eps:
        return {}
    batch = agent._collate_episodes(eps)
    valid = batch["mask"].nonzero()
    if len(valid) == 0:
        return {}
    if len(valid) > int(max_states):
        valid = valid[:int(max_states)]

    bi, ti = valid[:, 0], valid[:, 1]
    keys = batch["keys_full"][bi, ti]
    z_ep = batch["z_codes"][bi].detach()
    tm_seq = agent.env_model.teammate_features(batch["keys_full"][:, :-1])
    mates_oh = F.one_hot(batch["mates"], agent.dom.num_actions).float()
    _, s_dg_all, _ = agent.behavior.D_G.forward_seq(tm_seq, mates_oh, batch["z_codes"].detach())
    sd = s_dg_all[bi, ti].reshape(len(valid), -1)

    agent.V_G.eval()
    agent.Q_omega.eval()
    vg_vals = agent.V_G.value(agent.env_model.value_features(keys), z_ep, sd)
    q_om_vals = agent.Q_omega(agent.env_model.state_features(keys), sd, z_ep)

    Z_exec, Y_exec, pw_exec = agent._exec_anchors()
    Y_anc = Z_exec if agent.infer_mode == "behavior_mean" else agent.response.Y_bar
    true_cond = Y_anc[batch["anchor_idx"].clamp_min(0)].detach() if agent.ql_y_source == "true" else None
    ql_tgts = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent._ql_s_net(), agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, Z_exec, Y_exec, pw_exec, sigma_y=agent._sigma_y(), gamma=agent.gamma,
        n_step=int(agent.cfg.get("ql_nstep", 5)), K=2, M_cont=2,
        zero_cond=(agent.ql_y_source == "zero"),
        reward_mode=agent.reward_mode, true_cond=true_cond,
        reward_scale=agent.reward_scale, tail_source=agent.ql_tail_source,
        real_taken_action=agent.ql_real_taken_action,
        shaping_weight=agent.ql_shaping_weight, Q_omega=agent.Q_omega, generator=agent.gen,
    )

    def _stats(t):
        return {
            "mean": round(float(t.mean().item()), 4),
            "min": round(float(t.min().item()), 4),
            "max": round(float(t.max().item()), 4),
        }

    return {"V_G": _stats(vg_vals), "Q_Omega": _stats(q_om_vals), "Q_L_target": _stats(ql_tgts)}


@torch.no_grad()
def one_step_model_bias_diagnostic(agent, meta=None, K_mc=8, max_eps_per_team=16):
    """Per-team 1-step real vs model TD target bias and D_G teammate prediction accuracy."""
    agent.Q_L_target.eval()
    agent.behavior.D_G.eval()
    tmap = (meta or {}).get("type_map") or {}
    tt_map = (meta or {}).get("team_types") or {}
    A = agent.dom.num_actions
    dev = agent.device
    out = {}
    for k in range(agent.K_r):
        eps = list(agent.real_buffer.by_team[k])[-int(max_eps_per_team):]
        if not eps:
            continue
        batch = agent._collate_episodes(eps)
        valid = (batch["mask"] > 0.5).nonzero()
        if len(valid) == 0:
            continue
        bi, ti = valid[:, 0], valid[:, 1]
        S = len(bi)
        tm_seq = agent.env_model.teammate_features(batch["keys_full"][:, :-1])
        mates_oh = F.one_hot(batch["mates"], A).float()
        logits_dg, s_dg_all, _ = agent.behavior.D_G.forward_seq(tm_seq, mates_oh, batch["z_codes"].detach())
        dg_acc = float((logits_dg.argmax(dim=-1)[bi, ti] == batch["mates"][bi, ti]).float().mean().item())

        uQt, _ = encode_q_seq(agent.Q_L_target, batch["obs_full"], batch["prev_a_full"])
        tc = agent.response.Y_bar[k:k + 1].detach()
        v_next_real = q_head(agent.Q_L_target, uQt[bi, ti + 1], tc.expand(S, -1)).max(dim=-1).values
        y_real = batch["rew"][bi, ti] + agent.gamma * (1.0 - batch["term"][bi, ti]) * v_next_real

        cur = batch["keys_full"][bi, ti].repeat_interleave(int(K_mc), 0)
        a_t = batch["act"][bi, ti].repeat_interleave(int(K_mc), 0)
        z_ep = batch["z_codes"][bi].detach().repeat_interleave(int(K_mc), 0)
        s_dg = s_dg_all[bi, ti].repeat_interleave(int(K_mc), 0)
        hQ = uQt[bi, ti].repeat_interleave(int(K_mc), 0)[None].contiguous()
        gen = torch.Generator(device=dev).manual_seed(123 + k)

        mates_m, _ = agent.behavior.D_G.sample_from_state(
            agent.env_model.teammate_features(cur), s_dg, z_ep, generator=gen,
        )
        nxt_m, r_m, tm_m, _ = agent.env_model.step(
            cur, torch.cat([a_t[:, None], mates_m], dim=-1),
            reward_scale=agent.reward_scale, reward_mode=agent.reward_mode,
            member_idx=None, generator=gen,
        )
        o_m = agent.env_model.local_obs(nxt_m)[:, None]
        pv_m = F.one_hot(a_t, A).float()[:, None]
        uQ_m, _ = encode_q_seq(agent.Q_L_target, o_m, pv_m, hQ)
        v_next_m = q_head(agent.Q_L_target, uQ_m[:, 0], tc.expand(S * int(K_mc), -1)).max(dim=-1).values
        y_mod = (r_m + agent.gamma * (~tm_m).float() * v_next_m).reshape(S, int(K_mc)).mean(dim=1)

        diff = y_real - y_mod
        lbl = agent.train_labels[k] if k < len(agent.train_labels) else str(k)
        pol = tmap.get(lbl[0], lbl) if lbl else str(k)
        out[lbl] = {
            "policy": pol,
            "n": int(S),
            "dg_acc": round(dg_acc, 4),
            "y_real_mean": round(float(y_real.mean().item()), 5),
            "y_mod_mean": round(float(y_mod.mean().item()), 5),
            "bias_real_minus_mod": round(float(diff.mean().item()), 5),
            "mae": round(float(diff.abs().mean().item()), 4),
        }
    return out


def eval_conditions_gl_g(agent, cfg_full, spec, seed, n_eval=16, meta=None):
    ev_list, types_of = _diag_eval_context(cfg_full, spec, seed, meta=meta)
    out = {}
    for cond in ("L", "GL", "G"):
        actor = agent.make_eval_actor(cond, None)
        seen_vals, unseen_vals = [], []
        for team_str, unseen in ev_list:
            t_types = types_of(team_str)
            if not getattr(actor, "episode_independent", False):
                actor.reset_team(stable_seed(seed, "actor", team_str, cond))
            rets = []
            for ep in range(int(n_eval)):
                ep_seed = eval_episode_seed(seed, team_str, ep)
                order_rng = np.random.default_rng(ep_seed)
                perm = order_rng.permutation(len(t_types))
                order = tuple(t_types[int(i)] for i in perm)
                env = make_env(spec, order, stable_seed(ep_seed, "env"))
                state = env.reset()
                if getattr(actor, "episode_independent", False):
                    actor.reset_team(stable_seed(seed, "actor", team_str, cond, ep))
                if hasattr(actor, "set_episode_team"):
                    actor.set_episode_team(order)
                actor.reset_episode()
                ep_ret, done = 0.0, False
                while not done:
                    key = state.key
                    obs = env.observe(state)
                    a = actor.act(key if cond.startswith("G") else None, obs)
                    state, r, term, trunc, mates = env.step(a)
                    if cond.startswith("G"):
                        actor.observe(key, a, mates, state.key)
                    ep_ret += float(r)
                    done = term or trunc
                rets.append(ep_ret)
            mval = float(np.mean(rets))
            (seen_vals if unseen == 0 else unseen_vals).append(mval)
        s_m = float(np.mean(seen_vals)) if seen_vals else float("nan")
        u_m = float(np.mean(unseen_vals)) if unseen_vals else float("nan")
        a_m = float(np.mean(seen_vals + unseen_vals))
        out[cond] = {"seen": round(s_m, 2), "unseen": round(u_m, 2), "all": round(a_m, 2)}
    return out


def svd_refit_displacement_diagnostic(agent, diag_jsonl_path=None, seed=0):
    """Measure immediate Procrustes label displacement and log correlation with eval drops."""
    resp = agent.response
    S_ref = resp.S_ref
    if S_ref is None and agent._ref_raw_eps:
        S_ref = ResponseSpace.build_ref_episodes(
            agent._ref_raw_eps, max_steps=int(agent.cfg.get("ref_size", 512)),
            num_actions=agent.dom.num_actions, num_teammates=agent.dom.N, device=agent.device,
        )
    if S_ref is None or resp.V_d is None:
        raise RuntimeError("Checkpoint has no S_ref or SVD basis V_d.")

    K_r = agent.K_r
    Z_all = resp.all_codes(agent.behavior.Z_real).detach()
    p_w = resp.p_w.detach().to(agent.device)
    Y_old_real = resp.Y_bar[:K_r].detach().clone()
    centroid = Y_old_real.mean(dim=0, keepdim=True)
    anchor_diam = float((Y_old_real - centroid).norm(dim=-1).mean().item())

    probe = ResponseSpace(
        K_r, resp.z_dim, resp.d_y, agent.device,
        svd_energy_thresh=resp.svd_energy_thresh, w_img_max=resp.w_img_max,
        use_target_for_svd=resp.use_target_for_svd,
    )
    probe.V_d = resp.V_d.detach().clone()
    probe.a_bar = resp.a_bar.detach().clone()
    probe.d_eff = int(resp.d_eff)
    probe.q_scale = float(resp.q_scale)
    probe.Y_bar = resp.Y_bar.detach().clone()
    probe.p_w = p_w.clone()

    with torch.no_grad():
        Y_new, _ = probe.fit_svd(
            agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_all,
            p_w, S_ref, reset_scale=False, global_step=agent.total_steps, freeze_basis=False,
        )
    Y_new_real = Y_new[:K_r]
    disp_vec = Y_new_real - Y_old_real
    disp_frob_rel = float(disp_vec.norm().item() / max(float(Y_old_real.norm().item()), 1e-8))
    disp_mean_abs = float(disp_vec.norm(dim=-1).mean().item())
    disp_max_abs = float(disp_vec.norm(dim=-1).max().item())
    disp_over_diam = disp_mean_abs / max(anchor_diam, 1e-8)

    pa_cos, pa_deg = _principal_angles_deg(resp.V_d[:, :resp.d_eff], probe.V_d[:, :probe.d_eff])
    out = {
        "y_disp_frob_rel": round(disp_frob_rel, 4),
        "y_disp_over_diam": round(disp_over_diam, 4),
        "y_disp_mean_abs": round(disp_mean_abs, 4),
        "y_disp_max_abs": round(disp_max_abs, 4),
        "anchor_diam": round(anchor_diam, 4),
        "refit_energy": round(probe.last_svd_energy, 4),
        "stored_energy": round(resp.last_svd_energy, 4),
        "pa_deg_max": max(pa_deg) if pa_deg else None,
    }

    if diag_jsonl_path and os.path.exists(diag_jsonl_path):
        rows = []
        with open(diag_jsonl_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        rows = [r for r in rows if int(r.get("global_step", 0)) >= 300000 and "all_mean_return" in r]
        if len(rows) >= 4:
            svde = np.asarray([float(r.get("svd_energy", 0.0)) for r in rows], dtype=np.float64)
            rets = np.asarray([float(r["all_mean_return"]) for r in rows], dtype=np.float64)
            d_ref = np.diff([int(r.get("svd_refits", 0)) for r in rows])
            d_ret = np.diff(rets)
            def _corr(a, b):
                if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
                    return None
                return round(float(np.corrcoef(a, b)[0, 1]), 4)
            out["log_corr"] = {
                "n_ckpts": len(rows),
                "corr_svdE_vs_ret": _corr(svde, rets),
                "corr_svdE_lag_vs_dret": _corr(svde[:-1], d_ret),
                "corr_drefits_vs_dret": _corr(d_ref, d_ret),
                "corr_drefits_vs_abs_dret": _corr(d_ref, np.abs(d_ret)),
                "svdE_mean": round(float(svde.mean()), 4),
                "svdE_min": round(float(svde.min()), 4),
            }
    return out


def imagination_coverage_diagnostic(agent, cfg_full, spec, seed, n_eval=8, autodecode_steps=60, max_t=40, meta=None):
    """Section 5.3 (1) global-autodecoding coverage, inference error vs y*, and imagined mass on unseen teams."""
    ev_list, types_of = _diag_eval_context(cfg_full, spec, seed, meta=meta)
    unseen_list = [(t, nu) for t, nu in ev_list if nu > 0]
    if not unseen_list:
        raise RuntimeError("No unseen teams found.")

    dev = agent.device
    K_r, K = agent.K_r, agent.response.K
    K_g = agent.response.K_g
    A = agent.dom.num_actions
    lam_z = float(agent.cfg.get("lambda_z", 1e-3))

    with torch.no_grad():
        Z_all = agent.response.all_codes(agent.behavior.Z_real).detach().to(dev)
        Y_all = agent.response.Y_bar.detach().to(dev)
        Z_exec, Y_exec, pw_exec = agent._exec_anchors()
        Z_exec = Z_exec.detach().to(dev)
        Y_exec = Y_exec.detach().to(dev)
        pw_exec = pw_exec.detach().to(dev)
        s_eval = agent._ql_s_net().to(dev)
        s_eval.eval()
        v_anc = s_eval.embed_v(Z_exec)

    actor = agent.make_eval_actor("L", None)
    channel = agent._channel(cpu=False)

    by_step_err = {t: [] for t in (0, 5, 10, 20, max_t - 1)}
    by_step_norm = {t: [] for t in (0, 5, 10, 20, max_t - 1)}
    by_step_imass = {t: [] for t in (0, 5, 10, 20, max_t - 1)}
    per_team = {}

    dg_req = [p.requires_grad for p in agent.behavior.D_G.parameters()]
    for p in agent.behavior.D_G.parameters():
        p.requires_grad_(False)
    agent.behavior.D_G.eval()

    try:
        for team_str, _ in unseen_list:
            t_types = types_of(team_str)
            ep_recs, rets = [], []
            for ep in range(int(n_eval)):
                ep_seed = eval_episode_seed(seed, team_str, ep)
                order_rng = np.random.default_rng(ep_seed)
                perm = order_rng.permutation(len(t_types))
                order = tuple(t_types[int(i)] for i in perm)
                env = make_env(spec, order, stable_seed(ep_seed, "env"))
                state = env.reset()
                actor.reset_team(stable_seed(seed, "actor", team_str, "L", ep))
                actor.reset_episode()
                keys_ep, mates_ep, obs_ep, acts_ep = [state.key], [], [], []
                ep_ret, done = 0.0, False
                while not done:
                    obs = env.observe(state)
                    obs_ep.append(np.asarray(obs, dtype=np.float32))
                    a = actor.act(None, obs)
                    acts_ep.append(int(a))
                    state, r, term, trunc, mates = env.step(a)
                    keys_ep.append(state.key)
                    mates_ep.append(tuple(int(m) for m in mates))
                    ep_ret += float(r)
                    done = term or trunc
                obs_ep.append(np.asarray(env.observe(state), dtype=np.float32))
                rets.append(ep_ret)
                ep_recs.append({
                    "keys": np.asarray(keys_ep, dtype=np.int64),
                    "mates": np.asarray(mates_ep, dtype=np.int64),
                    "obs": np.asarray(obs_ep, dtype=np.float32),
                    "act": np.asarray(acts_ep, dtype=np.int64),
                })

            keys_arr, lengths = pad_sequences([e["keys"][:-1] for e in ep_recs], dtype=np.int64)
            mates_arr, _ = pad_sequences([e["mates"] for e in ep_recs], dtype=np.int64)
            B_ep, T_ep = mates_arr.shape[:2]
            keys_t = torch.as_tensor(keys_arr, dtype=torch.long, device=dev)
            mates_t = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
            len_t = torch.as_tensor(lengths, dtype=torch.long, device=dev)
            mask = (torch.arange(T_ep, device=dev)[None, :] < len_t[:, None]).float()
            mates_oh = F.one_hot(mates_t, A).float()
            with torch.no_grad():
                tm_feats = agent.env_model.teammate_features(keys_t)
                best_nll, best_idx = float("inf"), 0
                for k_i in range(K):
                    z_k = Z_all[k_i:k_i + 1].expand(B_ep, -1)
                    lg, _, _ = agent.behavior.D_G.forward_seq(tm_feats, mates_oh, z_k)
                    ce = F.cross_entropy(lg.reshape(-1, A), mates_t.reshape(-1), reduction="none").reshape(B_ep, T_ep, -1).mean(dim=-1)
                    nll = float(((ce * mask).sum() / mask.sum().clamp_min(1.0)).item())
                    if nll < best_nll:
                        best_nll, best_idx = nll, k_i

            z_opt = Z_all[best_idx].detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z_opt], lr=0.05)
            for _ in range(int(autodecode_steps)):
                lg, _, _ = agent.behavior.D_G.forward_seq(tm_feats, mates_oh, z_opt[None].expand(B_ep, -1))
                ce = F.cross_entropy(lg.reshape(-1, A), mates_t.reshape(-1), reduction="none").reshape(B_ep, T_ep, -1).mean(dim=-1)
                loss = (ce * mask).sum() / mask.sum().clamp_min(1.0) + lam_z * (z_opt ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()

            with torch.no_grad():
                z_star = z_opt.detach()
                y_star_t, rel_res_t = agent.response.project(
                    agent.Q_omega, agent.behavior.D_G, agent.env_model, z_star[None],
                )
                y_star = y_star_t[0]
                y_norm_sq = max(float((y_star ** 2).sum().item()), 1e-8)

                d_y_all = torch.norm(Y_all - y_star[None, :], dim=-1)
                d_z_all = torch.norm(Z_all - z_star[None, :], dim=-1)
                y_dist_real = float(d_y_all[:K_r].min().item())
                y_dist_all = float(d_y_all.min().item())
                z_dist_real = float(d_z_all[:K_r].min().item())
                z_dist_all = float(d_z_all.min().item())
                best_y_anchor = int(d_y_all.argmin().item())

                batch_l = agent._collate_episodes([
                    dict(
                        e,
                        rew=np.zeros(len(e["act"]), dtype=np.float32),
                        term=np.zeros(len(e["act"]), dtype=np.float32),
                        team_id=0, anchor_idx=0, z_code=None, is_real=True,
                    )
                    for e in ep_recs
                ])
                L_bias = None
                if channel is not None and agent.behavior.D_loc_ev is not None:
                    L_bias = sequence_L_rec(
                        agent.geom, agent.behavior.D_loc_ev, batch_l["obs_full"],
                        batch_l["lengths"], Z_exec, float(agent.cfg.get("loglik_eps", 0.01)),
                    )[:, :T_ep]
                h_id, _ = s_eval.encode_history(batch_l["obs"], batch_l["prev_a"])
                y_hat, _, w = posterior_expectation(
                    s_eval, h_id, Z_exec, Y_exec, pw_exec,
                    kappa=0.0, infer_mode=agent.infer_mode, v_anc=v_anc, bias=L_bias,
                )
                errs = ((y_hat - y_star[None, None, :]) ** 2).sum(dim=-1)  # [B, T]
                imass = w[:, :, K_r:].sum(dim=-1) if w.shape[-1] > K_r else torch.zeros_like(errs)

                end_errs, end_imass = [], []
                for b_i, L_i in enumerate(lengths):
                    t_e = max(0, int(L_i) - 1)
                    end_errs.append(float(errs[b_i, t_e].item()))
                    end_imass.append(float(imass[b_i, t_e].item()))
                    for t_p in by_step_err:
                        if t_p < int(L_i):
                            ev = float(errs[b_i, t_p].item())
                            by_step_err[t_p].append(ev)
                            by_step_norm[t_p].append(ev / y_norm_sq)
                            by_step_imass[t_p].append(float(imass[b_i, t_p].item()))

                is_homo = len(set(t_types)) == 1
                per_team[team_str] = {
                    "homo": is_homo,
                    "ret": round(float(np.mean(rets)), 2),
                    "y_dist_real": round(y_dist_real, 4),
                    "y_dist_all": round(y_dist_all, 4),
                    "y_dist_red": round((y_dist_real - y_dist_all) / max(y_dist_real, 1e-8), 4),
                    "z_dist_real": round(z_dist_real, 4),
                    "z_dist_all": round(z_dist_all, 4),
                    "best_anchor": best_y_anchor,
                    "best_is_img": bool(best_y_anchor >= K_r),
                    "y_err_end": round(float(np.mean(end_errs)), 4),
                    "y_err_norm_end": round(float(np.mean(end_errs)) / y_norm_sq, 4),
                    "img_mass_end": round(float(np.mean(end_imass)), 4),
                    "y_star_rel_res": round(float(rel_res_t.item()), 4),
                }
    finally:
        for p, rq in zip(agent.behavior.D_G.parameters(), dg_req):
            p.requires_grad_(rq)

    def _agg(items):
        if not items:
            return {}
        return {
            "n": len(items),
            "ret": round(float(np.mean([v["ret"] for v in items])), 2),
            "y_dist_real": round(float(np.mean([v["y_dist_real"] for v in items])), 4),
            "y_dist_all": round(float(np.mean([v["y_dist_all"] for v in items])), 4),
            "y_dist_red": round(float(np.mean([v["y_dist_red"] for v in items])), 4),
            "z_dist_real": round(float(np.mean([v["z_dist_real"] for v in items])), 4),
            "z_dist_all": round(float(np.mean([v["z_dist_all"] for v in items])), 4),
            "frac_best_img": round(float(np.mean([1.0 if v["best_is_img"] else 0.0 for v in items])), 3),
            "y_err_end": round(float(np.mean([v["y_err_end"] for v in items])), 4),
            "y_err_norm_end": round(float(np.mean([v["y_err_norm_end"] for v in items])), 4),
            "img_mass_end": round(float(np.mean([v["img_mass_end"] for v in items])), 4),
        }

    all_v = list(per_team.values())
    by_step = {
        str(t): {
            "n": len(by_step_err[t]),
            "y_err": round(float(np.mean(by_step_err[t])), 4) if by_step_err[t] else None,
            "y_err_norm": round(float(np.mean(by_step_norm[t])), 4) if by_step_norm[t] else None,
            "img_mass": round(float(np.mean(by_step_imass[t])), 4) if by_step_imass[t] else None,
        }
        for t in sorted(by_step_err.keys())
    }
    return {
        "K_r": K_r,
        "K_g": K_g,
        "coverage_summary": {
            "all_unseen": _agg(all_v),
            "homo_unseen": _agg([v for v in all_v if v["homo"]]),
            "hetero_unseen": _agg([v for v in all_v if not v["homo"]]),
        },
        "by_step": by_step,
        "per_team": per_team,
    }


def inference_cost_diagnostic(agent, cfg_full, spec, seed, n_eval=32, meta=None):
    """Compare inferred vs oracle (true y_k) returns on the SAME Q_L weights over tr8."""
    _, types_of = _diag_eval_context(cfg_full, spec, seed, meta=meta)
    tr_labels = list(agent.train_labels)
    if not tr_labels:
        raise RuntimeError("Agent has no train_labels.")

    orig_src = agent.ql_y_source
    results = {}
    try:
        for mode_name, src_val in (("inferred", "inferred"), ("oracle", "true")):
            agent.ql_y_source = src_val
            actor = agent.make_eval_actor("L", None)
            per_t = {}
            for team_str in tr_labels:
                t_types = types_of(team_str)
                rets = []
                for ep in range(int(n_eval)):
                    ep_seed = eval_episode_seed(seed, team_str, ep)
                    order_rng = np.random.default_rng(ep_seed)
                    perm = order_rng.permutation(len(t_types))
                    order = tuple(t_types[int(i)] for i in perm)
                    env = make_env(spec, order, stable_seed(ep_seed, "env"))
                    state = env.reset()
                    actor.reset_team(stable_seed(seed, "actor", team_str, "L", ep))
                    if hasattr(actor, "set_episode_team"):
                        actor.set_episode_team(order)
                    actor.reset_episode()
                    ep_ret, done = 0.0, False
                    while not done:
                        a = actor.act(None, env.observe(state))
                        state, r, term, trunc, _ = env.step(a)
                        ep_ret += float(r)
                        done = term or trunc
                    rets.append(ep_ret)
                per_t[team_str] = round(float(np.mean(rets)), 2)
            results[mode_name] = per_t
    finally:
        agent.ql_y_source = orig_src

    inf_m = float(np.mean(list(results["inferred"].values())))
    ora_m = float(np.mean(list(results["oracle"].values())))
    per_team_diff = {
        t: {
            "inferred": results["inferred"][t],
            "oracle": results["oracle"][t],
            "cost": round(results["oracle"][t] - results["inferred"][t], 2),
        }
        for t in tr_labels
    }
    return {
        "inferred_tr8": round(inf_m, 2),
        "oracle_tr8": round(ora_m, 2),
        "inference_cost": round(ora_m - inf_m, 2),
        "per_team": per_team_diff,
    }


@torch.no_grad()
def real_model_traj_inference_diagnostic(agent, n_episodes=16, max_t=40):
    """Shortcut-fix sanity check: feed model-generated trajectories of real anchors (D_G(.|s, z_k) in M_hat)
    into s_net over ALL K = K_r + K_g anchors and verify posterior remains on the true real anchor k."""
    if not agent.init_keys:
        raise RuntimeError("Agent has no init_keys to roll out model trajectories.")
    dev = agent.device
    K_r = int(agent.K_r)
    K_g = int(agent.response.K_g)
    H = int(agent.cfg.get("img_horizon", 40))
    eps = float(agent.cfg.get("img_eps", 0.25))
    A = agent.dom.num_actions

    Z_exec, Y_exec, pw_exec = agent._exec_anchors()
    Z_exec = Z_exec.detach().to(dev)
    Y_exec = Y_exec.detach().to(dev)
    pw_exec = pw_exec.detach().to(dev)
    Z_all = agent.response.all_codes(agent.behavior.Z_real).detach().to(dev)

    s_eval = agent._ql_s_net().to(dev)
    s_eval.eval()
    agent.Q_L.eval()
    agent.behavior.D_G.eval()
    v_anc = s_eval.embed_v(Z_exec)
    channel = agent._channel(cpu=False)

    init_list = list(agent.init_keys)
    all_top1_all, all_top1_real, all_real_mass, all_true_prob, all_img_mass = [], [], [], [], []
    per_anchor = {}

    for k in range(K_r):
        s0_idx = agent.rng.integers(len(init_list), size=int(n_episodes))
        keys = torch.stack([init_list[int(i)] for i in s0_idx], dim=0).to(dev)
        z_ep = Z_all[k:k + 1].expand(int(n_episodes), -1)

        obs_seq = [agent.env_model.local_obs(keys).cpu().numpy()]
        act_seq = []
        active = torch.ones(int(n_episodes), dtype=torch.bool, device=dev)
        alive_steps = np.zeros(int(n_episodes), dtype=np.int64)

        h_id = torch.zeros((1, int(n_episodes), agent.id_hidden), device=dev)
        h_c = torch.zeros((1, int(n_episodes), agent.c_hidden), device=dev)
        prev_a = torch.zeros((int(n_episodes), 1, A), device=dev)
        s_dg = agent.behavior.D_G.zero_state(int(n_episodes), device=dev)

        for t in range(min(H, int(max_t))):
            if not active.any():
                break
            obs_t = agent.env_model.local_obs(keys)
            h_id_out, h_id = s_eval.encode_history(obs_t[:, None, :], prev_a, h_id)
            if agent.shared_local_gru:
                uQ = h_id_out
            else:
                uQ, h_c = encode_q_seq(agent.Q_L, obs_t[:, None, :], prev_a, h_c)
            w_act = posterior_weights(s_eval, h_id_out[:, 0], Z_exec, pw_exec, v_anc=v_anc)
            q_vals = q_posterior_exact(agent.Q_L, uQ[:, 0], Y_exec, w_act)
            greedy_a = q_vals.argmax(dim=-1)
            rand_a = torch.randint(A, (int(n_episodes),), device=dev, generator=agent.gen)
            do_rand = torch.rand(int(n_episodes), device=dev, generator=agent.gen) < eps
            a_t = torch.where(do_rand, rand_a, greedy_a)

            tm_feats = agent.env_model.teammate_features(keys)
            mates_t, _ = agent.behavior.D_G.sample_from_state(tm_feats, s_dg, z_ep, generator=agent.gen)
            s_dg = agent.behavior.D_G.advance_step(tm_feats, F.one_hot(mates_t, A).float(), z_ep, s_dg)

            joint = torch.cat([a_t[:, None], mates_t], dim=-1)
            nxt_keys, _, term_t, u_t = agent.env_model.step(
                keys, joint, reward_scale=agent.reward_scale, reward_mode=agent.reward_mode, generator=agent.gen,
            )
            high_u = (u_t > agent.u_trunc) & (t >= 1)
            step_valid = active & (~high_u)
            alive_steps += step_valid.cpu().numpy().astype(np.int64)
            act_seq.append(a_t.cpu().numpy())
            obs_seq.append(agent.env_model.local_obs(nxt_keys).cpu().numpy())
            active = step_valid & (~term_t)
            keys = nxt_keys
            prev_a = F.one_hot(a_t[:, None], A).float()

        ep_recs = []
        for b in range(int(n_episodes)):
            L_b = int(alive_steps[b])
            if L_b < 2:
                continue
            ep_recs.append({
                "obs": np.stack([obs_seq[t][b] for t in range(L_b + 1)], axis=0).astype(np.float32),
                "act": np.asarray([act_seq[t][b] for t in range(L_b)], dtype=np.int64),
            })
        if not ep_recs:
            continue

        obs_arr, lengths = pad_sequences([e["obs"][:-1] for e in ep_recs])
        obs_full_arr, _ = pad_sequences([e["obs"] for e in ep_recs])
        act_arr, _ = pad_sequences([e["act"] for e in ep_recs], dtype=np.int64)
        B_e, T_e = act_arr.shape
        obs_b = torch.as_tensor(obs_arr, dtype=torch.float32, device=dev)
        obs_full_b = torch.as_tensor(obs_full_arr, dtype=torch.float32, device=dev)
        act_b = torch.as_tensor(act_arr, dtype=torch.long, device=dev)
        len_b = torch.as_tensor(lengths, dtype=torch.long, device=dev)
        prev_ab = torch.zeros((B_e, T_e, A), dtype=torch.float32, device=dev)
        if T_e > 1:
            prev_ab[:, 1:] = F.one_hot(act_b[:, :-1], A).float()

        L_bias = None
        if channel is not None and agent.behavior.D_loc_ev is not None:
            L_bias = sequence_L_rec(
                agent.geom, agent.behavior.D_loc_ev, obs_full_b,
                len_b, Z_exec, float(agent.cfg.get("loglik_eps", 0.01)),
            )[:, :T_e]

        h_id_seq, _ = s_eval.encode_history(obs_b, prev_ab)
        _, _, w_seq = posterior_expectation(
            s_eval, h_id_seq, Z_exec, Y_exec, pw_exec,
            kappa=0.0, infer_mode=agent.infer_mode, v_anc=v_anc, bias=L_bias,
        )

        k_t1_all, k_t1_real, k_rm, k_tp, k_im = [], [], [], [], []
        for b_i, L_i in enumerate(lengths):
            w_end = w_seq[b_i, max(0, int(L_i) - 1)]
            k_t1_all.append(float(int(w_end.argmax().item()) == k))
            k_t1_real.append(float(int(w_end[:K_r].argmax().item()) == k))
            k_rm.append(float(w_end[:K_r].sum().item()))
            k_tp.append(float(w_end[k].item()))
            k_im.append(float(w_end[K_r:].sum().item()) if w_end.shape[0] > K_r else 0.0)

        lbl = agent.train_labels[k] if k < len(agent.train_labels) else f"k{k}"
        per_anchor[lbl] = {
            "n_eps": len(ep_recs),
            "top1_all": round(float(np.mean(k_t1_all)), 4),
            "top1_real": round(float(np.mean(k_t1_real)), 4),
            "real_mass_end": round(float(np.mean(k_rm)), 4),
            "true_prob_end": round(float(np.mean(k_tp)), 4),
            "img_mass_end": round(float(np.mean(k_im)), 4),
        }
        all_top1_all.extend(k_t1_all)
        all_top1_real.extend(k_t1_real)
        all_real_mass.extend(k_rm)
        all_true_prob.extend(k_tp)
        all_img_mass.extend(k_im)

    return {
        "K_r": K_r,
        "K_g": K_g,
        "n_eps_total": len(all_top1_all),
        "top1_all": round(float(np.mean(all_top1_all)), 4) if all_top1_all else None,
        "top1_real": round(float(np.mean(all_top1_real)), 4) if all_top1_real else None,
        "real_mass_end": round(float(np.mean(all_real_mass)), 4) if all_real_mass else None,
        "true_prob_end": round(float(np.mean(all_true_prob)), 4) if all_true_prob else None,
        "img_mass_end": round(float(np.mean(all_img_mass)), 4) if all_img_mass else None,
        "per_anchor": per_anchor,
    }


def gap_posterior_concentration(agent, cfg_full, spec, seed, n_eval=16, max_t=40, meta=None):
    """Measure per-step posterior mass on same-gap training anchors for gap-seen teams (FYR/FYL/FYU, dev FXU)."""
    ev_list, types_of = _diag_eval_context(cfg_full, spec, seed, meta=meta)
    tr_labels = list(agent.train_labels)
    if not tr_labels:
        raise RuntimeError("Agent has no train_labels.")

    def _gap_of(pol):
        if pol in ("FXR", "FYR"):
            return "R"
        if pol in ("FXL", "FYL"):
            return "L"
        if pol in ("FXU", "FYU"):
            return "U"
        if pol == "FXD":
            return "D"
        return None

    tr_gaps = {}
    for k, lbl in enumerate(tr_labels):
        tt = types_of(lbl)
        if len(set(tt)) == 1:
            g = _gap_of(tt[0])
            if g is not None:
                tr_gaps.setdefault(g, []).append(k)

    targets = []
    for t_str, nu in ev_list:
        if nu == 0:
            continue
        tt = types_of(t_str)
        if len(set(tt)) == 1:
            g = _gap_of(tt[0])
            if g is not None and g in tr_gaps:
                targets.append((t_str, g, tr_gaps[g]))
    if not targets:
        return {"targets": {}, "message": "no gap-seen unseen teams in eval set"}

    with torch.no_grad():
        Z_exec, Y_exec, pw_exec = agent._exec_anchors()
        Z_exec = Z_exec.detach().cpu()
        Y_exec = Y_exec.detach().cpu()
        pw_exec = pw_exec.detach().cpu()
        s_net = to_cpu_copy(agent._ql_s_net())
        v_anc = s_net.embed_v(Z_exec)
    channel = agent._channel(cpu=True)
    actor = agent.make_eval_actor("L", None)
    K_r = agent.K_r

    out = {}
    for t_str, gap, match_ks in targets:
        t_types = types_of(t_str)
        match_set = set(match_ks)
        by_step_mass = [[] for _ in range(max_t)]
        by_step_top1 = [[] for _ in range(max_t)]
        end_mass, end_top1, rets = [], [], []
        for ep in range(int(n_eval)):
            ep_seed = eval_episode_seed(seed, t_str, ep)
            perm = np.random.default_rng(ep_seed).permutation(len(t_types))
            order = tuple(t_types[int(i)] for i in perm)
            env = make_env(spec, order, stable_seed(ep_seed, "env"))
            state = env.reset()
            actor.reset_team(stable_seed(seed, "actor", t_str, "L", ep))
            actor.reset_episode()
            h_id = None
            prev_a = torch.zeros(1, 1, agent.dom.num_actions, dtype=torch.float32)
            L_bias = torch.zeros(1, len(Z_exec), dtype=torch.float32) if channel is not None else None
            S_ch = channel.zero(1, len(Z_exec), torch.device("cpu")) if channel is not None else None
            prev_obs_t = None
            ep_ret, done, t = 0.0, False, 0
            last_m, last_t1 = 0.0, 0.0
            while not done:
                obs = env.observe(state)
                with torch.no_grad():
                    o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
                    if channel is not None:
                        if prev_obs_t is not None:
                            ll, S_ch, _ = channel.step(prev_obs_t, o[:, 0], Z_exec, S_ch)
                            L_bias = L_bias + ll
                        prev_obs_t = o[:, 0]
                    h_out, h_id = s_net.encode_history(o, prev_a, h_id)
                    _, _, w = posterior_expectation(
                        s_net, h_out[0], Z_exec, Y_exec, pw_exec,
                        kappa=0.0, infer_mode=agent.infer_mode, v_anc=v_anc, bias=L_bias,
                    )
                    w0 = w[0]
                    m_same = float(sum(w0[k].item() for k in match_ks))
                    top1_same = float(int(w0[:K_r].argmax().item()) in match_set)
                if t < max_t:
                    by_step_mass[t].append(m_same)
                    by_step_top1[t].append(top1_same)
                last_m, last_t1 = m_same, top1_same
                a = actor.act(None, obs)
                prev_a = F.one_hot(torch.tensor([[a]]), agent.dom.num_actions).float()
                state, r, term, trunc, _ = env.step(a)
                ep_ret += float(r)
                done = term or trunc
                t += 1
            rets.append(ep_ret)
            end_mass.append(last_m)
            end_top1.append(last_t1)
        out[t_str] = {
            "gap": gap,
            "same_gap_anchors": [tr_labels[k] for k in match_ks],
            "mean_return": round(float(np.mean(rets)), 2),
            "same_gap_mass_end": round(float(np.mean(end_mass)), 4),
            "same_gap_top1_real_end": round(float(np.mean(end_top1)), 4),
            "by_step": {
                str(t): {
                    "n": len(by_step_mass[t]),
                    "mass": round(float(np.mean(by_step_mass[t])), 4),
                    "top1_real": round(float(np.mean(by_step_top1[t])), 4),
                }
                for t in (0, 2, 5, 10, 20, max_t - 1) if by_step_mass[t]
            },
        }
    return {"targets": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--max-t", type=int, default=40)
    ap.add_argument("--eval-gl-g", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    agent, cfg_full, spec, _ = load_agent_from_ckpt(args.ckpt, meta_path=args.meta, device="cpu")
    decomp = svd_energy_decomposition(agent, seed=agent.seed)
    inf_curve = inference_quality_curve(agent, cfg_full, spec, agent.seed, n_eval=args.n_eval, max_t=args.max_t)
    gap_buckets = action_gap_by_steps_to_capture(agent, cfg_full, spec, agent.seed, n_eval=args.n_eval)
    scale_chk = reward_scale_consistency_check(agent)
    report = {
        "ckpt": args.ckpt,
        "total_steps": agent.total_steps,
        "svd_decomposition": decomp,
        "inference_curve": inf_curve,
        "action_gap_by_steps": gap_buckets,
        "reward_scale_check": scale_chk,
    }
    if args.eval_gl_g:
        report["cond_eval"] = eval_conditions_gl_g(agent, cfg_full, spec, agent.seed, n_eval=args.n_eval)

    print("=== SECTION II: SVD ENERGY DECOMPOSITION ===")
    print(json.dumps(decomp, indent=2))
    print("\n=== REWARD SCALE CONSISTENCY CHECK ===")
    print(json.dumps(scale_chk, indent=2))
    print("\n=== ACTION GAP BY STEPS TO CAPTURE ===")
    for bname, v in gap_buckets.items():
        print(f"  {bname:8s} (n={v['n']:5d}) | mean={v['mean']:.6f} | median={v['median']:.6f}")
    print("\n=== SECTION I.4: INFERENCE QUALITY BY STEP t ===")
    for t in (0, 1, 2, 5, 10, 15, 20, 30, 39):
        row = inf_curve["by_step"].get(str(t))
        if row:
            print(f"  t={t:2d} (n={row['n']:3d}) | y_err={row['y_err']:.4f} | top1_all={row['top1_all']:.3f} | top1_real={row['top1_real']:.3f} | ent={row['entropy']:.3f} | img_mass={row['img_mass']:.3f}")
    print("\n=== PER-TEAM INFERENCE SUMMARY ===")
    for tm, v in inf_curve["per_team"].items():
        print(f"  {tm:6s} | ret={v['mean_return']:6.2f} | y_err_end={v['y_err_end']:.4f} | top1_end={v['top1_end']:.3f}")
    if "cond_eval" in report:
        print("\n=== L vs GL vs G EVALUATION ===")
        for cond, v in report["cond_eval"].items():
            print(f"  {cond:4s} | seen={v['seen']:6.2f} | unseen={v['unseen']:6.2f} | all={v['all']:6.2f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
