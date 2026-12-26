"""Offline diagnostic for response-difference calculation (Point 1: SVD projection collapse,
Point 2: upstream D_G / Q_Omega fidelity on behavior-diff vs behavior-same states).

Saves a reproducible JSON report + stdout summary covering existing Stage 2 checkpoints
(fg2_FXR_FXL, fg3_TA_FXR_FXL, rl4_s1_v7).

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.diag_response_diff --out results_v7_fullprof/upstream_diag_report.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("AHT_MARL_POOL", os.path.join(ROOT, "results_zs", "marl_runs"))

from core.nets import pad_sequences
from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import make_teammate
from env.registry import make_env
from scripts.diag_dual_latent import load_agent_from_ckpt

DEFAULT_CKPTS = [
    ("fg2_FXR_FXL", "dual_latent", "results_v7_final/fg2_FXR_FXL/pursuit/dual_latent/seed0/model_final.pt"),
    ("fg2_FXR_FXL", "dl_noimg", "results_v7_final/fg2_FXR_FXL/pursuit/dl_noimg/seed0/model_final.pt"),
    ("fg2_FXR_FXL", "dl_img_cal", "results_v7_diag/fg2_FXR_FXL/pursuit/dl_img_cal/seed0/model_final.pt"),
    ("fg2_FXR_FXL", "dl_noimg_n1", "results_v7_diag/fg2_FXR_FXL/pursuit/dl_noimg_n1/seed0/model_final.pt"),
    ("fg3_TA_FXR_FXL", "dual_latent", "results_v7_final/fg3_TA_FXR_FXL/pursuit/dual_latent/seed0/model_final.pt"),
    ("fg3_TA_FXR_FXL", "dl_noimg", "results_v7_final/fg3_TA_FXR_FXL/pursuit/dl_noimg/seed0/model_final.pt"),
    ("fg3_TA_FXR_FXL", "dl_img_cal", "results_v7_diag/fg3_TA_FXR_FXL/pursuit/dl_img_cal/seed0/model_final.pt"),
    ("rl4_s1_v7", "dual_latent", "results_v7_final/rl4_s1_v7/pursuit/dual_latent/seed0/model_final.pt"),
    ("rl4_s1_v7", "dl_noimg", "results_v7_final/rl4_s1_v7/pursuit/dl_noimg/seed0/model_final.pt"),
    ("rl4_s1_v7", "dl_img_cal", "results_v7_diag/rl4_s1_v7/pursuit/dl_img_cal/seed0/model_final.pt"),
    ("rl4_s1_v7", "dl_noimg_n1", "results_v7_diag/rl4_s1_v7/pursuit/dl_noimg_n1/seed0/model_final.pt"),
    ("rl4_s1_v7", "dl_img_cal_n1", "results_v7_diag/rl4_s1_v7/pursuit/dl_img_cal_n1/seed0/model_final.pt"),
]


def _pairwise_l2(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def _spearman_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def _pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def _key_to_state(k, ws=(8, 8)):
    pts = [(int(k[2 * i]), int(k[2 * i + 1])) for i in range(4)]
    prey = (int(k[8]), int(k[9]))
    return PursuitState(tuple(pts), (prey,), ws)


def _min_mate_prey_dist(keys_np, w=8, h=8):
    px, py = keys_np[:, 8:9], keys_np[:, 9:10]
    dists = []
    for m in range(1, 4):
        mx, my = keys_np[:, 2 * m:2 * m + 1], keys_np[:, 2 * m + 1:2 * m + 2]
        dx = np.minimum((mx - px) % w, (px - mx) % w)
        dy = np.minimum((my - py) % h, (py - my) % h)
        dists.append(dx + dy)
    return np.concatenate(dists, axis=1)


def _build_step_balanced_ref_local(agent, max_steps=512, max_recent_eps_per_team=32, seed=0):
    """Local step-balanced recent reference sampler matching the planned ResponseSpace helper."""
    rng = np.random.default_rng(seed)
    K_r = agent.K_r
    team_lists = [
        [e for e in agent.real_buffer.by_team[k] if len(e.get("mates", ())) > 0]
        for k in range(K_r)
    ]
    active_ks = [k for k in range(K_r) if len(team_lists[k]) > 0]
    if not active_ks:
        return None, {}

    n_active = len(active_ks)
    base = max_steps // n_active
    rem = max_steps % n_active
    want = {k: base + (1 if pos < rem else 0) for pos, k in enumerate(active_ks)}

    recent_by_k = {}
    avail_by_k = {}
    for k in active_ks:
        chosen_eps = []
        tot_steps = 0
        for ep in reversed(team_lists[k]):
            chosen_eps.append(ep)
            tot_steps += len(ep["mates"])
            if len(chosen_eps) >= max_recent_eps_per_team and tot_steps >= want[k]:
                break
        recent_by_k[k] = chosen_eps
        avail_by_k[k] = tot_steps

    all_enough = all(avail_by_k[k] >= want[k] for k in active_ks)
    if all_enough:
        n_take = want
    else:
        common = max(1, min(base, min(avail_by_k[k] for k in active_ks)))
        n_take = {k: common for k in active_ks}

    selected_eps, selected_ts, selected_tids = [], [], []
    per_team_counts = {}
    for k in active_ks:
        eps_k = recent_by_k[k]
        pairs = [(ei, t) for ei, ep in enumerate(eps_k) for t in range(len(ep["mates"]))]
        nk = min(n_take[k], len(pairs))
        picks = rng.choice(len(pairs), size=nk, replace=False)
        by_ep = {}
        for ci in picks:
            ei, t = pairs[int(ci)]
            by_ep.setdefault(ei, []).append(t)
        for ei, ts in by_ep.items():
            ep = eps_k[ei]
            l_trim = max(ts) + 1
            selected_eps.append({
                "keys": ep["keys"][:l_trim],
                "mates": ep["mates"][:l_trim],
            })
            selected_ts.append(ts)
            selected_tids.append(k)
        per_team_counts[str(k)] = int(nk)

    keys_arr, _ = pad_sequences([e["keys"] for e in selected_eps], dtype=np.int64)
    mates_arr, _ = pad_sequences([e["mates"] for e in selected_eps], dtype=np.int64)
    R_ep, T_ref = mates_arr.shape[:2]
    dev = agent.device
    keys_t = torch.as_tensor(keys_arr, dtype=torch.long, device=dev)
    mates_t = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
    mates_oh = F.one_hot(mates_t, agent.dom.num_actions).float()
    mask = torch.zeros((R_ep, T_ref), dtype=torch.bool, device=dev)
    for row_i, ts in enumerate(selected_ts):
        for t in ts:
            mask[row_i, t] = True
    s_ref = {
        "keys": keys_t,
        "mates_oh": mates_oh,
        "mask": mask,
        "team_ids": torch.as_tensor(selected_tids, dtype=torch.long, device=dev),
    }
    return s_ref, per_team_counts


def _true_probs_on_sref(labels, S_ref, ws, device):
    keys = S_ref["keys"]
    mates_oh = S_ref["mates_oh"]
    mask = S_ref["mask"]
    R_ep, T_ref, _ = keys.shape
    N = mates_oh.shape[2]
    A = mates_oh.shape[3]
    keys_np = keys[mask].cpu().numpy()
    N_valid = len(keys_np)
    is_marl = any(lbl.startswith("M:") for lbl in labels)
    out = []
    if not is_marl:
        for lbl in labels:
            types = tuple(lbl.split("+"))
            tms = [make_teammate(t, i + 1, ws) for i, t in enumerate(types)]
            arr = np.zeros((N_valid, N, A), dtype=np.float32)
            for idx, k in enumerate(keys_np):
                st = _key_to_state(k, ws)
                for mi, tm in enumerate(tms):
                    arr[idx, mi] = tm.policy(st)
            out.append(torch.as_tensor(arr, device=device))
    else:
        keys_full_np = keys.cpu().numpy()
        mask_np = mask.cpu().numpy()
        lens_np = (mates_oh.sum(-1).sum(-1) > 0).sum(1).cpu().numpy()
        for lbl in labels:
            types = tuple(lbl.split("+"))
            tms = [make_teammate(t, i + 1, ws) for i, t in enumerate(types)]
            arr = np.zeros((R_ep, T_ref, N, A), dtype=np.float32)
            for r_i in range(R_ep):
                for tm in tms:
                    if hasattr(tm, "reset"):
                        tm.reset()
                for t in range(int(lens_np[r_i])):
                    st = _key_to_state(keys_full_np[r_i, t], ws)
                    for mi, tm in enumerate(tms):
                        arr[r_i, t, mi] = tm.policy(st)
                        if hasattr(tm, "observe"):
                            tm.observe(st, int(mates_oh[r_i, t, mi].argmax().item()))
            out.append(torch.as_tensor(arr[mask_np], device=device))
    return out, is_marl


def _sref_stats(S_ref, ws=(8, 8), per_team_counts=None):
    mask = S_ref["mask"]
    keys = S_ref["keys"]
    R_ep, T_ref = mask.shape
    N_valid = int(mask.sum().item())
    ep_lens = S_ref["mates_oh"].sum(-1).sum(-1).gt(0).sum(1).cpu().tolist()
    keys_np = keys[mask].cpu().numpy()
    dists = _min_mate_prey_dist(keys_np, ws[0], ws[1])
    adj_cnt = (dists <= 1).sum(axis=1)
    # Count raw episodes from mask sum if saved S_ref
    sampled_per_ep = mask.sum(1).cpu().tolist()
    stats = {
        "R_ep": int(R_ep),
        "T_ref": int(T_ref),
        "N_valid": int(N_valid),
        "ep_len_mean": round(float(np.mean(ep_lens)), 2),
        "ep_len_min": int(np.min(ep_lens)),
        "ep_len_max": int(np.max(ep_lens)),
        "ep_lens_head": [int(x) for x in ep_lens[:12]],
        "sampled_per_ep_head": [int(x) for x in sampled_per_ep[:12]],
        "near_d_le_2": round(float((dists.min(axis=1) <= 2).mean()), 4),
        "adj_d_eq_1": round(float((dists.min(axis=1) <= 1).mean()), 4),
        "endgame_ge_2_adj": round(float((adj_cnt >= 2).mean()), 4),
    }
    if per_team_counts is not None:
        stats["per_team_steps"] = per_team_counts
    return stats


def _eval_dg_q_on_sref(agent, S_ref, Z_codes, use_target=None):
    keys = S_ref["keys"]
    mates_oh = S_ref["mates_oh"]
    mask = S_ref["mask"]
    R_ep, T_ref, _ = keys.shape
    N_valid = int(mask.sum().item())
    N, A, H_dg = agent.dom.N, agent.dom.num_actions, agent.behavior.D_G.gru_hidden
    ut = agent.response.use_target_for_svd if use_target is None else bool(use_target)
    with torch.no_grad():
        sf_valid = agent.env_model.state_features(keys)[mask]
        tm_all = agent.env_model.teammate_features(keys)
        dg_probs, advs, qs = [], [], []
        agent.behavior.D_G.eval()
        agent.Q_omega.eval()
        for k in range(Z_codes.shape[0]):
            zk = Z_codes[k:k + 1].expand(R_ep, -1)
            lg, st_seq, _ = agent.behavior.D_G.forward_seq(tm_all, mates_oh, zk)
            p_v = torch.softmax(lg, dim=-1)[mask]
            s_v = st_seq[:, :T_ref][mask].reshape(N_valid, N * H_dg)
            zq = Z_codes[k:k + 1].expand(N_valid, -1)
            qv = agent.Q_omega.forward_target(sf_valid, s_v, zq) if ut else agent.Q_omega(sf_valid, s_v, zq)
            av = qv - qv.mean(dim=-1, keepdim=True)
            dg_probs.append(p_v)
            advs.append(av)
            qs.append(qv)
    return dg_probs, advs, qs


def _quadrant_metrics(name_i, name_j, tp_i, tp_j, dp_i, dp_j, adv_i, adv_j, q_i, q_j, is_marl):
    tv_true = 0.5 * (tp_i - tp_j).abs().sum(-1).mean(-1)
    tv_dg = 0.5 * (dp_i - dp_j).abs().sum(-1).mean(-1)
    adv_diff = (adv_i - adv_j).norm(dim=-1)
    adv_mag = 0.5 * (adv_i.norm(dim=-1) + adv_j.norm(dim=-1))
    rel_diff = adv_diff / adv_mag.clamp_min(1e-4)
    ego_diff = (q_i.argmax(-1) != q_j.argmax(-1)).float()

    t_thr = 0.15 if is_marl else 1e-4
    t_diff = tv_true >= t_thr
    t_same = ~t_diff
    d_diff = tv_dg >= 0.20
    d_same = ~d_diff

    sq_tot = float((adv_diff ** 2).sum().item())

    def _q_stat(m):
        n = int(m.sum().item())
        if n == 0:
            return {"n": 0, "dAdv_mean": None, "rel_dAdv_mean": None, "ego_diff": None, "energy_share": 0.0}
        return {
            "n": n,
            "dAdv_mean": round(float(adv_diff[m].mean().item()), 5),
            "rel_dAdv_mean": round(float(rel_diff[m].mean().item()), 4),
            "ego_diff": round(float(ego_diff[m].mean().item()), 4),
            "energy_share": round(float((adv_diff[m] ** 2).sum().item()) / max(sq_tot, 1e-12), 4),
        }

    s_mean = float(adv_diff[t_same].mean().item()) if t_same.any() else float("nan")
    d_mean = float(adv_diff[t_diff].mean().item()) if t_diff.any() else float("nan")
    return {
        "pair": f"{name_i}_vs_{name_j}",
        "true_diff_count": int(t_diff.sum().item()),
        "true_same_count": int(t_same.sum().item()),
        "dg_capture_rate_of_true_diff": round(float((t_diff & d_diff).sum().item()) / max(int(t_diff.sum().item()), 1), 4),
        "dg_false_alarm_on_true_same": round(float((t_same & d_diff).sum().item()) / max(int(t_same.sum().item()), 1), 4),
        "true_diff": _q_stat(t_diff),
        "true_same": _q_stat(t_same),
        "ratio_diff_over_same_dAdv": round(d_mean / max(s_mean, 1e-8), 4) if (not math.isnan(s_mean) and not math.isnan(d_mean)) else None,
        "quadrants": {
            "true_DIFF_dg_DIFF": _q_stat(t_diff & d_diff),
            "true_DIFF_dg_SAME": _q_stat(t_diff & d_same),
            "true_SAME_dg_SAME": _q_stat(t_same & d_same),
            "true_SAME_dg_DIFF": _q_stat(t_same & d_diff),
        },
        "corr_tv_true_vs_dAdv": _pearson_corr(tv_true.cpu().numpy(), adv_diff.cpu().numpy()),
        "corr_tv_dg_vs_dAdv": _pearson_corr(tv_dg.cpu().numpy(), adv_diff.cpu().numpy()),
    }


def _candidate_pool_diag(agent, S_saved, S_bal, device):
    resp = agent.response
    K_r = agent.K_r
    Z_real = agent.behavior.Z_real.detach()
    sigma0 = max(0.1, float(torch.sqrt((Z_real ** 2).mean()).item()))
    gen = torch.Generator(device=device).manual_seed(42)
    c_pert = Z_real[torch.randint(K_r, (24,), device=device, generator=gen)] + 0.4 * sigma0 * torch.randn(
        (24, agent.z_dim), device=device, generator=gen
    )
    c_pr = sigma0 * torch.randn((40, agent.z_dim), device=device, generator=gen)
    Z_cand = torch.cat([c_pert, c_pr], dim=0)

    def _bench_one(S_ref):
        with torch.no_grad():
            _ = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_cand, S_ref)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()
            raw_c = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_cand, S_ref)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt_ms = (time.time() - t0) * 1000.0
            raw_r = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_real, S_ref)
            qs_r = max(float(raw_r.std(unbiased=False).item() * math.sqrt(float(raw_r.shape[1]))), 1e-2)
            prof_r = raw_r / qs_r
            prof_c = raw_c / qs_r
            p_r = torch.full((K_r,), 1.0 / K_r, device=device)
            a_bar_r = (p_r[:, None] * prof_r).sum(dim=0)
            diffs_r = prof_r - a_bar_r[None, :]
            _, S_v, Vh_r = torch.linalg.svd(torch.sqrt(p_r)[:, None] * diffs_r, full_matrices=False)
            e_r = (S_v ** 2) / (S_v ** 2).sum().clamp_min(1e-12)
            rk = int((torch.cumsum(e_r, 0) < 0.98).sum().item()) + 1
            d_r = max(1, min(resp.d_y, rk, Vh_r.shape[0]))
            V_r = Vh_r[:d_r].T
            Y_r = diffs_r @ V_r
            diffs_c = prof_c - a_bar_r[None, :]
            Y_c = diffs_c @ V_r
            recon_c = Y_c @ V_r.T
            orth_frac = ((diffs_c - recon_c).norm(dim=-1) / diffs_c.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

            d_full = _pairwise_l2(prof_c, prof_r).min(dim=-1).values.cpu().numpy()
            d_proj = _pairwise_l2(Y_c, Y_r).min(dim=-1).values.cpu().numpy()

            g_c = agent.g_omega(Z_cand)
            d_g = _pairwise_l2(g_c, resp.Y_exact[:K_r]).min(dim=-1).values.cpu().numpy()

            # Pairwise cand-cand distances
            tri = torch.triu_indices(len(Z_cand), len(Z_cand), offset=1)
            pc_full = _pairwise_l2(prof_c, prof_c)[tri[0], tri[1]].cpu().numpy()
            pc_proj = _pairwise_l2(Y_c, Y_c)[tri[0], tri[1]].cpu().numpy()

            return {
                "d_r": int(d_r),
                "latency_64_ms": round(dt_ms, 2),
                "orth_res_frac_med": round(float(np.median(orth_frac)), 4),
                "orth_res_frac_max": round(float(np.max(orth_frac)), 4),
                "cand_to_real_full_med": round(float(np.median(d_full)), 4),
                "cand_to_real_proj_med": round(float(np.median(d_proj)), 4),
                "proj_over_full_med": round(float(np.median(d_proj / np.maximum(d_full, 1e-6))), 4),
                "cand_cand_proj_over_full_med": round(float(np.median(pc_proj / np.maximum(pc_full, 1e-6))), 4),
                "pearson_proj_vs_full": _pearson_corr(d_proj, d_full),
                "spearman_proj_vs_full": _spearman_corr(d_proj, d_full),
                "pearson_g_omega_vs_full": _pearson_corr(d_g, d_full),
                "spearman_g_omega_vs_full": _spearman_corr(d_g, d_full),
                "pass_0p05_full": int((d_full > 0.05).sum()),
                "pass_0p05_proj": int((d_proj > 0.05).sum()),
                "pass_0p15_full": int((d_full > 0.15).sum()),
                "pass_0p15_proj": int((d_proj > 0.15).sum()),
                "pass_0p30_full": int((d_full > 0.30).sum()),
                "pass_0p30_proj": int((d_proj > 0.30).sum()),
            }

    return {"saved_S_ref": _bench_one(S_saved), "balanced_recent_S_ref": _bench_one(S_bal)}


def _autodecode_fg2_check(agent, spec, S_ref, device, n_eps=16, opt_steps=80):
    """Autodecode FXU, FXD, GR, NGR into agent's D_G and compare full-profile vs projected-V_r
    distances (and after-refit distances), plus NGR vs FXR behavior-diff vs behavior-same Q_Omega stats.
    """
    ws = tuple(spec.world_size)
    resp = agent.response
    K_r = agent.K_r
    Z_real = agent.behavior.Z_real.detach()
    A = agent.dom.num_actions
    lam_z = float(agent.cfg.get("lambda_z", 1e-3))

    # Build real-only basis V_r on S_ref
    with torch.no_grad():
        raw_r = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_real, S_ref)
        qs_r = max(float(raw_r.std(unbiased=False).item() * math.sqrt(float(raw_r.shape[1]))), 1e-2)
        prof_r = raw_r / qs_r
        p_r = torch.full((K_r,), 1.0 / K_r, device=device)
        a_bar_r = (p_r[:, None] * prof_r).sum(dim=0)
        diffs_r = prof_r - a_bar_r[None, :]
        _, S_v, Vh_r = torch.linalg.svd(torch.sqrt(p_r)[:, None] * diffs_r, full_matrices=False)
        e_r = (S_v ** 2) / (S_v ** 2).sum().clamp_min(1e-12)
        rk = int((torch.cumsum(e_r, 0) < 0.98).sum().item()) + 1
        d_r = max(1, min(resp.d_y, rk, Vh_r.shape[0]))
        V_r = Vh_r[:d_r].T
        Y_r = diffs_r @ V_r

    actor = agent.make_eval_actor("L", None)
    dg_req = [p.requires_grad for p in agent.behavior.D_G.parameters()]
    for p in agent.behavior.D_G.parameters():
        p.requires_grad_(False)
    agent.behavior.D_G.eval()

    target_types = ("FXU", "FXD", "GR", "NGR")
    z_stars = {}
    dg_fit = {}
    try:
        for tname in target_types:
            order = (tname, tname, tname)
            ep_recs = []
            for ep in range(int(n_eps)):
                env = make_env(spec, order, 5000 + ep)
                st = env.reset()
                actor.reset_team(6000 + ep)
                actor.reset_episode()
                keys_ep, mates_ep = [st.key], []
                done = False
                while not done:
                    a = actor.act(None, env.observe(st))
                    st, _, term, trunc, mates = env.step(a)
                    keys_ep.append(st.key)
                    mates_ep.append(tuple(int(m) for m in mates))
                    done = term or trunc
                ep_recs.append({
                    "keys": np.asarray(keys_ep, dtype=np.int64),
                    "mates": np.asarray(mates_ep, dtype=np.int64),
                })

            k_arr, lens = pad_sequences([e["keys"][:-1] for e in ep_recs], dtype=np.int64)
            m_arr, _ = pad_sequences([e["mates"] for e in ep_recs], dtype=np.int64)
            B_e, T_e = m_arr.shape[:2]
            kt = torch.as_tensor(k_arr, dtype=torch.long, device=device)
            mt = torch.as_tensor(m_arr, dtype=torch.long, device=device)
            lt = torch.as_tensor(lens, dtype=torch.long, device=device)
            mk = (torch.arange(T_e, device=device)[None, :] < lt[:, None]).float()
            mo = F.one_hot(mt, A).float()

            with torch.no_grad():
                tm_f = agent.env_model.teammate_features(kt)
                best_nll, best_k = float("inf"), 0
                for k_i in range(K_r):
                    lg, _, _ = agent.behavior.D_G.forward_seq(tm_f, mo, Z_real[k_i:k_i + 1].expand(B_e, -1))
                    ce = F.cross_entropy(lg.reshape(-1, A), mt.reshape(-1), reduction="none").reshape(B_e, T_e, -1).mean(-1)
                    nll = float(((ce * mk).sum() / mk.sum().clamp_min(1.0)).item())
                    if nll < best_nll:
                        best_nll, best_k = nll, k_i

            z_opt = Z_real[best_k].detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z_opt], lr=0.05)
            with torch.backends.cudnn.flags(enabled=False):
                for _ in range(int(opt_steps)):
                    lg, _, _ = agent.behavior.D_G.forward_seq(tm_f, mo, z_opt[None].expand(B_e, -1))
                    ce = F.cross_entropy(lg.reshape(-1, A), mt.reshape(-1), reduction="none").reshape(B_e, T_e, -1).mean(-1)
                    loss = (ce * mk).sum() / mk.sum().clamp_min(1.0) + lam_z * (z_opt ** 2).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                z_s = z_opt.detach()
                lg_s, _, _ = agent.behavior.D_G.forward_seq(tm_f, mo, z_s[None].expand(B_e, -1))
                ce_s = F.cross_entropy(lg_s.reshape(-1, A), mt.reshape(-1), reduction="none").reshape(B_e, T_e, -1).mean(-1)
                nll_s = float(((ce_s * mk).sum() / mk.sum().clamp_min(1.0)).item())
                acc_s = float((((lg_s.argmax(-1) == mt).float().mean(-1)) * mk).sum().item() / mk.sum().clamp_min(1.0).item())
                z_stars[tname] = z_s
                dg_fit[tname] = {
                    "init_nll": round(best_nll, 4),
                    "autodecode_nll": round(nll_s, 4),
                    "autodecode_acc": round(acc_s, 4),
                    "z_dist_to_real_min": round(float(_pairwise_l2(z_s[None], Z_real).min().item()), 4),
                }
    finally:
        for p, rq in zip(agent.behavior.D_G.parameters(), dg_req):
            p.requires_grad_(rq)

    # Compare full profile vs projected V_r vs refit (adding each team or all 4)
    all_names = [lbl.split("+")[0] for lbl in agent.train_labels] + list(target_types)
    Z_combo = torch.cat([Z_real] + [z_stars[t][None] for t in target_types], dim=0)
    with torch.no_grad():
        raw_combo = resp._raw_advantage_profiles(agent.Q_omega, agent.behavior.D_G, agent.env_model, Z_combo, S_ref)
        prof_combo = raw_combo / qs_r
        diffs_combo = prof_combo - a_bar_r[None, :]
        Y_combo_Vr = diffs_combo @ V_r
        recon_Vr = Y_combo_Vr @ V_r.T
        rel_res_Vr = ((diffs_combo - recon_Vr).norm(dim=-1) / diffs_combo.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

        # Refit with all 4 autodecoded teams added
        p_all = torch.full((Z_combo.shape[0],), 1.0 / Z_combo.shape[0], device=device)
        a_all = (p_all[:, None] * prof_combo).sum(dim=0)
        diffs_all = prof_combo - a_all[None, :]
        _, S_all, Vh_all = torch.linalg.svd(torch.sqrt(p_all)[:, None] * diffs_all, full_matrices=False)
        e_all = (S_all ** 2) / (S_all ** 2).sum().clamp_min(1e-12)
        rk_all = int((torch.cumsum(e_all, 0) < 0.98).sum().item()) + 1
        d_all = max(1, min(resp.d_y, rk_all, Vh_all.shape[0]))
        V_all = Vh_all[:d_all].T
        Y_combo_refit = diffs_all @ V_all

        D_full = _pairwise_l2(prof_combo, prof_combo).cpu().numpy()
        D_Vr = _pairwise_l2(Y_combo_Vr, Y_combo_Vr).cpu().numpy()
        D_refit = _pairwise_l2(Y_combo_refit, Y_combo_refit).cpu().numpy()

    name_to_i = {n: i for i, n in enumerate(all_names)}
    pairs_report = {}
    for a_name, b_name in [
        ("FXR", "FXL"),
        ("FXU", "FXD"),
        ("FXU", "GR"),
        ("FXU", "FXR"),
        ("FXU", "FXL"),
        ("FXD", "FXR"),
        ("GR", "FXR"),
        ("NGR", "FXR"),
        ("NGR", "FXL"),
    ]:
        if a_name in name_to_i and b_name in name_to_i:
            ia, ib = name_to_i[a_name], name_to_i[b_name]
            pairs_report[f"{a_name}_vs_{b_name}"] = {
                "full_dist": round(float(D_full[ia, ib]), 4),
                "proj_Vr_dist": round(float(D_Vr[ia, ib]), 4),
                "refit_dist": round(float(D_refit[ia, ib]), 4),
                "proj_over_full": round(float(D_Vr[ia, ib]) / max(float(D_full[ia, ib]), 1e-6), 4),
            }

    # NGR vs FXR behavior-diff vs behavior-same Q_Omega check (true policies vs D_G(z*)!)
    dg_probs_c, advs_c, qs_c = _eval_dg_q_on_sref(agent, S_ref, Z_combo)
    true_probs_c, _ = _true_probs_on_sref([f"{n}+{n}+{n}" for n in all_names], S_ref, ws, device)
    i_fxr, i_ngr = name_to_i["FXR"], name_to_i["NGR"]
    ngr_quad = _quadrant_metrics(
        "NGR", "FXR",
        true_probs_c[i_ngr], true_probs_c[i_fxr],
        dg_probs_c[i_ngr], dg_probs_c[i_fxr],
        advs_c[i_ngr], advs_c[i_fxr],
        qs_c[i_ngr], qs_c[i_fxr],
        is_marl=False,
    )
    # Also check D_G(z*_NGR) fidelity vs TRUE NGR on S_ref
    ngr_dg_tv_err = round(float(0.5 * (true_probs_c[i_ngr] - dg_probs_c[i_ngr]).abs().sum(-1).mean().item()), 4)
    ngr_dg_acc = round(float((true_probs_c[i_ngr].argmax(-1) == dg_probs_c[i_ngr].argmax(-1)).float().mean().item()), 4)

    return {
        "d_r": int(d_r),
        "d_refit_with_4_new": int(d_all),
        "autodecode_fit": dg_fit,
        "rel_residual_on_Vr": {all_names[i]: round(float(rel_res_Vr[i]), 4) for i in range(len(all_names))},
        "distances": pairs_report,
        "ngr_dg_fidelity_on_sref": {"TV_err": ngr_dg_tv_err, "argmax_acc": ngr_dg_acc},
        "ngr_vs_fxr_upstream_check": ngr_quad,
    }


def diagnose_checkpoint(split_id, method, ckpt_path, device):
    agent, cfg_full, spec, meta = load_agent_from_ckpt(ckpt_path, device=device)
    ws = tuple(spec.world_size)
    resp = agent.response
    S_saved = resp.S_ref
    S_bal, per_team_counts = _build_step_balanced_ref_local(agent, max_steps=512, max_recent_eps_per_team=32, seed=0)

    Z_real = agent.behavior.Z_real.detach()
    short_labels = [lbl.split("+")[0].replace("M:", "") for lbl in agent.train_labels]

    def _analyze_sref(S_ref, ptc=None):
        st = _sref_stats(S_ref, ws=ws, per_team_counts=ptc)
        true_p, is_marl = _true_probs_on_sref(agent.train_labels, S_ref, ws, device)
        dg_p, advs, qs = _eval_dg_q_on_sref(agent, S_ref, Z_real)
        fidelity = {}
        for k in range(agent.K_r):
            tv_err = float(0.5 * (true_p[k] - dg_p[k]).abs().sum(-1).mean().item())
            acc = float((true_p[k].argmax(-1) == dg_p[k].argmax(-1)).float().mean().item())
            fidelity[short_labels[k]] = {"TV_err": round(tv_err, 4), "argmax_acc": round(acc, 4)}
        pairs = []
        for i in range(agent.K_r):
            for j in range(i + 1, agent.K_r):
                pairs.append(_quadrant_metrics(
                    short_labels[i], short_labels[j],
                    true_p[i], true_p[j], dg_p[i], dg_p[j],
                    advs[i], advs[j], qs[i], qs[j], is_marl=is_marl,
                ))
        return {"sref_stats": st, "dg_fidelity": fidelity, "pairs": pairs}

    entry = {
        "split_id": split_id,
        "method": method,
        "ckpt": ckpt_path,
        "K_r": int(agent.K_r),
        "K_g": int(resp.K_g),
        "d_eff": int(resp.d_eff),
        "stored_q_scale": round(float(resp.q_scale), 5),
        "use_target_for_svd": bool(resp.use_target_for_svd),
        "saved_S_ref": _analyze_sref(S_saved),
        "balanced_recent_S_ref": _analyze_sref(S_bal, ptc=per_team_counts),
        "candidate_pool_64": _candidate_pool_diag(agent, S_saved, S_bal, device),
    }

    if split_id == "fg2_FXR_FXL" and method in ("dual_latent", "dl_noimg"):
        entry["autodecode_fg2"] = _autodecode_fg2_check(agent, spec, S_bal, device, n_eps=16, opt_steps=80)

    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v7_fullprof/upstream_diag_report.json")
    ap.add_argument("--device", default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    args = ap.parse_args()

    out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    results = []
    for split_id, method, rel_p in DEFAULT_CKPTS:
        ckpt_p = os.path.join(ROOT, rel_p)
        if not os.path.exists(ckpt_p):
            print(f"[SKIP] missing {rel_p}")
            continue
        t0 = time.time()
        entry = diagnose_checkpoint(split_id, method, ckpt_p, args.device)
        dt = time.time() - t0
        results.append(entry)

        sr_s = entry["saved_S_ref"]["sref_stats"]
        sr_b = entry["balanced_recent_S_ref"]["sref_stats"]
        cp_b = entry["candidate_pool_64"]["balanced_recent_S_ref"]
        print(f"\n=== {split_id} / {method} (K_r={entry['K_r']}, K_g={entry['K_g']}, d_eff={entry['d_eff']}, q_scale={entry['stored_q_scale']}, {dt:.1f}s) ===")
        print(f"  saved S_ref : R_ep={sr_s['R_ep']:2d} N={sr_s['N_valid']:3d} lens={sr_s['ep_lens_head']}")
        print(f"  bal   S_ref : R_ep={sr_b['R_ep']:2d} N={sr_b['N_valid']:3d} per_team={sr_b.get('per_team_steps')}")
        print(f"  cand64(bal) : d_r={cp_b['d_r']} lat={cp_b['latency_64_ms']}ms orth_res_med={cp_b['orth_res_frac_med']} proj/full={cp_b['proj_over_full_med']} spearman(proj,full)={cp_b['spearman_proj_vs_full']} spearman(g_om,full)={cp_b['spearman_g_omega_vs_full']}")
        for p in entry["balanced_recent_S_ref"]["pairs"][:3]:
            q_dd = p["quadrants"]["true_DIFF_dg_DIFF"]
            q_ds = p["quadrants"]["true_DIFF_dg_SAME"]
            q_ss = p["quadrants"]["true_SAME_dg_SAME"]
            print(f"  pair {p['pair']:24s} | cap={p['dg_capture_rate_of_true_diff']:.3f} fa={p['dg_false_alarm_on_true_same']:.3f} | DIFF&dgD(n={q_dd['n']:3d}, dAdv={q_dd['dAdv_mean']}, egoD={q_dd['ego_diff']}) DIFF&dgS(n={q_ds['n']:2d}, dAdv={q_ds['dAdv_mean']}, egoD={q_ds['ego_diff']}) SAME&dgS(n={q_ss['n']:2d}, dAdv={q_ss['dAdv_mean']}, egoD={q_ss['ego_diff']})")
        if "autodecode_fg2" in entry:
            ad = entry["autodecode_fg2"]
            print(f"  autodecode_fg2 (d_r={ad['d_r']} -> d_refit={ad['d_refit_with_4_new']}):")
            for pn, pv in ad["distances"].items():
                print(f"    {pn:12s}: full={pv['full_dist']:.4f}  proj_Vr={pv['proj_Vr_dist']:.4f}  refit={pv['refit_dist']:.4f}  (proj/full={pv['proj_over_full']:.3f})")
            nq = ad["ngr_vs_fxr_upstream_check"]
            print(f"    NGR D_G fidelity on S_ref: {ad['ngr_dg_fidelity_on_sref']}")
            print(f"    NGR vs FXR: cap={nq['dg_capture_rate_of_true_diff']:.3f} fa={nq['dg_false_alarm_on_true_same']:.3f} ratio(diff/same)={nq['ratio_diff_over_same_dAdv']} diff={nq['true_diff']} same={nq['true_same']}")

    report = {
        "device": args.device,
        "n_checkpoints": len(results),
        "checkpoints": results,
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()
