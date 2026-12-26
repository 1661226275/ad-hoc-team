"""Unit and GPU smoke tests for full-profile novelty screening, step-balanced recent S_ref,
anchor-Procrustes alignment across S_ref refreshes, and SVD refit on anchor addition.
"""
import copy
import math
import os
import tempfile

import numpy as np
import pytest
import torch

from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.behavior_space import BehaviorSpace
from algos.dual_latent.env_ensemble import PursuitEnsembleModel
from algos.dual_latent.response_space import ResponseCritic, ResponseProjector, ResponseSpace, _pairwise_l2
from core.agent_api import Transition
from env.registry import make_env, spec_from_config
from scripts.diag_dual_latent import load_agent_from_ckpt
from scripts.run import load_config


def _make_ep(T, tid=0, seed=0, val=0):
    rng = np.random.default_rng(seed)
    keys = np.zeros((T + 1, 10), dtype=np.int64)
    keys[:, 0] = (np.arange(T + 1) + val) % 8
    keys[:, 8] = 4
    keys[:, 9] = 4
    mates = rng.integers(0, 4, size=(T, 3), dtype=np.int64)
    obs = np.zeros((T + 1, 14), dtype=np.float32)
    act = np.zeros(T, dtype=np.int64)
    rew = np.zeros(T, dtype=np.float32)
    term = np.zeros(T, dtype=np.float32)
    return {
        "obs": obs,
        "act": act,
        "rew": rew,
        "keys": keys,
        "mates": mates,
        "term": term,
        "terminated": False,
        "team_id": int(tid),
        "anchor_idx": int(tid),
        "z_code": None,
        "is_real": True,
        "kind": "local",
    }


def _ortho_basis(dim, k, device="cpu"):
    g = torch.Generator(device=device).manual_seed(123)
    q, _ = torch.linalg.qr(torch.randn(dim, k, generator=g, device=device))
    return q.T  # [k, dim]


def test_full_profile_preserves_orthogonal_candidates_and_rejects_duplicates():
    """With K_r=2 (d_eff=1 along e_0), orthogonal candidates along ±e_1 collapse to ~0 under SVD
    projection but keep full distance (~sqrt(2) / ~2.0) under imagine_full_profile=True while
    duplicates near z_real[0] are still rejected and pruned.
    """
    dev = torch.device("cpu")
    K_r, z_dim, d_y, N, A, H_dg = 2, 4, 4, 3, 4, 8
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=1, env_layers=(16, 16), device=dev)
    for k in range(4):
        model.remember((k, 0, 1, 0, 2, 0, 3, 0, 4, 4), (0, 1, 2, 3), (k, 1, 1, 0, 2, 0, 3, 0, 4, 4), False)
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(16, 16))
    g_omega = ResponseProjector(z_dim, d_y, hidden=(16, 16))
    resp = ResponseSpace(K_r, z_dim, d_y, device=dev, svd_energy_thresh=0.98, w_img_max=0.4)

    ref_eps = [_make_ep(T=6, tid=k, seed=k + 1) for k in range(K_r)]
    S_ref = ResponseSpace.build_ref_episodes(ref_eps, max_steps=64, num_actions=A, num_teammates=N, device=dev)
    N_valid = int(S_ref["mask"].sum().item())
    prof_dim = N_valid * A
    basis = _ortho_basis(prof_dim, 3, device=dev)
    e0, e1 = basis[0], basis[1]

    # Map z_real[0] -> +e0, z_real[1] -> -e0; any z -> z[0]*e0 + z[1]*e1
    with torch.no_grad():
        beh.Z_real.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]))

    def fake_raw(Q_omega, D_G, env_model, Z_codes, S_ref_in, chunk=16):
        z = Z_codes.detach()
        return z[:, 0:1] * e0[None, :] + z[:, 1:2] * e1[None, :]

    resp._raw_advantage_profiles = fake_raw
    # Bypass support/entropy check and Q_omega training for deterministic geometry verification
    resp._model_support_and_entropy = lambda *a, **kw: (
        torch.zeros(a[2].shape[0], device=dev),
        torch.zeros(a[2].shape[0], device=dev),
    )
    critic.train_step = lambda *a, **kw: 0.0

    # Fit real-only basis: d_eff MUST be 1 along e0
    resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S_ref, reset_scale=True, global_step=0)
    assert resp.d_eff == 1
    assert resp.Y_exact.shape == (K_r, d_y)

    # Candidate vectors: z_orth1=(0, 1), z_orth2=(0, -1), z_dup=(0.99, 0.0)
    z_orth1 = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    z_orth2 = torch.tensor([[0.0, -1.0, 0.0, 0.0]])
    z_dup = torch.tensor([[0.99, 0.0, 0.0, 0.0]])
    Z_test = torch.cat([z_orth1, z_orth2, z_dup], dim=0)

    # Confirm projection crushes orthogonal candidates to ~0 while full profile preserves ~1.414 & 2.0
    Y_proj, rel_res = resp.project(critic, beh.D_G, model, Z_test)
    assert float(_pairwise_l2(Y_proj[0:1], Y_proj[1:2]).item()) < 1e-4
    assert float(rel_res[0].item()) > 0.99 and float(rel_res[1].item()) > 0.99

    nov_scale = resp._nov_scale(fake_raw(critic, beh.D_G, model, beh.Z_real, S_ref))
    P_real = resp.full_advantage_profiles(critic, beh.D_G, model, beh.Z_real, scale=nov_scale)
    P_test = resp.full_advantage_profiles(critic, beh.D_G, model, Z_test, scale=nov_scale)
    d_orth_real = float(_pairwise_l2(P_test[0:1], P_real).min().item())
    d_orth_pair = float(_pairwise_l2(P_test[0:1], P_test[1:2]).item())
    d_dup_real = float(_pairwise_l2(P_test[2:3], P_real).min().item())
    assert d_orth_real > 1.0
    assert d_orth_pair > 1.5
    assert d_dup_real < 0.05

    # 1. Verify reaudit_and_prune under imagine_full_profile=False drops z_orth2 (duplicate of z_orth1 in projected space!)
    resp.Z_img = Z_test.clone()
    resp.img_counts = [10, 10, 10]
    resp.Y_bar = torch.cat([resp.Y_exact[:K_r], Y_proj], dim=0)
    g_opt = torch.optim.Adam(g_omega.parameters(), lr=1e-2)
    base_cfg = {
        "support_u_mult": 100.0,
        "max_entropy_ratio": 1.0,
        "imagine_metric": "response",
        "imagine_eps": 0.05,
        "prune_nov_ratio": 0.5,
        "g_omega_steps": 2,
    }
    kept_proj, _, n_pruned_proj = resp.reaudit_and_prune(
        model, beh.D_G, critic, g_omega, beh.Z_real,
        torch.zeros((4, 10), dtype=torch.long), g_opt,
        dict(base_cfg, imagine_full_profile=False),
    )
    assert 1 not in kept_proj and n_pruned_proj >= 1

    # 2. Verify reaudit_and_prune under imagine_full_profile=True keeps BOTH z_orth1 and z_orth2 while pruning z_dup!
    resp.Z_img = Z_test.clone()
    resp.img_counts = [10, 10, 10]
    resp.Y_bar = torch.cat([resp.Y_exact[:K_r], Y_proj], dim=0)
    kept_full, old_to_new, n_pruned_full = resp.reaudit_and_prune(
        model, beh.D_G, critic, g_omega, beh.Z_real,
        torch.zeros((4, 10), dtype=torch.long), g_opt,
        dict(base_cfg, imagine_full_profile=True),
    )
    assert kept_full == [0, 1] and n_pruned_full == 1 and old_to_new == {2: 2, 3: 3}

    # 3. Verify fit_svd with the added orthogonal anchors expands d_eff from 1 to >= 2 and matches full distances
    Z_all = resp.all_codes(beh.Z_real)
    pw_all = resp.update_prior_weights(ramp=1.0)
    Y_after, _ = resp.fit_svd(critic, beh.D_G, model, Z_all, pw_all, S_ref, reset_scale=False, global_step=100)
    assert resp.d_eff >= 2
    P_all = resp.full_advantage_profiles(critic, beh.D_G, model, Z_all, scale=resp.q_scale)
    torch.testing.assert_close(_pairwise_l2(Y_after, Y_after), _pairwise_l2(P_all, P_all), atol=1e-4, rtol=1e-4)

    # 4. Verify expand_imagined_teams pre-screen & verify also accept orthogonal candidates and reject duplicate
    resp_exp = ResponseSpace(K_r, z_dim, d_y, device=dev, svd_energy_thresh=0.98, w_img_max=0.4)
    resp_exp._raw_advantage_profiles = fake_raw
    resp_exp._model_support_and_entropy = resp._model_support_and_entropy
    resp_exp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp_exp.p_w, S_ref, reset_scale=True, global_step=0)
    resp_exp.build_anchor_start_pool = lambda *a, **kw: [_make_ep(T=3, tid=-1, seed=77)]

    # Inject fixed candidate generator by monkeypatching torch.cat? Easier: verify g_omega returns 0 for z_orth
    g_zero = ResponseProjector(z_dim, d_y, hidden=(8,))
    with torch.no_grad():
        for p in g_zero.parameters():
            p.zero_()
    pools_full = [[_make_ep(T=4, tid=k, seed=k)] for k in range(K_r)]
    added_full = resp_exp.expand_imagined_teams(
        model, beh.D_G, critic, g_zero, beh.Z_real, pools_full,
        torch.zeros((4, 10), dtype=torch.long),
        torch.optim.SGD(critic.net.parameters(), lr=1e-3),
        torch.optim.Adam(g_zero.parameters(), lr=1e-3),
        {
            "imagine_mode": "forward",
            "imagine_metric": "response",
            "imagine_full_profile": True,
            "max_imagined": 4,
            "imagine_per_round": 2,
            "imagine_candidates": 12,
            "imagine_eps": 0.05,
            "imagine_q_steps": 1,
            "support_u_mult": 100.0,
            "max_entropy_ratio": 1.0,
            "g_omega_steps": 2,
        },
        generator=torch.Generator(device=dev).manual_seed(0),
    )
    assert added_full == 2
    assert resp_exp.K_g == 2

    # Same fresh zero g_omega with imagine_full_profile=False cannot distinguish candidates from 0
    g_zero_leg = ResponseProjector(z_dim, d_y, hidden=(8,))
    with torch.no_grad():
        for p in g_zero_leg.parameters():
            p.zero_()
    resp_leg = ResponseSpace(K_r, z_dim, d_y, device=dev, svd_energy_thresh=0.98, w_img_max=0.4)
    resp_leg._raw_advantage_profiles = fake_raw
    resp_leg._model_support_and_entropy = resp._model_support_and_entropy
    resp_leg.fit_svd(critic, beh.D_G, model, beh.Z_real, resp_leg.p_w, S_ref, reset_scale=True, global_step=0)
    resp_leg.build_anchor_start_pool = lambda *a, **kw: [_make_ep(T=3, tid=-1, seed=77)]
    pools_leg = [[_make_ep(T=4, tid=k, seed=k)] for k in range(K_r)]
    added_leg = resp_leg.expand_imagined_teams(
        model, beh.D_G, critic, g_zero_leg, beh.Z_real, pools_leg,
        torch.zeros((4, 10), dtype=torch.long),
        torch.optim.SGD(critic.net.parameters(), lr=1e-3),
        torch.optim.Adam(g_zero_leg.parameters(), lr=1e-3),
        {
            "imagine_mode": "forward",
            "imagine_metric": "response",
            "imagine_full_profile": False,
            "max_imagined": 4,
            "imagine_per_round": 2,
            "imagine_candidates": 12,
            "imagine_eps": 0.05,
            "imagine_q_steps": 1,
            "support_u_mult": 100.0,
            "max_entropy_ratio": 1.0,
            "g_omega_steps": 2,
        },
        generator=torch.Generator(device=dev).manual_seed(0),
    )
    assert added_leg <= 1 and added_leg < added_full


def test_step_balanced_recent_ref_sampling_and_prefix_invariance():
    K_r, N, A = 3, 3, 4
    # Old length-150 episodes (val=0) followed by recent short episodes (val=5)
    team_lists = []
    for k in range(K_r):
        old_eps = [_make_ep(T=150, tid=k, seed=10 * k + i, val=0) for i in range(4)]
        rec_len = 10 + 4 * k  # imbalanced: 10, 14, 18
        rec_eps = [_make_ep(T=rec_len, tid=k, seed=100 * k + i, val=5) for i in range(25)]
        team_lists.append(old_eps + rec_eps)

    # 1. Exact step counts for 512 -> (171, 171, 170) and 300 -> (100, 100, 100)
    rng = np.random.default_rng(7)
    s512, raw512 = ResponseSpace.build_step_balanced_ref(
        team_lists, max_steps=512, max_recent_eps_per_team=25, num_actions=A, num_teammates=N, device="cpu", rng=rng,
    )
    assert s512 is not None and len(raw512) > 0
    assert int(s512["mask"].sum().item()) == 512
    counts_512 = [int(s512["mask"][s512["team_ids"] == k].sum().item()) for k in range(K_r)]
    assert counts_512 == [171, 171, 170]
    # Verify NO steps come from old timeout episodes (val=0 -> key[0] < 4? Actually use explicit tag)
    s300, _ = ResponseSpace.build_step_balanced_ref(
        team_lists, max_steps=300, max_recent_eps_per_team=25, num_actions=A, num_teammates=N, device="cpu", rng=rng,
    )
    counts_300 = [int(s300["mask"][s300["team_ids"] == k].sum().item()) for k in range(K_r)]
    assert counts_300 == [100, 100, 100]

    # 2. Early-warmup scarcity: team 0 only has 12 steps -> all teams get exactly 12 steps!
    scarce = [
        [_make_ep(T=12, tid=0, seed=1)],
        [_make_ep(T=40, tid=1, seed=2)],
        [_make_ep(T=60, tid=2, seed=3)],
    ]
    s_sc, _ = ResponseSpace.build_step_balanced_ref(
        scarce, max_steps=512, max_recent_eps_per_team=20, num_actions=A, num_teammates=N, device="cpu", rng=rng,
    )
    counts_sc = [int(s_sc["mask"][s_sc["team_ids"] == k].sum().item()) for k in range(K_r)]
    assert counts_sc == [12, 12, 12]

    # 3. Verify recency preference (never touches old length-150 episodes when recent pool is large enough)
    tagged_lists = []
    for k in range(K_r):
        old_ep = _make_ep(T=150, tid=k, seed=10 + k)
        old_ep["keys"][:, 1] = 7  # sentinel for old episode
        rec_eps = []
        for i in range(25):
            e = _make_ep(T=15, tid=k, seed=200 * k + i)
            e["keys"][:, 1] = 3  # sentinel for recent episode
            rec_eps.append(e)
        tagged_lists.append([old_ep] + rec_eps)
    s_rec, _ = ResponseSpace.build_step_balanced_ref(
        tagged_lists, max_steps=300, max_recent_eps_per_team=20, num_actions=A, num_teammates=N, device="cpu", rng=rng,
    )
    sampled_vals = s_rec["keys"][s_rec["mask"]][:, 1]
    assert torch.all(sampled_vals == 3)

    # 4. Verify prefix-trimmed _raw_advantage_profiles matches untrimmed episodes bit-for-bit (atol=1e-5)
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=1, env_layers=(16, 16), device="cpu")
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, 8, N, A, dg_gru_hidden=8, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * 8, 8, A, hidden=(16, 16))
    resp = ResponseSpace(K_r, 8, 4, device="cpu")

    full_eps = [_make_ep(T=20, tid=k, seed=50 + k) for k in range(K_r)]
    chosen_ts = [[0, 3, 7], [2, 5, 11], [1, 4, 9]]
    # Untrimmed
    S_untrim = ResponseSpace.build_ref_episodes(full_eps, max_steps=100, num_actions=A, num_teammates=N, device="cpu")
    mask_u = torch.zeros_like(S_untrim["mask"])
    for k, ts in enumerate(chosen_ts):
        for t in ts:
            mask_u[k, t] = True
    S_untrim["mask"] = mask_u
    # Trimmed
    from core.nets import pad_sequences
    trim_eps = [{"keys": full_eps[k]["keys"][:max(ts) + 1], "mates": full_eps[k]["mates"][:max(ts) + 1]} for k, ts in enumerate(chosen_ts)]
    k_arr, _ = pad_sequences([e["keys"] for e in trim_eps], dtype=np.int64)
    m_arr, _ = pad_sequences([e["mates"] for e in trim_eps], dtype=np.int64)
    mask_t = torch.zeros((K_r, m_arr.shape[1]), dtype=torch.bool)
    for k, ts in enumerate(chosen_ts):
        for t in ts:
            mask_t[k, t] = True
    S_trim = {
        "keys": torch.as_tensor(k_arr, dtype=torch.long),
        "mates_oh": torch.nn.functional.one_hot(torch.as_tensor(m_arr, dtype=torch.long), A).float(),
        "mask": mask_t,
    }
    raw_u = resp._raw_advantage_profiles(critic, beh.D_G, model, beh.Z_real, S_untrim)
    raw_t = resp._raw_advantage_profiles(critic, beh.D_G, model, beh.Z_real, S_trim)
    torch.testing.assert_close(raw_u, raw_t, atol=1e-5, rtol=1e-5)


def test_procrustes_alignment_across_sref_refresh_and_outer_round_refit():
    torch.manual_seed(0)
    K_r, z_dim, d_y, N, A = 3, 6, 4, 3, 4
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=1, device="cpu")
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=8, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * 8, z_dim, A, hidden=(16, 16))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu", svd_energy_thresh=0.98)

    # S_ref 1 has N_valid = 15, S_ref 2 has N_valid = 24 (different shapes -> old guard skipped Procrustes!)
    S1 = ResponseSpace.build_ref_episodes([_make_ep(T=5, tid=k, seed=k) for k in range(K_r)], max_steps=100, num_actions=A, num_teammates=N)
    S2 = ResponseSpace.build_ref_episodes([_make_ep(T=8, tid=k, seed=k) for k in range(K_r)], max_steps=100, num_actions=A, num_teammates=N)
    Y1, _ = resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S1, reset_scale=True, global_step=0, freeze_basis=False)
    Y_before = Y1.clone()
    Y2, _ = resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S2, reset_scale=False, global_step=1000, freeze_basis=False)
    assert float((Y2 - Y_before).norm()) <= float((-Y2 - Y_before).norm()) + 1e-5
    V_eff = resp.V_d[:, :resp.d_eff]
    torch.testing.assert_close(V_eff.T @ V_eff, torch.eye(resp.d_eff), atol=1e-4, rtol=1e-4)

    # Verify _outer_imagine_round refits SVD when expand_imagined_teams returns added > 0
    cfg = load_config(os.path.join(ROOT_DIR, "configs", "v7_final.yaml"), [
        "dual_latent.svd_refit_on_add=true",
        "dual_latent.imagine_full_profile=true",
        "dual_latent.ref_sample_mode=recent_step_balanced",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["FXR+FXR+FXR", "FXL+FXL+FXL"], {"FXR+FXR+FXR": ("FXR",) * 3, "FXL+FXL+FXL": ("FXL",) * 3})
    for k in range(2):
        for i in range(4):
            agent.real_buffer.add(_make_ep(T=6, tid=k, seed=10 * k + i), agent.rng)
    agent.init_keys.append(torch.zeros(10, dtype=torch.long))
    S_init = agent._sample_ref_episodes()
    assert S_init is not None and "team_ids" in S_init
    agent.response.fit_svd(agent.Q_omega, agent.behavior.D_G, agent.env_model, agent.behavior.Z_real, agent.response.p_w, S_init, reset_scale=True, freeze_basis=False)
    refits_before = agent.response.svd_refits

    def fake_expand(env_model, D_G, Q_omega, g_omega, Z_real, ep_pools, init_t, q_opt, g_opt, cfg_in, **kw):
        agent.response.Z_img = torch.randn(1, agent.z_dim)
        agent.response.img_counts = [0]
        ep_pools.append([_make_ep(T=4, tid=-1, seed=99)])
        return 1

    agent.response.expand_imagined_teams = fake_expand
    agent._train_g_omega = lambda *a, **kw: None
    agent._outer_imagine_round()
    assert agent.response.svd_refits == refits_before + 1
    assert agent.last["imagined_added"] == 1


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_smoke(extra_overrides):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_config(os.path.join(ROOT_DIR, "configs", "v7_final.yaml"), [])
    dl = copy.deepcopy(cfg["dual_latent"])
    dl.update({
        "warmup_steps": 400,
        "init_env_steps": 5,
        "init_dg_steps": 20,
        "init_loc_ev_steps": 5,
        "init_q_omega_steps": 5,
        "init_g_omega_steps": 5,
        "init_inf_steps": 5,
        "init_ql_steps": 5,
        "imagine_min_steps": 1000,
        "imagine_fallback_steps": 1000,
        "imagine_check_every": 200,
        "imagine_q_steps": 5,
        "init_img_episodes": 8,
        "img_episodes_per_update": 4,
        "img_rollout_every": 400,
        "imagine_full_profile": True,
        "ref_sample_mode": "recent_step_balanced",
        "ref_refresh_on_imagine": True,
        "svd_refit_on_add": True,
        "save_model": True,
    })
    dl.update(extra_overrides)
    spec = spec_from_config({"env": "pursuit", "spec": {"world_size": [8, 8], "view_radius": 2, "max_steps": 40, "gamma": 0.95}})
    agent = DualLatentAgent(dl, spec, seed=0, device=device)
    train_labels = ["FXR+FXR+FXR", "FXL+FXL+FXL"]
    train_orders = {"FXR+FXR+FXR": ("FXR", "FXR", "FXR"), "FXL+FXL+FXL": ("FXL", "FXL", "FXL")}
    agent.begin_training(train_labels, train_orders)
    envs = [make_env(spec, train_orders[lbl], 10 + i) for i, lbl in enumerate(train_labels)]

    step, total, ep_i = 0, 2600, 0
    while step < total:
        tid = ep_i % len(envs)
        env = envs[tid]
        agent.set_team(tid, train_labels[tid])
        st = env.reset()
        ep_start, done = True, False
        while not done and step < total:
            obs = env.observe(st)
            a = agent.act_train(st.key, obs, ep_start)
            nst, r, term, trunc, info = env.step(a)
            nobs = env.observe(nst)
            mates = info.get("teammate_actions", info.get("mates")) if isinstance(info, dict) else info
            tr = Transition(
                key=st.key, obs=obs, action=a, reward=float(r), next_key=nst.key,
                next_obs=nobs, terminated=bool(term), truncated=bool(trunc),
                mates=tuple(int(m) for m in mates), team_id=tid, episode_start=ep_start,
            )
            step += 1
            agent.observe_train(tr, step / float(total))
            st = nst
            ep_start = False
            done = term or trunc
        ep_i += 1

    diag = agent.diagnostics()
    assert agent.built
    assert diag["imagine_full_profile"] is True
    assert diag["ref_sample_mode"] == "recent_step_balanced"
    assert diag["ref_n_valid"] > 0
    assert diag["imagination_active"] is True
    assert diag["K_g"] > 0
    # Verify S_ref team_ids balanced
    sr = agent.response.S_ref
    assert "team_ids" in sr
    c0 = int(sr["mask"][sr["team_ids"] == 0].sum().item())
    c1 = int(sr["mask"][sr["team_ids"] == 1].sum().item())
    assert abs(c0 - c1) <= 1
    for k in ("loss_dg", "loss_q_omega", "loss_ql", "loss_ce"):
        if k in diag:
            assert math.isfinite(float(diag[k])), f"{k} not finite: {diag[k]}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = agent.save_final(tmpdir)
        assert ckpt is not None and os.path.exists(ckpt)
        reloaded, _, _, _ = load_agent_from_ckpt(ckpt, spec=spec, device="cpu")
        actor = reloaded.make_eval_actor("L", None)
        actor.reset_team(0)
        actor.reset_episode()
        a_eval = actor.act(None, envs[0].observe(envs[0].reset()))
        assert 0 <= a_eval < 4


def test_gpu_smoke_dl_fullprof():
    _run_smoke({})


def test_gpu_smoke_dl_fullprof_cal():
    _run_smoke({
        "init_dg_steps": 30,
        "max_entropy_mult": 1.5,
        "max_imagined": 6,
        "imagine_eps": 0.05,
        "w_img_max": 0.20,
        "img_batch_frac_max": 0.15,
        "loc_ev_balanced_img": True,
        "post_img_max": 0.30,
        "loglik_eps": 0.05,
    })
