"""Comprehensive unit and end-to-end tests for DualLatentAgent (Recurrent D_G + Gated Imagination)
and ODITS continuous training."""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.common.fastsim import FastSim
from algos.dual_latent.agent import DualLatentAgent, StratifiedEpisodeBuffer
from algos.dual_latent.behavior_space import (
    BehaviorSpace,
    DualLatentTeamSim,
    GlobalBehaviorDecoder,
)
from algos.dual_latent.control import (
    DualLatentEvalActor,
    QLocal,
    SharedLocalQNet,
    compute_nstep_lookahead_targets,
    q_posterior_exact,
)
from algos.dual_latent.env_ensemble import PursuitEnsembleModel, teammate_features_np
from algos.dual_latent.inference import (
    LikelihoodRatioNet,
    compute_inf_loss,
    posterior_expectation,
    refine_particles,
)
from algos.dual_latent.response_space import (
    GlobalValueNet,
    ResponseCritic,
    ResponseProjector,
    ResponseSpace,
)
from algos.interleave import wrap
from algos.ours.local_channel import LocalGeometry
from algos.ours.local_channel_rec import RecLocalChannel, seq_masked_inputs, sequence_L_rec
from algos.ours.planner_rec import RecUCTPlanner
from core.runner import run_experiment
from env.pursuit.local_obs import local_obs_from_key
from scripts.run import load_config, make_agent, make_spec


def _random_pursuit_keys(n=32, w=8, seed=0):
    rng = np.random.default_rng(seed)
    keys = []
    for _ in range(n):
        cells = rng.permutation(w * w)[:5]
        flat = []
        for c in cells:
            flat.extend([int(c % w), int(c // w)])
        keys.append(tuple(flat))
    return keys


def _fake_ep_dict(T=10, w=8, tid=0, seed=0):
    rng = np.random.default_rng(seed)
    keys = _random_pursuit_keys(T + 1, w=w, seed=seed)
    mates = rng.integers(0, 4, size=(T, 3), dtype=np.int64)
    obs = np.stack([local_obs_from_key(k, (w, w), 2) for k in keys], axis=0)
    return {
        "obs": obs.astype(np.float32),
        "act": rng.integers(0, 4, size=T, dtype=np.int64),
        "rew": np.full(T, -0.01, dtype=np.float32),
        "keys": np.asarray(keys, dtype=np.int64),
        "mates": mates,
        "term": np.zeros(T, dtype=np.float32),
        "team_id": tid,
        "anchor_idx": tid,
        "z_code": None,
        "is_real": True,
    }


# ------------------------------------------------------------------ 1-2. Ensemble Env Model & Teammate Obs
def test_movement_labels_match_fastsim():
    w = 8
    fs = FastSim((w, w))
    rng = np.random.default_rng(42)
    keys = _random_pursuit_keys(64, w=w, seed=42)
    nxt = []
    expected = []
    for k in keys:
        dirs = [int(d) for d in rng.integers(0, 5, size=5)]
        moved = fs.apply_directions(k, dirs)
        nk = fs.remove_collisions(k, moved, rng)
        nxt.append(nk)
        expected.append(fs.movement_labels(k, nk))
    kt = torch.tensor(keys, dtype=torch.long)
    nt = torch.tensor(nxt, dtype=torch.long)
    got = PursuitEnsembleModel.movement_labels(kt, nt, w, w).numpy().tolist()
    assert got == expected


def test_ensemble_model_train_step_disagreement_and_obs():
    w, r = 8, 2
    model = PursuitEnsembleModel((w, w), r, num_teammates=3, ensemble_size=3,
                                 env_layers=(32, 32), memory_size=20, hist_memory_size=20,
                                 device="cpu", seed=0)
    fs = FastSim((w, w))
    rng = np.random.default_rng(7)
    keys = _random_pursuit_keys(40, w=w, seed=7)
    for k in keys:
        joint = tuple(int(a) for a in rng.integers(0, 4, size=4))
        dirs = [int(d) for d in rng.integers(0, 5, size=5)]
        nk = fs.remove_collisions(k, fs.apply_directions(k, dirs), rng)
        term = fs.is_terminal(nk)
        model.remember(k, joint, nk, term)
    tk = (2, 1, 1, 2, 3, 2, 2, 3, 2, 2)
    model.remember(keys[0], (0, 1, 2, 3), tk, True)
    assert model._hist_size == 20 and model._size == 20

    info = model.train_steps(4, batch_size=16)
    assert np.isfinite(info["move_loss"])
    pred_acc = model.predator_movement_accuracy(64)
    assert 0.0 <= pred_acc <= 1.0

    kt = model.keys_tensor(keys[:8])
    jt = torch.zeros((8, 4), dtype=torch.long)
    probs_all, u = model.predict_and_disagreement(kt, jt)
    assert probs_all.shape == (3, 8, 5, 5)
    assert (u >= -1e-7).all()
    nxt, rew, term, u2 = model.step(kt, jt, reward_scale=0.01)
    assert nxt.shape == (8, 10) and rew.shape == (8,) and term.shape == (8,) and u2.shape == (8,)

    obs_t = model.local_obs(kt).numpy()
    tm_obs_t = model.teammate_local_obs(kt).numpy()
    for i in range(8):
        np.testing.assert_allclose(obs_t[i], local_obs_from_key(keys[i], (w, w), r, agent_id=0), atol=1e-6)
        for n in range(3):
            np.testing.assert_allclose(
                tm_obs_t[i, n], local_obs_from_key(keys[i], (w, w), r, agent_id=n + 1), atol=1e-6
            )

    # Exact parity between GPU/Torch teammate_features and CPU numpy helper for MCTS
    tm_torch = model.teammate_features(kt).numpy()
    for i in range(8):
        tm_np = teammate_features_np(fs, keys[i], w, w, r, 3, model.feat_scale)
        np.testing.assert_allclose(tm_np, tm_torch[i], atol=1e-5)

    # Picklable FrozenEnsembleEnvModel snapshot
    snap = model.snapshot()
    snap2 = pickle.loads(pickle.dumps(snap))
    nk, rew_s, term_s = snap2.step(keys[0], (0, 1, 2, 3), np.random.default_rng(0))
    assert len(nk) == 10 and rew_s in (0.0, 1.0) and isinstance(term_s, bool)


# ------------------------------------------------------------------ 3. Recurrent D_G, Numpy Parity & RecUCTPlanner
def test_recurrent_dg_seq_matches_step_numpy_and_mcts():
    torch.manual_seed(0)
    B, T, N, A, F_tm, Z_dim, H = 3, 6, 3, 4, 24, 8, 16
    dec = GlobalBehaviorDecoder(F_tm, Z_dim, N, A, gru_hidden=H)
    tm_feats = torch.randn(B, T, N, F_tm)
    mates = torch.randint(0, A, (B, T, N))
    mates_oh = F.one_hot(mates, A).float()
    z = torch.randn(B, Z_dim)

    with torch.no_grad():
        logits_seq, states_seq, hn_seq = dec.forward_seq(tm_feats, mates_oh, z)
        assert states_seq.shape == (B, T + 1, N, H)
        s_t = dec.zero_state(B)
        logits_step_list, states_step_list = [], [s_t]
        for t in range(T):
            lg_t = dec.logits_step(tm_feats[:, t], s_t, z)
            s_t = dec.advance_step(tm_feats[:, t], mates_oh[:, t], z, s_t)
            logits_step_list.append(lg_t)
            states_step_list.append(s_t)
        logits_step = torch.stack(logits_step_list, dim=1)
        states_step = torch.stack(states_step_list, dim=1)

    torch.testing.assert_close(logits_seq, logits_step, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(states_seq, states_step, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hn_seq, s_t, atol=1e-5, rtol=1e-5)

    # Exact parity with NumpyRecGlobalDecoder / ZetaGlobalDecoder on CPU
    ndec = dec.numpy()
    ndec2 = pickle.loads(pickle.dumps(ndec))
    zdec = ndec2.at(z[0].numpy())
    s_np = zdec.zero()
    for t in range(T):
        probs_np = zdec.probs(s_np, tm_feats[0, t].numpy())
        probs_th = torch.softmax(logits_seq[0, t], dim=-1).numpy()
        np.testing.assert_allclose(probs_np, probs_th, atol=1e-5)
        s_np = zdec.advance(s_np, tm_feats[0, t].numpy(), mates[0, t].numpy())
        np.testing.assert_allclose(s_np, states_seq[0, t + 1].numpy(), atol=1e-5)

    beh = BehaviorSpace(2, F_tm, 16, Z_dim, N, A, dg_gru_hidden=H, dl_hidden=(16, 16), use_local_channel=True)
    tids = torch.tensor([0, 1, 0])
    mask = torch.ones(B, T)
    loss, ce, acc = beh.loss_dg_seq(tm_feats, mates, tids, mask)
    assert loss.requires_grad and torch.isfinite(ce) and 0.0 <= float(acc) <= 1.0

    # RecUCTPlanner integration with FrozenEnsembleEnvModel, DualLatentTeamSim, and FrozenVGRec
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    k_list = _random_pursuit_keys(6, w=8, seed=1)
    model.remember(k_list[0], (0, 1, 2, 3), k_list[1], False)
    vg = GlobalValueNet(Z_dim, vphi_dim=8, dg_mem_dim=N * H, hidden=16, head_hidden=8, hyper_hidden=16)
    vg_f = vg.numpy()
    vg_f.set_cond(z[0].numpy())
    fs = FastSim((8, 8))
    team_sim = DualLatentTeamSim(zdec, fs, (8, 8), 2, model.feat_scale, "pursuit")
    planner = RecUCTPlanner(iterations=12, cp=1.41, gamma=0.95, max_depth=3, rollout_depth=3, num_actions=A)
    a, q_root, v_root = planner.search(
        k_list[0], model.snapshot(), team_sim, team_sim.zero(), np.random.default_rng(0),
        leaf_value=lambda k, sd: vg_f(fs.value_features(k), sd),
        tracker=team_sim, root_sd=team_sim.zero(),
    )
    assert 0 <= a < A and q_root.shape == (A,) and np.isfinite(v_root)


# ------------------------------------------------------------------ 4. Weighted SVD Propositions 1 & 3 + Procrustes
def test_weighted_svd_propositions_1_and_3():
    torch.manual_seed(0)
    K_r, z_dim, d_y, A, N, H_dg = 5, 6, 4, 4, 3, 12
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(32, 32))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu", svd_energy_thresh=1.0)
    Z = torch.randn(K_r, z_dim)
    p_w = torch.tensor([0.3, 0.25, 0.2, 0.15, 0.1])
    ref_eps = [_fake_ep_dict(T=8, w=8, tid=k, seed=k + 1) for k in range(3)]
    S_ref = ResponseSpace.build_ref_episodes(ref_eps, max_steps=64, num_actions=A, num_teammates=N, device="cpu")

    Y, _ = resp.fit_svd(critic, beh.D_G, model, Z, p_w, S_ref)
    assert Y.shape == (K_r, d_y)
    torch.testing.assert_close((p_w[:, None] * Y).sum(dim=0), torch.zeros(d_y), atol=1e-5, rtol=1e-5)

    # Proposition 1: ||y_k - y_l||^2 + ||(I - V_d V_d^T)(a_k - a_l)||^2 == d_R(k, l)^2
    raw = resp._raw_advantage_profiles(critic, beh.D_G, model, Z, S_ref) / resp.q_scale
    for k in range(K_r):
        for l in range(K_r):
            diff_a = raw[k] - raw[l]
            d_r_sq = float((diff_a ** 2).sum().item())
            y_dist_sq = float(((Y[k] - Y[l]) ** 2).sum().item())
            orth = diff_a - resp.V_d @ (resp.V_d.T @ diff_a)
            orth_sq = float((orth ** 2).sum().item())
            assert np.isclose(y_dist_sq + orth_sq, d_r_sq, rtol=1e-5, atol=1e-5)

    # Proposition 3: sum_k q(k) y_k == V_d^T (a[sum q(k) Q_k] - a_bar)
    q = torch.tensor([0.4, 0.1, 0.2, 0.05, 0.25])
    with torch.no_grad():
        mask = S_ref["mask"]
        T_ref = S_ref["keys"].shape[1]
        sf = model.state_features(S_ref["keys"])[mask]
        tm = model.teammate_features(S_ref["keys"])
        Q_list = []
        for k in range(K_r):
            _, s_seq, _ = beh.D_G.forward_seq(tm, S_ref["mates_oh"], Z[k:k + 1].expand(len(ref_eps), -1))
            s_val = s_seq[:, :T_ref][mask].reshape(sf.shape[0], -1)
            Q_list.append(critic(sf, s_val, Z[k:k + 1].expand(sf.shape[0], -1)))
        Q_mix = sum(float(q[k]) * Q_list[k] for k in range(K_r))
        N_val = sf.shape[0]
        adv_mix = (Q_mix - Q_mix.mean(dim=-1, keepdim=True)).reshape(-1) / np.sqrt(N_val * A) / resp.q_scale
        lhs = (q[:, None] * Y).sum(dim=0)
        rhs = resp.V_d.T @ (adv_mix - resp.a_bar)
        torch.testing.assert_close(lhs, rhs, atol=1e-5, rtol=1e-5)

    assert resp.sigma_y() > 0.0
    # Cooldown prevents premature refits; freeze_basis=True locks SVD permanently
    refitted_early = resp.refresh_labels(critic, beh.D_G, model, Z, energy_loss_thresh=-1.0, cooldown=1000, global_step=10)
    assert not refitted_early and resp.svd_refits == 0
    refitted_late = resp.refresh_labels(critic, beh.D_G, model, Z, energy_loss_thresh=-1.0, cooldown=100, global_step=200)
    assert refitted_late and resp.svd_refits == 1
    resp.fit_svd(critic, beh.D_G, model, Z, p_w, S_ref, global_step=300, freeze_basis=True)
    assert not resp.refresh_labels(critic, beh.D_G, model, Z, energy_loss_thresh=-1.0, cooldown=0, global_step=999999)
    assert resp.svd_refits == 1


# ------------------------------------------------------------------ 5. Gradient Firewalls (Rules 1-7) & MVE Q_Omega
def test_gradient_firewalls_rules_1_to_7():
    torch.manual_seed(0)
    K_r, z_dim, d_y, obs_dim, A, N, H_dg = 3, 6, 4, 14, 4, 3, 12
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    keys = _random_pursuit_keys(16, w=8, seed=3)
    for k in keys:
        model.remember(k, (0, 1, 2, 3), k, False)

    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16),
                        use_local_channel=True)
    vg = GlobalValueNet(z_dim, vphi_dim=8, dg_mem_dim=N * H_dg, hidden=16, head_hidden=8, hyper_hidden=16)
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(16, 16))
    g_omega = ResponseProjector(z_dim, d_y, hidden=(16, 16))
    s_net = LikelihoodRatioNet(obs_dim, A, z_dim, d_y, id_hidden=16, score_dim=16, use_local_channel=True)
    q_l = QLocal(obs_dim, A, d_y, hidden=16, head_hidden=8, hyper_hidden=16, condition="hyper")
    q_lt = QLocal(obs_dim, A, d_y, hidden=16, head_hidden=8, hyper_hidden=16, condition="hyper")

    # Rule 1 & 2: L_Omega (MVE / mcts_root / hybrid) must not put grad on env_model, D_G, or Z_real
    opt_q = torch.optim.SGD(critic.net.parameters(), lr=0.01)
    pools = [[_fake_ep_dict(T=6, w=8, tid=k, seed=k + i * 10) for i in range(2)] for k in range(K_r)]
    for ep_l in pools:
        for e in ep_l:
            e["q_root"] = np.zeros((len(e["act"]), A), dtype=np.float32)
    p_w = torch.full((K_r,), 1.0 / K_r)
    for tm_mode in ("mve", "mcts_root", "hybrid"):
        loss_qo = critic.train_step(
            model, beh.D_G, beh.Z_real, pools, p_w, opt_q,
            batch_size=4, ep_batch=3, n_step=3, n_mc=2,
            target_mode=tm_mode, plan_eps=[pools[0][0], pools[1][0]],
        )
        assert np.isfinite(loss_qo)
        assert beh.Z_real.grad is None
        assert all(p.grad is None for p in beh.D_G.parameters())
        assert all(p.grad is None for m in model.move_nets for p in m.parameters())

    # Rules 3, 4, 7: L_inf with dual_beta=0 puts zero grad on Z_real & g_omega & tau stays bounded
    B, T = 4, 5
    ep_batch = [_fake_ep_dict(T=T, w=8, tid=i % K_r, seed=20 + i) for i in range(B)]
    obs_f = torch.as_tensor(np.stack([e["obs"] for e in ep_batch]), dtype=torch.float32)
    mates_t = torch.as_tensor(np.stack([e["mates"] for e in ep_batch]), dtype=torch.long)
    keys_f = torch.as_tensor(np.stack([e["keys"] for e in ep_batch]), dtype=torch.long)
    act_t = torch.as_tensor(np.stack([e["act"] for e in ep_batch]), dtype=torch.long)
    prev_f = torch.zeros(B, T + 1, A)
    prev_f[:, 1:] = F.one_hot(act_t, A).float()
    lengths_t = torch.full((B,), T, dtype=torch.long)

    geom = LocalGeometry((8, 8), 2, N, device="cpu")
    L_bias = sequence_L_rec(geom, beh.D_loc_ev, obs_f, lengths_t, beh.Z_real, 0.01)[:, :T]
    Y_bar = torch.randn(K_r, d_y, requires_grad=True)
    batch = {
        "obs": obs_f[:, :T],
        "obs_full": obs_f,
        "prev_a": prev_f[:, :T],
        "prev_a_full": prev_f,
        "mates": mates_t,
        "keys_full": keys_f,
        "mask": torch.ones(B, T),
        "step_weights": torch.ones(B, T),
        "z_codes": beh.Z_real[torch.tensor([0, 1, 2, 0])].detach(),
        "anchor_idx": torch.tensor([0, 1, 2, 0]),
        "team_ids": torch.tensor([0, 1, 2, 0]),
    }
    loss_inf, inf_info = compute_inf_loss(
        s_net, beh, batch, beh.Z_real, Y_bar, p_w,
        beh.Z_real.detach(), m_neg=4, lam_ce=1.0, lam_nce=0.2, lam_y=0.1, lam_dl=0.5,
        dual_beta=0.0, L_bias=L_bias,
    )
    assert "loss_ce" in inf_info and 0.05 <= float(s_net.tau().item()) <= 2.0
    loss_inf.backward()
    assert beh.Z_real.grad is None or torch.all(beh.Z_real.grad == 0)
    assert Y_bar.grad is None
    assert all(p.grad is None for p in g_omega.parameters())
    assert all(p.grad is None for p in beh.D_loc_ev.parameters())

    # Rule 7: dual_beta = 0.1 puts nonzero grad on Z_real from L_DL only
    s_net.zero_grad(); beh.zero_grad()
    loss_inf2, _ = compute_inf_loss(
        s_net, beh, batch, beh.Z_real, Y_bar.detach(), p_w,
        beh.Z_real.detach(), m_neg=4, lam_ce=1.0, lam_nce=0.2, lam_y=0.1, lam_dl=0.5,
        dual_beta=0.1, L_bias=L_bias,
    )
    loss_inf2.backward()
    assert beh.Z_real.grad is not None and beh.Z_real.grad.abs().sum().item() > 0

    # LocalChannel training never pushes grad into Z_real
    beh.zero_grad()
    ctx_m, C_m, has_m = seq_masked_inputs(geom, obs_f, lengths_t)
    phi_f = model.sim.teammate_feats(keys_f[:, :T].reshape(B * T, -1))[:, 1:N + 1].float().reshape(B, T, N, -1)
    l_ch, _, _ = beh.loss_local_channel(phi_f, mates_t, batch["mask"], ctx_m, C_m, has_m, batch["z_codes"])
    l_ch.backward()
    assert beh.Z_real.grad is None or torch.all(beh.Z_real.grad == 0)

    # Rule 5: L_QL with lookahead targets puts zero grad on s_net, V_G, Q_omega, D_G, Z_real
    s_net.zero_grad(); beh.zero_grad(); critic.zero_grad(); g_omega.zero_grad(); vg.vg.zero_grad()
    valid = batch["mask"].nonzero()[:6]
    targets = compute_nstep_lookahead_targets(
        q_lt, s_net, vg, model, beh.D_G, batch, valid,
        beh.Z_real, Y_bar.detach(), p_w, sigma_y=0.05, gamma=0.95, n_step=3, K=2, M_cont=2,
        local_channel_L=sequence_L_rec(geom, beh.D_loc_ev, obs_f, lengths_t, beh.Z_real, 0.01),
    )
    cond = Y_bar.detach()[batch["anchor_idx"]][:, None, :].expand(-1, T, -1)
    q_pred, _ = q_l(batch["obs"], batch["prev_a"], cond)
    loss_ql = ((q_pred[valid[:, 0], valid[:, 1]] - targets) ** 2).mean()
    loss_ql.backward()
    assert all(p.grad is None for p in s_net.parameters())
    assert all(p.grad is None for p in vg.vg.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.grad is None for p in beh.D_G.parameters())
    assert beh.Z_real.grad is None


# ------------------------------------------------------------------ 6. Posterior Q-avg Execution
def test_posterior_q_avg_and_local_channel_actor():
    torch.manual_seed(0)
    K_r, z_dim, d_y, obs_dim, A, N, H_dg = 3, 6, 4, 14, 4, 3, 12
    q_net = QLocal(obs_dim, A, d_y, hidden=16, head_hidden=8, hyper_hidden=16, condition="hyper")
    s_net = LikelihoodRatioNet(obs_dim, A, z_dim, d_y, id_hidden=16, score_dim=16, use_local_channel=True)
    beh = BehaviorSpace(K_r, 24, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16), use_local_channel=True)
    g_omega = ResponseProjector(z_dim, d_y, hidden=(16, 16))
    geom = LocalGeometry((8, 8), 2, N, device="cpu")
    ch = RecLocalChannel(geom, beh.D_loc_ev, 0.01)

    Z_anc = beh.Z_real.detach()
    Y_anc = torch.randn(K_r, d_y)
    p_w = torch.full((K_r,), 1.0 / K_r)

    actor = DualLatentEvalActor(
        s_net, beh.D_L, g_omega, q_net, Z_anc, Y_anc, p_w,
        sigma0=0.2, ood_thresh=5.0, kappa=0.05, n_particles=8,
        infer_mode="response_expectation", ql_y_source="inferred",
        env_name="pursuit", world_size=(8, 8), view_radius=2,
        num_teammates=N, num_actions=A, channel=ch,
    )
    actor2 = pickle.loads(pickle.dumps(actor))
    actor2.reset_team(42)
    actor2.reset_episode()
    ep = _fake_ep_dict(T=4, w=8, tid=0, seed=5)
    for t in range(4):
        a = actor2.act(None, ep["obs"][t])
        assert 0 <= a < A

    # Check q_posterior_exact linearity wrt one-hot vs uniform posterior
    uQ = torch.randn(1, 16)
    w_one = torch.tensor([[0.0, 1.0, 0.0]])
    q_exact = q_posterior_exact(q_net, uQ, Y_anc, w_one)
    q_direct = q_net.head(uQ, Y_anc[1:2])
    torch.testing.assert_close(q_exact, q_direct, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ 7. Posterior & Particles
def test_posterior_t0_and_particle_refinement():
    torch.manual_seed(0)
    K_r, z_dim, d_y = 4, 6, 3
    beh = BehaviorSpace(K_r, 24, 16, z_dim, 3, 4, dg_gru_hidden=16, dl_hidden=(16, 16))
    s_net = LikelihoodRatioNet(14, 4, z_dim, d_y, id_hidden=16, score_dim=16)
    p_w = torch.tensor([0.4, 0.3, 0.2, 0.1])
    Y_anc = torch.randn(K_r, d_y)
    Y_anc = Y_anc - (p_w[:, None] * Y_anc).sum(dim=0, keepdim=True)

    h_zero = torch.zeros(1, 16)
    with torch.no_grad():
        s_net.u_net.net[-1].weight.zero_()
        s_net.u_net.net[-1].bias.zero_()
        y0, _, w0 = posterior_expectation(s_net, h_zero, beh.Z_real, Y_anc, p_w, kappa=0.0)
        torch.testing.assert_close(w0[0], p_w, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y0[0], torch.zeros(d_y), atol=1e-5, rtol=1e-5)

    before = [p.clone() for p in s_net.parameters()]
    P = torch.randn(8, z_dim) * 0.2
    P_new, log_imp = refine_particles(P, w0[0], torch.randn(1, 16), beh.Z_real, beh, s_net, n_steps=3)
    assert P_new.shape == (8, z_dim) and log_imp.shape == (8,) and torch.isfinite(log_imp).all()
    for p0, p1 in zip(before, s_net.parameters()):
        assert torch.equal(p0, p1)
        assert p1.grad is None


# ------------------------------------------------------------------ 8. Imagined Expansion (Algo A & B)
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_imagined_expansion_forward_and_reverse(mode):
    torch.manual_seed(0)
    K_r, z_dim, d_y, N, A, H_dg = 3, 6, 3, 3, 4, 12
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    keys = _random_pursuit_keys(24, w=8, seed=11)
    for k in keys:
        model.remember(k, (0, 1, 2, 3), k, False)
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16))
    with torch.no_grad():
        beh.Z_real.copy_(torch.randn(K_r, z_dim) * 0.8)
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(16, 16))
    g_omega = ResponseProjector(z_dim, d_y, hidden=(16, 16))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu", w_img_max=0.4)
    ref_eps = [_fake_ep_dict(T=6, w=8, tid=k, seed=k + 1) for k in range(K_r)]
    S_ref = ResponseSpace.build_ref_episodes(ref_eps, max_steps=64, num_actions=A, num_teammates=N, device="cpu")
    resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S_ref)
    g_opt = torch.optim.Adam(g_omega.parameters(), lr=1e-2)
    q_opt = torch.optim.Adam(critic.net.parameters(), lr=1e-3)
    g_omega.train_steps(beh.Z_real, resp.Y_exact, g_opt, n_steps=30)

    pools = [[_fake_ep_dict(T=6, w=8, tid=k, seed=k + 10 * i) for i in range(2)] for k in range(K_r)]
    init_t = model.keys_tensor(keys[:8])
    cfg = {
        "imagine_mode": mode, "imagine_metric": "response", "max_imagined": 6,
        "imagine_per_round": 2, "imagine_candidates": 24, "imagine_eps": 1e-4,
        "imagine_q_steps": 5, "support_u_mult": 10.0, "max_entropy_ratio": 1.0,
        "q_omega_batch": 8, "q_omega_ep_batch": 4, "q_omega_mc": 2, "g_omega_steps": 10,
    }
    added = resp.expand_imagined_teams(model, beh.D_G, critic, g_omega, beh.Z_real,
                                       pools, init_t, q_opt, g_opt, cfg)
    assert added >= 0
    assert resp.K == K_r + resp.K_g
    if resp.K_g > 0:
        assert resp.p_w[K_r:].sum().item() <= 0.5 + 1e-6


# ------------------------------------------------------------------ 9. Stratified Buffer & Imagination Gate
def test_stratified_episode_buffer_and_imagination_gate():
    rng = np.random.default_rng(0)
    buf = StratifiedEpisodeBuffer(num_teams=3, recent_cap=5, hist_cap=10, team_cap=5)
    for i in range(30):
        buf.add({"team_id": i % 3, "id": i}, rng)
    assert len(buf.recent) == 5 and len(buf.hist) == 10 and buf.seen == 30
    assert any(ep["id"] < 25 for ep in buf.hist)
    sampled = buf.sample(20, hist_frac=0.5, rng=rng)
    assert len(sampled) == 20

    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        warmup_steps=40, imagine_min_steps=500, imagine_pred_acc_thresh=0.5,
        imagine_rew_loss_thresh=1.0, imagine_dg_acc_thresh=0.0,
        init_env_steps=2, init_dg_steps=2, init_q_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=6, w=8, tid=i % 3, seed=i), agent.rng)
    for k in _random_pursuit_keys(10, w=8, seed=2):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.env_model.remember(_random_pursuit_keys(1, w=8, seed=99)[0], (0, 1, 2, 3),
                             (2, 1, 1, 2, 3, 2, 2, 3, 2, 2), True)
    agent._initial_build()
    assert not agent.imagination_active and agent.response.K_g == 0 and len(agent.img_episodes) == 0

    # Gate stays closed when total_steps < imagine_min_steps or plan_episodes < threshold
    agent.total_steps = 100
    agent.last["reward_loss"] = 0.01
    agent.last["dg_acc"] = 0.9
    agent.last["loss_vg"] = 0.01
    assert not agent._check_imagination_gate()

    # Gate opens when all criteria are satisfied
    agent.total_steps = 600
    agent.plan_episodes = int(agent.cfg["imagine_min_plan_eps"])
    agent.cfg["imagine_pred_acc_thresh"] = 0.0
    agent.cfg["imagine_vg_loss_thresh"] = 1.0
    assert agent._check_imagination_gate()
    assert agent.imagination_active


# ------------------------------------------------------------------ 10. Eval Actor Picklability & Locality
def test_eval_actor_picklable_and_strictly_local():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    actor = agent.make_eval_actor("L", None)
    blob = pickle.dumps(actor)
    actor2 = pickle.loads(blob)
    actor2.reset_team(123)
    actor2.reset_episode()
    o0 = np.zeros(spec.obs_dim, dtype=np.float32)
    o1 = np.zeros(spec.obs_dim, dtype=np.float32)
    a0 = actor2.act(None, o0)
    a1 = actor2.act(None, o1)
    assert 0 <= a0 < spec.num_actions and 0 <= a1 < spec.num_actions


def test_shared_local_gru_weight_sharing_firewalls_and_eval():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"]["shared_local_gru"] = True
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})

    assert isinstance(agent.Q_L, SharedLocalQNet)
    assert agent.Q_L.gru is agent.s_net.gru
    assert agent.Q_L.fc_in is agent.s_net.fc_in
    assert agent.Q_L_target.gru is not agent.Q_L.gru

    # Q_L backward updates head + shared GRU/fc_in without leaking into inference towers or global zones
    for i in range(4):
        ep = _fake_ep_dict(T=5, w=8, tid=i % 3, seed=50 + i)
        agent.real_buffer.add(ep, agent.rng)
        agent.local_replay.append(ep)
    for k in _random_pursuit_keys(8, w=8, seed=61):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent._train_ql_steps(1)
    assert all(p.grad is None for p in agent.s_net.u_net.parameters())
    assert all(p.grad is None for p in agent.s_net.v_net.parameters())
    assert all(p.grad is None for p in agent.V_G.vg.parameters())
    assert all(p.grad is None for p in agent.Q_omega.parameters())
    assert all(p.grad is None for p in agent.behavior.D_G.parameters())
    assert agent.behavior.Z_real.grad is None
    assert agent.s_net.gru.weight_ih_l0.grad is not None

    actor = agent.make_eval_actor("L", None)
    actor2 = pickle.loads(pickle.dumps(actor))
    assert actor2.shared_local_gru is True
    actor2.reset_team(7)
    actor2.reset_episode()
    o0 = np.zeros(spec.obs_dim, dtype=np.float32)
    a0 = actor2.act(None, o0)
    a1 = actor2.act(None, o0)
    assert 0 <= a0 < spec.num_actions and 0 <= a1 < spec.num_actions
    assert actor2.h_c is None


# ------------------------------------------------------------------ 11. ODITS Continuous Runner E2E (All Methods)
@pytest.mark.parametrize("method", ["dual_latent", "odits", "teamster", "plastic_policy", "recbayes"])
def test_odits_continuous_runner_all_methods(tmp_path, method):
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg.update(total_steps=160, eval_every=80, n_eval=2, eval_workers=0, eval_set="hom")
    cfg["dual_latent"].update(
        warmup_steps=60, init_env_steps=4, init_dg_steps=4, init_loc_ev_steps=4, init_q_omega_steps=4,
        init_g_omega_steps=4, init_imagine_rounds=1, init_img_episodes=6,
        init_inf_steps=4, init_ql_steps=4, imagine_q_steps=2, g_omega_steps=4,
        dg_batch_episodes=4, loc_ev_batch=4, q_omega_batch=8, q_omega_ep_batch=4,
        q_omega_nstep=2, q_omega_mc=2, ql_batch=4, q_target_states=12, ql_nstep=2, q_all_samples=2, q_cont_samples=2,
        mcts_iterations=8, vg_batch=4, vg_max_steps_per_ep=4, n_warm=1,
        plan_prob_early=0.5, svd_upgrade_step=120, svd_upgrade_min_plan=1,
        imagine_min_steps=80, imagine_min_plan_eps=1, imagine_pred_acc_thresh=0.0,
        imagine_rew_loss_thresh=10.0, imagine_dg_acc_thresh=0.0, imagine_vg_loss_thresh=10.0,
        imagine_check_every=40, env_update_every=40, q_omega_update_every=40, label_refresh_every=80,
        imagine_every=1000, img_rollout_every=80, vg_img_plan_every=0, inf_update_every=40, ql_update_every=40,
    )
    cfg["odits"].update(min_episodes=2, batch_size=2)
    cfg["teamster"].update(mcts_iterations=5)
    cfg["recbayes"].update(rollout_steps=40, clf_steps=10, ppo_epochs=2)

    spec = make_spec(cfg)
    agent = make_agent(method, cfg, spec, seed=0, device="cpu")
    if method in ("teamster", "plastic_policy", "recbayes"):
        agent = wrap(agent)
    out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=str(tmp_path), log=lambda m: None)

    files = os.listdir(out_dir)
    assert not any(f.startswith("session") for f in files)
    assert os.path.exists(os.path.join(out_dir, "eval.csv"))
    assert os.path.exists(os.path.join(out_dir, "diagnostics.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "train_log.csv"))
    assert os.path.exists(os.path.join(out_dir, "meta.json"))

    df = pd.read_csv(os.path.join(out_dir, "eval.csv"))
    assert set(df["global_step"].unique()) == {0, 80, 160}
    assert set(df["eval_team"].unique()) == {"AAA", "BBB", "CCC", "DDD"}
    assert df["return"].notna().all()


# ------------------------------------------------------------------ 12. Ablation Switches Smoke
@pytest.mark.parametrize("overrides", [
    {"infer_mode": "behavior_mean"},
    {"infer_mode": "direct_regression"},
    {"imagine_metric": "behavior"},
    {"ql_y_source": "true"},
    {"ql_y_source": "zero"},
    {"use_local_channel": False},
    {"q_condition": "concat"},
    {"q_omega_target_mode": "mcts_root"},
    {"q_omega_target_mode": "hybrid"},
    {"eval_conditions": ["L", "GL", "G"]},
    {"dual_beta": 0.1},
    {"kappa": 0.0},
    {"lambda_y": 0.0},
    {"shared_local_gru": True},
])
def test_dual_latent_ablation_switches(tmp_path, overrides):
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg.update(total_steps=100, eval_every=100, n_eval=1, eval_workers=0, eval_set="test")
    cfg["dual_latent"].update(
        warmup_steps=50, init_env_steps=4, init_dg_steps=4, init_loc_ev_steps=4, init_q_omega_steps=4,
        init_g_omega_steps=4, init_imagine_rounds=1, init_img_episodes=4,
        init_inf_steps=4, init_ql_steps=4, imagine_q_steps=2, g_omega_steps=4,
        dg_batch_episodes=4, loc_ev_batch=4, q_omega_batch=8, q_omega_ep_batch=4,
        q_omega_nstep=2, q_omega_mc=2, ql_batch=4, q_target_states=12, ql_nstep=2, q_all_samples=2, q_cont_samples=2,
        mcts_iterations=6, vg_batch=4, vg_max_steps_per_ep=4, n_warm=1,
    )
    cfg["dual_latent"].update(overrides)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=str(tmp_path), log=lambda m: None)
    df = pd.read_csv(os.path.join(out_dir, "eval.csv"))
    assert df["return"].notna().all()


# ------------------------------------------------------------------ 13. v4 Imagination & De-biasing Tests
def test_v4_dg_freeze_on_imagine():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        warmup_steps=40, imagine_min_steps=0, imagine_min_plan_eps=0,
        imagine_pred_acc_thresh=0.0, imagine_rew_loss_thresh=10.0,
        imagine_dg_acc_thresh=0.0, imagine_vg_loss_thresh=10.0,
        init_env_steps=2, init_dg_steps=2, init_q_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
        env_update_every=10, freeze_dg_on_imagine=True,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=6, w=8, tid=i % 3, seed=i), agent.rng)
    for k in _random_pursuit_keys(10, w=8, seed=3):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.env_model.remember(_random_pursuit_keys(1, w=8, seed=88)[0], (0, 1, 2, 3),
                             (2, 1, 1, 2, 3, 2, 2, 3, 2, 2), True)
    agent._initial_build()
    assert agent._check_imagination_gate()

    z_before = agent.behavior.Z_real.detach().clone()
    dg_before = [p.detach().clone() for p in agent.behavior.D_G.parameters()]
    agent.total_steps = 9  # next observe_train hits env_update_every=10
    from core.agent_api import Transition
    tr = Transition(
        key=_random_pursuit_keys(1, w=8, seed=12)[0],
        obs=np.zeros(spec.obs_dim, dtype=np.float32),
        action=0, mates=(1, 2, 3), reward=-0.01,
        next_key=_random_pursuit_keys(1, w=8, seed=13)[0],
        next_obs=np.zeros(spec.obs_dim, dtype=np.float32),
        terminated=False, truncated=False, episode_start=True, team_id=0,
    )
    agent._ep_act, agent._ep_rew, agent._ep_mates, agent._ep_term = [], [], [], []
    agent._ep_keys = [tr.key]
    agent._ep_obs = [tr.obs]
    agent.observe_train(tr, 0.5)
    assert torch.equal(z_before, agent.behavior.Z_real)
    for p0, p1 in zip(dg_before, agent.behavior.D_G.parameters()):
        assert torch.equal(p0, p1)


def test_v4_start_pool_and_prune_remap():
    torch.manual_seed(0)
    K_r, z_dim, d_y, N, A, H_dg = 3, 6, 3, 3, 4, 12
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    keys = _random_pursuit_keys(24, w=8, seed=21)
    for k in keys:
        model.remember(k, (0, 1, 2, 3), k, False)
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(16, 16))
    g_omega = ResponseProjector(z_dim, d_y, hidden=(16, 16))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu", w_img_max=0.4)
    ref_eps = [_fake_ep_dict(T=6, w=8, tid=k, seed=k + 1) for k in range(K_r)]
    S_ref = ResponseSpace.build_ref_episodes(ref_eps, max_steps=64, num_actions=A, num_teammates=N, device="cpu")
    resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S_ref)
    g_opt = torch.optim.Adam(g_omega.parameters(), lr=1e-2)
    init_t = model.keys_tensor(keys[:8])

    pool = resp.build_anchor_start_pool(
        model, beh.D_G, critic, beh.Z_real[0].detach(), init_t,
        ref_eps=ref_eps, own_img_eps=[_fake_ep_dict(T=5, w=8, tid=-1, seed=99)],
        pool_size=20, q_eps=0.15, q_horizon=10, include_q_omega=True,
    )
    assert len(pool) >= 12 and all("keys" in e and "mates" in e for e in pool)

    # Insert 2 imagined codes where the second is an exact duplicate -> prune should drop index 1
    resp.Z_img = torch.stack([beh.Z_real[0].detach() + 2.0, beh.Z_real[0].detach() + 2.0], dim=0)
    resp.img_counts = [10, 20]
    resp.Y_bar = torch.zeros((K_r + 2, d_y))
    cfg = {"support_u_mult": 100.0, "max_entropy_ratio": 1.0, "imagine_metric": "behavior",
           "imagine_eps": 0.1, "prune_nov_ratio": 0.5, "g_omega_steps": 5}
    kept, old_to_new, n_pruned = resp.reaudit_and_prune(
        model, beh.D_G, critic, g_omega, beh.Z_real, init_t, g_opt, cfg,
    )
    assert n_pruned == 1 and kept == [0] and old_to_new == {K_r: K_r}
    assert resp.K_g == 1 and resp.img_counts == [10]


def test_v4_kaplan_meier_and_zone3_weighted_loss():
    # Natural termination (terminated=True) should NOT reduce survival; truncation (terminated=False) should
    eps_km = [
        {"act": np.zeros(2), "terminated": True},   # ends naturally at T=2
        {"act": np.zeros(2), "terminated": False},  # artificially truncated at t=2
        {"act": np.zeros(5), "terminated": False},  # artificially truncated at t=5
        {"act": np.zeros(6), "terminated": False},  # reaches horizon=6
    ]
    surv = DualLatentAgent._kaplan_meier_survival(eps_km, T_max=8, horizon=6, step_decay=1.0)
    assert surv[0] == 1.0 and surv[1] == 1.0
    # At t=2: ep0 ended naturally after t=1 -> at-risk set has {ep1, ep2, ep3} (n=3), truncated={ep1} (d=1)
    assert abs(float(surv[2]) - (2.0 / 3.0)) < 1e-5
    assert surv[6] == 0.0 and surv[7] == 0.0

    # Verify compute_inf_loss works with train_prior_t & neg_weights and masks out zero-prior steps safely
    torch.manual_seed(0)
    K_r, z_dim, d_y, O, A, N, B, T = 3, 6, 4, 14, 4, 3, 4, 6
    s_net = LikelihoodRatioNet(O, A, z_dim, d_y, id_hidden=16, score_dim=16)
    beh = BehaviorSpace(K_r, 24, 16, z_dim, N, A, dg_gru_hidden=12, dl_hidden=(16, 16))
    batch = {
        "obs": torch.randn(B, T, O),
        "prev_a": torch.zeros(B, T, A),
        "mates": torch.randint(0, A, (B, T, N)),
        "mask": torch.ones(B, T),
        "step_weights": torch.ones(B, T),
        "z_codes": beh.Z_real[torch.arange(B) % K_r].detach(),
        "anchor_idx": torch.tensor([0, 1, 2, -1], dtype=torch.long),
        "team_ids": torch.tensor([0, 1, 2, -1], dtype=torch.long),
    }
    train_prior_t = torch.full((T, K_r), 1.0 / K_r)
    train_prior_t[T - 1, 0] = 0.0  # zero prior at last step for anchor 0 must remain finite
    neg_pool = beh.Z_real.detach()
    neg_weights = torch.ones(T, K_r)
    loss, info = compute_inf_loss(
        s_net, beh, batch, beh.Z_real, torch.randn(K_r, d_y), torch.full((K_r,), 1.0 / K_r),
        neg_pool, m_neg=2, train_prior_t=train_prior_t, neg_weights=neg_weights,
    )
    assert torch.isfinite(loss) and all(np.isfinite(v) for v in info.values())


def test_v4_ql_disagreement_truncation_bootstraps_and_replay_ratio():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(warmup_steps=20, w_img_max=0.4, img_ramp_steps=100)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    for i in range(4):
        ep = _fake_ep_dict(T=5, w=8, tid=i % 3, seed=70 + i)
        agent.real_buffer.add(ep, agent.rng)
        agent.local_replay.append(ep)
    for k in _random_pursuit_keys(8, w=8, seed=75):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)

    # Set Q_L_target head bias high so bootstrap value > 0 is distinguishable from 0 termination
    with torch.no_grad():
        for p in agent.Q_L_target.head.parameters():
            p.zero_()
        agent.Q_L_target.head.out.bias[-agent.dom.num_actions:].fill_(0.5)
        for p in agent.V_G.vg.parameters():
            p.zero_()
    batch = agent._collate_episodes(list(agent.local_replay)[:2])
    valid = batch["mask"].nonzero()[:4]
    tgt_trunc = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, torch.zeros(3, agent.d_y), agent.response.p_w,
        n_step=3, K=1, M_cont=1, u_trunc=-1.0, reward_mode="capture",
    )
    assert (tgt_trunc > 0.1).all()

    # Verify Q_L replay ratio matches p_w[K_r:].sum()
    agent.imagination_active = True
    agent.imagination_start_step = 0
    agent.total_steps = 100
    agent.response.Z_img = torch.randn(2, agent.z_dim)
    agent.response.img_counts = [10, 10]
    img_ep_list = [dict(ep, is_real=False) for ep in agent.local_replay]
    agent.img_anchor_eps = [img_ep_list, img_ep_list]
    agent.response.update_prior_weights(ramp=agent._img_ramp())
    expected_frac = float(agent.response.p_w[agent.K_r:].sum().item())
    assert abs(expected_frac - 0.4) < 1e-6
    sampled = agent._sample_episode_batch(200, for_ql=True)
    obs_frac = sum(1 for e in sampled if not e["is_real"]) / float(len(sampled))
    assert abs(obs_frac - expected_frac) < 0.12


# ------------------------------------------------------------------ 14. Diagnostic & Oracle Helpers
def test_oracle_true_y_eval_and_lookahead():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(ql_y_source="true", warmup_steps=20)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    orders = {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")}
    agent.begin_training(["AAA", "BBB", "CCC"], orders)
    with torch.no_grad():
        agent.response.Y_bar.copy_(torch.randn_like(agent.response.Y_bar) * 2.0)
    agent.built = True

    actor = agent.make_eval_actor("L", None)
    assert actor._oracle_idx is None
    actor.set_episode_team(("B", "B", "B"))
    assert actor._oracle_idx == 1
    actor.reset_team(11)
    actor.reset_episode()
    assert actor._oracle_idx == 1  # reset_episode must preserve set_episode_team

    o0 = np.ones(spec.obs_dim, dtype=np.float32) * 0.3
    a1 = actor.act(None, o0)

    # Scrambling s_net inference towers must have zero effect on oracle action
    with torch.no_grad():
        for p in actor.s_net.u_net.parameters():
            p.normal_(0.0, 5.0)
        actor.v_anc.normal_(0.0, 5.0)
    actor.reset_episode()
    a2 = actor.act(None, o0)
    assert a1 == a2

    # Lookahead targets with true_cond must run cleanly and produce finite targets
    for i in range(4):
        ep = _fake_ep_dict(T=5, w=8, tid=i % 3, seed=80 + i)
        agent.real_buffer.add(ep, agent.rng)
        agent.local_replay.append(ep)
    for k in _random_pursuit_keys(8, w=8, seed=85):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
    batch = agent._collate_episodes(list(agent.local_replay)[:2])
    valid = batch["mask"].nonzero()[:4]
    true_cond = agent.response.Y_bar[batch["anchor_idx"].clamp_min(0)].detach()
    tgts = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        n_step=3, K=1, M_cont=1, true_cond=true_cond,
    )
    assert tgts.shape == (4, spec.num_actions) and torch.isfinite(tgts).all()


def test_svd_periodic_refit_procrustes():
    torch.manual_seed(0)
    K_r, z_dim, d_y, N, A, H_dg = 3, 6, 3, 3, 4, 12
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=2, env_layers=(16, 16), device="cpu")
    keys = _random_pursuit_keys(16, w=8, seed=31)
    for k in keys:
        model.remember(k, (0, 1, 2, 3), k, False)
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=H_dg, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * H_dg, z_dim, A, hidden=(16, 16))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu")
    ref_eps = [_fake_ep_dict(T=6, w=8, tid=k, seed=k + 40) for k in range(K_r)]
    S_ref = ResponseSpace.build_ref_episodes(ref_eps, max_steps=48, num_actions=A, num_teammates=N, device="cpu")

    resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S_ref, global_step=1000, freeze_basis=False)
    assert not resp.basis_permanently_frozen
    # Before refit_every=5000, periodic_refit does not fire
    did_refit = resp.refresh_labels(
        critic, beh.D_G, model, beh.Z_real,
        energy_loss_thresh=0.99, cooldown=100000, global_step=3000,
        periodic_refit=True, refit_every=5000,
    )
    assert not did_refit
    # At step 6000 (elapsed 5000 >= refit_every), periodic_refit triggers even if energy loss is low
    did_refit = resp.refresh_labels(
        critic, beh.D_G, model, beh.Z_real,
        energy_loss_thresh=0.99, cooldown=100000, global_step=6000,
        periodic_refit=True, refit_every=5000,
    )
    assert did_refit and resp.svd_refits == 1 and resp.last_refit_step == 6000


def test_save_final_and_diag_script(tmp_path):
    from scripts.diag_dual_latent import load_agent_from_ckpt, svd_energy_decomposition

    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        warmup_steps=20, save_model=True,
        init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2,
        init_q_omega_steps=2, init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=6, w=8, tid=i % 3, seed=90 + i), agent.rng)
    for k in _random_pursuit_keys(10, w=8, seed=95):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.env_model.remember(_random_pursuit_keys(1, w=8, seed=99)[0], (0, 1, 2, 3),
                             (2, 1, 1, 2, 3, 2, 2, 3, 2, 2), True)
    agent._initial_build()

    ckpt_path = agent.save_final(str(tmp_path))
    assert ckpt_path is not None and os.path.exists(ckpt_path)

    loaded, _, _, _ = load_agent_from_ckpt(ckpt_path, spec=spec, device="cpu")
    decomp = svd_energy_decomposition(loaded, seed=0)
    assert "test1_mean_drift" in decomp and "test2_subspace_drift" in decomp and "test3_noise_and_concentration" in decomp
    assert np.isfinite(decomp["test1_mean_drift"]["energy_recentered_frozen_Vd"])
    assert np.isfinite(decomp["test3_noise_and_concentration"]["state_frac_for_80pct_var"])


# ------------------------------------------------------------------ 15. Env Reward & E2/E3/E4 Tests
def test_env_reward_consistency_and_no_clamp():
    from algos.dual_latent.env_ensemble import compute_reward_scalar, compute_reward_torch
    from scripts.diag_dual_latent import reward_scale_consistency_check

    assert compute_reward_scalar(False, "env", 0.01) == pytest.approx(-0.01)
    assert compute_reward_scalar(True, "env", 0.01) == pytest.approx(1.0)
    assert compute_reward_scalar(False, "capture", 0.01) == 0.0
    t_rew = compute_reward_torch(torch.tensor([False, True]), "env", 0.01)
    torch.testing.assert_close(t_rew, torch.tensor([-0.01, 1.0]))

    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        reward_mode="env", reward_scale=0.01, warmup_steps=20,
        init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2,
        init_q_omega_steps=2, init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    assert agent.planner.value_clip is None
    for i in range(4):
        ep = _fake_ep_dict(T=6, w=8, tid=i % 3, seed=100 + i)
        agent.real_buffer.add(ep, agent.rng)
        agent.local_replay.append(ep)
    for k in _random_pursuit_keys(10, w=8, seed=105):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.env_model.remember(_random_pursuit_keys(1, w=8, seed=109)[0], (0, 1, 2, 3),
                             (2, 1, 1, 2, 3, 2, 2, 3, 2, 2), True)
    agent._initial_build()

    snap = agent.env_model.snapshot(reward_mode="env", reward_scale=0.01)
    assert snap.reward_mode == "env" and snap.reward_scale == pytest.approx(0.01)
    # Non-terminal step in FrozenEnsembleEnvModel must yield -0.01
    non_term_key = (0, 0, 2, 2, 4, 4, 6, 6, 1, 5)
    snap._term_cache[non_term_key] = False
    _, r_sc, tm_sc = snap.step(non_term_key, (0, 0, 0, 0), agent.rng)
    if not tm_sc:
        assert r_sc == pytest.approx(-0.01)

    # RecUCTPlanner must preserve negative leaf values when value_clip=None
    class _NegTeam:
        def probs(self, key, ts):
            return np.full((3, 4), 0.25)
        def advance(self, key, ts, mates):
            return None
    planner = RecUCTPlanner(iterations=5, max_depth=2, rollout_depth=1, num_actions=4, value_clip=None)
    _, q_root, _ = planner.search(non_term_key, snap, _NegTeam(), None, agent.rng, leaf_value=lambda k, s: -0.5)
    assert q_root.min() < 0.0

    # V_G negative tail must NOT be clamped to 0 in env mode
    with torch.no_grad():
        for p in agent.V_G.vg_target.parameters():
            p.zero_()
        agent.V_G.vg_target.head.net[-1].bias.fill_(-0.4)
    ep_plan = _fake_ep_dict(T=4, w=8, tid=0, seed=110)
    ep_plan["g"] = np.zeros(4, dtype=np.float32)
    ep_plan["tail"] = np.full(4, 0.9, dtype=np.float32)
    ep_plan["terminated"] = False
    agent.vg_replay.append(ep_plan)
    agent._update_vg(1)
    assert np.isfinite(agent.last["loss_vg"])

    # Reward scale consistency check across V_G, Q_Omega, Q_L_target
    chk = reward_scale_consistency_check(agent)
    assert set(chk.keys()) == {"V_G", "Q_Omega", "Q_L_target"}
    assert chk["Q_L_target"]["min"] < 0.0


def test_e2_e3_e4_ql_targets():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(reward_mode="env", reward_scale=0.01, ql_y_source="true", warmup_steps=20)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    ep = _fake_ep_dict(T=5, w=8, tid=0, seed=120)
    ep["rew"] = np.array([-0.01, -0.01, 1.0, -0.01, -0.01], dtype=np.float32)
    ep["term"] = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    agent.real_buffer.add(ep, agent.rng)
    agent.local_replay.append(ep)
    for k in _random_pursuit_keys(8, w=8, seed=125):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)

    batch = agent._collate_episodes([ep])
    valid = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    true_cond = agent.response.Y_bar[batch["anchor_idx"].clamp_min(0)].detach()

    # E2: tail_source='ql' must be completely invariant to scrambling V_G
    tgts_e2_a = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=0.95, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", generator=torch.Generator().manual_seed(1),
    )
    with torch.no_grad():
        for p in agent.V_G.vg.parameters():
            p.normal_(0.0, 10.0)
    tgts_e2_b = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=0.95, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", generator=torch.Generator().manual_seed(1),
    )
    torch.testing.assert_close(tgts_e2_a, tgts_e2_b)

    # E3: real_taken_action=True sets taken action to exact real n-step return + bootstrap
    with torch.no_grad():
        for p in agent.Q_L_target.parameters():
            p.zero_()
    tgts_e3 = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=0.95, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=True,
    )
    # Row 0 (t=0, n_step=3): -0.01 + 0.95*(-0.01) + 0.95^2*(1.0), terminated at t=2 (no bootstrap)
    expected_t0 = -0.01 + 0.95 * (-0.01) + (0.95 ** 2) * 1.0
    assert float(tgts_e3[0, int(ep["act"][0])]) == pytest.approx(expected_t0, abs=1e-5)

    # E4: shaping_weight=1.0 puts zero grad on Q_omega and satisfies fixed-point telescoping
    with torch.no_grad():
        for p in agent.Q_omega.parameters():
            p.zero_()
        for p in agent.Q_omega.target.parameters():
            p.zero_()
        agent.Q_omega.target.net[-1].bias.fill_(0.3)
        # If Q_L_target represents Q* - Phi, where Q* = 0.2 and Phi = 0.3 -> Q_L_target = -0.1
        agent.Q_L_target.head.out.bias[-spec.num_actions:].fill_(-0.1)
    ep_nb = _fake_ep_dict(T=5, w=8, tid=0, seed=121)
    ep_nb["rew"] = np.full(5, -0.01, dtype=np.float32)
    ep_nb["term"] = np.zeros(5, dtype=np.float32)
    batch_nb = agent._collate_episodes([ep_nb])
    agent.Q_omega.zero_grad()
    tgts_e4 = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch_nb, torch.tensor([[0, 0]], dtype=torch.long),
        agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=0.95, n_step=2, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=True,
        shaping_weight=1.0, Q_omega=agent.Q_omega,
    )
    assert torch.isfinite(tgts_e4).all()
    assert all(p.grad is None for p in agent.Q_omega.parameters())
    # Telescoping check: (-0.01 + 0.95*(-0.01)) + 0.95^2 * ((-0.1) + 0.3) - 0.3
    expected_e4 = -0.01 + 0.95 * (-0.01) + (0.95 ** 2) * 0.2 - 0.3
    assert float(tgts_e4[0, int(ep_nb["act"][0])]) == pytest.approx(expected_e4, abs=1e-5)


def test_diag_inference_curve_and_action_gap(tmp_path):
    from scripts.diag_dual_latent import (
        action_gap_by_steps_to_capture,
        inference_quality_curve,
        load_agent_from_ckpt,
    )

    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        warmup_steps=20, save_model=True, kappa=0.05, ood_thresh=0.0,
        init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2,
        init_q_omega_steps=2, init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=6, w=8, tid=i % 3, seed=130 + i), agent.rng)
    for k in _random_pursuit_keys(10, w=8, seed=135):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.env_model.remember(_random_pursuit_keys(1, w=8, seed=139)[0], (0, 1, 2, 3),
                             (2, 1, 1, 2, 3, 2, 2, 3, 2, 2), True)
    agent._initial_build()
    ckpt_path = agent.save_final(str(tmp_path))

    loaded, cfg_full, _, _ = load_agent_from_ckpt(ckpt_path, spec=spec, device="cpu")
    cfg_full.update({"experiment": "odits_h", "env": "pursuit"})
    # Ensure refine_particles (which uses autograd) works inside inference_quality_curve
    loaded.ood_thresh = 0.0
    inf = inference_quality_curve(loaded, cfg_full, spec, seed=0, n_eval=1, max_t=5)
    assert "by_step" in inf and "0" in inf["by_step"]
    gaps = action_gap_by_steps_to_capture(loaded, cfg_full, spec, seed=0, n_eval=1)
    assert sum(v["n"] for v in gaps.values()) > 0


# ------------------------------------------------------------------ 15. v5 Clean Architecture & Shaping Tests
def test_no_vg_mcts_lifecycle():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        use_vg_mcts=False, q_omega_target_mode="hybrid", reward_mode="env", reward_scale=0.01,
        imagine_min_steps=10, imagine_pred_acc_thresh=0.0, imagine_rew_loss_thresh=10.0,
        imagine_dg_acc_thresh=0.0, init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2,
        init_q_omega_steps=2, init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
        init_img_episodes=2, imagine_candidates=6, max_imagined=2, imagine_per_round=1,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    assert agent.q_omega_target_mode == "mve"

    for i in range(4):
        ep = _fake_ep_dict(T=6, w=8, tid=i % 3, seed=200 + i)
        agent.real_buffer.add(ep, agent.rng)
    for k in _random_pursuit_keys(10, w=8, seed=205):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent._initial_build()
    assert agent._plan_prob() == 0.0

    # _estimate_regret works via Q_omega.value_target without needing V_G
    with torch.no_grad():
        for p in agent.V_G.vg.parameters():
            p.fill_(float("nan"))
    r = agent._estimate_regret(agent.behavior.Z_real[:2].detach())
    assert r.shape == (2,) and np.all(np.isfinite(r))

    # _check_imagination_gate can activate without plan_episodes or loss_vg
    agent.total_steps = 100
    agent.last["reward_loss"] = 0.01
    agent.last["dg_acc"] = 0.90
    agent.last["loss_vg"] = 99.0  # ignored when use_vg_mcts=False
    assert agent._check_imagination_gate() is True
    assert agent.imagination_active is True and agent.plan_episodes == 0


def test_c3_plan_episodes_excluded_from_inf_and_local_replay():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(use_vg_mcts=True, warmup_steps=20)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})

    keys = _random_pursuit_keys(6, w=8, seed=210)
    def _push_ep(kind):
        agent._ep_kind = kind
        agent._ep_keys = list(keys)
        agent._ep_obs = [local_obs_from_key(k, (8, 8), 2).astype(np.float32) for k in keys]
        agent._ep_act = [0] * (len(keys) - 1)
        agent._ep_rew = [-0.01] * (len(keys) - 1)
        agent._ep_mates = [(1, 2, 3)] * (len(keys) - 1)
        agent._ep_term = [0.0] * (len(keys) - 1)
        agent._ep_q_root = [np.zeros(4, dtype=np.float32)] * (len(keys) - 1) if kind == "plan" else []
        agent._finish_episode(0, False)

    _push_ep("plan")
    assert len(agent.real_buffer) == 1
    assert len(agent.vg_replay) == 1
    assert len(agent.inf_real_buffer) == 0
    assert len(agent.local_replay) == 0

    _push_ep("local")
    assert len(agent.real_buffer) == 2
    assert len(agent.vg_replay) == 1
    assert len(agent.inf_real_buffer) == 1
    assert len(agent.local_replay) == 1


def test_s_net_slow_polyak_and_usage():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        use_s_net_slow=True, s_net_slow_tau=0.25, shared_local_gru=False, warmup_steps=20,
        init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2, init_q_omega_steps=2,
        init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    assert agent._ql_s_net() is agent.s_net_slow

    for i in range(4):
        ep = _fake_ep_dict(T=5, w=8, tid=i % 3, seed=220 + i)
        agent.real_buffer.add(ep, agent.rng)
        agent.inf_real_buffer.add(ep, agent.rng)
    for k in _random_pursuit_keys(6, w=8, seed=225):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
    agent._initial_build()

    # Right after _initial_build, s_net_slow matches s_net
    for ps, p in zip(agent.s_net_slow.parameters(), agent.s_net.parameters()):
        torch.testing.assert_close(ps, p)

    # Modify s_net and verify _polyak_s_net_slow moves s_net_slow by tau=0.25
    with torch.no_grad():
        p0_old = next(agent.s_net_slow.parameters()).clone()
        p0_target = next(agent.s_net.parameters())
        p0_target.add_(1.0)
    agent._polyak_s_net_slow()
    p0_new = next(agent.s_net_slow.parameters())
    torch.testing.assert_close(p0_new, p0_old + 0.25)

    actor = agent.make_eval_actor("L", None)
    torch.testing.assert_close(actor.s_net.fc_in.bias.data, agent.s_net_slow.fc_in.bias.data)


def test_step_by_step_shaping_matches_telescoping():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(reward_mode="env", reward_scale=0.01, ql_y_source="true", warmup_steps=20)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})

    # Non-terminating model episode -> exact analytical telescoping:
    # sum_{j=0}^{n-1} gamma^j r_step + gamma^n (Q_L_tgt + sw * Phi(s_n)) - sw * Phi(s_0)
    k0 = _random_pursuit_keys(1, w=8, seed=230)[0]
    for a in range(4):
        agent.env_model.remember(k0, (a, 0, 0, 0), k0, False)
    ep = _fake_ep_dict(T=4, w=8, tid=0, seed=231)
    batch = agent._collate_episodes([ep])
    valid = torch.tensor([[0, 0]], dtype=torch.long)
    true_cond = agent.response.Y_bar[batch["anchor_idx"].clamp_min(0)].detach()

    with torch.no_grad():
        for p in agent.Q_L_target.parameters():
            p.zero_()
        agent.Q_L_target.head.out.bias[-spec.num_actions:].fill_(0.25)
        for p in agent.Q_omega.target.parameters():
            p.zero_()
        agent.Q_omega.target.net[-1].bias.fill_(0.40)

    gamma = 0.95
    sw = 1.0
    tgts_nb = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=False,
        shaping_weight=sw, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
    )
    # Every transition yields r = -0.01 since env_model predicts non-terminal from deterministic buffer
    # Verify step-by-step shaping equals base target (no shaping) + gamma^n * Phi(s_n) - Phi(s_0)
    tgts_base = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=False,
        shaping_weight=0.0, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
    )
    delta_expected = sw * ((gamma ** 3) * 0.40 - 0.40)
    torch.testing.assert_close(tgts_nb - tgts_base, torch.full_like(tgts_nb, delta_expected), atol=1e-5, rtol=1e-5)

    # Terminating model path (Phi(s_term) = 0): difference from base must equal -sw * Phi(s_0)
    agent.env_model.remember(k0, (0, 0, 0, 0), k0, True)
    for m in agent.env_model.reward_nets:
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.net[-1].bias[0] = -10.0
            m.net[-1].bias[1] = 10.0  # r_sel[:, 1] > r_sel[:, 0] -> terminates on j=0!
    tgts_term = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=False,
        shaping_weight=sw, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
    )
    tgts_term_base = compute_nstep_lookahead_targets(
        agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
        batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
        gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
        true_cond=true_cond, tail_source="ql", real_taken_action=False,
        shaping_weight=0.0, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
    )
    torch.testing.assert_close(tgts_term - tgts_term_base, torch.full_like(tgts_term, -sw * 0.40), atol=1e-5, rtol=1e-5)


def test_periodic_svd_anchor_procrustes_and_recenter():
    torch.manual_seed(0)
    K_r, z_dim, d_y, N, A = 4, 6, 3, 3, 4
    keys = _random_pursuit_keys(16, w=8, seed=240)
    model = PursuitEnsembleModel((8, 8), 2, ensemble_size=1, device="cpu")
    beh = BehaviorSpace(K_r, model.tm_feat_dim, 16, z_dim, N, A, dg_gru_hidden=8, dl_hidden=(16, 16))
    critic = ResponseCritic(model.state_feat_dim, N * 8, z_dim, A, hidden=(32, 32))
    resp = ResponseSpace(K_r, z_dim, d_y, device="cpu", svd_energy_thresh=0.99, use_target_for_svd=True)
    S_ref = ResponseSpace.build_ref_episodes(
        [_fake_ep_dict(T=5, w=8, tid=k, seed=241 + k) for k in range(K_r)],
        max_steps=32, num_actions=A, num_teammates=N, device="cpu",
    )
    resp.fit_svd(critic, beh.D_G, model, beh.Z_real, resp.p_w, S_ref, global_step=0, freeze_basis=False)
    assert resp.basis_permanently_frozen is False
    Y_before = resp.Y_bar.clone()

    # Check target net usage + mean recentering + anchor Procrustes after critic drift
    with torch.no_grad():
        for p in critic.target.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    a_bar_old = resp.a_bar.clone()
    refit = resp.refresh_labels(
        critic, beh.D_G, model, beh.Z_real, ema_alpha=0.5,
        global_step=100000, periodic_refit=True, refit_every=50000, recenter_a_bar=True,
    )
    assert refit is True
    assert not torch.allclose(resp.a_bar, a_bar_old)
    V_eff = resp.V_d[:, :resp.d_eff]
    torch.testing.assert_close(V_eff.T @ V_eff, torch.eye(resp.d_eff), atol=1e-4, rtol=1e-4)
    # Anchor-Procrustes should align Y_bar to Y_before better than random sign flip
    assert float((resp.Y_bar - Y_before).norm()) <= float((-resp.Y_bar - Y_before).norm()) + 1e-5


def test_dg_plateau_gate():
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        use_vg_mcts=False, dg_freeze_on_plateau=True, dg_plateau_window=100000,
        dg_plateau_delta=0.008, dg_plateau_max_steps=550000, imagine_min_steps=200000,
        imagine_pred_acc_thresh=0.0, imagine_rew_loss_thresh=10.0, imagine_dg_acc_thresh=0.80,
        init_img_episodes=2, imagine_candidates=4, max_imagined=2, imagine_per_round=1,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=5, w=8, tid=i % 3, seed=245 + i), agent.rng)
    for k in _random_pursuit_keys(6, w=8, seed=249):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent.last["reward_loss"] = 0.01
    agent.last["dg_acc"] = 0.85

    # Step 250k: no 100k history window yet -> wait
    agent.total_steps = 250000
    agent._dg_acc_ema = 0.82
    assert agent._check_imagination_gate() is False

    # Step 360k: EMA grew by 0.03 (> 0.008) over window -> still improving, wait
    agent.total_steps = 360000
    agent._dg_acc_ema = 0.85
    assert agent._check_imagination_gate() is False

    # Step 470k: EMA grew by only 0.003 (< 0.008) over >=100k -> plateau detected, activate!
    agent.total_steps = 470000
    agent._dg_acc_ema = 0.853
    assert agent._check_imagination_gate() is True


def test_diag_load_syncs_ql_target(tmp_path):
    from scripts.diag_dual_latent import load_agent_from_ckpt, one_step_model_bias_diagnostic

    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        warmup_steps=20, save_model=True, use_s_net_slow=True,
        init_env_steps=2, init_dg_steps=2, init_loc_ev_steps=2,
        init_q_omega_steps=2, init_g_omega_steps=2, init_inf_steps=2, init_ql_steps=2,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=5, w=8, tid=i % 3, seed=250 + i), agent.rng)
    for k in _random_pursuit_keys(8, w=8, seed=255):
        agent.env_model.remember(k, (0, 1, 2, 3), k, False)
        agent.init_keys.append(torch.as_tensor(k, dtype=torch.long))
    agent._initial_build()
    with torch.no_grad():
        agent.s_net_slow.fc_in.bias.fill_(3.21)
    ckpt_path = agent.save_final(str(tmp_path))

    loaded, _, _, meta = load_agent_from_ckpt(ckpt_path, spec=spec, device="cpu")
    for pt, p in zip(loaded.Q_L_target.parameters(), loaded.Q_L.parameters()):
        torch.testing.assert_close(pt, p)
    torch.testing.assert_close(loaded.s_net_slow.fc_in.bias, torch.full_like(loaded.s_net_slow.fc_in.bias, 3.21))
    bias = one_step_model_bias_diagnostic(loaded, meta, K_mc=2)
    assert set(bias.keys()) == {"AAA", "BBB", "CCC"}


def test_shaping_with_u_trunc_j0_and_j1():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(reward_mode="env", reward_scale=0.01, ql_y_source="true", warmup_steps=20)
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {"AAA": ("A", "A", "A"), "BBB": ("B", "B", "B"), "CCC": ("C", "C", "C")})

    k0, k1 = _random_pursuit_keys(2, w=8, seed=260)
    for a in range(4):
        agent.env_model.remember(k0, (a, 0, 0, 0), k1, False)
        agent.env_model.remember(k1, (a, 0, 0, 0), k0, False)
    ep = _fake_ep_dict(T=4, w=8, tid=0, seed=261)
    ep["keys"][0] = np.asarray(k0, dtype=np.int64)
    batch = agent._collate_episodes([ep])
    valid = torch.tensor([[0, 0]], dtype=torch.long)
    true_cond = agent.response.Y_bar[batch["anchor_idx"].clamp_min(0)].detach()

    # Deterministic D_G mates=0, distinct Phi(k0) != Phi(k1), non-zero Q_L_target
    with torch.no_grad():
        for p in agent.behavior.D_G.parameters():
            p.zero_()
        agent.behavior.D_G.head.net[-1].bias[0] = 20.0
        for p in agent.Q_L_target.parameters():
            p.zero_()
        agent.Q_L_target.head.out.bias[-spec.num_actions:].fill_(0.2)
    agent.Q_omega.target.eval()

    gamma, sw = 0.95, 1.0
    # Compute exact Phi_0 and Phi_1 along the j=0 -> j=1 transition with deterministic mates=0
    with torch.no_grad():
        k0_t = batch["keys_full"][0:1, 0].repeat_interleave(4, 0)
        z0 = agent.behavior.Z_real[0:1].expand(4, -1).detach()
        s_dg0 = torch.zeros(4, agent.dom.N, agent.dg_gru_hidden)
        phi_0 = agent.Q_omega.value_target(agent.env_model.state_features(k0_t), s_dg0.reshape(4, -1), z0)
        mates0 = torch.zeros(4, agent.dom.N, dtype=torch.long)
        tm0 = agent.env_model.teammate_features(k0_t)
        s_dg1 = agent.behavior.D_G.advance_step(tm0, F.one_hot(mates0, 4).float(), z0, s_dg0)

    # Case 1: j=0 triggers trunc_next (u_trunc=-1.0) -> boots at top of j=1 on state nxt_0
    orig_step = agent.env_model.step
    call_idx = {"n": 0}
    seen_nxt0 = {}
    def _mock_step(keys, joint, **kwargs):
        nxt, rew, tm, _ = orig_step(keys, joint, **kwargs)
        tm = torch.zeros_like(tm)
        if call_idx["n"] == 0:
            seen_nxt0["nxt"] = nxt.clone()
            u = torch.full_like(rew, 0.25)
        else:
            u = torch.full_like(rew, 1.0)
        call_idx["n"] += 1
        return nxt, rew, tm, u

    agent.env_model.step = _mock_step
    try:
        # With u_trunc=0.1: step 0 gives u=0.25 > 0.1 -> trunc_next fires at top of j=1
        call_idx["n"] = 0
        t_j0_shp = compute_nstep_lookahead_targets(
            agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
            batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
            gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
            u_trunc=0.1, true_cond=true_cond, tail_source="ql", real_taken_action=False,
            shaping_weight=sw, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
        )
        call_idx["n"] = 0
        t_j0_base = compute_nstep_lookahead_targets(
            agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
            batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
            gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
            u_trunc=0.1, true_cond=true_cond, tail_source="ql", real_taken_action=False,
            shaping_weight=0.0, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
        )
        with torch.no_grad():
            phi_1 = agent.Q_omega.value_target(
                agent.env_model.state_features(seen_nxt0["nxt"]), s_dg1.reshape(4, -1), z0,
            )
        assert float((phi_1 - phi_0).abs().max()) > 1e-4
        expected_j0 = sw * (gamma * phi_1 - phi_0)[None, :]
        torch.testing.assert_close(t_j0_shp - t_j0_base, expected_j0, atol=1e-5, rtol=1e-5)

        # Case 2: u_trunc=0.5 -> step 0 survives (u=0.25<=0.5), step 1 fires high_u (u=1.0>0.5)
        call_idx["n"] = 0
        t_j1_shp = compute_nstep_lookahead_targets(
            agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
            batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
            gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
            u_trunc=0.5, true_cond=true_cond, tail_source="ql", real_taken_action=False,
            shaping_weight=sw, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
        )
        call_idx["n"] = 0
        t_j1_base = compute_nstep_lookahead_targets(
            agent.Q_L_target, agent.s_net, agent.V_G, agent.env_model, agent.behavior.D_G,
            batch, valid, agent.behavior.Z_real, agent.response.Y_bar, agent.response.p_w,
            gamma=gamma, n_step=3, K=1, M_cont=1, reward_mode="env", reward_scale=0.01,
            u_trunc=0.5, true_cond=true_cond, tail_source="ql", real_taken_action=False,
            shaping_weight=0.0, Q_omega=agent.Q_omega, generator=torch.Generator().manual_seed(0),
        )
        torch.testing.assert_close(t_j1_shp - t_j1_base, expected_j0, atol=1e-5, rtol=1e-5)
    finally:
        agent.env_model.step = orig_step


def test_dg_kl_retention_freezes_codebook_and_preserves_img_behavior():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "odits_h8.yaml"), [])
    cfg["dual_latent"].update(
        use_vg_mcts=False, freeze_dg_on_imagine=True, dg_freeze_mode="kl_retention",
        lambda_dg_kl=1.0, warmup_steps=20,
    )
    spec = make_spec(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    for i in range(4):
        agent.real_buffer.add(_fake_ep_dict(T=5, w=8, tid=i % 3, seed=270 + i), agent.rng)

    # Activate kl_retention freeze and insert 1 imagined anchor + pool
    agent.imagination_active = True
    agent._activate_dg_freeze()
    assert agent.behavior.Z_real.requires_grad is False
    z_before = agent.behavior.Z_real.detach().clone()
    dg_before = next(agent.behavior.D_G.parameters()).detach().clone()

    agent.response.Z_img = torch.randn(1, agent.z_dim)
    agent.response.img_counts = [10]
    agent.img_anchor_pools = [[_fake_ep_dict(T=5, w=8, tid=-1, seed=275)]]

    agent._train_dg_steps(4)
    torch.testing.assert_close(agent.behavior.Z_real, z_before)
    assert not torch.allclose(next(agent.behavior.D_G.parameters()), dg_before)
    assert "loss_dg_kl" in agent.last and np.isfinite(agent.last["loss_dg_kl"])


