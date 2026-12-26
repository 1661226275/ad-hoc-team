"""Unit and smoke tests for Step 1: dev teammates, shortcut fix, K_r<2 guard,
img_batch_frac_max decoupling, split manifest, and real-model diag.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.inference import compute_inf_loss
from core.protocol import load_split, resolve_split
from core.runner import run_experiment
from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import TEAMMATE_CLASSES, make_teammate
from env.registry import make_env, spec_from_config
from scripts.diag_dual_latent import real_model_traj_inference_diagnostic
from scripts.make_pilot_jobs import build as build_pilot_jobs
from scripts.run import load_config


def _make_ep(T=6, w=8, tid=0, anchor_idx=0, is_real=True, z_code=None, seed=0, obs_dim=14):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(T + 1, obs_dim)).astype(np.float32),
        "act": rng.integers(0, 4, size=T, dtype=np.int64),
        "rew": np.zeros(T, dtype=np.float32),
        "keys": rng.integers(0, w, size=(T + 1, 10), dtype=np.int64),
        "mates": rng.integers(0, 4, size=(T, 3), dtype=np.int64),
        "term": np.zeros(T, dtype=np.float32),
        "terminated": False,
        "team_id": int(tid),
        "anchor_idx": int(anchor_idx),
        "z_code": z_code,
        "is_real": bool(is_real),
    }


def test_dev_and_formal_handcoded_teammates():
    expected = {
        "TA", "GR", "PD", "GP", "H7", "H9", "RN", "EG", "LZ", "SW",
        "FXR", "FXL", "FXD", "FXU", "FYR", "FYL", "FYU",
        "FMR", "FML", "FMD", "FMU", "NGR", "NGL",
    }
    assert set(TEAMMATE_CLASSES.keys()) == expected
    ws = (8, 8)
    state_far = PursuitState(((0, 0), (1, 1), (2, 2), (3, 3)), ((4, 4),), ws)
    state_near = PursuitState(((0, 0), (5, 5), (2, 2), (3, 3)), ((6, 6),), ws)

    for code in ("TA", "GR", "PD", "GP", "H7", "H9", "RN", "EG", "LZ", "SW"):
        tm = make_teammate(code, 1, ws)
        pi = tm.policy(state_far)
        assert pi.shape == (4,) and np.isclose(pi.sum(), 1.0) and (pi >= 0.0).all()

    rn = make_teammate("RN", 1, ws)
    assert np.allclose(rn.policy(state_far), np.full(4, 0.25))

    eg = make_teammate("EG", 1, ws)
    gr = make_teammate("GR", 1, ws)
    ta = make_teammate("TA", 1, ws)
    np.testing.assert_allclose(eg.policy(state_far), 0.7 * gr.policy(state_far) + 0.3 * 0.25)

    # H7/H9: wait uniformly when predator 1 is alone inside wait_radius=2, else match GR/TA
    h7 = make_teammate("H7", 1, ws)
    h9 = make_teammate("H9", 1, ws)
    assert h7.wait_radius == 2 and h9.wait_radius == 2
    state_alone_in_wait = PursuitState(((0, 0), (5, 6), (1, 1), (2, 2)), ((6, 6),), ws)
    np.testing.assert_allclose(h7.policy(state_alone_in_wait), np.full(4, 0.25))
    np.testing.assert_allclose(h9.policy(state_alone_in_wait), np.full(4, 0.25))
    state_mate_also_in_wait = PursuitState(((0, 0), (5, 6), (6, 5), (2, 2)), ((6, 6),), ws)
    np.testing.assert_allclose(h7.policy(state_mate_also_in_wait), gr.policy(state_mate_also_in_wait))
    np.testing.assert_allclose(h9.policy(state_mate_also_in_wait), ta.policy(state_mate_also_in_wait))

    lz = make_teammate("LZ", 1, ws)
    np.testing.assert_allclose(lz.policy(state_far), np.full(4, 0.25))
    np.testing.assert_allclose(lz.policy(state_near), gr.policy(state_near))

    sw = make_teammate("SW", 1, ws)
    # Row y=0 (even), x=1 < 7 -> RIGHT=(1,0) idx 0
    st_even = PursuitState(((0, 0), (1, 0), (5, 5), (6, 6)), ((4, 4),), ws)
    assert np.isclose(sw.policy(st_even)[0], 1.0)
    # Row y=1 (odd), x=1 > 0 -> LEFT=(-1,0) idx 1
    st_odd = PursuitState(((0, 0), (1, 1), (5, 5), (6, 6)), ((4, 4),), ws)
    assert np.isclose(sw.policy(st_odd)[1], 1.0)
    # Fully surrounded except no free cells -> falls back cleanly
    st_box = PursuitState(((2, 1), (1, 1), (0, 1), (1, 2)), ((1, 0),), ws)
    pi_box = sw.policy(st_box)
    assert np.isclose(pi_box.sum(), 1.0) and (pi_box >= 0.0).all()


def test_shortcut_fix_part1_uniform_model_prior_and_sampling():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "v6_pilot.yaml"), [])
    cfg["dual_latent"]["use_local_channel"] = False
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC", "DDD"], {})
    agent.imagination_active = True
    agent.imagination_start_step = 0
    agent.total_steps = 400000
    agent.response.Z_img = torch.randn(4, agent.z_dim)
    agent.response.img_counts = [100] * 4
    agent.response.update_prior_weights(ramp=1.0)
    agent.img_anchor_eps = [
        [_make_ep(T=6, tid=-1, anchor_idx=4 + m, is_real=False, z_code=agent.response.Z_img[m].numpy(), seed=m)
         for _ in range(10)]
        for m in range(4)
    ]
    for k in range(4):
        agent.inf_real_buffer.add(_make_ep(T=6, tid=k, anchor_idx=k, is_real=True, seed=10 + k), agent.rng)
        agent.real_model_eps[k].append(
            _make_ep(T=6, tid=-1, anchor_idx=k, is_real=False, z_code=agent.behavior.Z_real[k].detach().numpy(), seed=20 + k)
        )

    eps, mix = agent._sample_zone3_batch(400)
    assert "q_anc" in mix and np.isclose(sum(mix["q_anc"]), 1.0)
    p_w = agent.response.p_w.detach().numpy()
    np.testing.assert_allclose(mix["q_anc"], p_w, atol=1e-5)

    # All real-env episodes must carry is_real=True and anchor_idx < K_r; model episodes carry is_real=False
    real_eps = [e for e in eps if e["is_real"]]
    mod_eps = [e for e in eps if not e["is_real"]]
    assert real_eps and mod_eps
    assert all(0 <= e["anchor_idx"] < agent.K_r for e in real_eps)
    mod_real_cnt = sum(1 for e in mod_eps if 0 <= e["anchor_idx"] < agent.K_r)
    mod_img_cnt = sum(1 for e in mod_eps if e["anchor_idx"] >= agent.K_r)
    assert mod_real_cnt > 0 and mod_img_cnt > 0

    z3w = agent._compute_zone3_weights(6, mix, pool_size=32)
    assert z3w["train_prior_model_t"] is not None
    # Model-only prior at t=0 matches q_anc == p_w (real_env excluded)
    pm0 = z3w["train_prior_model_t"][0].numpy()
    np.testing.assert_allclose(pm0 / pm0.sum(), p_w, atol=1e-4)


def test_shortcut_fix_part2_real_env_zero_grad_on_imagined_anchors():
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, "configs", "v6_pilot.yaml"), [])
    cfg["dual_latent"]["use_local_channel"] = False
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB", "CCC"], {})
    agent.response.Z_img = torch.randn(2, agent.z_dim)
    agent.response.img_counts = [100, 100]
    agent.response.update_prior_weights(ramp=1.0)
    agent.response.Y_bar = torch.randn(5, agent.d_y)

    # Probe gradient on v_net when feeding ONLY real-env episodes (shortcut_fix=True)
    real_eps = [_make_ep(T=5, tid=k, anchor_idx=k, is_real=True, seed=50 + k) for k in range(3) for _ in range(2)]
    batch_re = agent._collate_episodes(real_eps)

    # Check directly on v_anc logits path: detach Z_img vs leaf requires_grad copy
    Z_anc = agent.response.all_codes(agent.behavior.Z_real).detach()
    Z_anc_probe = Z_anc.clone().requires_grad_(True)
    # Wait: compute_inf_loss detaches Z_anc internally per Rule 3, so test via v_net gradient wrt Z_img-only directions
    # Verify instead: replacing Z_anc[K_r:] and Y_bar[K_r:] with huge adversarial values does NOT change loss or grads for real-env batch!
    agent.s_net.zero_grad()
    loss_a, info_a = compute_inf_loss(
        agent.s_net, agent.behavior, batch_re, Z_anc, agent.response.Y_bar, agent.response.p_w,
        agent.behavior.Z_real.detach(), m_neg=4, K_r=3, shortcut_fix=True,
        train_prior_model_t=torch.ones(5, 5), neg_pool_real=agent.behavior.Z_real.detach(),
        generator=torch.Generator().manual_seed(123),
    )
    loss_a.backward()
    grads_a = [p.grad.detach().clone() if p.grad is not None else None for p in agent.s_net.parameters()]

    Z_anc_pert = Z_anc.clone()
    Z_anc_pert[3:] = 999.0 * torch.randn_like(Z_anc_pert[3:])
    Y_bar_pert = agent.response.Y_bar.clone()
    Y_bar_pert[3:] = 999.0 * torch.randn_like(Y_bar_pert[3:])
    agent.s_net.zero_grad()
    loss_b, info_b = compute_inf_loss(
        agent.s_net, agent.behavior, batch_re, Z_anc_pert, Y_bar_pert, agent.response.p_w,
        agent.behavior.Z_real.detach(), m_neg=4, K_r=3, shortcut_fix=True,
        train_prior_model_t=torch.ones(5, 5), neg_pool_real=agent.behavior.Z_real.detach(),
        generator=torch.Generator().manual_seed(123),
    )
    loss_b.backward()
    grads_b = [p.grad.detach().clone() if p.grad is not None else None for p in agent.s_net.parameters()]

    assert info_a == info_b
    torch.testing.assert_close(loss_a, loss_b)
    for ga, gb in zip(grads_a, grads_b):
        if ga is None:
            assert gb is None
        else:
            torch.testing.assert_close(ga, gb)

    # Conversely, model-source batch DOES depend on imagined anchors!
    mod_eps = [
        _make_ep(T=5, tid=-1, anchor_idx=3 + m, is_real=False, z_code=Z_anc[3 + m].numpy(), seed=60 + m)
        for m in range(2) for _ in range(2)
    ]
    batch_mod = agent._collate_episodes(mod_eps)
    loss_ma, _ = compute_inf_loss(
        agent.s_net, agent.behavior, batch_mod, Z_anc, agent.response.Y_bar, agent.response.p_w,
        Z_anc, m_neg=4, K_r=3, shortcut_fix=True,
        train_prior_model_t=torch.ones(5, 5), neg_pool_model=Z_anc,
    )
    loss_mb, _ = compute_inf_loss(
        agent.s_net, agent.behavior, batch_mod, Z_anc_pert, Y_bar_pert, agent.response.p_w,
        Z_anc_pert, m_neg=4, K_r=3, shortcut_fix=True,
        train_prior_model_t=torch.ones(5, 5), neg_pool_model=Z_anc_pert,
    )
    assert abs(float(loss_ma.item()) - float(loss_mb.item())) > 1e-3


def test_kr_one_single_team_protection():
    cfg = load_config(os.path.join(ROOT, "configs", "v6_pilot.yaml"), [
        "split_id=hc1_GR", "total_steps=220", "eval_every=220", "n_eval=2", "eval_workers=0",
        "dual_latent.warmup_steps=100", "dual_latent.init_env_steps=5", "dual_latent.init_dg_steps=5",
        "dual_latent.init_q_omega_steps=5", "dual_latent.init_ql_steps=5",
        "dual_latent.svd_upgrade_step=120", "dual_latent.imagine_min_steps=130",
        "dual_latent.save_model=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=tmp, log=lambda *_: None)
        assert agent.single_team_mode is True
        assert agent.use_imagined is False
        assert agent.imagination_active is False
        assert agent.response.K_g == 0
        assert agent.response.d_eff == 0
        assert float(agent.response.Y_bar.abs().max().item()) == 0.0
        actor = agent.make_eval_actor("L")
        actor.reset_episode()
        assert actor.ql_y_source == "zero" and actor.kappa == 0.0 and actor.P is None
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        assert meta["train_teams"] == ["GR+GR+GR"]
        assert meta["split_id"] == "hc1_GR"


def test_img_batch_frac_max_zero_decoupling():
    cfg = load_config(os.path.join(ROOT, "configs", "v6_pilot.yaml"), [
        "dual_latent.w_img_max=0.25", "dual_latent.img_batch_frac_max=0.0",
        "dual_latent.use_local_channel=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["AAA", "BBB"], {})
    agent.imagination_active = True
    agent.imagination_start_step = 0
    agent.total_steps = 500000
    agent.response.Z_img = torch.randn(3, agent.z_dim)
    agent.response.img_counts = [100, 100, 100]
    agent.response.update_prior_weights(ramp=1.0)
    agent.img_anchor_eps = [[_make_ep(T=5, tid=-1, anchor_idx=2 + m, is_real=False, seed=m)] for m in range(3)]
    for k in range(2):
        agent.real_buffer.add(_make_ep(T=5, tid=k, anchor_idx=k, is_real=True, seed=10 + k), agent.rng)

    assert float(agent.response.p_w[2:].sum().item()) > 0.2
    assert agent._current_img_frac() == 0.0
    ql_batch = agent._sample_episode_batch(32, for_ql=True)
    assert len(ql_batch) == 32
    assert all(e["is_real"] for e in ql_batch)


def test_split_manifest_and_pilot_jobs_integrity():
    from core.protocol import parse_team_label
    manifest = json.load(open(os.path.join(ROOT, "configs", "experiment_splits.json")))
    assert manifest["version"] == 2
    splits = manifest["splits"]
    assert "pilot_rl4" in splits and "pilot_hc_a" in splits and "pilot_hc_b" in splits
    assert all("type_map" not in sp for sp in splits.values())

    # Updated dev HC splits use GPL H7 / H9 waiting heuristics
    assert splits["pilot_hc_a"]["train_teams"] == ["EG+EG+EG", "H9+H9+H9"]
    assert splits["pilot_hc_b"]["train_teams"] == ["H7+H7+H7", "LZ+LZ+LZ"]

    # Check RL4 and RL6 frequency balance and disjointness from pilot_rl4
    rl_train_pool = [
        "M:iql_s0/c2", "M:iql_s1/c1", "M:iql_s3/c3", "M:qmix_s1/c3",
        "M:qmix_s2/c2", "M:vdn_s0/c3", "M:vdn_s1/c3", "M:vdn_s3/c3",
    ]
    pilot_set = frozenset(splits["pilot_rl4"]["train_teams"])
    rl4_sets = [frozenset(splits[f"rl4_s{i}"]["train_teams"]) for i in range(4)]
    assert all(s != pilot_set and len(s) == 4 for s in rl4_sets)
    counts_4 = {f"{p}+{p}+{p}": sum(1 for s in rl4_sets if f"{p}+{p}+{p}" in s) for p in rl_train_pool}
    assert set(counts_4.values()) == {2}

    rl6_sets = [frozenset(splits[f"rl6_s{i}"]["train_teams"]) for i in range(4)]
    assert all(len(s) == 6 for s in rl6_sets)
    counts_6 = {f"{p}+{p}+{p}": sum(1 for s in rl6_sets if f"{p}+{p}+{p}" in s) for p in rl_train_pool}
    assert set(counts_6.values()) == {3}

    # Check fixed RL unseen test set is 100% unseen (u=3) and has 7 homo + 7 test-only mixed
    for sid in ["pilot_rl4"] + [f"rl4_s{i}" for i in range(4)] + [f"rl6_s{i}" for i in range(4)]:
        tr, ev, tmap, _ = resolve_split({"split_file": "configs/experiment_splits.json", "split_id": sid})
        assert tmap is None
        unseen = [(t, nu) for t, nu in ev if nu > 0]
        assert len(unseen) == 14
        assert all(nu == 3 for _, nu in unseen)

    # Check HC1 (4 splits, 10 unseen each) & HC2 (6 splits, 4 unseen each) & HC4->RL (4 splits, 8 unseen each)
    hc1_ids = [k for k in splits if k.startswith("hc1_")]
    hc2_ids = [k for k in splits if k.startswith("hc2_")]
    hc_rl_ids = [k for k in splits if k.startswith("hc4_to_rl_")]
    assert len(hc1_ids) == 4 and len(hc2_ids) == 6 and len(hc_rl_ids) == 4
    for sid in hc1_ids:
        tr, ev, _, _ = resolve_split({"split_file": "configs/experiment_splits.json", "split_id": sid})
        assert len(tr) == 1 and sum(1 for _, nu in ev if nu > 0) == 10
    for sid in hc2_ids:
        tr, ev, _, _ = resolve_split({"split_file": "configs/experiment_splits.json", "split_id": sid})
        assert len(tr) == 2 and sum(1 for _, nu in ev if nu > 0) == 4
    covered_marl = set()
    for sid in hc_rl_ids:
        tr, ev, tmap, _ = resolve_split({"split_file": "configs/experiment_splits.json", "split_id": sid})
        assert len(tr) == 4
        unseen = [t for t, nu in ev if nu > 0]
        assert len(unseen) == 8
        for t in unseen:
            for pol in parse_team_label(t, tmap):
                covered_marl.add(pol)
    assert len(covered_marl) == 15

    # Pilot jobs (6 RL + 4 HC)
    jobs = build_pilot_jobs("results_pilot_v6")
    assert len(jobs) == 10
    assert sum(1 for j in jobs if j["experiment"] == "pilot_rl4") == 6
    assert sum(1 for j in jobs if j["experiment"] in ("pilot_hc_a", "pilot_hc_b")) == 4


def test_smoke_pilot_hc_and_real_model_diag():
    cfg = load_config(os.path.join(ROOT, "configs", "v6_pilot.yaml"), [
        "split_id=pilot_hc_a", "total_steps=200", "eval_every=200", "n_eval=2", "eval_workers=0",
        "dual_latent.warmup_steps=80", "dual_latent.init_env_steps=4", "dual_latent.init_dg_steps=4",
        "dual_latent.init_loc_ev_steps=4", "dual_latent.init_q_omega_steps=4",
        "dual_latent.init_g_omega_steps=4", "dual_latent.init_inf_steps=4", "dual_latent.init_ql_steps=4",
        "dual_latent.svd_upgrade_step=100", "dual_latent.svd_upgrade_min_plan=1",
        "dual_latent.imagine_min_steps=110", "dual_latent.imagine_check_every=10",
        "dual_latent.imagine_dg_acc_thresh=0.0", "dual_latent.imagine_pred_acc_thresh=0.0",
        "dual_latent.imagine_rew_loss_thresh=10.0", "dual_latent.dg_freeze_on_plateau=false",
        "dual_latent.max_imagined=4", "dual_latent.imagine_per_round=2",
        "dual_latent.imagine_candidates=8", "dual_latent.save_model=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=tmp, log=lambda *_: None)
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        assert meta["train_teams"] == ["EG+EG+EG", "H9+H9+H9"]
        assert meta["team_types"]["EG+EG+EG"] == ["EG", "EG", "EG"]
        assert meta["team_types"]["H7+LZ+LZ"] == ["H7", "LZ", "LZ"]
        # Ensure real_model_traj_inference_diagnostic runs cleanly
        agent.response.img_counts = [max(64, c) for c in agent.response.img_counts]
        diag = real_model_traj_inference_diagnostic(agent, n_episodes=4, max_t=10)
        assert diag["K_r"] == 2 and diag["n_eps_total"] > 0
        assert 0.0 <= diag["top1_all"] <= 1.0 and 0.0 <= diag["img_mass_end"] <= 1.0


def test_prune_remaps_evicted_img_anchor_eps_and_asserts_bounds():
    import pytest
    cfg = load_config(os.path.join(ROOT, "configs", "v6_final.yaml"), [
        "dual_latent.img_buffer_episodes=4",
        "dual_latent.use_local_channel=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["TA+TA+TA", "GR+GR+GR"], {})
    agent.imagination_active = True
    agent.imagination_start_step = 0
    agent.total_steps = 800000
    for k in range(2):
        agent.real_buffer.add(_make_ep(T=5, tid=k, anchor_idx=k, is_real=True, seed=k), agent.rng)
    # Build minimal S_ref and add 2 imagined anchors (0 and 1 -> total K=4, anchor_idx 2 & 3)
    agent.response.S_ref = {
        "keys": torch.zeros(16, 10, dtype=torch.long),
        "acts": torch.zeros(16, dtype=torch.long),
    }
    agent.response.Z_img = torch.randn(2, agent.z_dim)
    agent.response.Y_exact = torch.cat([agent.response.Y_exact[:2], torch.randn(2, agent.d_y)], dim=0)
    agent.response.Y_bar = torch.cat([agent.response.Y_bar[:2], torch.randn(2, agent.d_y)], dim=0)
    # Anchor 0 has low novelty/regret count and will be pruned; anchor 1 survives.
    agent.response.img_counts = [10, 100]
    agent.response.update_prior_weights(ramp=1.0)
    agent.img_anchor_pools = [[], []]
    agent.img_anchor_eps = [agent.img_anchor_eps_cls() if hasattr(agent, "img_anchor_eps_cls") else [], []]
    # Populate anchor 1 with 10 episodes so > maxlen (4) evicts from img_episodes while remaining in img_anchor_eps
    for i in range(3):
        ep0 = _make_ep(T=4, tid=-1, anchor_idx=2, is_real=False, z_code=agent.response.Z_img[0].numpy(), seed=100 + i)
        agent.img_anchor_eps[0].append(ep0)
        agent.img_episodes.append(ep0)
    for i in range(10):
        ep1 = _make_ep(T=4, tid=-1, anchor_idx=3, is_real=False, z_code=agent.response.Z_img[1].numpy(), seed=200 + i)
        agent.img_anchor_eps[1].append(ep1)
        agent.img_episodes.append(ep1)
    assert len(agent.img_episodes) == 4  # overflowed maxlen=4, first 9 dicts evicted from img_episodes
    agent.cfg["variant_min_episodes"] = 1
    agent.response.reaudit_and_prune = lambda *a, **kw: ([1], {3: 2}, 1)
    agent.init_keys.append(torch.zeros(10, dtype=torch.long))
    agent.response._fit_mock = True
    agent.response.fit_svd = lambda *a, **kw: None
    agent._train_g_omega = lambda *a, **kw: None
    agent._train_q_omega_steps = lambda *a, **kw: None
    # Execute _outer_imagine_round with mocked expansion adding 0 new anchors so prune executes directly
    agent.response.expand_imagined_teams = lambda *a, **kw: 0
    agent._outer_imagine_round()

    assert agent.last["imagined_pruned"] == 1
    assert len(agent.img_anchor_eps) == 1
    # All kept episodes in img_anchor_eps[0] (including those evicted from img_episodes!) were remapped to 2
    assert all(e["anchor_idx"] == 2 for e in agent.img_anchor_eps[0])
    assert all(e["anchor_idx"] < agent.K_r + agent.response.K_g for e in agent.img_episodes)
    Z_anc = torch.cat([agent.behavior.Z_real.detach(), agent.response.Z_img[:1].detach()], dim=0)
    batch_ok = agent._collate_episodes(list(agent.img_anchor_eps[0]))
    loss_ok, _ = compute_inf_loss(
        agent.s_net, agent.behavior, batch_ok, Z_anc, agent.response.Y_bar[:3], agent.response.p_w[:3],
        Z_anc, m_neg=2, K_r=2, shortcut_fix=True, train_prior_model_t=torch.ones(4, 3),
    )
    assert torch.isfinite(loss_ok)

    # Deliberate out-of-bounds anchor_idx triggers assertion before CUDA gather
    ep_bad = _make_ep(T=4, tid=-1, anchor_idx=3, is_real=False, z_code=Z_anc[0].numpy(), seed=999)
    batch_bad = agent._collate_episodes([ep_bad])
    with pytest.raises(AssertionError, match="anchor_idx out of bounds"):
        compute_inf_loss(
            agent.s_net, agent.behavior, batch_bad, Z_anc, agent.response.Y_bar[:3], agent.response.p_w[:3],
            Z_anc, m_neg=2, K_r=2, shortcut_fix=True, train_prior_model_t=torch.ones(4, 3),
        )


def test_nll_plateau_gate_plateau_and_fallback():
    cfg = load_config(os.path.join(ROOT, "configs", "v6_final.yaml"), [
        "dual_latent.use_local_channel=false",
        "dual_latent.imagine_min_steps=700000",
        "dual_latent.imagine_fallback_steps=1000000",
        "dual_latent.dg_nll_window=100000",
        "dual_latent.dg_nll_rel_drop_thresh=0.01",
        "dual_latent.dg_nll_consec_required=2",
    ])
    spec = spec_from_config(cfg)

    # Case 1: Opens via plateau after 2 consecutive checks >= 700k with < 1% relative NLL drop
    ag1 = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    ag1.begin_training(["TA+TA+TA", "GR+GR+GR"], {})
    ag1._dg_nll_hist = [(575000, 0.5000), (600000, 0.4990), (625000, 0.4985)]
    ag1._dg_nll_ema = 0.4980
    ag1.total_steps = 675000
    assert ag1._check_imagination_gate() is False  # before min_steps
    ag1._dg_nll_ema = 0.4970
    ag1.total_steps = 700000  # vs 600000 (0.4990 -> 0.4970, drop=0.4% < 1%) => consec=1
    assert ag1._check_imagination_gate() is False and ag1._dg_nll_consec == 1
    ag1._dg_nll_hist.append((700000, 0.4970))
    ag1._dg_nll_ema = 0.4965
    ag1.total_steps = 725000  # vs 625000 (0.4985 -> 0.4965, drop=0.4% < 1%) => consec=2 -> OPEN
    assert ag1._check_imagination_gate() is True
    assert ag1.gate_reason == "plateau" and ag1.gate_open_step == 725000

    # Case 2: Keeps improving > 1%, stays closed until forced fallback at 1.0M
    ag2 = DualLatentAgent(cfg["dual_latent"], spec, seed=1, device="cpu")
    ag2.begin_training(["TA+TA+TA", "GR+GR+GR"], {})
    ag2._dg_nll_hist = [(875000, 0.8000), (900000, 0.7000)]
    ag2._dg_nll_ema = 0.6000
    ag2.total_steps = 975000
    assert ag2._check_imagination_gate() is False and ag2._dg_nll_consec == 0
    ag2._dg_nll_ema = 0.5500
    ag2.total_steps = 1000000
    assert ag2._check_imagination_gate() is True
    assert ag2.gate_reason == "fallback" and ag2.gate_open_step == 1000000


def test_variable_n_eval_and_particle_refine_logging():
    import csv
    import algos.dual_latent.agent as dl_agent_mod
    cfg = load_config(os.path.join(ROOT, "configs", "v6_final.yaml"), [
        "spec.max_steps=15",
        "split_id=pilot_hc_a",
        "total_steps=80", "eval_every=20",
        "n_eval=2", "n_eval_final=4", "n_eval_final_ckpts=2", "eval_workers=0",
        "dual_latent.warmup_steps=30",
        "dual_latent.init_env_steps=2", "dual_latent.init_dg_steps=2",
        "dual_latent.init_loc_ev_steps=2", "dual_latent.init_q_omega_steps=2",
        "dual_latent.init_g_omega_steps=2", "dual_latent.init_inf_steps=2",
        "dual_latent.init_ql_steps=2",
        "dual_latent.save_model=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    orig_cal = dl_agent_mod.calibrate_ood_threshold
    dl_agent_mod.calibrate_ood_threshold = lambda *a, **kw: -10.0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=tmp, log=lambda *_: None)
            diags = [json.loads(line) for line in open(os.path.join(out_dir, "diagnostics.jsonl"))]
            by_step = {d["global_step"]: d for d in diags}
            assert by_step[0]["n_eval_used"] == 2 and by_step[20]["n_eval_used"] == 2 and by_step[40]["n_eval_used"] == 2
            assert by_step[60]["n_eval_used"] == 4 and by_step[80]["n_eval_used"] == 4
            assert by_step[60]["built"] is True and by_step[80]["built"] is True
            # Post-warmup ckpts (60, 80) run particle refinement with ood_thresh=-10.0
            assert by_step[60]["eval_particle_refines_total"] > 0
            assert by_step[80]["eval_particle_refines_total"] > 0
            with open(os.path.join(out_dir, "eval.csv")) as f:
                rows = list(csv.DictReader(f))
            r40 = [r for r in rows if int(r["global_step"]) == 40]
            r80 = [r for r in rows if int(r["global_step"]) == 80]
            assert len(r40) == 6 * 2 and len(r80) == 6 * 4
    finally:
        dl_agent_mod.calibrate_ood_threshold = orig_cal


def test_teammates_local_obs_from_keys_parity():
    from algos.dual_latent.behavior_space import teammates_local_obs_from_keys
    from env.pursuit.local_obs import local_obs_from_key

    rng = np.random.default_rng(7)
    keys_np = rng.integers(0, 8, size=(2, 5, 10), dtype=np.int64)
    out = teammates_local_obs_from_keys(torch.from_numpy(keys_np), (8, 8), 1, 3).numpy()
    assert out.shape == (2, 5, 3, 14)
    for b in range(2):
        for t in range(5):
            k_tuple = tuple(int(v) for v in keys_np[b, t])
            for mate_idx in range(3):
                expected = local_obs_from_key(k_tuple, (8, 8), view_radius=1, agent_id=mate_idx + 1)
                assert np.allclose(out[b, t, mate_idx], expected, atol=1e-6)


def test_dl_beh_only_and_dl_obs_beh_ablation_smoke():
    from algos.dual_latent.behavior_space import BehaviorSpace

    # 1. Verify obs_net + coupled Z_real gradient when obs_weight > 0 and dual_beta > 0
    beh = BehaviorSpace(
        num_real_teams=2, tm_feat_dim=21, id_hidden=16, z_dim=8,
        num_teammates=3, num_actions=4, dl_obs_dim=14,
    )
    h_id = torch.randn(3, 4, 16)
    mates = torch.randint(0, 4, (3, 4, 3))
    mask = torch.ones(3, 4)
    tids = torch.tensor([0, 1, 0])
    z_dl = beh.coupled_code(tids, beta=0.5)
    mates_obs = torch.randn(3, 4, 3, 14)
    loss_act = beh.loss_dl(h_id, z_dl, mates, mask, mates_obs=mates_obs, obs_weight=0.0)
    loss_both = beh.loss_dl(h_id, z_dl, mates, mask, mates_obs=mates_obs, obs_weight=1.0)
    obs_only = loss_both - loss_act
    obs_only.backward()
    assert beh.Z_real.grad is not None and float(beh.Z_real.grad.abs().sum().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in beh.D_L.obs_net.parameters())

    # 2. End-to-end smoke runs for dl_beh_only and dl_obs_beh
    for overrides, expect_obs_net in [
        (["dual_latent.infer_mode=behavior_mean", "dual_latent.imagine_metric=behavior"], False),
        ([
            "dual_latent.infer_mode=behavior_mean",
            "dual_latent.imagine_metric=behavior",
            "dual_latent.dl_obs_weight=1.0",
            "dual_latent.dual_beta=0.5",
        ], True),
    ]:
        cfg = load_config(os.path.join(ROOT, "configs", "v6_final.yaml"), [
            "spec.max_steps=15",
            "split_id=pilot_hc_a",
            "total_steps=50", "eval_every=25",
            "n_eval=1", "n_eval_final=1", "n_eval_final_ckpts=1", "eval_workers=0",
            "dual_latent.warmup_steps=20",
            "dual_latent.init_env_steps=2", "dual_latent.init_dg_steps=2",
            "dual_latent.init_loc_ev_steps=2", "dual_latent.init_q_omega_steps=2",
            "dual_latent.init_g_omega_steps=2", "dual_latent.init_inf_steps=2",
            "dual_latent.init_ql_steps=2",
            "dual_latent.save_model=false",
            *overrides,
        ])
        spec = spec_from_config(cfg)
        agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
        assert (agent.behavior.D_L.obs_net is not None) is expect_obs_net
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=tmp, log=lambda *_: None)
            assert os.path.isfile(os.path.join(out_dir, "eval.csv"))
