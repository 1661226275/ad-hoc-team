"""Unit and end-to-end smoke tests for v7 diagnostic modifications:
  - D4 dihedral symmetry group operations (Option A: dg_d4_equiv)
  - Capped posterior softmax (Option B: post_img_max)
  - 2600-step end-to-end smoke runs for Group B, Option A, and Option B
"""
import copy
import math
import os
import tempfile

import numpy as np
import pytest
import torch

from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.d4_symmetry import (
    ACTION_PERM,
    D4_ORDER,
    d4_orbit_codes,
    transform_actions,
    transform_keys,
    transform_z,
)
from algos.dual_latent.inference import _softmax_with_img_cap, posterior_expectation, posterior_weights
from core.agent_api import Transition
from scripts.run import load_config
from env.pursuit.teammates.handcoded import TEAMMATE_CLASSES
from env.pursuit.utils import agent_directions
from env.registry import make_env, spec_from_config
from scripts.diag_dual_latent import load_agent_from_ckpt


def _composition_table_actions():
    """comp[g2, g1] = element g such that perm[g2][perm[g1][a]] == perm[g][a]."""
    table = {}
    ap = ACTION_PERM.tolist()
    for g2 in range(D4_ORDER):
        for g1 in range(D4_ORDER):
            composed = [ap[g2][ap[g1][a]] for a in range(4)]
            table[(g2, g1)] = ap.index(composed)
    return table


def test_d4_group_closure_keys_actions_and_z():
    size = 8
    comp = _composition_table_actions()
    rng = np.random.default_rng(7)
    keys = torch.tensor(rng.integers(0, size, size=(12, 10)), dtype=torch.long)
    acts = torch.tensor(rng.integers(0, 4, size=(12, 3)), dtype=torch.long)
    z = torch.randn(12, 16, requires_grad=True)

    # Closure on keys, actions, and latent representation rho(g)
    for g1 in range(D4_ORDER):
        for g2 in range(D4_ORDER):
            g12 = comp[(g2, g1)]
            t1 = torch.full((12,), g1, dtype=torch.long)
            t2 = torch.full((12,), g2, dtype=torch.long)
            t12 = torch.full((12,), g12, dtype=torch.long)
            assert torch.equal(transform_keys(transform_keys(keys, t1, size), t2, size), transform_keys(keys, t12, size))
            assert torch.equal(transform_actions(transform_actions(acts, t1), t2), transform_actions(acts, t12))
            z_comp = transform_z(transform_z(z, t1), t2)
            z_dir = transform_z(z, t12)
            assert torch.allclose(z_comp, z_dir, atol=1e-5)

    # Orthogonality and gradient flow to Z_real
    z_norms = z.detach().norm(dim=-1)
    for g in range(D4_ORDER):
        tg = torch.full((12,), g, dtype=torch.long)
        zg = transform_z(z, tg)
        assert torch.allclose(zg.norm(dim=-1), z_norms, atol=1e-5)
    loss = (transform_z(z, torch.arange(12) % D4_ORDER) ** 2).sum()
    loss.backward()
    assert z.grad is not None and torch.all(torch.isfinite(z.grad))
    assert torch.allclose(z.grad, 2.0 * z.detach(), atol=1e-5)

    # d4_orbit_codes shape and orthogonality
    z_real = torch.randn(3, 16)
    orb = d4_orbit_codes(z_real)
    assert orb.shape == (21, 16)
    assert torch.allclose(orb.norm(dim=-1), z_real.norm(dim=-1).repeat(7), atol=1e-5)


def test_d4_fxr_equivariance_and_torus_displacement():
    """Applying g in D4 maps FXR (gap at R) cleanly to FXU/FXD/FXL and preserves torus wrapped deltas."""
    from env.pursuit.local_obs import local_obs_from_key
    from env.pursuit.state import PursuitState

    size = 8
    r = 2
    dirs = agent_directions()

    # Check L1 distance & local_obs visibility invariance across all 8 D4 elements on random states
    rng = np.random.default_rng(42)
    for g_idx in range(D4_ORDER):
        for _ in range(15):
            cells = rng.choice(size * size, size=5, replace=False)
            coords = [(int(c % size), int(c // size)) for c in cells]
            k_orig = torch.tensor([[v for xy in coords for v in xy]], dtype=torch.long)
            k_tr = transform_keys(k_orig, torch.tensor([g_idx]), size)[0].tolist()
            tr_coords = [(k_tr[2 * i], k_tr[2 * i + 1]) for i in range(5)]
            for i in range(4):
                dx0 = (coords[4][0] - coords[i][0]) % size
                dy0 = (coords[4][1] - coords[i][1]) % size
                d0 = min(dx0, size - dx0) + min(dy0, size - dy0)
                dx1 = (tr_coords[4][0] - tr_coords[i][0]) % size
                dy1 = (tr_coords[4][1] - tr_coords[i][1]) % size
                d1 = min(dx1, size - dx1) + min(dy1, size - dy1)
                assert d0 == d1
            o0 = local_obs_from_key(tuple(k_orig[0].tolist()), (size, size), r, 0)
            o1 = local_obs_from_key(tuple(k_tr), (size, size), r, 0)
            assert np.allclose(o0[2::3], o1[2::3])

    # Check exact FXR -> FXR/FXD/FXL/FXU equivariance on tie-free torus-shifted states
    for g_idx, target_short in [(0, "FXR"), (1, "FXD"), (2, "FXL"), (3, "FXU")]:
        rng_g = np.random.default_rng(100 + g_idx)
        for _ in range(25):
            sx, sy = int(rng_g.integers(size)), int(rng_g.integers(size))
            coords = [((x + sx) % size, (y + sy) % size) for x, y in [(0, 0), (2, 4), (4, 2), (4, 6), (4, 4)]]
            k_orig = torch.tensor([[v for xy in coords for v in xy]], dtype=torch.long)
            k_tr = transform_keys(k_orig, torch.tensor([g_idx]), size)[0].tolist()
            tr_coords = [(k_tr[2 * i], k_tr[2 * i + 1]) for i in range(5)]
            orig_st = PursuitState(tuple(coords[:4]), (coords[4],), (size, size))
            tr_st = PursuitState(tuple(tr_coords[:4]), (tr_coords[4],), (size, size))
            for mid in (1, 2, 3):
                a_orig = int(np.argmax(TEAMMATE_CLASSES["FXR"](mid, (size, size)).policy(orig_st)))
                a_tr = int(np.argmax(TEAMMATE_CLASSES[target_short](mid, (size, size)).policy(tr_st)))
                a_exp = int(transform_actions(torch.tensor([[a_orig]]), torch.tensor([g_idx]))[0, 0].item())
                assert a_tr == a_exp, (
                    f"g={g_idx} {target_short} mid={mid}: expected {a_exp} ({dirs[a_exp]}), got {a_tr} ({dirs[a_tr]})"
                )


def test_softmax_with_img_cap_no_underflow_and_exact_ratio():
    # Extreme +500 offset on imagined anchors [2:] should NOT NaN and MUST preserve relative real weights
    logits = torch.tensor([[1.0, 2.0, 500.0, 501.0, 499.0]], dtype=torch.float32)
    w = _softmax_with_img_cap(logits, K_r=2, post_img_max=0.30)
    assert torch.all(torch.isfinite(w))
    assert abs(float(w.sum().item()) - 1.0) < 1e-6
    assert abs(float(w[0, 2:].sum().item()) - 0.30) < 1e-6
    assert abs(float(w[0, :2].sum().item()) - 0.70) < 1e-6
    exp_real = torch.softmax(logits[0, :2], dim=-1) * 0.70
    exp_img = torch.softmax(logits[0, 2:], dim=-1) * 0.30
    assert torch.allclose(w[0, :2], exp_real, atol=1e-6)
    assert torch.allclose(w[0, 2:], exp_img, atol=1e-6)

    # When imagined mass is already below cap, distribution is untouched
    logits_low = torch.tensor([[5.0, 4.0, 0.0, 0.0]], dtype=torch.float32)
    w_low = _softmax_with_img_cap(logits_low, K_r=2, post_img_max=0.30)
    assert torch.allclose(w_low, torch.softmax(logits_low, dim=-1), atol=1e-6)

    # Verify posterior_weights / posterior_expectation respect cap
    class _DummySNet:
        def embed_u(self, h):
            return h
        def embed_v(self, z):
            return z
        def score_candidates(self, u, v, bias=None):
            return u @ v.t() + (0.0 if bias is None else bias)

    s_net = _DummySNet()
    h = torch.tensor([[1.0, 0.0]])
    Z = torch.tensor([[0.0, 1.0], [1.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
    Y = torch.randn(4, 3)
    pw = torch.full((4,), 0.25)
    bias = torch.tensor([[0.0, 0.0, 500.0, 501.0]])
    w_pw = posterior_weights(s_net, h, Z, pw, bias=bias, K_r=2, post_img_max=0.30)
    assert abs(float(w_pw[0, 2:].sum().item()) - 0.30) < 1e-6
    y_hat, _, w_pe = posterior_expectation(s_net, h, Z, Y, pw, bias=bias, K_r=2, post_img_max=0.30)
    assert torch.allclose(w_pw, w_pe, atol=1e-6)
    assert torch.all(torch.isfinite(y_hat))


def _run_short_smoke(extra_dl_overrides, expect_imagined=False):
    cfg = load_config("configs/v7_final.yaml", [])
    dl = copy.deepcopy(cfg["dual_latent"])
    dl.update({
        "warmup_steps": 400,
        "init_env_steps": 5,
        "init_dg_steps": 5,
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
        "save_model": True,
    })
    dl.update(extra_dl_overrides)
    spec = spec_from_config({"env": "pursuit", "spec": {"world_size": [8, 8], "view_radius": 2, "max_steps": 40, "gamma": 0.95}})
    agent = DualLatentAgent(dl, spec, seed=0, device="cpu")
    train_labels = ["FXR+FXR+FXR", "FXL+FXL+FXL"]
    train_orders = {"FXR+FXR+FXR": ("FXR", "FXR", "FXR"), "FXL+FXL+FXL": ("FXL", "FXL", "FXL")}
    agent.begin_training(train_labels, train_orders)
    envs = [make_env(spec, train_orders[lbl], 10 + i) for i, lbl in enumerate(train_labels)]

    step = 0
    total = 2600
    ep_i = 0
    while step < total:
        tid = ep_i % len(envs)
        env = envs[tid]
        agent.set_team(tid, train_labels[tid])
        st = env.reset()
        ep_start = True
        done = False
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
    for k in ("loss_dg", "loss_q_omega", "loss_ql", "loss_ce"):
        if k in diag:
            assert math.isfinite(float(diag[k])), f"{k} is not finite: {diag[k]}"
    if expect_imagined:
        assert diag["imagination_active"], "Expected imagination to activate during smoke run"
        assert diag["K_g"] > 0, f"Expected K_g > 0, got {diag['K_g']}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = agent.save_final(tmpdir)
        assert ckpt is not None and os.path.exists(ckpt)
        reloaded, _, _, _ = load_agent_from_ckpt(ckpt, spec=spec, device="cpu")
        actor = reloaded.make_eval_actor("L", None)
        actor.reset_team(0)
        actor.reset_episode()
        a_eval = actor.act(None, envs[0].observe(envs[0].reset()))
        assert 0 <= a_eval < 4


def test_smoke_group_b_real_mates():
    _run_short_smoke({
        "use_imagined": False,
        "q_omega_nstep": 1,
        "ql_nstep": 1,
        "use_real_mates": True,
    }, expect_imagined=False)


def test_smoke_option_a_d4_equiv():
    _run_short_smoke({
        "dg_d4_equiv": True,
        "max_entropy_mult": 1.25,
    }, expect_imagined=True)


def test_smoke_option_b_img_cal():
    _run_short_smoke({
        "init_dg_steps": 30,
        "max_entropy_mult": 1.5,
        "max_imagined": 6,
        "imagine_eps": 0.05,
        "w_img_max": 0.20,
        "img_batch_frac_max": 0.15,
        "loc_ev_balanced_img": True,
        "post_img_max": 0.30,
        "loglik_eps": 0.05,
    }, expect_imagined=True)


def test_smoke_group_a_plus_img_cal():
    _run_short_smoke({
        "q_omega_nstep": 1,
        "ql_nstep": 1,
        "use_real_mates": False,
        "init_dg_steps": 30,
        "max_entropy_mult": 1.5,
        "max_imagined": 6,
        "imagine_eps": 0.05,
        "w_img_max": 0.20,
        "img_batch_frac_max": 0.15,
        "loc_ev_balanced_img": True,
        "post_img_max": 0.30,
        "loglik_eps": 0.05,
    }, expect_imagined=True)


def test_smoke_group_a_plus_img_cal_no_loc_ev():
    _run_short_smoke({
        "q_omega_nstep": 1,
        "ql_nstep": 1,
        "use_real_mates": False,
        "use_local_channel": False,
        "init_dg_steps": 30,
        "max_entropy_mult": 1.5,
        "max_imagined": 6,
        "imagine_eps": 0.05,
        "w_img_max": 0.20,
        "img_batch_frac_max": 0.15,
        "loc_ev_balanced_img": True,
        "post_img_max": 0.30,
        "loglik_eps": 0.05,
    }, expect_imagined=True)
