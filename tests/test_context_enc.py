"""Unit tests for Module 1 main ablation: context_only (情景编码)."""
import os
import time

import numpy as np
import pandas as pd
import torch

from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.context_enc import ContextEncEvalActor
from core.runner import run_experiment
from env.registry import spec_from_config
from scripts.run import load_config


def _tiny_ctx_cfg(extra=None):
    base = load_config("configs/v6_final.yaml", [
        "split_id=fg2_FXR_FXL",
        "total_steps=2600",
        "eval_schedule=null",
        "eval_every=1300",
        "n_eval=2",
        "n_eval_final=2",
        "eval_workers=0",
        "dual_latent.context_only=true",
        "dual_latent.warmup_steps=400",
        "dual_latent.init_env_steps=20",
        "dual_latent.init_q_omega_steps=20",
        "dual_latent.init_ql_steps=10",
        "dual_latent.env_update_every=100",
        "dual_latent.q_omega_update_every=100",
        "dual_latent.ql_update_every=100",
        "dual_latent.q_omega_batch=16",
        "dual_latent.ql_batch=4",
        "dual_latent.q_target_states=32",
        "dual_latent.save_model=true",
    ] + (extra or []))
    return base


def test_context_only_gradients_and_latency(tmp_path):
    cfg = _tiny_ctx_cfg()
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.begin_training(["FXR+FXR+FXR", "FXL+FXL+FXL"], {})
    assert agent.context_only is True
    assert agent.use_imagined is False
    assert agent.use_local_channel is False
    assert agent.use_vg_mcts is False
    assert agent.kappa == 0.0

    # Populate minimal episodes
    rng = np.random.default_rng(0)
    for k in range(2):
        for _ in range(4):
            T = 12
            rec = {
                "obs": rng.standard_normal((T + 1, spec.obs_dim)).astype(np.float32),
                "act": rng.integers(4, size=T, dtype=np.int64),
                "rew": np.zeros(T, dtype=np.float32),
                "keys": rng.integers(0, 8, size=(T + 1, 10), dtype=np.int64),
                "mates": rng.integers(4, size=(T, 3), dtype=np.int64),
                "term": np.zeros(T, dtype=np.float32),
                "terminated": False,
                "team_id": k,
                "anchor_idx": k,
                "z_code": None,
                "is_real": True,
                "kind": "local",
            }
            agent.real_buffer.add(rec, rng)
            agent.inf_real_buffer.add(rec, rng)
            agent.local_replay.append(rec)
            agent.local_replay_steps += T
            for t in range(T):
                joint = (int(rec["act"][t]),) + tuple(int(x) for x in rec["mates"][t])
                agent.env_model.remember(rec["keys"][t], joint, rec["keys"][t + 1], False)

    # Check gradients flow to both Q_omega and ctx_enc
    p_q_before = agent.Q_omega.net.net[0].weight.detach().clone()
    p_c_before = agent.ctx_enc.out.weight.detach().clone()
    agent._initial_build()
    p_q_after = agent.Q_omega.net.net[0].weight.detach()
    p_c_after = agent.ctx_enc.out.weight.detach()
    assert not torch.allclose(p_q_before, p_q_after), "Q_omega weights did not update"
    assert not torch.allclose(p_c_before, p_c_after), "ContextEncoder weights did not update"
    assert agent.ctx_response.sf_ref is not None
    assert agent.ctx_response.sf_ref.shape[0] <= 64

    # Check CPU latency at N_ref=64 (projection step separately and full act step)
    actor = agent.make_eval_actor("L")
    assert isinstance(actor, ContextEncEvalActor)
    actor.reset_team(0)
    actor.reset_episode()
    obs = np.zeros(spec.obs_dim, dtype=np.float32)
    c_dummy = torch.zeros(1, agent.ctx_dim, dtype=torch.float32)
    for _ in range(20):
        actor.project_single(c_dummy)
        actor.act(None, obs)
    t_p0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        actor.project_single(c_dummy)
    proj_ms = (time.perf_counter() - t_p0) * 1000.0 / iters
    t0 = time.perf_counter()
    for _ in range(200):
        actor.act(None, obs)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 200
    print(f"ContextEncEvalActor CPU latency: project_single={proj_ms:.3f} ms, full_act={dt_ms:.3f} ms")
    assert proj_ms < 0.3, f"ContextEncEvalActor project_single too slow: {proj_ms:.3f} ms/step"
    assert dt_ms < 1.5, f"ContextEncEvalActor act too slow: {dt_ms:.3f} ms/step"

    # Check determinism & key ignored
    actor.reset_episode()
    a1 = actor.act(None, obs)
    actor.reset_episode()
    a2 = actor.act((1, 2, 3, 4, 5, 6, 7, 0, 1, 2), obs)
    assert a1 == a2

    # Check save_final
    p = agent.save_final(str(tmp_path))
    assert p is not None and os.path.exists(p)


def test_context_only_runner_end_to_end(tmp_path):
    cfg = _tiny_ctx_cfg(["experiment=v7_ctx_smoke"])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.name = "dl_ctx_enc"
    out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=str(tmp_path), log=lambda *_: None)
    df = pd.read_csv(os.path.join(out_dir, "eval.csv"))
    assert set(df["eval_role"].unique()) == {"train", "dev", "test"}
    assert np.isfinite(df["return"]).all()
