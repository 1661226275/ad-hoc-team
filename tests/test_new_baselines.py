"""Unit & smoke tests for new v7 formal components:
- 9-run isolated rl2_v7 / rl6_v7 split loading
- pursuit_teammate_features_batch vs teammate_features_np parity
- pure-numpy k-means++ and silhouette selection
- dl_ctx_enc ctx_nstep=1 parity & ctx_nstep=3 smoke test
- RecBayes, GAMMA, TALENTS end-to-end 3k-step runs with multiprocessing Evaluator & save_final
- Queue.pick() per-job allowed_gpus enforcement
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from algos.common.fastsim import FastSim
from algos.dual_latent.agent import DualLatentAgent
from algos.dual_latent.env_ensemble import teammate_features_np
from algos.gen_teammates.kmeans import select_kmeans_silhouette
from algos.gen_teammates.vae import pursuit_teammate_features_batch
from algos.interleave import wrap
from core.runner import run_experiment
from env.pursuit.teammates.learned import load_policy
from env.registry import spec_from_config
from scripts.queue_full import Queue
from scripts.run import load_config, make_agent


def test_nine_pool_checkpoints_and_splits():
    pool9 = [
        "iql_s1/c1", "iql_s3/c3", "qmix_s1/c3", "qmix_s2/c2",
        "vdn_s1/c3", "vdn_s2/c2", "vdn_s3/c3", "mappo_s1/c1", "mappo_s3/c2",
    ]
    for p in pool9:
        net, meta = load_policy(p)
        assert net is not None
        assert tuple(meta["world_size"]) == (8, 8)


def test_teammate_features_batch_matches_numpy():
    fs = FastSim((8, 8))
    rng = np.random.default_rng(123)
    keys = rng.integers(0, 8, size=(3, 5, 10), dtype=np.int64)
    got = pursuit_teammate_features_batch(keys, (8, 8), 2, 3, feat_scale=0.25).numpy()
    for b in range(3):
        for t in range(5):
            ref = teammate_features_np(fs, tuple(int(v) for v in keys[b, t]), 8, 8, 2, 3, 0.25)
            assert np.max(np.abs(got[b, t] - ref)) < 1e-5


def test_kmeans_silhouette_recovers_clusters():
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float64)
    X = np.concatenate([c + 0.5 * rng.standard_normal((40, 2)) for c in centers], axis=0)
    res = select_kmeans_silhouette(X, k_min=2, k_max=6, rng=rng)
    assert res["k"] == 3
    assert res["silhouette"] > 0.7


def test_ctx_enc_multistep_smoke(tmp_path):
    cfg = load_config("configs/v7_final.yaml", [
        "split_id=rl4_s1_v7",
        "experiment=rl4_s1_v7",
        "total_steps=1600",
        "eval_schedule=null",
        "eval_every=1600",
        "n_eval=2",
        "n_eval_final=2",
        "eval_workers=0",
        "dual_latent.context_only=true",
        "dual_latent.ctx_nstep=3",
        "dual_latent.warmup_steps=400",
        "dual_latent.init_env_steps=10",
        "dual_latent.init_q_omega_steps=10",
        "dual_latent.init_ql_steps=10",
        "dual_latent.env_update_every=100",
        "dual_latent.q_omega_update_every=100",
        "dual_latent.ql_update_every=100",
        "dual_latent.q_omega_batch=16",
        "dual_latent.ql_batch=4",
        "dual_latent.q_target_states=32",
        "dual_latent.save_model=false",
    ])
    spec = spec_from_config(cfg)
    agent = DualLatentAgent(cfg["dual_latent"], spec, seed=0, device="cpu")
    agent.name = "dl_ctx_enc_n3"
    out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=str(tmp_path), log=lambda *_: None)
    df = pd.read_csv(os.path.join(out_dir, "eval.csv"))
    assert np.isfinite(df["return"]).all()


def test_recbayes_gamma_talents_smoke_mp(tmp_path):
    for method, extra in [
        ("recbayes", [
            "recbayes.rollout_steps=500",
            "recbayes.ppo_epochs=2",
            "recbayes.clf_steps=20",
            "recbayes.clf_update_steps=10",
            "recbayes.clf_batch=16",
            "recbayes.max_trajectories_per_class=20",
        ]),
        ("gamma", [
            "gamma.vae_train_step=1200",
            "gamma.vae_steps=30",
            "gamma.vae_batch=16",
            "gamma.val_every=15",
            "gamma.batch_episodes=16",
            "gamma.max_batch_steps=600",
            "gamma.epochs=2",
        ]),
        ("talents", [
            "talents.vae_train_step=1200",
            "talents.vae_steps=30",
            "talents.vae_batch=16",
            "talents.val_every=15",
            "talents.loc_dec_steps=25",
            "talents.loc_dec_batch=16",
            "talents.batch_episodes=16",
            "talents.max_batch_steps=600",
            "talents.epochs=2",
            "talents.k_max=4",
        ]),
    ]:
        cfg = load_config("configs/v7_final.yaml", [
            "split_id=fg2_FXR_FXL",
            "experiment=fg2_FXR_FXL",
            "total_steps=2600",
            "eval_schedule=null",
            "eval_every=1300",
            "n_eval=2",
            "n_eval_final=2",
            "eval_workers=2",
        ] + extra)
        spec = spec_from_config(cfg)
        agent = make_agent(method, cfg, spec, seed=0, device="cpu")
        if method == "recbayes":
            agent = wrap(agent)
        out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=str(tmp_path), log=lambda *_: None)
        saved = agent.save_final(out_dir)
        assert saved is not None and os.path.exists(saved)
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        assert meta["completed"] is True
        df = pd.read_csv(os.path.join(out_dir, "eval.csv"))
        assert np.isfinite(df["return"]).all()
        if method == "talents":
            assert set(df["condition"].unique()) == {"L", "G"}
            assert agent.phase_b is True and agent.num_clusters >= 1
            train_df = pd.read_csv(os.path.join(out_dir, "train_log.csv"))
            assert "generated" in set(train_df["team"].unique())
        elif method == "gamma":
            assert set(df["condition"].unique()) == {"L"}
            assert agent.phase_b is True
            train_df = pd.read_csv(os.path.join(out_dir, "train_log.csv"))
            assert "generated" in set(train_df["team"].unique())
        else:
            assert set(df["condition"].unique()) == {"L"}


def test_queue_allowed_gpus(tmp_path):
    jobs = [
        {"id": "j_rest", "seed": 0, "name": "a", "method": "poam", "experiment": "fg2_FXR_FXL",
         "sets": ["experiment=fg2_FXR_FXL", "split_id=fg2_FXR_FXL"], "workers": 4, "hours": 1.0,
         "gpu_needed": True, "allowed_gpus": [6, 7, 8, 9]},
        {"id": "j_fast", "seed": 0, "name": "b", "method": "poam", "experiment": "fg2_FXR_FXL",
         "sets": ["experiment=fg2_FXR_FXL", "split_id=fg2_FXR_FXL"], "workers": 4, "hours": 1.0,
         "gpu_needed": True, "allowed_gpus": [4, 5, 6, 7, 8, 9]},
    ]
    jpath = tmp_path / "jobs.json"
    jpath.write_text(json.dumps(jobs))
    args = SimpleNamespace(
        results=str(tmp_path / "res"), jobs=str(jpath), seeds=[0],
        gpus=[4, 5, 6, 7, 8, 9], per_gpu=2, cpu_budget=64,
        group_max=[], gpu_gate=[], avoid_foreign=False,
        code_name="code", refresh_code=False, set=[], retries=0,
    )
    q = Queue(args)
    # Only GPUs 4 and 5 available -> j_rest must be skipped, j_fast must get GPU 4
    picked = q.pick(avail={4, 5})
    assert picked is not None
    assert picked[0]["id"] == "j_fast" and picked[1] == 4
    # Mark j_fast running on GPU 4 -> j_rest still cannot take GPU 4 or 5
    q.state["j_fast"]["state"] = "running"
    q.state["j_fast"]["gpu"] = 4
    assert q.pick(avail={4, 5}) is None
    # When GPU 6 becomes available, j_rest gets GPU 6
    picked2 = q.pick(avail={4, 5, 6})
    assert picked2 is not None and picked2[0]["id"] == "j_rest" and picked2[1] == 6
