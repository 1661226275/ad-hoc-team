"""Smoke & unit tests for N=1 POAM baseline (algos/poam/agent.py)."""
import json
import math
import os
import pickle
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.runner import run_experiment
from env.registry import spec_from_config
from scripts.run import load_config, make_agent


def test_poam_smoke_run_eval_and_save():
    cfg = load_config(os.path.join(ROOT, "configs", "v6_final.yaml"), [
        "split_id=rl4_s0",
        "total_steps=320",
        "eval_every=160",
        "n_eval=2",
        "n_eval_final=2",
        "n_eval_final_ckpts=1",
        "eval_workers=0",
        "poam.batch_episodes=2",
        "poam.max_batch_steps=120",
        "poam.epochs=2",
        "poam.save_model=true",
    ])
    spec = spec_from_config(cfg)
    agent = make_agent("poam", cfg, spec, seed=0, device="cpu")
    assert agent.name == "poam" and agent.conditions == ("L",)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = run_experiment(agent, cfg, spec, seed=0, results_root=tmp, log=lambda *_: None)
        diags = [json.loads(line) for line in open(os.path.join(out_dir, "diagnostics.jsonl"))]
        last = diags[-1]
        assert last["poam_updates"] > 0
        for key in ("poam_actor_loss", "poam_critic_loss", "poam_ed_obs_loss", "poam_ed_act_loss", "poam_ed_loss"):
            assert math.isfinite(last[key]), f"{key} not finite: {last[key]}"

        # Local execution & multiprocessing pickling check
        actor = agent.make_eval_actor("L", None)
        assert actor.episode_independent is True
        raw = pickle.dumps(actor)
        actor2 = pickle.loads(raw)
        actor2.reset_team(7)
        actor2.reset_episode()
        obs0 = np.zeros(spec.obs_dim, dtype=np.float32)
        a = actor2.act(None, obs0)
        assert 0 <= a < spec.num_actions

        ckpt_path = agent.save_final(out_dir)
        assert ckpt_path and os.path.exists(ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert payload["updates"] == last["poam_updates"]
