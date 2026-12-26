"""Dev-only backfill evaluation for completed Stage 2 checkpoints in results_v7_final.

Strictly evaluates TRAIN and DEV teams only (NEVER touches any test team):
  1. rl4_s1_v7: M:mappo_s3/c2 (unified dev checkpoint) and M:mappo_s3/c3 (delta check)
  2. fg2_FXR_FXL: FMR, FML (dev_beh same-gap-different-path) and FXR, FXL (seen reference)

Usage:
    python -m scripts.eval_v7_dev_backfill --n-eval 64
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("AHT_MARL_POOL", os.path.join(ROOT, "results_zs", "marl_runs"))

from algos.poam.agent import PoamAgent
from core.protocol import eval_episode_seed
from env.registry import make_env, spec_from_config
from scripts.diag_dual_latent import load_agent_from_ckpt


def _load_poam_from_ckpt(ckpt_path, meta_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    cfg_full = meta.get("config", {})
    if "spec" in cfg_full and "env" in cfg_full:
        spec = spec_from_config(cfg_full)
    else:
        spec = spec_from_config({
            "env": "pursuit",
            "spec": {"world_size": [8, 8], "view_radius": 2, "max_steps": 150, "gamma": 0.95},
        })
    agent = PoamAgent(ckpt["cfg"], spec, int(ckpt.get("seed", 0)), device=device)
    agent.encoder.load_state_dict(ckpt["encoder"])
    agent.decoder.load_state_dict(ckpt["decoder"])
    agent.actor.load_state_dict(ckpt["actor"])
    agent.critic.load_state_dict(ckpt["critic"])
    return agent, spec, meta


def _eval_actor_on_team(actor, spec, team_str, seed, n_eval):
    t_code = team_str.split("+")[0]
    types = tuple(team_str.split("+"))
    rets = []
    caps = []
    for ep in range(int(n_eval)):
        es = eval_episode_seed(seed, team_str, ep)
        env = make_env(spec, types, es)
        actor.reset_team(es)
        actor.reset_episode()
        st = env.reset()
        ep_ret = 0.0
        done = False
        term = False
        while not done:
            obs = env.observe(st)
            a = actor.act(st.key, obs)
            st, r, term, trunc, _ = env.step(a)
            ep_ret += float(r)
            done = bool(term or trunc)
        rets.append(ep_ret)
        caps.append(int(bool(term)))
    return {
        "team": team_str,
        "short": t_code.replace("M:", ""),
        "return_mean": float(np.mean(rets)),
        "capture_rate": float(np.mean(caps)),
        "n_eval": int(n_eval),
    }


def _run_suite(results_root, split_id, methods, seeds, teams, n_eval, device="cpu"):
    out = {}
    for method in methods:
        m_res = {}
        for sd in seeds:
            run_dir = os.path.join(results_root, split_id, "pursuit", method, f"seed{sd}")
            meta_p = os.path.join(run_dir, "meta.json")
            ckpt_p = os.path.join(run_dir, "model_final.pt")
            if not (os.path.exists(meta_p) and os.path.exists(ckpt_p)):
                continue
            meta = json.load(open(meta_p))
            if not meta.get("completed", False):
                continue
            t0 = time.time()
            if method == "poam":
                agent, spec, _ = _load_poam_from_ckpt(ckpt_p, meta_p, device=device)
            else:
                agent, _, spec, _ = load_agent_from_ckpt(ckpt_p, meta_path=meta_p, device=device)
            actor = agent.make_eval_actor("L", None)
            per_team = {}
            for team_str in teams:
                r = _eval_actor_on_team(actor, spec, team_str, sd, n_eval)
                per_team[team_str] = r
            m_res[f"seed{sd}"] = per_team
            dt = time.time() - t0
            vals = ", ".join(f"{v['short']}={v['return_mean']:6.2f}" for v in per_team.values())
            print(f"  [{split_id}] {method:20s} seed{sd}: {vals}  ({dt:.1f}s)", flush=True)
        if m_res:
            out[method] = m_res
    return out


def _print_summary(title, suite_res, teams):
    print("\n" + "=" * 96)
    print(title)
    shorts = [t.split("+")[0].replace("M:", "") for t in teams]
    header = f"{'method':20s} {'n':>3s}  " + "  ".join(f"{s:>16s}" for s in shorts)
    print(header)
    print("-" * len(header))
    for method, m_res in suite_res.items():
        seeds_sorted = sorted(m_res.keys())
        cols = []
        for t in teams:
            vs = [m_res[sk][t]["return_mean"] for sk in seeds_sorted]
            cols.append(f"{np.mean(vs):6.2f}+-{np.std(vs):4.1f}")
        print(f"{method:20s} {len(seeds_sorted):3d}  " + "  ".join(f"{c:>16s}" for c in cols))
        for t, s in zip(teams, shorts):
            pass
    print("\nPer-seed details:")
    for method, m_res in suite_res.items():
        for t, s in zip(teams, shorts):
            vals = {sk: round(m_res[sk][t]["return_mean"], 2) for sk in sorted(m_res.keys())}
            print(f"  {method:20s} {s:12s}: {vals}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v7_final")
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rl-methods", nargs="+", default=None)
    ap.add_argument("--hc-methods", nargs="+", default=None)
    args = ap.parse_args()

    torch.set_num_threads(1)
    res_root = args.results if os.path.isabs(args.results) else os.path.join(ROOT, args.results)
    out_path = args.out or os.path.join(res_root, "dev_backfill_summary.json")

    rl_methods = tuple(args.rl_methods) if args.rl_methods else ("dual_latent", "dl_noimg", "dl_ctx_enc", "dl_no_loc_ev", "dl_beh_only", "dl_img_beh_metric")
    rl_teams = [
        "M:mappo_s3/c2+M:mappo_s3/c2+M:mappo_s3/c2",
        "M:mappo_s3/c3+M:mappo_s3/c3+M:mappo_s3/c3",
    ]
    hc_methods = tuple(args.hc_methods) if args.hc_methods else ("dual_latent", "dl_noimg", "dl_ctx_enc", "dl_no_loc_ev", "dl_beh_only", "dl_img_beh_metric", "poam")
    hc_teams = [
        "FMR+FMR+FMR",
        "FML+FML+FML",
        "FXR+FXR+FXR",
        "FXL+FXL+FXL",
    ]

    print(f"Running dev-only backfill (n_eval={args.n_eval}, seeds={args.seeds}) on {res_root} ...")
    rl_res = _run_suite(res_root, "rl4_s1_v7", rl_methods, args.seeds, rl_teams, args.n_eval, device=args.device)
    hc_res = _run_suite(res_root, "fg2_FXR_FXL", hc_methods, args.seeds, hc_teams, args.n_eval, device=args.device)

    _print_summary("RL4 s1_v7 — mappo_s3/c2 vs mappo_s3/c3 (dev only)", rl_res, rl_teams)
    _print_summary("fg2_FXR_FXL — FMR/FML (dev_beh) & FXR/FXL (seen)", hc_res, hc_teams)

    summary = {
        "n_eval": int(args.n_eval),
        "seeds": [int(s) for s in args.seeds],
        "rl4_s1_v7": rl_res,
        "fg2_FXR_FXL": hc_res,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
