"""§3.5.5 Fast Pilot Verification for RecBayes, GAMMA, TALENTS vs POAM.

STRICT TEST-SET HYGIENE: evaluates and prints ONLY train/val/dev metrics.
Never reads or displays any held-out test team return!
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _run_one(method, split_id, gpu, root, total_steps, vae_step, vae_steps=4000, loc_dec_steps=1500, device="cuda:0"):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.setdefault("AHT_MARL_POOL", os.path.join(ROOT, "results_zs", "marl_runs"))
    env.setdefault("AHT_MARL_SPLIT", os.path.join(ROOT, "results_zs", "marl_pool", "screen.json"))
    sets = [
        f"experiment={split_id}", f"split_id={split_id}",
        f"total_steps={total_steps}",
        "eval_schedule=null",
        f"eval_every={vae_step}",
        "n_eval=16", "n_eval_final=16", "eval_workers=4",
    ]
    if method == "gamma":
        sets += [f"gamma.vae_train_step={vae_step}", f"gamma.vae_steps={vae_steps}", "gamma.val_every=200"]
    elif method == "talents":
        sets += [f"talents.vae_train_step={vae_step}", f"talents.vae_steps={vae_steps}",
                 "talents.val_every=200", f"talents.loc_dec_steps={loc_dec_steps}"]
    cmd = [sys.executable, "-B", "-m", "scripts.run", "--method", method,
           "--config", "configs/v7_final.yaml", "--seed", "0",
           "--device", device, "--results", root]
    for s in sets:
        cmd += ["--set", s]
    log_path = os.path.join(root, f"{split_id}_{method}.log")
    os.makedirs(root, exist_ok=True)
    logf = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
    return (method, split_id, gpu, proc, logf, log_path, t0)


def _check_talents_id_and_replay(run_dir, split_id, n_eps=32):
    """Check (a) TALENTS cluster->train_team ID accuracy (L & G) and (b) decoder replay return."""
    from algos.dual_latent.behavior_space import NumpyRecGlobalDecoder
    from algos.gen_teammates.teammate import make_generated_team
    from algos.gen_teammates.vae import TeammateVAE, encode_segments_mu, slice_episode_segments
    from algos.gen_teammates.ppo_base import LocalRecActor
    from algos.ours.recurrent_models import RecTeamDecoder
    from algos.talents.agent import TalentsEvalActor
    from core.protocol import parse_team_label, resolve_split, stable_seed
    from env.registry import make_env, spec_from_config
    from scripts.run import load_config

    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    ck = torch.load(os.path.join(run_dir, "model_final.pt"), map_location="cpu", weights_only=False)
    cfg = load_config("configs/v7_final.yaml", [f"split_id={split_id}", f"experiment={split_id}"])
    spec = spec_from_config(cfg)
    tr_teams, _, tmap, split_entry = resolve_split(cfg)
    tt_map = split_entry.get("_team_types_map", {})
    types_of = lambda t: tuple(tt_map[t]) if t in tt_map else parse_team_label(t, tmap)

    N, A = int(spec.num_teammates), int(spec.num_actions)
    tm_feat_dim = 8 + 2 + (2 + 3 * (N + 1))
    tcfg = ck["cfg"]
    z_dim = int(tcfg["z_dim"])
    vae = TeammateVAE(tm_feat_dim, N, A, z_dim=z_dim,
                      enc_hidden=int(tcfg["vae_hidden"]), dec_hidden=int(tcfg["dec_hidden"]))
    vae.load_state_dict(ck["vae"])
    vae.eval()

    actor_in_dim = spec.obs_dim + A + (1 + N)
    actor = LocalRecActor(actor_in_dim, int(tcfg["hidden_dim"]), A,
                          use_rnn=bool(tcfg["use_rnn"]), use_obs_norm=bool(tcfg["use_obs_norm"]),
                          use_orthogonal=bool(tcfg["use_orthogonal_init"]))
    K = int(ck["num_clusters"])
    actor.set_clusters(K)
    actor.load_state_dict(ck["actor"])
    actor.eval()

    loc_dec = RecTeamDecoder(latent_dim=z_dim, num_slots=N, hidden=(64, 64),
                             gru_hidden=int(tcfg["loc_dec_gru_hidden"]),
                             feat_scale=float(tcfg["feat_scale"]), feature_dim=8, num_actions=A)
    loc_dec.load_state_dict(ck["loc_dec"])
    loc_dec.eval()
    glob_ndec = NumpyRecGlobalDecoder(vae.decoder)

    # Map each cluster -> majority train team_id (from diagnostic histogram saved in model_final.pt)
    hist = ck["cluster_team_hist"]
    clust_to_team = {}
    for k_s, cnts in hist.items():
        if cnts:
            best_t = max(cnts.items(), key=lambda kv: kv[1])[0]
            clust_to_team[int(k_s)] = int(best_t)

    # Evaluate L and G identification on fresh train-team episodes ONLY
    id_res = {}
    for cond in ("L", "G"):
        ev_actor = TalentsEvalActor(
            cond, actor, spec.obs_dim, A, 1 + N, spec.world_size, spec.view_radius,
            feat_scale=float(tcfg["feat_scale"]), greedy=True,
            cluster_means=ck["cluster_means"],
            loc_dec=(loc_dec if cond == "L" else None),
            glob_ndec=(glob_ndec if cond == "G" else None),
            loc_dec_eps=float(tcfg.get("loc_dec_eps", 0.01)),
        )
        correct, total = 0, 0
        team_rets = []
        ep_trajs_by_team = {}
        for tid, tname in enumerate(tr_teams):
            t_rets = []
            ep_trajs_by_team[tid] = []
            for ep in range(n_eps):
                env = make_env(spec, types_of(tname), stable_seed(999, "pilot", cond, tid, ep))
                state = env.reset()
                ev_actor.reset_episode()
                ret, done = 0.0, False
                ks, ms = [], []
                while not done:
                    key = state.key
                    obs = env.observe(state)
                    a = ev_actor.act(key if cond == "G" else None, obs)
                    nxt, r, term, trunc, mates = env.step(a)
                    if cond == "G":
                        ev_actor.observe(key, a, mates, nxt.key)
                    ks.append(np.asarray(key, dtype=np.int64))
                    ms.append(np.asarray(mates, dtype=np.int64))
                    state = nxt
                    ret += r
                    done = term or trunc
                pred_t = clust_to_team.get(int(ev_actor.k_hat), -1)
                if pred_t == tid:
                    correct += 1
                total += 1
                t_rets.append(ret)
                if cond == "L" and len(ms) > 0:
                    ep_trajs_by_team[tid].append({"keys": np.asarray(ks), "mates": np.asarray(ms), "team_id": tid})
            team_rets.append(float(np.mean(t_rets)))
        id_res[f"id_acc_{cond}"] = round(correct / max(1, total), 3)
        id_res[f"real_train_ret_{cond}"] = round(float(np.mean(team_rets)), 2)

        # Decoder replay sanity on L run trajectories
        if cond == "L":
            from algos.common.fastsim import FastSim
            from algos.dual_latent.env_ensemble import teammate_features_np
            fs = FastSim(spec.world_size)
            rep_rets = []
            step_accs = []
            for tid, trajs in ep_trajs_by_team.items():
                segs = slice_episode_segments(trajs, int(tcfg["seq_len"]))
                mus = encode_segments_mu(vae, segs, spec, float(tcfg["feat_scale"]), device="cpu")
                z_mean = mus.mean(axis=0)
                zd = glob_ndec.at(z_mean)
                for ep in trajs:
                    s_g = zd.zero()
                    for k_s, m_s in zip(ep["keys"], ep["mates"]):
                        feats = teammate_features_np(fs, tuple(int(v) for v in k_s),
                                                     spec.world_size[0], spec.world_size[1],
                                                     spec.view_radius, N, float(tcfg["feat_scale"]))
                        probs = zd.probs(s_g, feats)
                        step_accs.append(float(np.mean(probs.argmax(-1) == m_s)))
                        s_g = zd.advance(s_g, feats, m_s)
                t_rep = []
                for ep in range(n_eps):
                    gmates = make_generated_team(glob_ndec, z_mean, spec.world_size, spec.view_radius,
                                                 feat_scale=float(tcfg["feat_scale"]))
                    env = make_env(spec, gmates, stable_seed(999, "pilot-rep", tid, ep))
                    state = env.reset()
                    ev_actor.reset_episode()
                    ret, done = 0.0, False
                    while not done:
                        obs = env.observe(state)
                        a = ev_actor.act(None, obs)
                        state, r, term, trunc, _ = env.step(a)
                        ret += r
                        done = term or trunc
                    t_rep.append(ret)
                rep_rets.append(float(np.mean(t_rep)))
            id_res["decoder_replay_ret"] = round(float(np.mean(rep_rets)), 2)
            id_res["real_traj_1step_acc"] = round(float(np.mean(step_accs)), 4)
    id_res["K"] = K
    id_res["random_acc"] = round(1.0 / max(1, len(tr_teams)), 3)
    id_res["silhouette"] = round(float(ck["cluster_silhouette"]), 3)
    id_res["cluster_team_hist"] = hist
    return id_res


def _check_gamma_replay(run_dir, split_id, n_eps=32):
    from algos.dual_latent.behavior_space import NumpyRecGlobalDecoder
    from algos.gen_teammates.teammate import make_generated_team
    from algos.gen_teammates.vae import TeammateVAE, encode_segments_mu, slice_episode_segments
    from algos.gen_teammates.ppo_base import LocalRecActor
    from algos.gamma.agent import GammaEvalActor
    from core.protocol import parse_team_label, resolve_split, stable_seed
    from env.registry import make_env, spec_from_config
    from scripts.run import load_config

    ck = torch.load(os.path.join(run_dir, "model_final.pt"), map_location="cpu", weights_only=False)
    cfg = load_config("configs/v7_final.yaml", [f"split_id={split_id}", f"experiment={split_id}"])
    spec = spec_from_config(cfg)
    tr_teams, _, tmap, split_entry = resolve_split(cfg)
    tt_map = split_entry.get("_team_types_map", {})
    types_of = lambda t: tuple(tt_map[t]) if t in tt_map else parse_team_label(t, tmap)

    N, A = int(spec.num_teammates), int(spec.num_actions)
    tm_feat_dim = 8 + 2 + (2 + 3 * (N + 1))
    gcfg = ck["cfg"]
    vae = TeammateVAE(tm_feat_dim, N, A, z_dim=int(gcfg["z_dim"]),
                      enc_hidden=int(gcfg["vae_hidden"]), dec_hidden=int(gcfg["dec_hidden"]))
    vae.load_state_dict(ck["vae"])
    vae.eval()
    glob_ndec = NumpyRecGlobalDecoder(vae.decoder)

    actor_in_dim = spec.obs_dim + A + (1 + N)
    actor = LocalRecActor(actor_in_dim, int(gcfg["hidden_dim"]), A,
                          use_rnn=bool(gcfg["use_rnn"]), use_obs_norm=bool(gcfg["use_obs_norm"]),
                          use_orthogonal=bool(gcfg["use_orthogonal_init"]))
    actor.load_state_dict(ck["actor"])
    actor.eval()
    ev_actor = GammaEvalActor(actor, spec.obs_dim, A, 1 + N, greedy=True)

    from algos.common.fastsim import FastSim
    from algos.dual_latent.env_ensemble import teammate_features_np
    fs = FastSim(spec.world_size)
    real_rets, rep_rets, step_accs = [], [], []
    for tid, tname in enumerate(tr_teams):
        trajs = []
        tr_r = []
        for ep in range(n_eps):
            env = make_env(spec, types_of(tname), stable_seed(888, "gpilot", tid, ep))
            state = env.reset()
            ev_actor.reset_episode()
            ret, done = 0.0, False
            ks, ms = [], []
            while not done:
                key = state.key
                obs = env.observe(state)
                a = ev_actor.act(None, obs)
                nxt, r, term, trunc, mates = env.step(a)
                ks.append(np.asarray(key, dtype=np.int64))
                ms.append(np.asarray(mates, dtype=np.int64))
                state = nxt
                ret += r
                done = term or trunc
            tr_r.append(ret)
            if ms:
                trajs.append({"keys": np.asarray(ks), "mates": np.asarray(ms), "team_id": tid})
        real_rets.append(float(np.mean(tr_r)))
        segs = slice_episode_segments(trajs, int(gcfg["seq_len"]))
        z_mean = encode_segments_mu(vae, segs, spec, float(gcfg["feat_scale"]), device="cpu").mean(axis=0)
        zd = glob_ndec.at(z_mean)
        for ep in trajs:
            s_g = zd.zero()
            for k_s, m_s in zip(ep["keys"], ep["mates"]):
                feats = teammate_features_np(fs, tuple(int(v) for v in k_s),
                                             spec.world_size[0], spec.world_size[1],
                                             spec.view_radius, N, float(gcfg["feat_scale"]))
                probs = zd.probs(s_g, feats)
                step_accs.append(float(np.mean(probs.argmax(-1) == m_s)))
                s_g = zd.advance(s_g, feats, m_s)
        rp_r = []
        for ep in range(n_eps):
            gmates = make_generated_team(glob_ndec, z_mean, spec.world_size, spec.view_radius,
                                         feat_scale=float(gcfg["feat_scale"]))
            env = make_env(spec, gmates, stable_seed(888, "gpilot-rep", tid, ep))
            state = env.reset()
            ev_actor.reset_episode()
            ret, done = 0.0, False
            while not done:
                obs = env.observe(state)
                a = ev_actor.act(None, obs)
                state, r, term, trunc, _ = env.step(a)
                ret += r
                done = term or trunc
            rp_r.append(ret)
        rep_rets.append(float(np.mean(rp_r)))
    return {
        "real_train_ret": round(float(np.mean(real_rets)), 2),
        "decoder_replay_ret": round(float(np.mean(rep_rets)), 2),
        "real_traj_1step_acc": round(float(np.mean(step_accs)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/v7_baseline_pilot")
    ap.add_argument("--total-steps", type=int, default=200000)
    ap.add_argument("--vae-step", type=int, default=100000)
    ap.add_argument("--vae-steps", type=int, default=4000)
    ap.add_argument("--loc-dec-steps", type=int, default=1500)
    ap.add_argument("--methods", nargs="+", default=["poam", "recbayes", "gamma", "talents"])
    args = ap.parse_args()

    allowed = set(args.methods)
    full_plan = [
        ("poam", "fg2_FXR_FXL", 4),
        ("recbayes", "fg2_FXR_FXL", 5),
        ("gamma", "fg2_FXR_FXL", 6),
        ("talents", "fg2_FXR_FXL", 7),
        ("poam", "rl4_s1_v7", 8),
        ("recbayes", "rl4_s1_v7", 9),
        ("gamma", "rl4_s1_v7", 4),
        ("talents", "rl4_s1_v7", 5),
    ]
    plan = [(m, sp, g) for m, sp, g in full_plan if m in allowed]
    procs = [
        _run_one(m, sp, g, args.root, args.total_steps, args.vae_step,
                 vae_steps=args.vae_steps, loc_dec_steps=args.loc_dec_steps)
        for m, sp, g in plan
    ]
    summary = {}
    for m, sp, g, p, logf, log_path, t0 in procs:
        code = p.wait()
        dt = time.time() - t0
        logf.close()
        key = f"{sp}:{m}"
        if code != 0:
            print(f"[FAIL] {key} gpu={g} exit={code} ({dt:.1f}s) log={log_path}")
            with open(log_path) as f:
                print("".join(f.readlines()[-20:]))
            summary[key] = {"ok": False, "exit": code}
            continue
        run_dir = os.path.join(args.root, sp, "pursuit", m, "seed0")
        ev = pd.read_csv(os.path.join(run_dir, "eval.csv"))
        # STRICT TEST-SET HYGIENE: filter ONLY train & dev rows!
        ev_nd = ev[ev["eval_role"].isin(["train", "dev"])]
        final_step = ev_nd["global_step"].max()
        rec = {"ok": True, "sec": round(dt, 1), "proj_3m_hours": round(dt * (3000000 / args.total_steps) / 3600, 2)}
        for cond, grp in ev_nd[ev_nd["global_step"] == final_step].groupby("condition"):
            for role in ("train", "dev"):
                sub = grp[grp["eval_role"] == role]
                if len(sub):
                    rec[f"{role}_{cond}"] = round(float(sub["return"].mean()), 2)
        diag_path = os.path.join(run_dir, "diagnostics.jsonl")
        if os.path.exists(diag_path):
            last_d = json.loads([l for l in open(diag_path) if l.strip()][-1])
            for dk in ("vae_val_ce", "vae_val_acc", "vae_val_kl", "vae_best_step", "vae_sel_rule",
                       "talents_k", "talents_sil", "talents_loc_val_nll", "clf_acc", "clf_loss"):
                if dk in last_d:
                    rec[dk] = last_d[dk]
        if m == "talents":
            rec["extra"] = _check_talents_id_and_replay(run_dir, sp)
        elif m == "gamma":
            rec["extra"] = _check_gamma_replay(run_dir, sp)
        summary[key] = rec
        print(f"[OK] {key:28s} {json.dumps(rec, ensure_ascii=False)}")

    out_path = os.path.join(args.root, "pilot_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
