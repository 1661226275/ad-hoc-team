"""Unified ODITS-style continuous training / evaluation loop (no sessions/rounds).

Every episode samples one training team uniformly at random from the training pool,
trains continuously for `total_steps`, and evaluates on the evaluation set every `eval_every` steps.
Episodes are never truncated at evaluation checkpoints.
"""
import time

import numpy as np

from core.agent_api import Transition
from core.evaluator import Evaluator
from core.protocol import (train_teams, eval_teams, session_order, stable_seed,
                           type_rotation, letter_table, team_types, zsm_split_path,
                           resolve_split, parse_team_label)
from core.results import ResultWriter
from env.registry import make_env


def _merge_chunks(results):
    """Join the episode chunks of one (condition, team, candidate) back into a single result,
    episodes in order."""
    merged = {}
    for res in results:
        m = merged.get(res["tag"])
        if m is None:
            merged[res["tag"]] = dict(res, rows=list(res["rows"]))
        else:
            m["rows"].extend(res["rows"])
            m["seconds"] += res["seconds"]
            m["steps"] += res["steps"]
    for m in merged.values():
        m["rows"].sort(key=lambda r: r["episode_idx"])
    return list(merged.values())


def build_eval_schedule(total_steps, eval_every, eval_schedule=None):
    """Build sorted list of checkpoint steps from optional piecewise `eval_schedule`
    (list of [end_step, step_every] pairs) or uniform `eval_every`."""
    total_steps = int(total_steps)
    eval_every = int(eval_every)
    if eval_schedule:
        ckpt_steps = []
        prev_end = 0
        for seg_end, seg_every in eval_schedule:
            seg_end_i = min(int(seg_end), total_steps)
            seg_every_i = int(seg_every)
            if seg_every_i <= 0 or seg_end_i <= prev_end:
                continue
            s = prev_end + seg_every_i
            while s <= seg_end_i:
                ckpt_steps.append(s)
                s += seg_every_i
            prev_end = max(prev_end, seg_end_i)
        if total_steps > 0 and (not ckpt_steps or ckpt_steps[-1] != total_steps):
            ckpt_steps.append(total_steps)
        return sorted(set(ckpt_steps))
    ckpt_steps = list(range(eval_every, total_steps + 1, eval_every))
    if total_steps > 0 and (not ckpt_steps or ckpt_steps[-1] != total_steps):
        ckpt_steps.append(total_steps)
    return ckpt_steps


def run_experiment(agent, cfg, spec, seed, results_root="results", log=print):
    experiment, env_name = cfg["experiment"], cfg["env"]
    total_steps = int(cfg["total_steps"])
    eval_every = int(cfg["eval_every"])
    eval_schedule = cfg.get("eval_schedule", None)
    n_eval = int(cfg["n_eval"])
    n_eval_final_raw = cfg.get("n_eval_final", None)
    n_eval_final = int(n_eval_final_raw) if n_eval_final_raw is not None else None
    n_eval_final_ckpts = int(cfg.get("n_eval_final_ckpts", 5))
    ckpt_steps = build_eval_schedule(total_steps, eval_every, eval_schedule=eval_schedule)
    ckpt_steps_set = set(ckpt_steps)
    if n_eval_final is not None and n_eval_final_ckpts > 0 and ckpt_steps:
        final_eval_min_step = ckpt_steps[-min(len(ckpt_steps), n_eval_final_ckpts)]
    else:
        final_eval_min_step = total_steps + 1
    eval_set = cfg.get("eval_set", "all")

    resolved = resolve_split(cfg)
    if resolved is not None:
        tr_teams, ev_teams, tmap, split_entry = resolved
        tt_map = split_entry.get("_team_types_map", {})
        dev_set = set(split_entry.get("_dev_teams_set", ()))
        types_of = lambda t: tuple(tt_map[t]) if t in tt_map else parse_team_label(t, tmap)
        rotation = 0
    else:
        tr_teams = train_teams(experiment, env_name)
        ev_teams = eval_teams(experiment, env_name, eval_set)
        tmap = letter_table(experiment, env_name, seed)
        dev_set = set()
        types_of = lambda t: team_types(experiment, env_name, seed, t)
        rotation = type_rotation(experiment, env_name, seed)
        split_entry = None

    writer = ResultWriter(results_root, experiment, env_name, agent.name, seed)
    writer.write_meta({
        "experiment": experiment,
        "env": env_name,
        "method": agent.name,
        "seed": seed,
        "rotation": rotation,
        "training_mode": "odits_continuous",
        "train_teams": tr_teams,
        "eval_teams": [t for t, _ in ev_teams],
        "dev_teams": sorted(dev_set),
        "total_steps": total_steps,
        "eval_every": eval_every,
        "eval_schedule": eval_schedule,
        "n_eval": n_eval,
        "n_eval_final": n_eval_final,
        "n_eval_final_ckpts": n_eval_final_ckpts,
        "type_map": tmap,
        "team_types": {t: list(types_of(t)) for t in list(dict.fromkeys(tr_teams + [t for t, _ in ev_teams]))},
        **({"split_file": split_entry["_path"], "split_id": split_entry["_split_id"]}
           if split_entry is not None else {}),
        **({"marl_split": zsm_split_path()}
           if (split_entry is None and experiment in ("zsM", "zsMi", "odits_m")) else {}),
        "config": cfg,
    })

    evaluator = Evaluator(int(cfg.get("eval_workers", 0)))
    split = int(cfg.get("eval_episode_chunk", 0))
    t_start = time.time()

    tr_orders = [session_order(seed, k, types_of(t))
                 for k, t in enumerate(tr_teams)]
    envs = [make_env(spec, order, stable_seed(seed, "train-env", k))
            for k, order in enumerate(tr_orders)]
    team_rng = np.random.default_rng(stable_seed(seed, "odits-team-sample"))
    agent.begin_training(tr_teams, {t: o for t, o in zip(tr_teams, tr_orders)})

    def checkpoint(global_step):
        t0 = time.time()
        agent.before_checkpoint(global_step)
        cur_n_eval = n_eval_final if (n_eval_final is not None and global_step > 0 and global_step >= final_eval_min_step) else n_eval
        tasks = []
        for cond in agent.conditions:
            cands = agent.eval_candidates(cond, None) or {None: agent.make_eval_actor(cond, None)}
            for eval_team, unseen in ev_teams:
                for label, actor in cands.items():
                    chunk = split if (split > 0 and getattr(actor, "episode_independent", False)) else cur_n_eval
                    for e0 in range(0, cur_n_eval, chunk):
                        tasks.append({
                            "actor": actor,
                            "condition": cond,
                            "team_types": types_of(eval_team),
                            "team_str": eval_team,
                            "episodes": list(range(e0, min(cur_n_eval, e0 + chunk))),
                            "seed": seed,
                            "spec": spec,
                            "tag": (cond, eval_team, unseen, label),
                        })
        results = _merge_chunks(evaluator.run(tasks))
        groups = {}
        for res in results:
            groups.setdefault(res["tag"][:3], []).append(res)
        seen_vals, dev_vals, test_vals, all_vals = [], [], [], []
        seen_caps, dev_caps, test_caps, unseen_cap_steps_list, all_caps = [], [], [], [], []
        cond_vals = {c: {"train": [], "dev": [], "test": []} for c in agent.conditions}
        ref_seen, ref_unseen, ood_total, ep_total = 0, 0, 0, 0
        has_refine_stats = False
        summary = {}
        eval_steps = 0
        for (cond, eval_team, unseen), group in groups.items():
            role = "train" if unseen == 0 else ("dev" if eval_team in dev_set else "test")
            means = [float(np.mean([r["return"] for r in g["rows"]])) for g in group]
            best = int(np.argmax(means))
            if len(group) > 1:
                writer.add_sweep([[global_step, cond, eval_team, g["tag"][3], int(i == best),
                                   r["episode_idx"], r["return"], r["steps"]]
                                  for i, g in enumerate(group) for r in g["rows"]])
            for row in group[best]["rows"]:
                writer.add_eval(condition=cond, global_step=global_step, eval_team=eval_team,
                                n_unseen=unseen, episode_idx=row["episode_idx"],
                                **{"return": row["return"]}, steps=row["steps"], eval_role=role)
                cap = int(row.get("captured", 0))
                all_caps.append(cap)
                if role == "train":
                    seen_caps.append(cap)
                elif role == "dev":
                    dev_caps.append(cap)
                else:
                    test_caps.append(cap)
                    if cap:
                        unseen_cap_steps_list.append(int(row["steps"]))
                if "particle_refines" in row:
                    has_refine_stats = True
                    pr = int(row["particle_refines"])
                    oc = int(row.get("ood_checks", 0))
                    ood_total += oc
                    ep_total += 1
                    if role == "train":
                        ref_seen += pr
                    elif role == "test":
                        ref_unseen += pr
            mval = means[best]
            summary[f"{cond}:{eval_team}"] = round(mval, 2)
            all_vals.append(mval)
            cond_vals.setdefault(cond, {"train": [], "dev": [], "test": []})[role].append(mval)
            if role == "train":
                seen_vals.append(mval)
            elif role == "dev":
                dev_vals.append(mval)
            else:
                test_vals.append(mval)
            eval_steps += sum(g["steps"] for g in group)
        writer.flush()
        seen_mean = float(np.mean(seen_vals)) if seen_vals else float("nan")
        dev_mean = float(np.mean(dev_vals)) if dev_vals else float("nan")
        test_mean = float(np.mean(test_vals)) if test_vals else float("nan")
        all_mean = float(np.mean(all_vals)) if all_vals else float("nan")
        diag = {
            "global_step": global_step,
            "n_eval_used": cur_n_eval,
            "seen_mean_return": round(seen_mean, 3),
            "dev_mean_return": round(dev_mean, 3),
            "test_mean_return": round(test_mean, 3),
            "unseen_mean_return": round(test_mean, 3),
            "all_mean_return": round(all_mean, 3),
            "seen_capture_rate": round(float(np.mean(seen_caps)), 4) if seen_caps else float("nan"),
            "dev_capture_rate": round(float(np.mean(dev_caps)), 4) if dev_caps else float("nan"),
            "test_capture_rate": round(float(np.mean(test_caps)), 4) if test_caps else float("nan"),
            "unseen_capture_rate": round(float(np.mean(test_caps)), 4) if test_caps else float("nan"),
            "all_capture_rate": round(float(np.mean(all_caps)), 4) if all_caps else float("nan"),
            "unseen_capture_steps": round(float(np.mean(unseen_cap_steps_list)), 2) if unseen_cap_steps_list else float("nan"),
            "eval_mean_return": summary,
            "eval_seconds": round(time.time() - t0, 1),
            "eval_steps": eval_steps,
            "elapsed_min": round((time.time() - t_start) / 60, 1),
        }
        for c, roles_d in cond_vals.items():
            diag[f"seen_mean_return_{c}"] = round(float(np.mean(roles_d["train"])), 3) if roles_d["train"] else float("nan")
            diag[f"dev_mean_return_{c}"] = round(float(np.mean(roles_d["dev"])), 3) if roles_d["dev"] else float("nan")
            diag[f"test_mean_return_{c}"] = round(float(np.mean(roles_d["test"])), 3) if roles_d["test"] else float("nan")
        if has_refine_stats:
            ref_total = ref_seen + ref_unseen
            diag.update({
                "eval_particle_refines_total": int(ref_total),
                "eval_particle_refines_seen": int(ref_seen),
                "eval_particle_refines_unseen": int(ref_unseen),
                "eval_particle_refines_per_ep": round(ref_total / float(max(1, ep_total)), 3),
                "eval_ood_checks_total": int(ood_total),
            })
        diag.update(agent.diagnostics())
        writer.add_diag(diag)
        dev_str = f"dev {dev_mean:6.2f} " if dev_set else ""
        log(f"[{agent.name}] step {global_step:7d}/{total_steps} | seen {seen_mean:6.2f} "
            f"{dev_str}test {test_mean:6.2f} all {all_mean:6.2f} | eval {diag['eval_seconds']}s | {diag['elapsed_min']}m")

    try:
        checkpoint(0)
        ep_start, ep_ret, ep_len = True, 0.0, 0
        team_idx = 0
        ep_team_name = tr_teams[0] if tr_teams else "generated"
        gen_ep_count = 0
        env = state = obs = None
        for global_step in range(1, total_steps + 1):
            if ep_start:
                gen_mates = agent.episode_teammates()
                if gen_mates is None:
                    team_idx = int(team_rng.integers(len(tr_teams)))
                    ep_team_name = tr_teams[team_idx]
                    env = envs[team_idx]
                    agent.set_team(team_idx, ep_team_name)
                    agent.debug_truth = tr_orders[team_idx]
                else:
                    team_idx = -1
                    ep_team_name = "generated"
                    env = make_env(spec, gen_mates, stable_seed(seed, "gen-train-env", gen_ep_count))
                    gen_ep_count += 1
                    agent.set_team(-1, "generated")
                    agent.debug_truth = None
                state = env.reset()
                obs = env.observe(state)
            key = state.key
            a = agent.act_train(key, obs, ep_start)
            next_state, r, term, trunc, mates = env.step(a)
            next_obs = env.observe(next_state)
            last = (global_step == total_steps)
            tr = Transition(key, obs, int(a), mates, r, next_state.key, next_obs, term,
                            bool(trunc or (last and not term)), ep_start, team_id=team_idx)
            agent.observe_train(tr, global_step / total_steps)
            ep_ret += r
            ep_len += 1
            if term or trunc or last:
                writer.add_train_episode(global_step, ep_team_name, agent.last_episode_kind,
                                         ep_ret, ep_len, term)
                ep_start, ep_ret, ep_len = True, 0.0, 0
            else:
                state, obs, ep_start = next_state, next_obs, False
            if global_step in ckpt_steps_set or last:
                checkpoint(global_step)
        writer.write_meta({**writer.read_meta(), "completed": True, "global_step": total_steps,
                           "elapsed_min": round((time.time() - t_start) / 60, 1)})
    finally:
        evaluator.close()
    return writer.dir
