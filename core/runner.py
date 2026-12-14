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
                           type_rotation, letter_table, team_types, zsm_split_path)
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


def run_experiment(agent, cfg, spec, seed, results_root="results", log=print):
    experiment, env_name = cfg["experiment"], cfg["env"]
    total_steps = int(cfg["total_steps"])
    eval_every = int(cfg["eval_every"])
    n_eval = int(cfg["n_eval"])
    eval_set = cfg.get("eval_set", "all")

    tr_teams = train_teams(experiment, env_name)
    ev_teams = eval_teams(experiment, env_name, eval_set)
    rotation = type_rotation(experiment, env_name, seed)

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
        "total_steps": total_steps,
        "eval_every": eval_every,
        "type_map": letter_table(experiment, env_name, seed),
        **({"marl_split": zsm_split_path()} if experiment in ("zsM", "zsMi", "odits_m") else {}),
        "config": cfg,
    })

    evaluator = Evaluator(int(cfg.get("eval_workers", 0)))
    split = int(cfg.get("eval_episode_chunk", 0))
    t_start = time.time()

    tr_orders = [session_order(seed, k, team_types(experiment, env_name, seed, t))
                 for k, t in enumerate(tr_teams)]
    envs = [make_env(spec, order, stable_seed(seed, "train-env", k))
            for k, order in enumerate(tr_orders)]
    team_rng = np.random.default_rng(stable_seed(seed, "odits-team-sample"))
    agent.begin_training(tr_teams, {t: o for t, o in zip(tr_teams, tr_orders)})

    def checkpoint(global_step):
        t0 = time.time()
        agent.before_checkpoint(global_step)
        tasks = []
        for cond in agent.conditions:
            cands = agent.eval_candidates(cond, None) or {None: agent.make_eval_actor(cond, None)}
            for eval_team, unseen in ev_teams:
                for label, actor in cands.items():
                    chunk = split if (split > 0 and getattr(actor, "episode_independent", False)) else n_eval
                    for e0 in range(0, n_eval, chunk):
                        tasks.append({
                            "actor": actor,
                            "condition": cond,
                            "team_types": team_types(experiment, env_name, seed, eval_team),
                            "team_str": eval_team,
                            "episodes": list(range(e0, min(n_eval, e0 + chunk))),
                            "seed": seed,
                            "spec": spec,
                            "tag": (cond, eval_team, unseen, label),
                        })
        results = _merge_chunks(evaluator.run(tasks))
        groups = {}
        for res in results:
            groups.setdefault(res["tag"][:3], []).append(res)
        seen_vals, unseen_vals, all_vals = [], [], []
        summary = {}
        eval_steps = 0
        for (cond, eval_team, unseen), group in groups.items():
            means = [float(np.mean([r["return"] for r in g["rows"]])) for g in group]
            best = int(np.argmax(means))
            if len(group) > 1:
                writer.add_sweep([[global_step, cond, eval_team, g["tag"][3], int(i == best),
                                   r["episode_idx"], r["return"], r["steps"]]
                                  for i, g in enumerate(group) for r in g["rows"]])
            for row in group[best]["rows"]:
                writer.add_eval(condition=cond, global_step=global_step, eval_team=eval_team,
                                n_unseen=unseen, episode_idx=row["episode_idx"],
                                **{"return": row["return"]}, steps=row["steps"])
            mval = means[best]
            summary[f"{cond}:{eval_team}"] = round(mval, 2)
            all_vals.append(mval)
            (seen_vals if unseen == 0 else unseen_vals).append(mval)
            eval_steps += sum(g["steps"] for g in group)
        writer.flush()
        seen_mean = float(np.mean(seen_vals)) if seen_vals else float("nan")
        unseen_mean = float(np.mean(unseen_vals)) if unseen_vals else float("nan")
        all_mean = float(np.mean(all_vals)) if all_vals else float("nan")
        diag = {
            "global_step": global_step,
            "seen_mean_return": round(seen_mean, 3),
            "unseen_mean_return": round(unseen_mean, 3),
            "all_mean_return": round(all_mean, 3),
            "eval_mean_return": summary,
            "eval_seconds": round(time.time() - t0, 1),
            "eval_steps": eval_steps,
            "elapsed_min": round((time.time() - t_start) / 60, 1),
        }
        diag.update(agent.diagnostics())
        writer.add_diag(diag)
        log(f"[{agent.name}] step {global_step:7d}/{total_steps} | seen {seen_mean:6.2f} "
            f"unseen {unseen_mean:6.2f} all {all_mean:6.2f} | eval {diag['eval_seconds']}s | {diag['elapsed_min']}m")

    try:
        checkpoint(0)
        ep_start, ep_ret, ep_len = True, 0.0, 0
        team_idx = 0
        env = state = obs = None
        for global_step in range(1, total_steps + 1):
            if ep_start:
                team_idx = int(team_rng.integers(len(tr_teams)))
                env = envs[team_idx]
                agent.set_team(team_idx, tr_teams[team_idx])
                agent.debug_truth = tr_orders[team_idx]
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
                writer.add_train_episode(global_step, tr_teams[team_idx], agent.last_episode_kind,
                                         ep_ret, ep_len, term)
                ep_start, ep_ret, ep_len = True, 0.0, 0
            else:
                state, obs, ep_start = next_state, next_obs, False
            if global_step % eval_every == 0 or last:
                checkpoint(global_step)
        writer.write_meta({**writer.read_meta(), "completed": True, "global_step": total_steps,
                           "elapsed_min": round((time.time() - t_start) / 60, 1)})
    finally:
        evaluator.close()
    return writer.dir
