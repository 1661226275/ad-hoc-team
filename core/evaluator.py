"""Checkpoint evaluation: frozen actors, shared episode seeds, optional process pool.

One task = one (actor, condition, team): its episodes run sequentially in one worker so that
state carried across the episodes of a team (e.g. beliefs, reset only before each team) behaves
as in the protocol. Different teams / conditions run in parallel.
"""
import multiprocessing as mp
import os
import time

import numpy as np

from core.protocol import eval_episode_seed, stable_seed
from env.registry import make_env


def _worker_init():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def run_eval_task(task):
    """task: dict(actor, condition, team_types, team_str, episodes, seed, spec). Returns list of
    dicts (episode_idx, return, steps) plus timing."""
    actor = task["actor"]
    cond = task["condition"]
    spec = task["spec"]
    seed = task["seed"]
    team_types = task["team_types"]
    independent = getattr(actor, "episode_independent", False)
    if not independent:
        actor.reset_team(stable_seed(seed, "actor", task["team_str"], cond))
    out = []
    t0 = time.time()
    n_steps = 0
    for ep in task["episodes"]:
        ep_seed = eval_episode_seed(seed, task["team_str"], ep)
        order_rng = np.random.default_rng(ep_seed)
        perm = order_rng.permutation(len(team_types))
        order = tuple(team_types[int(i)] for i in perm)
        env = make_env(spec, order, stable_seed(ep_seed, "env"))
        state = env.reset()
        if independent:        # fresh actor state and random stream per episode: chunking-invariant
            actor.reset_team(stable_seed(seed, "actor", task["team_str"], cond, ep))
        if hasattr(actor, "set_episode_team"):     # reference actors that plan with the true team (LBF anchor)
            actor.set_episode_team(order)
        actor.reset_episode()
        ret, steps, done = 0.0, 0, False
        while not done:
            key = state.key
            obs = env.observe(state)
            a = actor.act(key if cond.startswith("G") else None, obs)
            state, r, term, trunc, mates = env.step(a)
            if cond.startswith("G"):        # "G" and the diagnostic "G1" are privileged
                actor.observe(key, a, mates, state.key)
            ret += r
            steps += 1
            done = term or trunc
        row = {"episode_idx": ep, "return": ret, "steps": steps, "captured": int(term)}
        if hasattr(actor, "episode_stats"):
            est = actor.episode_stats()
            if est:
                row.update(est)
        out.append(row)
        n_steps += steps
    dt = time.time() - t0
    return {"rows": out, "seconds": dt, "steps": n_steps, "tag": task.get("tag")}


class Evaluator:

    def __init__(self, workers=0):
        self.workers = workers
        self.pool = None
        if workers and workers > 0:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(workers, initializer=_worker_init)

    def run(self, tasks):
        if not tasks:
            return []
        if self.pool is None:
            return [run_eval_task(t) for t in tasks]
        return self.pool.map(run_eval_task, tasks, chunksize=1)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
