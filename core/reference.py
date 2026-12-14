"""Reference lines for normalisation (design doc 3, sections 6.1 and 8).

  random            the ad hoc agent acts uniformly at random (lower bound);
  lazy              the ad hoc agent never moves (Pursuit: an extra stay action that no learner has;
                    LBF: its no-op action), i.e. the teammates on their own plus an obstacle;
  original teammate the ad hoc agent's seat is taken by a member of one of the team's types;
                    for a mixed team the best of its types is used (Pursuit only). Protocol M
                    (original="homogeneous", user 2026-12-08): homogeneous teams only, the seat taken by the team's
                    own MARL policy; mixed teams get no original line;
  known             LBF upper anchor (design doc 3, section 8, user 2026-11-28): the privileged planner's UCT
                    (S = 300, depth 5, random-rollout leaves of depth 5) on the TRUE dynamics with the TRUE policies
                    of the team, i.e. "team identified and models exact, no V_G"; LBF has no original-teammate line.
All use the same evaluation episode seeds as the learning methods.
"""
import csv
import os

import numpy as np

from core.agent_api import EvalActor, RandomActor
from core.protocol import real_types
from env.registry import make_seat_policy


class LazyActor(EvalActor):
    condition = "L"

    def __init__(self, env_name):
        self.action = 0 if env_name == "lbf" else 4            # Pursuit STAY_ACTION / CMU STAY / LBF NONE

    def act(self, key, obs):
        return self.action


class KnownTeamPlannerActor(EvalActor):
    """LBF anchor: UCT on the true model of the episode's team (the evaluator passes the teammate order).
    Episode-independent (own random stream per episode), so the result does not depend on the chunking."""
    condition = "G"
    episode_independent = True

    def __init__(self, spec, planner_cfg):
        self.spec, self.planner_cfg = spec, planner_cfg

    def reset_team(self, seed):
        from algos.ours.planner import UCTPlanner
        self.rng = np.random.default_rng(seed)
        self.planner = UCTPlanner(**self.planner_cfg)
        self._models = {}

    def set_episode_team(self, order):
        from env.lbf.true_model import LbfTrueModel
        m = self._models.get(order)
        if m is None:
            m = self._models[order] = LbfTrueModel(self.spec, order)
        self.model = m

    def act(self, key, obs):
        a, _, _ = self.planner.search(key, self.model, self.model, self.rng, None)
        return a


KNOWN_PLANNER = {"iterations": 300, "cp": 1.41, "gamma": 0.95, "max_depth": 5, "rollout_depth": 5, "num_actions": 6}


class OriginalTeammateActor(EvalActor):
    condition = "G"          # the seat policy gets the full state; a local-view teammate masks it itself

    def __init__(self, type_name, spec):
        self.type_name = type_name
        self.spec = spec

    def reset_team(self, seed):
        self.rng = np.random.default_rng(seed)
        self.policy = make_seat_policy(self.spec, self.type_name)

    def reset_episode(self):
        reset = getattr(self.policy, "reset", None)          # seat teammates with memory (teammate_view local_mem)
        if reset is not None:
            reset()

    def act(self, key, obs):
        return self.policy(key, self.rng)


def run_reference(teams, env_name, spec, seed, n_episodes, evaluator, out_path, rotation=0, known_episodes=None,
                  known_chunk=8, types_of=None, original="members"):
    """`types_of(team_str)` -> real types (default: real_types with `rotation`); `original` = "members" (one line per
    member type) or "homogeneous" (only for teams of one type)."""
    assert original in ("members", "homogeneous"), original
    tasks = []
    for team in teams:
        types = types_of(team) if types_of is not None else real_types(team, env_name, rotation)
        base = {"team_types": types, "team_str": team, "episodes": list(range(n_episodes)),
                "seed": seed, "spec": spec}
        tasks.append(dict(base, actor=RandomActor(spec.num_actions), condition="L", tag=(team, "random")))
        tasks.append(dict(base, actor=LazyActor(env_name), condition="L", tag=(team, "lazy")))
        if env_name == "lbf":
            n_known = int(known_episodes or n_episodes)
            for k in range(0, n_known, known_chunk):          # chunks run in parallel; merged below by tag
                eps = list(range(k, min(k + known_chunk, n_known)))
                tasks.append(dict(base, episodes=eps, actor=KnownTeamPlannerActor(spec, dict(KNOWN_PLANNER)),
                                  condition="G", tag=(team, "known")))
            continue
        if original == "homogeneous" and len(set(types)) > 1:
            continue
        for t in sorted(set(types)):
            tasks.append(dict(base, actor=OriginalTeammateActor(t, spec), condition="G",
                              tag=(team, f"original:{t}")))
    results = evaluator.run(tasks)
    merged = {}
    for res in results:                                    # join the chunks of the known-team planner
        m = merged.get(res["tag"])
        if m is None:
            merged[res["tag"]] = dict(res, rows=list(res["rows"]))
        else:
            m["rows"].extend(res["rows"])
    results = list(merged.values())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    summary = {}
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "seed", "eval_team", "policy", "episode_idx", "return", "steps"])
        for res in results:
            team, policy = res["tag"]
            for row in res["rows"]:
                w.writerow([env_name, seed, team, policy, row["episode_idx"], row["return"], row["steps"]])
            summary[(team, policy)] = (float(np.mean([r["return"] for r in res["rows"]])),
                                       float(np.mean([r["steps"] for r in res["rows"]])))
    return summary


def load_reference(path):
    """-> {team: {"random": mean_return, "original": best mean return over the team's types (Pursuit),
                  "known": known-team planner (LBF), "anchor": the upper anchor of the environment,
                  "lazy": mean return (when present)}}"""
    import pandas as pd
    df = pd.read_csv(path)
    out = {}
    for team, g in df.groupby("eval_team"):
        means = g.groupby("policy")["return"].mean()
        orig = [p for p in means.index if p.startswith("original:")]
        out[team] = {"random": float(means["random"])}
        if orig:
            out[team]["original"] = out[team]["anchor"] = float(means[orig].max())
        if "known" in means.index:
            out[team]["known"] = out[team]["anchor"] = float(means["known"])
        if "lazy" in means.index:
            out[team]["lazy"] = float(means["lazy"])
    return out
