"""Run one method on one experiment/seed in the unified protocol.

    python -m scripts.run --method ours --config configs/pursuit_exp1.yaml --seed 0 --device cuda:0
    python -m scripts.run --method reference --config configs/pursuit_exp1.yaml --seed 0

`--set a.b=value` overrides a config entry (used by the smoke test).
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

METHODS = ("dual_latent", "ours", "ours_z", "teamster", "plastic_policy", "odits", "poam", "recbayes",
           "gamma", "talents", "reference",
           "learns_team", "learns_env", "plastic_model")
# auxiliary baselines of TEAMSTER (restructure 2026-11-30): the TEAMSTER agent with true environment / team models
TEAMSTER_VARIANTS = {"learns_team": ("true", "learned"), "learns_env": ("learned", "true"),
                     "plastic_model": ("true", "true")}


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_yaml(path):
    """A config may name a `base:` file (relative to itself), or a list of them merged in order; its own
    entries override the bases."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base:
        merged = {}
        for b in ([base] if isinstance(base, str) else list(base)):
            merged = _merge(merged, _load_yaml(os.path.join(os.path.dirname(path), b)))
        cfg = _merge(merged, cfg)
    return cfg


def load_config(path, overrides):
    cfg = _load_yaml(path)
    for item in overrides or []:
        k, v = item.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(v)
    return cfg


def make_spec(cfg):
    from env.registry import spec_from_config
    return spec_from_config(cfg)


PURSUIT_ONLY = ("ours",)      # the legacy design (algos/ours/agent.py); ours_z and teamster use algos/common/domain.py


def make_agent(method, cfg, spec, seed, device):
    if method in PURSUIT_ONLY and spec.env != "pursuit":
        raise NotImplementedError(
            f"'{method}' (legacy design) runs on Pursuit only; on '{spec.env}' use ours_z (domain interface, "
            f"algos/common/domain.py).")
    if method == "teamster":
        from algos.teamster.agent import TeamsterAgent
        return TeamsterAgent(cfg["teamster"], spec, seed)
    if method in TEAMSTER_VARIANTS:
        from algos.teamster.agent import TeamsterAgent
        env_src, team_src = TEAMSTER_VARIANTS[method]
        return TeamsterAgent(dict(cfg["teamster"], env_source=env_src, team_source=team_src), spec, seed)
    if method == "dual_latent" or (method == "ours" and "dual_latent" in cfg):
        from algos.dual_latent.agent import DualLatentAgent
        return DualLatentAgent(cfg["dual_latent"], spec, seed, device)
    if method == "ours":
        from algos.ours.agent import OursAgent
        return OursAgent(cfg["ours"], spec, seed, device)
    if method == "ours_z":
        from algos.ours.agent_z import OursZAgent
        from core.protocol import train_teams
        n_sess = len(train_teams(cfg["experiment"], cfg["env"]))
        acfg = dict(cfg["ours_z"], _n_sessions=n_sess, _T=int(cfg.get("total_steps", cfg.get("steps_per_session", 10000))))
        if acfg.get("recurrent"):            # design doc 2, section 10 (2026-12-08): recurrent models, latent variants
            from algos.ours.agent_zr import OursZRAgent
            return OursZRAgent(acfg, spec, seed, device)
        if acfg.get("latent_variants"):
            raise ValueError("ours_z.latent_variants needs ours_z.recurrent")
        return OursZAgent(acfg, spec, seed, device)
    if method == "plastic_policy":
        from algos.plastic_policy_local.agent import PlasticPolicyLocalAgent
        return PlasticPolicyLocalAgent(cfg["plastic_policy"], spec, seed, device)
    if method == "odits":
        from algos.odits.agent import OditsAgent
        return OditsAgent(cfg["odits"], spec, seed, device)
    if method == "poam":
        from algos.poam.agent import PoamAgent
        return PoamAgent(cfg["poam"], spec, seed, device)
    if method == "recbayes":
        from algos.recbayes.agent import RecBayesAgent
        return RecBayesAgent(cfg["recbayes"], spec, seed, device)
    if method == "gamma":
        from algos.gamma.agent import GammaAgent
        return GammaAgent(cfg["gamma"], spec, seed, device)
    if method == "talents":
        from algos.talents.agent import TalentsAgent
        return TalentsAgent(cfg["talents"], spec, seed, device)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--config", default="configs/pursuit_exp1.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--results", default="results")
    ap.add_argument("--name", default=None, help="override the method name used for the output directory")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_config(args.config, args.set)
    spec = make_spec(cfg)

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    if args.method == "reference":
        from core.evaluator import Evaluator
        from core.protocol import (train_teams, eval_teams, team_types, type_rotation,
                                   resolve_split, parse_team_label)
        from core.reference import run_reference
        resolved = resolve_split(cfg)
        if resolved is not None:
            tr, ev_pairs, tmap, split_entry = resolved
            ev_list = [t for t, _ in ev_pairs]
            tt_map = split_entry.get("_team_types_map", {})
            types_fn = lambda t: tuple(tt_map[t]) if t in tt_map else parse_team_label(t, tmap)
            rotation = 0
        else:
            tr = train_teams(cfg["experiment"], cfg["env"])
            ev_list = [t for t, _ in eval_teams(cfg["experiment"], cfg["env"], cfg.get("eval_set", "all"))]
            types_fn = lambda t: team_types(cfg["experiment"], cfg["env"], args.seed, t)
            rotation = type_rotation(cfg["experiment"], cfg["env"], args.seed)
        teams = list(dict.fromkeys(tr + ev_list))
        out = os.path.join(args.results, cfg["experiment"], cfg["env"], "_reference", f"seed{args.seed}",
                           "reference.csv")
        ev = Evaluator(int(cfg.get("eval_workers", 0)))
        try:
            summary = run_reference(teams, cfg["env"], spec, args.seed, int(cfg["reference_episodes"]), ev, out,
                                    rotation=rotation, known_episodes=int(cfg.get("reference_known_episodes",
                                                                                  cfg["n_eval"])),
                                    **({"types_of": types_fn, "original": "homogeneous"}
                                       if (resolved is not None or cfg["experiment"] in ("zsM", "odits_m")) else {}))
        finally:
            ev.close()
        for (team, policy), (ret, steps) in sorted(summary.items()):
            log(f"reference {team:4s} {policy:14s} return {ret:7.2f}  steps {steps:6.1f}")
        log(f"saved {out}")
        return

    agent = make_agent(args.method, cfg, spec, args.seed, args.device)
    if args.method in ("teamster", "plastic_policy", "recbayes"):
        from algos.interleave import wrap
        agent = wrap(agent)
    if args.name:
        agent.name = args.name
    from core.runner import run_experiment
    out_dir = run_experiment(agent, cfg, spec, args.seed, results_root=args.results, log=log)
    saved = agent.save_final(out_dir) if hasattr(agent, "save_final") else None   # ODITS with save_model only
    if saved:
        log(f"saved {saved}")
    log(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
