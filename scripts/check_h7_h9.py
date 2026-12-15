"""Pre-flight verification for GPL waiting heuristics H7 and H9 (§4.3).

Checks:
1. Waiting zone covers strictly less than half the grid on 8x8 (wait_radius=2 -> 13/64 = 20.3%).
2. Homogeneous 4-predator capture rate for H7 and H9 is at least 0.5x that of 4xGR under identical settings.
"""
import argparse
import os
import sys

import numpy as np

EXP1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXP1_DIR not in sys.path:
    sys.path.insert(0, EXP1_DIR)

from env.pursuit.aht_env import AHTPursuitEnv
from env.pursuit.dynamics import NUM_ACTIONS
from env.pursuit.teammates.handcoded import make_teammate
from env.pursuit.utils import manhattan_distance


def waiting_zone_fraction(world_size=(8, 8), type_name="H7"):
    w, h = tuple(world_size)
    agent = make_teammate(type_name, 0, (w, h))
    prey = (w // 2, h // 2)
    cells_in = sum(
        1
        for x in range(w)
        for y in range(h)
        if manhattan_distance((x, y), prey, w, h) <= agent.wait_radius
    )
    return int(agent.wait_radius), cells_in, w * h, cells_in / float(w * h)


def eval_homogeneous_team(type_name, n_episodes=200, world_size=(8, 8), max_steps=150, seed=42):
    env = AHTPursuitEnv((type_name, type_name, type_name), world_size=world_size, max_steps=max_steps, seed=seed)
    pred0 = make_teammate(type_name, 0, world_size)
    captures = 0
    cap_steps = []
    returns = []
    for ep in range(int(n_episodes)):
        state = env.reset(seed=seed * 1000 + ep)
        if pred0.stateful:
            pred0.reset()
        ret = 0.0
        done = False
        steps = 0
        while not done:
            pi0 = pred0.policy(state)
            a0 = int(env.rng.choice(NUM_ACTIONS, p=pi0))
            if pred0.stateful:
                pred0.observe(state, a0)
            state, r, term, trunc, _ = env.step(a0)
            ret += r
            steps += 1
            done = term or trunc
        returns.append(ret)
        if term:
            captures += 1
            cap_steps.append(steps)
    return {
        "type": type_name,
        "capture_rate": captures / float(n_episodes),
        "mean_return": float(np.mean(returns)),
        "mean_cap_steps": float(np.mean(cap_steps)) if cap_steps else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--world_size", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ws = (args.world_size, args.world_size)
    for t in ("H7", "H9"):
        wr, c_in, total, frac = waiting_zone_fraction(ws, t)
        print(f"[WaitZone] {t} world={ws} wait_radius={wr} cells={c_in}/{total} ({frac:.1%})")
        assert frac < 0.5, f"Waiting zone for {t} covers {frac:.1%} of grid"

    stats = {}
    for t in ("GR", "TA", "H7", "H9", "EG", "LZ"):
        st = eval_homogeneous_team(t, n_episodes=args.episodes, world_size=ws, max_steps=args.max_steps, seed=args.seed)
        stats[t] = st
        print(
            f"[Team 4x{t}] cap_rate={st['capture_rate']:.3f}  "
            f"mean_ret={st['mean_return']:+.4f}  cap_steps={st['mean_cap_steps']:.1f}"
        )

    gr_cap = stats["GR"]["capture_rate"]
    for t in ("H7", "H9"):
        ratio = stats[t]["capture_rate"] / max(gr_cap, 1e-8)
        print(f"[Check] {t} / GR capture ratio = {ratio:.3f} (req >= 0.500)")
        assert stats[t]["capture_rate"] >= 0.5 * gr_cap, (
            f"{t} capture rate {stats[t]['capture_rate']:.3f} < 0.5 * GR ({0.5 * gr_cap:.3f})"
        )
    print("PASS: H7 and H9 pre-flight checks succeeded.")


if __name__ == "__main__":
    main()
