"""Verify behavioral TV distances for the motivation shift pairs (Section 4.1).

Expected approximate TV distances on 8x8 torus:
  FXR vs FYR : ~0.21
  NGR vs NGL : ~0.30
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import make_teammate


def mean_tv_distance(type_a, type_b, n_states=5000, world_size=(8, 8), seed=0):
    rng = np.random.default_rng(seed)
    w, h = world_size
    n_cells = w * h
    tms_a = [make_teammate(type_a, i + 1, world_size) for i in range(3)]
    tms_b = [make_teammate(type_b, i + 1, world_size) for i in range(3)]
    tvs = []
    for _ in range(int(n_states)):
        cells = rng.choice(n_cells, size=5, replace=False)
        pts = [(int(c % w), int(c // w)) for c in cells]
        st = PursuitState(tuple(pts[:4]), (pts[4],), world_size)
        for ta, tb in zip(tms_a, tms_b):
            pa = ta.policy(st)
            pb = tb.policy(st)
            tvs.append(0.5 * float(np.abs(pa - pb).sum()))
    return float(np.mean(tvs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-states", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = [
        ("FXR", "FYR", 0.21),
        ("NGR", "NGL", 0.30),
        ("FXR", "FXL", None),
        ("FXR", "TA", None),
    ]
    for a, b, ref in pairs:
        tv = mean_tv_distance(a, b, n_states=args.n_states, seed=args.seed)
        ref_str = f" (ref ~ {ref:.2f}, diff={tv - ref:+.3f})" if ref is not None else ""
        print(f"{a} vs {b}: mean TV = {tv:.4f}{ref_str}")


if __name__ == "__main__":
    main()
