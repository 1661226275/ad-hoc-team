"""Job list for ODITS-style continuous MARL-pool training (configs/odits_m8.yaml, 4.5M steps).

Priority order:
  1. reference (CPU) across seeds
  2. dual_latent across seeds (immediately occupies GPUs 5-8)
  3. odits across seeds (immediately occupies GPU 9, then refills GPUs 5-9)
  4. plastic_policy across seeds
  5. recbayes across seeds
"""
import argparse
import json

CONFIG = "configs/odits_m8.yaml"
EXPERIMENT = "odits_m"

GROUPS = [
    ("reference", "reference", 8, 0.1, False),
    ("dual_latent", "dual_latent", 8, 4.0, True),
    ("odits", "odits", 8, 2.5, True),
    ("plastic_policy", "plastic_policy", 6, 2.5, True),
    ("recbayes", "recbayes", 6, 2.5, True),
]


def build(root, seeds):
    jobs = []
    for name, method, workers, hours, gpu in GROUPS:
        for seed in seeds:
            jobs.append({
                "id": f"s{seed}:{EXPERIMENT}:{name}",
                "seed": seed,
                "name": name,
                "method": method,
                "experiment": EXPERIMENT,
                "config": CONFIG,
                "sets": [],
                "workers": workers,
                "hours": hours,
                "gpu_needed": gpu,
                "results": root,
            })
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_dl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    args = ap.parse_args()
    print(json.dumps(build(args.root, args.seeds), indent=1))
