"""Generate the 10-job pilot queue for Step 2 (6 RL + 4 dev hand-coded, 3M steps each)."""
import argparse
import json

CONFIG = "configs/v6_pilot.yaml"


def build(root="results_pilot_v6"):
    jobs = []
    # 1. RL side: 4-team dev split (pilot_rl4), 2 seeds x 3 variants = 6 jobs
    rl_variants = [
        ("img_fixed", ["dual_latent.use_imagined=true", "dual_latent.inf_shortcut_fix=true"]),
        ("noimg", ["dual_latent.use_imagined=false"]),
        ("img_unfixed", ["dual_latent.use_imagined=true", "dual_latent.inf_shortcut_fix=false"]),
    ]
    for seed in (0, 1):
        for name, extra_sets in rl_variants:
            jobs.append({
                "id": f"s{seed}:pilot_rl4:{name}",
                "seed": seed,
                "name": name,
                "method": "dual_latent",
                "experiment": "pilot_rl4",
                "config": CONFIG,
                "sets": [
                    "experiment=pilot_rl4",
                    "split_id=pilot_rl4",
                    *extra_sets,
                ],
                "workers": 8,
                "hours": 7.0,
                "gpu_needed": True,
                "results": root,
            })

    # 2. Hand-coded side: 2 complementary dev splits x 2 variants = 4 jobs
    hc_variants = [
        ("img_fixed", ["dual_latent.use_imagined=true", "dual_latent.inf_shortcut_fix=true"]),
        ("noimg", ["dual_latent.use_imagined=false"]),
    ]
    for split_id in ("pilot_hc_a", "pilot_hc_b"):
        for name, extra_sets in hc_variants:
            jobs.append({
                "id": f"s0:{split_id}:{name}",
                "seed": 0,
                "name": name,
                "method": "dual_latent",
                "experiment": split_id,
                "config": CONFIG,
                "sets": [
                    f"experiment={split_id}",
                    f"split_id={split_id}",
                    *extra_sets,
                ],
                "workers": 8,
                "hours": 7.0,
                "gpu_needed": True,
                "results": root,
            })

    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)) == 10
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_pilot_v6")
    args = ap.parse_args()
    print(json.dumps(build(args.root), indent=1))
