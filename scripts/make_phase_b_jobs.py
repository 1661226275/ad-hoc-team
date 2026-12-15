"""Generate the 10-job Phase B queue (§4.4 POAM vs ODITS on rl4_s0 + §4.5 1.5M hc2 smoke tests)."""
import argparse
import json

CONFIG = "configs/v6_final.yaml"


def build(root="results_phase_b"):
    jobs = []

    # 1. §4.4 POAM vs ODITS acceptance on rl4_s0 (4 jobs, 3M steps)
    for method in ("poam", "odits"):
        for seed in (0, 1):
            jobs.append({
                "id": f"s{seed}:rl4_s0:{method}",
                "seed": seed,
                "name": method,
                "method": method,
                "experiment": "rl4_s0",
                "config": CONFIG,
                "sets": [
                    "experiment=rl4_s0",
                    "split_id=rl4_s0",
                ],
                "workers": 6,
                "hours": 4.0,
                "gpu_needed": True,
                "results": root,
            })

    # 2. §4.5 hc2 / stochastic-teammate 1.5M smoke tests (6 jobs, DualLatent)
    smoke_splits = (
        "hc2_TA_GP",
        "hc2_GR_PD",
        "hc2_PD_GP",
        "hc2_TA_GR",
        "pilot_hc_a",
        "pilot_hc_b",
    )
    for split_id in smoke_splits:
        jobs.append({
            "id": f"s0:{split_id}:dl_smoke",
            "seed": 0,
            "name": "dl_smoke",
            "method": "dual_latent",
            "experiment": split_id,
            "config": CONFIG,
            "sets": [
                f"experiment={split_id}",
                f"split_id={split_id}",
                "total_steps=1500000",
                "n_eval=16",
                "n_eval_final=16",
                "n_eval_final_ckpts=0",
                "dual_latent.save_model=false",
            ],
            "workers": 6,
            "hours": 3.5,
            "gpu_needed": True,
            "results": root,
        })

    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)) == 10
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_phase_b")
    args = ap.parse_args()
    print(json.dumps(build(args.root), indent=1))
