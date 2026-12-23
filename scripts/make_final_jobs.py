"""Generate §6 formal experiment job queues under configs/v6_final.yaml.

Stages:
  main_batch1 : dual_latent (22) + poam (22) = 44 runs  [completed]
  main_batch2 : odits (22) + plastic_policy (22) = 44 runs
  ablations   : no_imagine (18) + no_dl (14) = 32 runs
  sensitivity : gamma (12) + img_batch_frac_max (12) = 24 runs
  ablsens     : ablations + sensitivity = 56 runs
  rl_hom8     : (8 rl2_hom8 + 4 rl4_hom8 + 4 rl6_hom8) x 4 methods = 64 runs
  rl_supp     : (2 rl2_hom8 + 2 rl4_hom8 + 2 rl6_hom8 + 4 seeds rl8_hom8) x 4 methods = 40 runs
  all         : all 248 training runs
"""
import argparse
import json

CONFIG = "configs/v6_final.yaml"

HC1_SPLITS = ["hc1_TA", "hc1_GR", "hc1_PD", "hc1_GP"]
HC2_SPLITS = ["hc2_TA_GR", "hc2_TA_PD", "hc2_TA_GP", "hc2_GR_PD", "hc2_GR_GP", "hc2_PD_GP"]
RL4_SPLITS = ["rl4_s0", "rl4_s1", "rl4_s2", "rl4_s3"]
RL6_SPLITS = ["rl6_s0", "rl6_s1", "rl6_s2", "rl6_s3"]
HC4_RL_SPLITS = ["hc4_to_rl_s0", "hc4_to_rl_s1", "hc4_to_rl_s2", "hc4_to_rl_s3"]
RL2_HOM8_SPLITS = [f"rl2_hom8_s{i}" for i in range(8)]
RL4_HOM8_SPLITS = [f"rl4_hom8_s{i}" for i in range(4)]
RL6_HOM8_SPLITS = [f"rl6_hom8_s{i}" for i in range(4)]
RL_HOM8_SPLITS_ORDERED = RL6_HOM8_SPLITS + RL4_HOM8_SPLITS + RL2_HOM8_SPLITS

# Longest-first order avoids GPU tail stragglers when running with --per-gpu 2.
MAIN_SPLITS_ORDERED = RL6_SPLITS + RL4_SPLITS + HC4_RL_SPLITS + HC2_SPLITS + HC1_SPLITS


def _make_job(root, method, split_id, name=None, seed=0, extra_sets=None, workers=6, hours=6.0):
    nm = name or method
    sets = [f"experiment={split_id}", f"split_id={split_id}", *(extra_sets or ())]
    return {
        "id": f"s{seed}:{split_id}:{nm}",
        "seed": int(seed),
        "name": nm,
        "method": method,
        "experiment": split_id,
        "config": CONFIG,
        "sets": sets,
        "workers": int(workers),
        "hours": float(hours),
        "gpu_needed": True,
        "results": root,
    }


def build_main_batch1(root="results_v6_final"):
    jobs = [_make_job(root, "dual_latent", s, hours=7.0) for s in MAIN_SPLITS_ORDERED]
    jobs += [_make_job(root, "poam", s, hours=2.0) for s in MAIN_SPLITS_ORDERED]
    return jobs


def build_main_batch2(root="results_v6_final"):
    jobs = [_make_job(root, "odits", s, hours=2.0) for s in MAIN_SPLITS_ORDERED]
    jobs += [_make_job(root, "plastic_policy", s, hours=1.5) for s in MAIN_SPLITS_ORDERED]
    return jobs


def build_ablations(root="results_v6_final"):
    jobs = []
    # No imagination: hc2 (6) + rl (8) + hc->rl (4) = 18 runs
    for s in RL6_SPLITS + RL4_SPLITS + HC4_RL_SPLITS + HC2_SPLITS:
        jobs.append(_make_job(
            root, "dual_latent", s, name="dl_noimg",
            extra_sets=["dual_latent.use_imagined=false"], hours=6.0,
        ))
    # No D_L (and triggered particle refinement): rl (8) + hc2 (6) = 14 runs
    for s in RL6_SPLITS + RL4_SPLITS + HC2_SPLITS:
        jobs.append(_make_job(
            root, "dual_latent", s, name="dl_nodl",
            extra_sets=["dual_latent.lambda_dl=0.0", "dual_latent.kappa=0.0"], hours=6.5,
        ))
    return jobs


def build_sensitivity(root="results_v6_final"):
    jobs = []
    # gamma in {0.90, 0.93, 0.97, 0.99} on 3 rl4 splits = 12 runs (0.95 reused from main)
    for g in (0.90, 0.93, 0.97, 0.99):
        tag = f"{g:.2f}".replace(".", "p")
        for s in RL4_SPLITS[:3]:
            jobs.append(_make_job(
                root, "dual_latent", s, name=f"dl_gamma_{tag}",
                extra_sets=[f"dual_latent.gamma={g}"], hours=7.0,
            ))
    # img_batch_frac_max in {0, 0.1, 0.4, 0.55} on 3 hc2 splits = 12 runs (0.25 reused from main)
    for frac, tag in ((0.0, "0"), (0.1, "0p1"), (0.4, "0p4"), (0.55, "0p55")):
        for s in ("hc2_TA_GR", "hc2_TA_PD", "hc2_GR_PD"):
            jobs.append(_make_job(
                root, "dual_latent", s, name=f"dl_imgfrac_{tag}",
                extra_sets=[f"dual_latent.img_batch_frac_max={frac}"], hours=6.5,
            ))
    return jobs


def build_rl_hom8(root="results_v6_final"):
    jobs = []
    # Slowest methods first (dual_latent ~6.8h, plastic_policy ~7.0h) then fast methods (odits/poam ~1.8h)
    for method, hours in (("dual_latent", 6.8), ("plastic_policy", 7.0), ("odits", 2.0), ("poam", 1.9)):
        for s in RL_HOM8_SPLITS_ORDERED:
            jobs.append(_make_job(root, method, s, hours=hours))
    return jobs


def build_rl_supp(root="results_v6_final"):
    jobs = []
    targets = (
        [("rl8_hom8", s) for s in range(4)]
        + [("rl6_hom8_s4", 0), ("rl6_hom8_s5", 0)]
        + [("rl4_hom8_s4", 0), ("rl4_hom8_s5", 0)]
        + [("rl2_hom8_s8", 0), ("rl2_hom8_s9", 0)]
    )
    # Slowest methods first (dual_latent ~6.8h, plastic_policy ~7.0h) -> 20 concurrent on GPUs 0-9, then odits/poam
    for method, hours in (("dual_latent", 6.8), ("plastic_policy", 7.0), ("odits", 2.0), ("poam", 1.9)):
        for sid, sd in targets:
            jobs.append(_make_job(root, method, sid, seed=sd, workers=4, hours=hours))
    return jobs


def build_abl_new(root="results_v6_final"):
    jobs = []
    # Ablation 2: behavior-space-only generalization (infer_mode=behavior_mean, imagine_metric=behavior)
    # Ablation 3 (Route A): obs+beh generalization (dl_obs_weight=1.0, dual_beta=0.5)
    for s in ("rl4_s0", "hc2_TA_PD"):
        jobs.append(_make_job(
            root, "dual_latent", s, name="dl_beh_only", workers=6, hours=6.5,
            extra_sets=[
                "dual_latent.infer_mode=behavior_mean",
                "dual_latent.imagine_metric=behavior",
            ],
        ))
        jobs.append(_make_job(
            root, "dual_latent", s, name="dl_obs_beh", workers=6, hours=6.5,
            extra_sets=[
                "dual_latent.infer_mode=behavior_mean",
                "dual_latent.imagine_metric=behavior",
                "dual_latent.dl_obs_weight=1.0",
                "dual_latent.dual_beta=0.5",
            ],
        ))
    return jobs


def build(stage="main_batch1", root="results_v6_final"):
    builders = {
        "main_batch1": build_main_batch1,
        "main_batch2": build_main_batch2,
        "ablations": build_ablations,
        "sensitivity": build_sensitivity,
        "ablsens": lambda r: build_ablations(r) + build_sensitivity(r),
        "rl_hom8": build_rl_hom8,
        "rl_supp": build_rl_supp,
        "abl_new": build_abl_new,
    }
    if stage == "all":
        jobs = (
            build_main_batch1(root)
            + build_main_batch2(root)
            + build_ablations(root)
            + build_sensitivity(root)
            + build_rl_hom8(root)
            + build_rl_supp(root)
            + build_abl_new(root)
        )
    else:
        jobs = builders[stage](root)
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "Duplicate job IDs detected"
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main_batch1",
                    choices=["main_batch1", "main_batch2", "ablations", "sensitivity",
                             "ablsens", "rl_hom8", "rl_supp", "abl_new", "all"])
    ap.add_argument("--root", default="results_v6_final")
    args = ap.parse_args()
    print(json.dumps(build(args.stage, args.root), indent=1))
