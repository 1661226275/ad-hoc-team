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


V7_CONFIG = "configs/v7_final.yaml"
V7_FG2_SPLITS = ["fg2_FXR_FXL", "fg2_FXL_FXU", "fg2_TA_FXR", "fg2_FXU_TA"]
V7_FG2_NEW_SPLITS = ["fg2_FXL_FXU", "fg2_TA_FXR", "fg2_FXU_TA"]
V7_FG3_SPLITS = ["fg3_TA_FXR_FXL", "fg3_TA_FXR_FXU", "fg3_TA_FXL_FXU", "fg3_FXR_FXL_FXU"]
V7_HC_SPLITS = V7_FG2_SPLITS + V7_FG3_SPLITS
V7_RL2_SPLITS = ["rl2_s1_v7", "rl2_s2_v7", "rl2_s3_v7", "rl2_s4_v7"]
V7_RL4_SPLITS = ["rl4_s1_v7", "rl4_s2_v7", "rl4_s3_v7", "rl4_s4_v7"]
V7_RL4_NEW_SPLITS = ["rl4_s2_v7", "rl4_s3_v7", "rl4_s4_v7"]
V7_RL6_SPLITS = ["rl6_s1_v7", "rl6_s2_v7", "rl6_s3_v7", "rl6_s4_v7"]
V7_RL_ALL_SPLITS = V7_RL2_SPLITS + V7_RL4_SPLITS + V7_RL6_SPLITS
V7_CROSS_SPLITS = ["fg4_to_rl"]
V7_ALL_8_SPLITS = V7_RL4_SPLITS + V7_FG2_SPLITS
V7_NEW_6_SPLITS = V7_RL4_NEW_SPLITS + V7_FG2_NEW_SPLITS

V7_OPT_A_EXTRA = [
    "dual_latent.dg_d4_equiv=true",
    "dual_latent.max_entropy_mult=1.25",
]
V7_OPT_B_EXTRA = [
    "dual_latent.max_entropy_mult=1.15",
    "dual_latent.max_imagined=6",
    "dual_latent.imagine_eps=0.15",
    "dual_latent.w_img_max=0.20",
    "dual_latent.img_batch_frac_max=0.15",
    "dual_latent.loc_ev_balanced_img=true",
    "dual_latent.post_img_max=0.30",
    "dual_latent.loglik_eps=0.05",
]
V7_N1_EXTRA = [
    "dual_latent.q_omega_nstep=1",
    "dual_latent.ql_nstep=1",
]
V7_N1_REALMATES_EXTRA = [
    "dual_latent.q_omega_nstep=1",
    "dual_latent.ql_nstep=1",
    "dual_latent.use_real_mates=true",
]
V7_FULLPROF_EXTRA = [
    "dual_latent.imagine_full_profile=true",
    "dual_latent.ref_sample_mode=recent_step_balanced",
    "dual_latent.ref_refresh_on_imagine=true",
    "dual_latent.svd_refit_on_add=true",
]


def _make_v7_job(root, method, split_id, name=None, seed=0, extra_sets=None, workers=6, hours=7.0):
    nm = name or method
    sets = [f"experiment={split_id}", f"split_id={split_id}", *(extra_sets or ())]
    return {
        "id": f"s{seed}:{split_id}:{nm}",
        "seed": int(seed),
        "name": nm,
        "method": method,
        "experiment": split_id,
        "config": V7_CONFIG,
        "sets": sets,
        "workers": int(workers),
        "hours": float(hours),
        "gpu_needed": True,
        "results": root,
    }


def build_v7_batch1_base(root="results_v7_final", frozen_lambda_dl=0.0):
    """24 no-regret Batch 1 base runs (seeds 0, 1 on the 6 new splits).

    Runs all 12 fast dl_ctx_enc jobs FIRST (~1.8h each), then the 12 dl_noimg jobs (~6.5h each).
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    jobs = []
    for sd in (0, 1):
        for sid in V7_NEW_6_SPLITS:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_ctx_enc", seed=sd,
                extra_sets=["dual_latent.context_only=true"], hours=1.8,
            ))
    for sd in (0, 1):
        for sid in V7_NEW_6_SPLITS:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg", seed=sd,
                extra_sets=base_dl + ["dual_latent.use_imagined=false"], hours=6.5,
            ))
    return jobs


def build_v7_batch1_a(root="results_v7_diag", frozen_lambda_dl=0.0, include_old_s0=False):
    """Batch 1 Group A runs (1-step only, NO use_real_mates, NO imagination) across all 8 splits x seeds (0, 1).

    Default (include_old_s0=False): skips ONLY s0:rl4_s1_v7:dl_noimg_n1 (already completed in
    results_v7_diag), keeping s0:fg2_FXR_FXL:dl_noimg_n1 -> 15 jobs (s0: 7, s1: 8).
    With include_old_s0=True -> 16 jobs.
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    grp_a_sets = base_dl + ["dual_latent.use_imagined=false"] + V7_N1_EXTRA
    jobs = []
    for sd in (0, 1):
        for sid in V7_ALL_8_SPLITS:
            if (not include_old_s0) and sd == 0 and sid == "rl4_s1_v7":
                continue
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg_n1", seed=sd,
                extra_sets=grp_a_sets, hours=5.8,
            ))
    return jobs


def build_v7_batch1_5_img(root="results_v7_diag", frozen_lambda_dl=0.0, use_n1=True):
    """Batch 1.5 targeted calibrated-imagination check (NO D4, NO use_real_mates).

    Target splits: (rl4_s1_v7, rl4_s2_v7, fg2_FXL_FXU, fg2_TA_FXR) x seeds (0, 1) = 8 jobs.
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    bb_extra = list(V7_N1_EXTRA) if use_n1 else []
    vname = "dl_img_cal_n1" if use_n1 else "dl_img_cal"
    hrs = 6.2 if use_n1 else 7.0
    splits = ("rl4_s1_v7", "rl4_s2_v7", "fg2_FXL_FXU", "fg2_TA_FXR")
    jobs = []
    for sd in (0, 1):
        for sid in splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name=vname, seed=sd,
                extra_sets=base_dl + bb_extra + V7_OPT_B_EXTRA, hours=hrs,
            ))
    return jobs


def build_v7_batch1_a_and_1_5(root="results_v7_diag", frozen_lambda_dl=0.0, include_old_s0=False):
    """Combined queue: 15 Group A jobs first, followed by 8 Group A + calibrated imagination jobs = 23 jobs."""
    return (
        build_v7_batch1_a(root, frozen_lambda_dl=frozen_lambda_dl, include_old_s0=include_old_s0)
        + build_v7_batch1_5_img(root, frozen_lambda_dl=frozen_lambda_dl, use_n1=True)
    )


def build_v7_batch2(root="results_v7_batch2", frozen_lambda_dl=0.0, use_n1=True, img_variant="cal"):
    """Batch 2 full ablation matrix (seeds 0, 1): Group A (1-step, NO use_real_mates) + calibrated imagination (NO D4).

    4 variants x 8 splits x 2 seeds = 64 runs (or 48 runs skipping old rl4_s1_v7 & fg2_FXR_FXL if 5-step + orig kept).
    Writes to `results_v7_batch2` by default to avoid colliding with old 5-step Stage 2 checkpoints in results_v7_final.
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    bb_extra = list(V7_N1_EXTRA) if use_n1 else []
    if img_variant == "orig":
        img_extra = []
    elif img_variant == "cal":
        img_extra = list(V7_OPT_B_EXTRA)
    else:
        raise ValueError(f"Unknown img_variant={img_variant!r}; expected 'orig' or 'cal' (D4 disabled)")

    changed = bool(use_n1) or (img_variant != "orig")
    target_splits = V7_ALL_8_SPLITS if changed else V7_NEW_6_SPLITS
    h_full = 6.2 if use_n1 else 7.0
    h_no_loc = 3.8 if use_n1 else 4.5
    h_beh = 5.5 if use_n1 else 6.5

    jobs = []
    for sd in (0, 1):
        for sid in target_splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dual_latent", seed=sd,
                extra_sets=base_dl + bb_extra + img_extra, hours=h_full,
            ))
        for sid in target_splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_img_beh_metric", seed=sd,
                extra_sets=base_dl + bb_extra + img_extra + ["dual_latent.imagine_metric=behavior"],
                hours=h_full,
            ))
        for sid in target_splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_beh_only", seed=sd,
                extra_sets=base_dl + bb_extra + [
                    "dual_latent.infer_mode=behavior_mean",
                    "dual_latent.use_imagined=false",
                    "dual_latent.ql_shaping_weight=0.0",
                ], hours=h_beh,
            ))
        for sid in target_splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_no_loc_ev", seed=sd,
                extra_sets=base_dl + bb_extra + img_extra + ["dual_latent.use_local_channel=false"],
                hours=h_no_loc,
            ))
    return jobs


def build_v7_stage1_merge(root="results_v7_final"):
    """Stage 1 merge pilot (seed-major): 4 seeds x 2 splits x 2 arms (lambda_dl in {0.0, 0.5}, kappa=0.0) = 16 runs."""
    jobs = []
    for sd in range(4):
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_nodl", seed=sd,
                extra_sets=["dual_latent.lambda_dl=0.0", "dual_latent.kappa=0.0"], hours=7.0,
            ))
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_withdl", seed=sd,
                extra_sets=["dual_latent.lambda_dl=0.5", "dual_latent.kappa=0.0"], hours=7.0,
            ))
    return jobs


def _lookup_kg(results_root, split_id, full_name, seed):
    import os
    p = os.path.join(results_root, split_id, "pursuit", full_name, f"seed{seed}", "diagnostics.jsonl")
    if not os.path.exists(p):
        return None
    last = None
    with open(p) as f:
        for line in f:
            if line.strip():
                last = json.loads(line)
    if last is None or "K_g" not in last:
        return None
    return int(last["K_g"])


def build_v7_stage2_fast_abl(root="results_v7_final", frozen_lambda_dl=0.0, match_kg_from=None, full_name="dual_latent"):
    """Stage 2 fast ablations (STRICTLY seed-major: 4 seeds x 16 jobs/seed = 64 runs).

    Each seed completes all 3 splits (rl4_s1_v7, fg3_TA_FXR_FXL, fg2_FXR_FXL) and all 7
    methods/variants in longest-first order before the next seed begins.
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    jobs = []
    for sd in range(4):
        # 1. dual_latent (full, frozen lambda_dl & kappa=0.0) on all 3 splits (7.0h)
        for sid in ("rl4_s1_v7", "fg3_TA_FXR_FXL", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dual_latent", seed=sd,
                                     extra_sets=base_dl, hours=7.0))
        # 2. dl_no_loc_ev (6.5h)
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_no_loc_ev", seed=sd,
                                     extra_sets=base_dl + ["dual_latent.use_local_channel=false"], hours=6.5))
        # 3. dl_img_beh_metric (6.5h)
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            img_beh_sets = base_dl + ["dual_latent.imagine_metric=behavior"]
            if match_kg_from:
                kg = _lookup_kg(match_kg_from, sid, full_name, sd)
                if kg is not None:
                    img_beh_sets.append(f"dual_latent.max_imagined={kg}")
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_img_beh_metric", seed=sd,
                                     extra_sets=img_beh_sets, hours=6.5))
        # 4. dl_noimg on all 3 splits (6.0h)
        for sid in ("rl4_s1_v7", "fg3_TA_FXR_FXL", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_noimg", seed=sd,
                                     extra_sets=base_dl + ["dual_latent.use_imagined=false"], hours=6.0))
        # 5. dl_beh_only (5.5h)
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_beh_only", seed=sd,
                                     extra_sets=base_dl + [
                                         "dual_latent.infer_mode=behavior_mean",
                                         "dual_latent.use_imagined=false",
                                         "dual_latent.ql_shaping_weight=0.0",
                                     ], hours=5.5))
        # 6. dl_ctx_enc (4.0h)
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_ctx_enc", seed=sd,
                                     extra_sets=["dual_latent.context_only=true"], hours=4.0))
        # 7. poam baseline on fg3 & fg2 (2.0h)
        for sid in ("fg3_TA_FXR_FXL", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "poam", sid, name="poam", seed=sd, hours=2.0))
    return jobs


def build_v7_stage2_diag(root="results_v7_diag", frozen_lambda_dl=0.0):
    """Targeted Stage 2 diagnostics (STRICTLY seed-major: 4 seeds x 9 jobs/seed = 36 runs).

    Per seed (longest first):
      - Option A (dl_img_d4): rl4_s1_v7, fg3_TA_FXR_FXL, fg2_FXR_FXL
      - Option B (dl_img_cal): rl4_s1_v7, fg3_TA_FXR_FXL, fg2_FXR_FXL
      - Group B (dl_noimg_n1_realmates): rl4_s1_v7, fg2_FXR_FXL
      - Group A (dl_noimg_n1): rl4_s1_v7
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    opt_a_sets = base_dl + V7_OPT_A_EXTRA
    opt_b_sets = base_dl + V7_OPT_B_EXTRA
    grp_b_sets = base_dl + ["dual_latent.use_imagined=false"] + V7_N1_REALMATES_EXTRA
    grp_a_sets = base_dl + [
        "dual_latent.use_imagined=false",
        "dual_latent.q_omega_nstep=1",
        "dual_latent.ql_nstep=1",
    ]
    jobs = []
    for sd in range(4):
        for sid in ("rl4_s1_v7", "fg3_TA_FXR_FXL", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_img_d4", seed=sd,
                                     extra_sets=opt_a_sets, hours=7.0))
        for sid in ("rl4_s1_v7", "fg3_TA_FXR_FXL", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_img_cal", seed=sd,
                                     extra_sets=opt_b_sets, hours=6.5))
        for sid in ("rl4_s1_v7", "fg2_FXR_FXL"):
            jobs.append(_make_v7_job(root, "dual_latent", sid, name="dl_noimg_n1_realmates", seed=sd,
                                     extra_sets=grp_b_sets, hours=4.5))
        jobs.append(_make_v7_job(root, "dual_latent", "rl4_s1_v7", name="dl_noimg_n1", seed=sd,
                                 extra_sets=grp_a_sets, hours=4.5))
    return jobs


def build_v7_stage2_fullprof(root="results_v7_fullprof", frozen_lambda_dl=0.0):
    """Stage 2 rerun with full-profile novelty screening + step-balanced recent S_ref (36 runs).

    Strictly seed-major across (rl4_s1_v7, fg3_TA_FXR_FXL, fg2_FXR_FXL):
      - dl_fullprof     : full-profile + balanced S_ref + ref refresh + SVD refit on add (7.0h)
      - dl_fullprof_cal : same + calibrated imagination V7_OPT_B_EXTRA (6.5h)
      - dl_noimg_balref : no imagination + step-balanced recent S_ref (6.0h)
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    splits = ("rl4_s1_v7", "fg3_TA_FXR_FXL", "fg2_FXR_FXL")
    jobs = []
    for sd in range(4):
        for sid in splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_fullprof", seed=sd,
                extra_sets=base_dl + V7_FULLPROF_EXTRA, hours=7.0,
            ))
        for sid in splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_fullprof_cal", seed=sd,
                extra_sets=base_dl + V7_FULLPROF_EXTRA + V7_OPT_B_EXTRA, hours=6.5,
            ))
        for sid in splits:
            jobs.append(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg_balref", seed=sd,
                extra_sets=base_dl + [
                    "dual_latent.use_imagined=false",
                    "dual_latent.ref_sample_mode=recent_step_balanced",
                ], hours=6.0,
            ))
    return jobs


def _attach_phase(job, phase, allowed_gpus):
    job["phase"] = phase
    job["allowed_gpus"] = list(allowed_gpus)
    return job


def build_v7_formal_primary(root="results_v7_final", frozen_lambda_dl=0.0):
    """Formal v7 split-domain experiment matrix (844 jobs total: 70 reusable + 774 new).

    Strict order:
      seed (0..3) -> split (HC fg2/fg3 -> RL rl2/rl4/rl6 -> Cross fg4_to_rl)
                  -> phase1 -> phase4 -> phase3a -> phase3b -> phase2 (ablations).

    GPU policy:
      - Seed 0 phase1/phase4/phase3a: allowed_gpus = [4, 5, 6, 7, 8, 9]
      - Everything else (Seed 0 phase3b/phase2 & Seeds 1..3): allowed_gpus = [6, 7, 8, 9]
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    beh_only_sets = base_dl + [
        "dual_latent.infer_mode=behavior_mean",
        "dual_latent.use_imagined=false",
        "dual_latent.ql_shaping_weight=0.0",
    ]
    noimg_sets = base_dl + ["dual_latent.use_imagined=false"]
    noimg_n1_sets = base_dl + ["dual_latent.use_imagined=false"] + V7_N1_EXTRA
    ctx_sets = ["dual_latent.context_only=true"]
    cal_n1_sets = base_dl + V7_N1_EXTRA + V7_OPT_B_EXTRA

    jobs = []
    for sd in range(4):
        g_fast = [4, 5, 6, 7, 8, 9] if sd == 0 else [6, 7, 8, 9]
        g_rest = [6, 7, 8, 9]

        # 1. Hand-coded splits (fg2 + fg3)
        for sid in V7_HC_SPLITS:
            # Phase 1: Main algorithm (dl_noimg 5-step)
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg", seed=sd, extra_sets=noimg_sets, hours=6.5,
            ), "phase1", g_fast))
            # Phase 4: New baselines (recbayes, gamma, talents)
            jobs.append(_attach_phase(_make_v7_job(
                root, "recbayes", sid, name="recbayes", seed=sd, hours=2.0,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "gamma", sid, name="gamma", seed=sd, hours=2.0,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "talents", sid, name="talents", seed=sd, hours=2.2,
            ), "phase4", g_fast))
            # Phase 3A: Fast baselines (poam, odits)
            jobs.append(_attach_phase(_make_v7_job(
                root, "poam", sid, name="poam", seed=sd, hours=1.8,
            ), "phase3a", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "odits", sid, name="odits", seed=sd, hours=2.0,
            ), "phase3a", g_fast))
            # Phase 3B: Slow baseline (plastic_policy)
            jobs.append(_attach_phase(_make_v7_job(
                root, "plastic_policy", sid, name="plastic_policy", seed=sd, hours=7.0,
            ), "phase3b", g_rest))
            # Phase 2: Ablations (dl_noimg_n1, dl_ctx_enc, dl_beh_only)
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg_n1", seed=sd, extra_sets=noimg_n1_sets, hours=5.8,
            ), "phase2", g_rest))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_ctx_enc", seed=sd, extra_sets=ctx_sets, hours=1.8,
            ), "phase2", g_rest))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_beh_only", seed=sd, extra_sets=beh_only_sets, hours=6.4,
            ), "phase2", g_rest))

        # 2. RL splits (rl2_v7 + rl4_v7 + rl6_v7)
        for sid in V7_RL_ALL_SPLITS:
            # Phase 1: Main algorithm (dl_ctx_enc)
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_ctx_enc", seed=sd, extra_sets=ctx_sets, hours=1.9,
            ), "phase1", g_fast))
            # Phase 4: New baselines (recbayes, gamma, talents)
            jobs.append(_attach_phase(_make_v7_job(
                root, "recbayes", sid, name="recbayes", seed=sd, hours=2.2,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "gamma", sid, name="gamma", seed=sd, hours=2.2,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "talents", sid, name="talents", seed=sd, hours=2.5,
            ), "phase4", g_fast))
            # Phase 3A: Fast baselines (poam, odits)
            jobs.append(_attach_phase(_make_v7_job(
                root, "poam", sid, name="poam", seed=sd, hours=1.9,
            ), "phase3a", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "odits", sid, name="odits", seed=sd, hours=2.0,
            ), "phase3a", g_fast))
            # Phase 3B: Slow baseline (plastic_policy)
            jobs.append(_attach_phase(_make_v7_job(
                root, "plastic_policy", sid, name="plastic_policy", seed=sd, hours=7.1,
            ), "phase3b", g_rest))
            # Phase 2: Ablations (dual_latent 5-step, dl_noimg 5-step, dl_beh_only)
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dual_latent", seed=sd, extra_sets=base_dl, hours=7.2,
            ), "phase2", g_rest))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg", seed=sd, extra_sets=noimg_sets, hours=6.6,
            ), "phase2", g_rest))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_beh_only", seed=sd, extra_sets=beh_only_sets, hours=6.8,
            ), "phase2", g_rest))

        # 3. Cross-domain split (fg4_to_rl)
        for sid in V7_CROSS_SPLITS:
            # Phase 1: All 5 variants
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_ctx_enc", seed=sd, extra_sets=ctx_sets, hours=1.9,
            ), "phase1", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_noimg", seed=sd, extra_sets=noimg_sets, hours=6.5,
            ), "phase1", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dual_latent", seed=sd, extra_sets=base_dl, hours=7.2,
            ), "phase1", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_img_cal_n1", seed=sd, extra_sets=cal_n1_sets, hours=6.2,
            ), "phase1", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", sid, name="dl_beh_only", seed=sd, extra_sets=beh_only_sets, hours=6.6,
            ), "phase1", g_fast))
            # Phase 4: New baselines (recbayes, gamma, talents)
            jobs.append(_attach_phase(_make_v7_job(
                root, "recbayes", sid, name="recbayes", seed=sd, hours=2.2,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "gamma", sid, name="gamma", seed=sd, hours=2.2,
            ), "phase4", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "talents", sid, name="talents", seed=sd, hours=2.5,
            ), "phase4", g_fast))
            # Phase 3A: Fast baselines (poam, odits)
            jobs.append(_attach_phase(_make_v7_job(
                root, "poam", sid, name="poam", seed=sd, hours=1.9,
            ), "phase3a", g_fast))
            jobs.append(_attach_phase(_make_v7_job(
                root, "odits", sid, name="odits", seed=sd, hours=2.0,
            ), "phase3a", g_fast))
            # Phase 3B: Slow baseline (plastic_policy)
            jobs.append(_attach_phase(_make_v7_job(
                root, "plastic_policy", sid, name="plastic_policy", seed=sd, hours=7.1,
            ), "phase3b", g_rest))
    return jobs


def build_v7_formal_sensitivity(root="results_v7_final", frozen_lambda_dl=0.0):
    """Parameter sensitivity (44 new runs; launch ONLY after v7_formal_primary finishes).

    - HC fg2_FXR_FXL (dl_noimg 5-step): LR in {3e-4, 5e-4, 2e-3} (1e-3 reused) + nstep in {2, 3} (1, 5 reused)
    - RL rl4_s1_v7 (dl_ctx_enc):       LR in {3e-4, 5e-4, 2e-3} (1e-3 reused) + nstep in {2, 3, 5} (1 reused)
    """
    base_dl = [f"dual_latent.lambda_dl={frozen_lambda_dl}", "dual_latent.kappa=0.0"]
    noimg_sets = base_dl + ["dual_latent.use_imagined=false"]
    ctx_sets = ["dual_latent.context_only=true"]
    g_rest = [6, 7, 8, 9]
    jobs = []
    for sd in range(4):
        # HC side: fg2_FXR_FXL dl_noimg
        for lr, tag in (("0.0003", "3e4"), ("0.0005", "5e4"), ("0.002", "2e3")):
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", "fg2_FXR_FXL", name=f"dl_noimg_lr_{tag}", seed=sd,
                extra_sets=noimg_sets + [f"dual_latent.q_omega_lr={lr}", f"dual_latent.ql_lr={lr}"],
                hours=6.5,
            ), "sensitivity", g_rest))
        for n in (2, 3):
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", "fg2_FXR_FXL", name=f"dl_noimg_n{n}", seed=sd,
                extra_sets=noimg_sets + [f"dual_latent.q_omega_nstep={n}", f"dual_latent.ql_nstep={n}"],
                hours=6.2,
            ), "sensitivity", g_rest))
        # RL side: rl4_s1_v7 dl_ctx_enc
        for lr, tag in (("0.0003", "3e4"), ("0.0005", "5e4"), ("0.002", "2e3")):
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", "rl4_s1_v7", name=f"dl_ctx_enc_lr_{tag}", seed=sd,
                extra_sets=ctx_sets + [f"dual_latent.q_omega_lr={lr}", f"dual_latent.ql_lr={lr}"],
                hours=1.9,
            ), "sensitivity", g_rest))
        for n in (2, 3, 5):
            jobs.append(_attach_phase(_make_v7_job(
                root, "dual_latent", "rl4_s1_v7", name=f"dl_ctx_enc_n{n}", seed=sd,
                extra_sets=ctx_sets + [f"dual_latent.ctx_nstep={n}"],
                hours=2.4,
            ), "sensitivity", g_rest))
    return jobs


def build(stage="main_batch1", root="results_v6_final", frozen_lambda_dl=0.0, match_kg_from=None, full_name="dual_latent",
          include_old_s0=False, use_n1=True, img_variant="cal"):
    builders = {
        "main_batch1": build_main_batch1,
        "main_batch2": build_main_batch2,
        "ablations": build_ablations,
        "sensitivity": build_sensitivity,
        "ablsens": lambda r: build_ablations(r) + build_sensitivity(r),
        "rl_hom8": build_rl_hom8,
        "rl_supp": build_rl_supp,
        "abl_new": build_abl_new,
        "v7_stage1_merge": build_v7_stage1_merge,
        "v7_stage2_fast_abl": lambda r: build_v7_stage2_fast_abl(
            r, frozen_lambda_dl=frozen_lambda_dl, match_kg_from=match_kg_from, full_name=full_name,
        ),
        "v7_stage2_diag": lambda r: build_v7_stage2_diag(
            r, frozen_lambda_dl=frozen_lambda_dl,
        ),
        "v7_stage2_fullprof": lambda r: build_v7_stage2_fullprof(
            r, frozen_lambda_dl=frozen_lambda_dl,
        ),
        "v7_batch1_base": lambda r: build_v7_batch1_base(
            r, frozen_lambda_dl=frozen_lambda_dl,
        ),
        "v7_batch1_a": lambda r: build_v7_batch1_a(
            r, frozen_lambda_dl=frozen_lambda_dl, include_old_s0=include_old_s0,
        ),
        "v7_batch1_5_img": lambda r: build_v7_batch1_5_img(
            r, frozen_lambda_dl=frozen_lambda_dl, use_n1=use_n1,
        ),
        "v7_batch1_a_and_1_5": lambda r: build_v7_batch1_a_and_1_5(
            r, frozen_lambda_dl=frozen_lambda_dl, include_old_s0=include_old_s0,
        ),
        "v7_batch2": lambda r: build_v7_batch2(
            r, frozen_lambda_dl=frozen_lambda_dl,
            use_n1=use_n1, img_variant=img_variant,
        ),
        "v7_formal_primary": lambda r: build_v7_formal_primary(
            r, frozen_lambda_dl=frozen_lambda_dl,
        ),
        "v7_formal_sensitivity": lambda r: build_v7_formal_sensitivity(
            r, frozen_lambda_dl=frozen_lambda_dl,
        ),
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
    for j in jobs:
        if any(s.startswith("split_id=") for s in j.get("sets", [])):
            assert f"experiment={j['experiment']}" in j["sets"], (
                f"Job {j['id']} missing experiment={j['experiment']} in sets!"
            )
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main_batch1",
                    choices=["main_batch1", "main_batch2", "ablations", "sensitivity",
                             "ablsens", "rl_hom8", "rl_supp", "abl_new",
                             "v7_stage1_merge", "v7_stage2_fast_abl", "v7_stage2_diag",
                             "v7_stage2_fullprof",
                             "v7_batch1_base", "v7_batch1_a", "v7_batch1_5_img",
                             "v7_batch1_a_and_1_5", "v7_batch2",
                             "v7_formal_primary", "v7_formal_sensitivity", "all"])
    ap.add_argument("--root", default="results_v6_final")
    ap.add_argument("--frozen-lambda-dl", type=float, default=0.0)
    ap.add_argument("--match-kg-from", default=None)
    ap.add_argument("--full-name", default="dl_nodl")
    ap.add_argument("--include-old-s0", action="store_true")
    ap.add_argument("--five-step", action="store_true", help="Use 5-step instead of Group A 1-step")
    ap.add_argument("--img-variant", choices=["orig", "cal"], default="cal")
    args = ap.parse_args()
    print(json.dumps(build(
        args.stage, args.root, args.frozen_lambda_dl, args.match_kg_from, args.full_name,
        include_old_s0=args.include_old_s0,
        use_n1=(not args.five_step),
        img_variant=args.img_variant,
    ), indent=1))
