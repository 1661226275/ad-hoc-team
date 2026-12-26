# ad-hoc-team
毕设第一个研究点代码

## Behavior-Response Dual Latent Space (`dual_latent`)

Experimental codebase for **Behavior–Response Dual Latent Space (`dual_latent`)** under partial observability in Ad Hoc Teamwork, along with the continuous training/evaluation protocol (`core/runner.py`) and comparison baselines (`odits`, `poam`, `gamma`, `talents`, `teamster`, `plastic_policy`, `recbayes`).

### Repository Layout

- `algos/dual_latent/`: Core `DualLatentAgent` implementation
  - `env_ensemble.py`: Joint-action environment ensemble (`PursuitEnsembleModel`)
  - `behavior_space.py`: Global/local behavior decoders (`BehaviorSpace`, `GlobalBehaviorDecoder`, `DualLatentTeamSim`)
  - `response_space.py`: Privileged response critic, value network, stage-frozen SVD basis, and projector (`ResponseCritic`, `GlobalValueNet`, `ResponseSpace`, `ResponseProjector`)
  - `inference.py`: Amortized likelihood-ratio network and posterior weighting/expectation (`LikelihoodRatioNet`, `posterior_expectation`)
  - `control.py`: Local Q-network with lookahead targets and posterior Q-averaging (`QLocal`, `SharedLocalQNet`, `DualLatentEvalActor`)
  - `context_enc.py`: Module 1 context-encoding ablation (`ContextEncoder`)
  - `d4_symmetry.py`: Exact D4 dihedral symmetry group operations for square Pursuit torus
  - `agent.py`: `DualLatentAgent` training and evaluation orchestration
- `algos/ours/`: Shared utilities reused by `dual_latent` (`local_channel.py`, `local_channel_rec.py`, `nets.py`, `nets_z.py`, `planner.py`, `planner_rec.py`, `recurrent_models.py`)
- `algos/common/`: Shared domain abstraction, fast simulators, and model helpers
- `algos/odits/`, `algos/poam/`, `algos/gamma/`, `algos/talents/`, `algos/gen_teammates/`, `algos/teamster/`, `algos/plastic_policy_local/`, `algos/recbayes/`, `algos/interleave.py`: Comparison baselines (and shared generative-teammate components in `algos/gen_teammates/`)
- `core/`: Continuous training loop (`runner.py`), protocol (`protocol.py`), parallel evaluation (`evaluator.py`), reference line (`reference.py`), and result writer (`results.py`)
- `env/`: Environment registry and domains (`pursuit/`, `lbf/`, `cmu/`)
- `configs/`: `dual_latent.yaml`, `v6_pilot.yaml`, `v6_final.yaml`, `v7_final.yaml`, `experiment_splits.json`, `odits_h8.yaml` (hand-coded teammates), `odits_m8.yaml` / `odits_m8_fast.yaml` (MARL teammate pool), and base Pursuit configs
- `scripts/`: `run.py` (single run), `diag_dual_latent.py` (offline & real-model trajectory diagnostics), `diag_response_diff.py`, `eval_v7_dev_backfill.py`, `motivation_shift_check.py`, `pilot_check_baselines.py`, `check_h7_h9.py`, `make_dl_jobs.py`, `make_pilot_jobs.py`, `make_phase_b_jobs.py`, `make_final_jobs.py`, & `queue_full.py` (batch job scheduling)
- `tests/`: Unit and end-to-end tests (`tests/test_dual_latent.py`, `tests/test_poam.py`, `tests/test_v6_pilot.py`, `tests/test_context_enc.py`, `tests/test_fixed_gap.py`, `tests/test_full_profile_ref.py`, `tests/test_new_baselines.py`, `tests/test_v7_diag_mods.py`)

### Quick Start

1. Run tests:
```bash
python -m pytest tests/ -q
```

2. Run on Pursuit (hand-coded teammates, `odits_h8`):
```bash
python -m scripts.run --method dual_latent --config configs/odits_h8.yaml --seed 0 --device cuda:0
```

3. Run on Pursuit with MARL teammate pool (`odits_m8`):
`odits_m8.yaml` expects external MARL teammate checkpoints and split metadata (not included in this repository). Provide them via environment variables or place them under `results_zs/`:
```bash
export AHT_MARL_POOL=/path/to/marl_runs
export AHT_MARL_SPLIT=/path/to/marl_pool/screen.json
python -m scripts.run --method dual_latent --config configs/odits_m8.yaml --seed 0 --device cuda:0
```

4. Offline checkpoint diagnostics:
```bash
python -m scripts.diag_dual_latent --ckpt <path/to/model_final.pt>
```
