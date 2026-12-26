"""Behavior-Response Dual Latent Space Agent v3
(V_G + MCTS planning, Q_Omega n-step MVE, HyperHead Q_L + CRN n-step lookahead,
Posterior Q-averaging execution, Stage-Frozen SVD, Normalized Likelihood Ratio + RecLocalChannel).
"""
import copy
import math
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from algos.common.domain import make_domain
from algos.dual_latent.behavior_space import (
    BehaviorSpace,
    DualLatentTeamSim,
    extract_visible_actions,
    teammates_local_obs_from_keys,
)
from algos.dual_latent.context_enc import (
    ContextEncEvalActor,
    ContextEncoder,
    ContextResponseSpace,
)
from algos.dual_latent.control import (
    DualLatentEvalActor,
    DualLatentGActor,
    DualLatentGLActor,
    QLocal,
    SharedLocalQNet,
    compute_nstep_lookahead_targets,
    encode_q_seq,
    q_posterior_exact,
)
from algos.dual_latent.d4_symmetry import (
    D4_ORDER,
    transform_actions,
    transform_keys,
    transform_z,
)
from algos.dual_latent.env_ensemble import make_ensemble_model
from algos.dual_latent.inference import (
    LikelihoodRatioNet,
    calibrate_ood_threshold,
    calibrate_temperature,
    compute_inf_loss,
    posterior_expectation,
    posterior_weights,
)
from algos.dual_latent.response_space import (
    GlobalValueNet,
    ResponseCritic,
    ResponseProjector,
    ResponseSpace,
)
from algos.ours.local_channel import LocalGeometry
from algos.ours.local_channel_rec import RecLocalChannel, seq_masked_inputs, sequence_L_rec
from algos.ours.nets_z import q_gru_seq, q_head
from algos.ours.planner_rec import RecUCTPlanner
from core.agent_api import Agent
from core.nets import hard_update, pad_sequences, to_cpu_copy


class StratifiedEpisodeBuffer:
    """Combines a recent FIFO buffer with a Vitter historical reservoir + per-team episode pools."""

    def __init__(self, num_teams, recent_cap=2000, hist_cap=6000, team_cap=1000):
        self.recent = deque(maxlen=int(recent_cap))
        self.hist = []
        self.hist_cap = int(hist_cap)
        self.seen = 0
        self.by_team = [deque(maxlen=int(team_cap)) for _ in range(int(num_teams))]

    def __len__(self):
        return len(self.recent)

    def add(self, ep, rng):
        self.recent.append(ep)
        tid = int(ep.get("team_id", -1))
        if 0 <= tid < len(self.by_team):
            self.by_team[tid].append(ep)
        if self.hist_cap > 0:
            if len(self.hist) < self.hist_cap:
                self.hist.append(ep)
            else:
                j = int(rng.integers(self.seen + 1))
                if j < self.hist_cap:
                    self.hist[j] = ep
        self.seen += 1

    def sample(self, n, hist_frac=0.35, rng=None):
        if len(self.recent) == 0 and len(self.hist) == 0:
            return []
        r_gen = rng if rng is not None else np.random
        if len(self.hist) > 0 and float(hist_frac) > 0.0:
            n_hist = min(n, int(round(n * float(hist_frac))))
        else:
            n_hist = 0
        n_rec = n - n_hist
        out = []
        if n_hist > 0:
            idx = r_gen.integers(len(self.hist), size=n_hist)
            out.extend(self.hist[int(i)] for i in idx)
        if n_rec > 0:
            rec_list = self.recent
            idx = r_gen.integers(len(rec_list), size=n_rec)
            out.extend(rec_list[int(i)] for i in idx)
        return out

    def recent_list(self, limit=64):
        if not self.recent:
            return []
        if len(self.recent) <= limit:
            return list(self.recent)
        return list(self.recent)[-limit:]


class DualLatentAgent(Agent):
    name = "dual_latent"

    def __init__(self, cfg, spec, seed, device="cpu"):
        try:
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
        except RuntimeError:
            pass
        self.cfg = dict(cfg)
        self.spec = spec
        self.seed = int(seed)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed) + 17)
        self.dom = make_domain(spec)
        self.env_model = make_ensemble_model(self.dom, self.cfg, self.device, seed)

        self.conditions = tuple(cfg.get("eval_conditions", ["L"]))
        self.z_dim = int(cfg.get("z_dim", 16))
        self.d_y = int(cfg.get("response_dim", 12))
        self.dg_gru_hidden = int(cfg.get("dg_gru_hidden", 64))
        self.id_hidden = int(cfg.get("id_hidden", 64))
        self.shared_local_gru = bool(cfg.get("shared_local_gru", False))
        self.c_hidden = self.id_hidden if self.shared_local_gru else int(cfg.get("c_hidden", 64))
        self.score_dim = int(cfg.get("score_dim", 64))
        self.gamma = float(cfg.get("gamma", spec.gamma))
        self.reward_scale = float(cfg.get("reward_scale", 0.01))
        self.reward_mode = cfg.get("reward_mode", "capture")

        # Algorithm switches & ablation flags
        self.context_only = bool(cfg.get("context_only", False))
        self.infer_mode = cfg.get("infer_mode", "response_expectation")
        assert self.infer_mode in ("response_expectation", "behavior_mean", "direct_regression")
        self.use_imagined = bool(cfg.get("use_imagined", True))
        self.imagine_mode = cfg.get("imagine_mode", "forward")
        self.imagine_metric = cfg.get("imagine_metric", "response")
        self.ql_y_source = cfg.get("ql_y_source", "inferred")
        assert self.ql_y_source in ("inferred", "true", "zero")
        self.ql_tail_source = cfg.get("ql_tail_source", "vg")
        assert self.ql_tail_source in ("vg", "ql")
        self.ql_real_taken_action = bool(cfg.get("ql_real_taken_action", False))
        self.ql_cf_weight = float(cfg.get("ql_cf_weight", 0.25))
        self.ql_shaping_weight = float(cfg.get("ql_shaping_weight", 0.0))
        self.q_condition = cfg.get("q_condition", "hyper")
        self.q_omega_target_mode = cfg.get("q_omega_target_mode", "mve")
        assert self.q_omega_target_mode in ("mve", "mcts_root", "hybrid")
        self.use_vg_mcts = bool(cfg.get("use_vg_mcts", True))
        if self.context_only:
            self.use_imagined = False
            self.use_vg_mcts = False
            self.shared_local_gru = False
        if not self.use_vg_mcts:
            self.q_omega_target_mode = "mve"
        self.use_s_net_slow = bool(cfg.get("use_s_net_slow", False))
        self.s_net_slow_tau = float(cfg.get("s_net_slow_tau", 0.005))
        self.inf_shortcut_fix = bool(cfg.get("inf_shortcut_fix", False))
        self.use_real_mates = bool(cfg.get("use_real_mates", False))
        self.dg_d4_equiv = bool(cfg.get("dg_d4_equiv", False))
        if self.dg_d4_equiv:
            assert spec.env == "pursuit", f"dg_d4_equiv requires Pursuit, got {spec.env}"
            assert int(spec.world_size[0]) == int(spec.world_size[1]), (
                f"dg_d4_equiv requires square world, got {spec.world_size}"
            )
        self.loc_ev_balanced_img = bool(cfg.get("loc_ev_balanced_img", False))
        self.post_img_max = float(cfg.get("post_img_max", 1.0))
        self.single_team_mode = False
        self.dg_freeze_on_plateau = bool(cfg.get("dg_freeze_on_plateau", False))
        self.dg_freeze_mode = cfg.get("dg_freeze_mode", "full")
        assert self.dg_freeze_mode in ("full", "kl_retention")
        self.lambda_dg_kl = float(cfg.get("lambda_dg_kl", 1.0))
        self._dg_frozen_ref = None
        self._dg_acc_ema = None
        self._dg_acc_hist = []
        self.imagine_gate_mode = str(cfg.get("imagine_gate_mode", "acc_plateau"))
        assert self.imagine_gate_mode in ("acc_plateau", "nll_plateau")
        self._dg_nll_ema = None
        self._dg_nll_hist = []
        self._dg_nll_consec = 0
        self._dg_nll_last_checked_step = -1
        self.gate_open_step = None
        self.gate_reason = None
        self.dg_val_buffer = deque(maxlen=int(cfg.get("dg_val_max_episodes", 512)))

        self.use_local_channel = (
            bool(cfg.get("use_local_channel", True))
            and (spec.env == "pursuit")
            and (not self.context_only)
        )
        self.dual_beta = float(cfg.get("dual_beta", 0.0))
        self.kappa = 0.0 if self.context_only else float(cfg.get("kappa", 0.05))
        self.n_particles = int(cfg.get("n_particles", 16))
        self.lambda_ce = float(cfg.get("lambda_ce", 1.0))
        self.lambda_nce = float(cfg.get("lambda_nce", 0.2))
        self.lambda_y = float(cfg.get("lambda_y", 0.1))
        self.lambda_dl = 0.0 if self.context_only else float(cfg.get("lambda_dl", 0.5))
        self.dl_obs_weight = float(cfg.get("dl_obs_weight", 0.0))
        self.hist_real_frac = float(cfg.get("hist_real_frac", 0.35))

        self.ctx_dim = int(cfg.get("ctx_dim", self.z_dim))
        self.ctx_ref_size = int(cfg.get("ctx_ref_size", 64))
        self.out_dim = self.z_dim if (self.infer_mode == "behavior_mean" and not self.context_only) else self.d_y
        self.cond_dim = self.out_dim

        self.geom = (
            LocalGeometry(spec.world_size, spec.view_radius, self.dom.N, device=self.device)
            if self.use_local_channel
            else None
        )
        self.planner = RecUCTPlanner(
            iterations=int(cfg.get("mcts_iterations", 120)),
            cp=float(cfg.get("mcts_cp", 1.41)),
            gamma=self.gamma,
            max_depth=int(cfg.get("mcts_max_depth", 5)),
            rollout_depth=int(cfg.get("rollout_depth", 5)),
            num_actions=self.dom.num_actions,
            value_clip=((0.0, 1.0) if self.reward_mode == "capture" else None),
        )

        self.init_keys = deque(maxlen=2000)
        self.img_episodes = deque(maxlen=int(cfg.get("img_buffer_episodes", 1536)))
        self.img_anchor_pools = []
        self.img_anchor_eps = []
        self.real_model_eps = []
        self.prior_model_eps = deque(maxlen=512)
        self._ref_raw_eps = []
        self.vg_replay = deque()
        self.vg_replay_steps = 0
        self.vg_img_replay = deque()
        self.vg_img_replay_steps = 0
        self.local_replay = deque()
        self.local_replay_steps = 0

        self.total_steps = 0
        self.total_episodes = 0
        self.plan_episodes = 0
        self.ql_updates = 0
        self.current_team_id = 0
        self.last_episode_kind = "local"
        self.built = False
        self.svd_upgraded = False
        self.imagination_active = False
        self.imagination_start_step = None
        self.ood_thresh = 5.0
        self.u_trunc = float(cfg.get("u_trunc_default", 0.35))
        self._dg_ndec = None
        self._plan_team = None
        self._plan_sd = None
        self._plan_z = None
        self._plan_step_times = deque(maxlen=500)
        self._ep_kind = "local"
        self._ep_q_root = []
        self._train_local_actor = None
        self._active_local_actor = None
        self._actor_refresh_step = -1
        self._order_to_idx = {}
        self.train_labels = []
        self.train_orders = {}
        self.last = {}

        self._init_networks(int(cfg.get("num_real_teams", 3)))

    def _init_networks(self, K_r):
        cfg = self.cfg
        dev = self.device
        self.K_r = int(K_r)
        self.single_team_mode = (self.K_r < 2)
        if self.single_team_mode:
            self.use_imagined = False
            self.imagination_active = False
        self._dg_frozen_ref = None
        self.real_buffer = StratifiedEpisodeBuffer(
            self.K_r,
            recent_cap=int(cfg.get("real_recent_episodes", 2000)),
            hist_cap=int(cfg.get("real_hist_episodes", 6000)),
            team_cap=int(cfg.get("team_pool_episodes", 1000)),
        )
        self.inf_real_buffer = StratifiedEpisodeBuffer(
            self.K_r,
            recent_cap=int(cfg.get("real_recent_episodes", 2000)),
            hist_cap=int(cfg.get("real_hist_episodes", 6000)),
            team_cap=int(cfg.get("team_pool_episodes", 1000)),
        )
        self.img_anchor_pools = []
        self.img_anchor_eps = []
        self.real_model_eps = [deque(maxlen=256) for _ in range(self.K_r)]
        self.prior_model_eps = deque(maxlen=512)

        if self.context_only:
            self.ctx_enc = ContextEncoder(
                self.spec.obs_dim,
                self.dom.num_actions,
                hidden=int(cfg.get("ctx_hidden", self.id_hidden)),
                ctx_dim=self.ctx_dim,
            ).to(dev)
            self.Q_omega = ResponseCritic(
                self.env_model.state_feat_dim,
                0,
                self.ctx_dim,
                self.dom.num_actions,
                hidden=tuple(cfg.get("q_omega_hidden", (128, 128))),
            ).to(dev)
            self.opt_q_omega = torch.optim.Adam(
                list(self.Q_omega.net.parameters()) + list(self.ctx_enc.parameters()),
                lr=float(cfg.get("q_omega_lr", 1e-3)),
            )
            self.ctx_response = ContextResponseSpace(
                self.ctx_dim,
                self.d_y,
                self.dom.num_actions,
                dev,
                svd_energy_thresh=float(cfg.get("svd_energy_thresh", 0.98)),
                use_target=bool(cfg.get("svd_use_target", True)),
            )
            self.Q_L = QLocal(
                self.spec.obs_dim,
                self.dom.num_actions,
                self.cond_dim,
                hidden=self.c_hidden,
                head_hidden=int(cfg.get("ql_head_hidden", 32)),
                hyper_hidden=int(cfg.get("ql_hyper_hidden", 64)),
                condition=self.q_condition,
            ).to(dev)
            self.Q_L_target = copy.deepcopy(self.Q_L).to(dev)
            self.Q_L_target.eval()
            for p in self.Q_L_target.parameters():
                p.requires_grad_(False)
            self.opt_ql = torch.optim.Adam(self.Q_L.parameters(), lr=float(cfg.get("ql_lr", 1e-3)))
            self._dg_ndec = None
            self._train_local_actor = None
            self._active_local_actor = None
            self._actor_refresh_step = -1
            return

        # Zone 1: BehaviorSpace (Z_real, recurrent D_G, D_L, optional D_loc_ev)
        self.behavior = BehaviorSpace(
            self.K_r,
            self.env_model.tm_feat_dim,
            self.id_hidden,
            self.z_dim,
            self.dom.N,
            self.dom.num_actions,
            dg_gru_hidden=self.dg_gru_hidden,
            dl_hidden=tuple(cfg.get("dl_hidden", (64, 64))),
            use_local_channel=self.use_local_channel,
            local_ch_gru_hidden=int(cfg.get("local_ch_gru_hidden", 32)),
            phi_dim=self.dom.phi_dim,
            feat_scale=self.dom.feat_scale,
            dl_obs_dim=(self.spec.obs_dim if (self.dl_obs_weight > 0.0 and self.spec.env == "pursuit") else 0),
        ).to(dev)
        self.opt_dg = torch.optim.Adam(
            list(self.behavior.D_G.parameters()) + [self.behavior.Z_real],
            lr=float(cfg.get("dg_lr", 1e-3)),
        )
        self.opt_z_dl = torch.optim.Adam([self.behavior.Z_real], lr=float(cfg.get("dg_lr", 1e-3)))
        self.opt_loc_ev = (
            torch.optim.Adam(self.behavior.D_loc_ev.parameters(), lr=float(cfg.get("loc_ev_lr", 1e-3)))
            if self.behavior.D_loc_ev is not None
            else None
        )

        # Zone 2: V_G (MCTS leaves + lookahead tail) & independent n-step MVE ResponseCritic Q_Omega
        dg_mem_dim = self.dom.N * self.dg_gru_hidden
        self.V_G = GlobalValueNet(
            self.z_dim,
            vphi_dim=self.dom.vphi_dim,
            dg_mem_dim=dg_mem_dim,
            hidden=int(cfg.get("vg_hidden", 64)),
            head_hidden=int(cfg.get("vg_head_hidden", 32)),
            hyper_hidden=int(cfg.get("vg_hyper_hidden", 64)),
            feat_scale=self.dom.feat_scale,
            lr=float(cfg.get("vg_lr", 1e-3)),
            target_update=int(cfg.get("vg_target_update", 200)),
            device=dev,
        )
        self.Q_omega = ResponseCritic(
            self.env_model.state_feat_dim,
            dg_mem_dim,
            self.z_dim,
            self.dom.num_actions,
            hidden=tuple(cfg.get("q_omega_hidden", (128, 128))),
        ).to(dev)
        self.opt_q_omega = torch.optim.Adam(self.Q_omega.net.parameters(), lr=float(cfg.get("q_omega_lr", 1e-3)))

        self.g_omega = ResponseProjector(
            self.z_dim, self.d_y, hidden=tuple(cfg.get("g_omega_hidden", (64, 64)))
        ).to(dev)
        self.opt_g_omega = torch.optim.Adam(self.g_omega.parameters(), lr=float(cfg.get("g_omega_lr", 1e-3)))

        self.response = ResponseSpace(
            self.K_r,
            self.z_dim,
            self.d_y,
            dev,
            svd_energy_thresh=float(cfg.get("svd_energy_thresh", 0.98)),
            w_img_max=float(cfg.get("w_img_max", 0.4)),
            use_target_for_svd=bool(cfg.get("svd_use_target", False)),
        )
        if self.single_team_mode:
            self.response.d_eff = 0
            self.response.basis_frozen = True
            self.response.basis_permanently_frozen = True
            self.response.last_svd_energy = 1.0
            self.response.last_rel_residual = 0.0
            self.response.Y_exact.zero_()
            self.response.Y_bar.zero_()

        # Zone 3: Local Inference (GRU_id + normalized s_theta + D_L)
        self.s_net = LikelihoodRatioNet(
            self.spec.obs_dim,
            self.dom.num_actions,
            self.z_dim,
            self.d_y,
            id_hidden=self.id_hidden,
            score_dim=self.score_dim,
            tau_init=float(cfg.get("tau_init", 0.25)),
            use_direct_head=(self.infer_mode == "direct_regression"),
            use_local_channel=self.use_local_channel,
            lam_init=float(cfg.get("lam_init", 1.0)),
        ).to(dev)
        self.opt_inf = torch.optim.Adam(
            list(self.s_net.parameters()) + list(self.behavior.D_L.parameters()),
            lr=float(cfg.get("inf_lr", 1e-3)),
        )
        self.s_net_slow = copy.deepcopy(self.s_net).to(dev)
        self.s_net_slow.eval()
        for p in self.s_net_slow.parameters():
            p.requires_grad_(False)

        # Zone 4: Local Control (QLocal or SharedLocalQNet sharing GRU with s_net)
        if self.shared_local_gru:
            self.Q_L = SharedLocalQNet(
                self.s_net.fc_in,
                self.s_net.gru,
                self.dom.num_actions,
                self.cond_dim,
                hidden=self.id_hidden,
                head_hidden=int(cfg.get("ql_head_hidden", 32)),
                hyper_hidden=int(cfg.get("ql_hyper_hidden", 64)),
                condition=self.q_condition,
            ).to(dev)
        else:
            self.Q_L = QLocal(
                self.spec.obs_dim,
                self.dom.num_actions,
                self.cond_dim,
                hidden=self.c_hidden,
                head_hidden=int(cfg.get("ql_head_hidden", 32)),
                hyper_hidden=int(cfg.get("ql_hyper_hidden", 64)),
                condition=self.q_condition,
            ).to(dev)
        self.Q_L_target = copy.deepcopy(self.Q_L).to(dev)
        self.Q_L_target.eval()
        for p in self.Q_L_target.parameters():
            p.requires_grad_(False)
        self.opt_ql = torch.optim.Adam(self.Q_L.parameters(), lr=float(cfg.get("ql_lr", 1e-3)))
        self._dg_ndec = None
        self._train_local_actor = None
        self._active_local_actor = None
        self._actor_refresh_step = -1

    # ------------------------------------------------------------------ lifecycle & acting
    def begin_training(self, train_labels, train_orders):
        self.train_labels = list(train_labels)
        self.train_orders = dict(train_orders)
        self._order_to_idx = {
            tuple(sorted(train_orders[lbl])): i
            for i, lbl in enumerate(self.train_labels)
            if lbl in train_orders
        }
        if len(train_labels) != self.K_r:
            self._init_networks(len(train_labels))

    def set_team(self, team_idx, label):
        self.current_team_id = int(team_idx)

    def _eps(self):
        e0 = float(self.cfg.get("eps_start", 1.0))
        e1 = float(self.cfg.get("eps_end", 0.05))
        warmup = int(self.cfg.get("warmup_steps", 2000))
        anneal = max(1, int(self.cfg.get("eps_anneal_steps", 50000)))
        frac = min(1.0, max(0, self.total_steps - warmup) / float(anneal))
        return e0 + (e1 - e0) * frac

    def _ql_s_net(self):
        return self.s_net_slow if (self.use_s_net_slow and not self.shared_local_gru) else self.s_net

    def _polyak_s_net_slow(self):
        tau = float(self.s_net_slow_tau)
        with torch.no_grad():
            for p_slow, p in zip(self.s_net_slow.parameters(), self.s_net.parameters()):
                p_slow.data.lerp_(p.data, tau)

    def _plan_prob(self):
        if (not self.built) or (not self.use_vg_mcts):
            return 0.0
        if self.total_steps < int(self.cfg.get("plan_takeoff_steps", 300000)):
            return float(self.cfg.get("plan_prob_early", 0.45))
        return float(self.cfg.get("plan_prob_late", 0.06))

    def _numpy_dec(self):
        if self._dg_ndec is None:
            self._dg_ndec = self.behavior.D_G.numpy()
        return self._dg_ndec

    def _exec_anchors(self):
        """Return mature anchors (Z_exec, Y_exec, p_w_exec) shared consistently across training & eval."""
        Z_all = self.response.all_codes(self.behavior.Z_real)
        Y_all = Z_all if self.infer_mode == "behavior_mean" else self.response.Y_bar
        min_ep = int(self.cfg.get("variant_min_episodes", 64))
        if self.response.K_g > 0:
            keep = self.response.mature_indices(min_ep)
            Z_exec = Z_all[keep]
            Y_exec = Y_all[keep]
            pw = self.response.p_w[keep]
            pw = pw / pw.sum().clamp_min(1e-12)
        else:
            Z_exec, Y_exec, pw = Z_all, Y_all, self.response.p_w
        return Z_exec, Y_exec, pw

    def _channel(self, cpu=False):
        if (not self.use_local_channel) or (self.behavior.D_loc_ev is None):
            return None
        eps = float(self.cfg.get("loglik_eps", 0.01))
        if cpu:
            return RecLocalChannel(self.geom.to("cpu"), to_cpu_copy(self.behavior.D_loc_ev), eps)
        return RecLocalChannel(self.geom, self.behavior.D_loc_ev, eps)

    def _sigma_y(self):
        if not self.response.basis_frozen:
            return 0.05
        if self.infer_mode == "behavior_mean":
            return 0.1 * self.behavior.prior_sigma()
        return self.response.sigma_y(
            sigma_frac=float(self.cfg.get("sigma_frac", 0.1)),
            sigma0=float(self.cfg.get("sigma_y0", 0.05)),
        )

    def _get_train_local_actor(self):
        refresh_every = int(self.cfg.get("actor_refresh_every", 500))
        if self._train_local_actor is None or (self.total_steps - self._actor_refresh_step) >= refresh_every:
            if self.context_only:
                q_om_src = self.Q_omega.target if self.ctx_response.use_target else self.Q_omega.net
                self._train_local_actor = ContextEncEvalActor(
                    to_cpu_copy(self.ctx_enc),
                    to_cpu_copy(q_om_src),
                    to_cpu_copy(self.Q_L),
                    self.ctx_response.sf_ref,
                    self.ctx_response.V_d,
                    self.ctx_response.a_bar,
                    self.ctx_response.q_scale,
                    self.dom.num_actions,
                    cond_dim=self.cond_dim,
                )
                self._actor_refresh_step = self.total_steps
                return self._train_local_actor
            Z_exec, Y_exec, pw_exec = self._exec_anchors()
            eff_channel = None if self.single_team_mode else self._channel(cpu=True)
            eff_y_src = "zero" if self.single_team_mode else self.ql_y_source
            self._train_local_actor = DualLatentEvalActor(
                to_cpu_copy(self._ql_s_net()),
                to_cpu_copy(self.behavior.D_L),
                to_cpu_copy(self.g_omega),
                to_cpu_copy(self.Q_L),
                Z_exec.detach().cpu(),
                Y_exec.detach().cpu(),
                pw_exec.detach().cpu(),
                self.behavior.prior_sigma(),
                self.ood_thresh,
                0.0,
                0,
                self.infer_mode,
                eff_y_src,
                self.spec.env,
                self.spec.world_size,
                self.spec.view_radius,
                self.dom.N,
                self.dom.num_actions,
                particle_steps=int(self.cfg.get("particle_steps", 5)),
                particle_lr=float(self.cfg.get("particle_lr", 0.1)),
                channel=eff_channel,
                shared_local_gru=self.shared_local_gru,
                order_to_idx=(self._order_to_idx if eff_y_src == "true" else None),
                K_r=self.K_r,
                post_img_max=self.post_img_max,
            )
            self._actor_refresh_step = self.total_steps
        return self._train_local_actor

    def act_train(self, key, obs, episode_start):
        if episode_start:
            self._ep_keys = [key]
            self._ep_obs = [np.asarray(obs, dtype=np.float32)]
            self._ep_act = []
            self._ep_rew = []
            self._ep_mates = []
            self._ep_term = []
            self._ep_q_root = []

            use_plan = self.rng.random() < self._plan_prob()
            self._ep_kind = "plan" if use_plan else "local"
            self.last_episode_kind = self._ep_kind

            if use_plan:
                z_k = self.behavior.Z_real[self.current_team_id].detach().cpu().numpy()
                ndec = self._numpy_dec()
                self._plan_team = DualLatentTeamSim(
                    ndec.at(z_k), self.dom.fast_sim(),
                    self.spec.world_size, self.spec.view_radius, self.dom.feat_scale, self.spec.env,
                )
                self._plan_sd = self._plan_team.zero()
                self._plan_z = z_k
                self._active_local_actor = None
            else:
                self._plan_team = None
                self._plan_sd = None
                self._plan_z = None
                if self.built:
                    self._active_local_actor = self._get_train_local_actor()
                    self._active_local_actor.reset_team(self.seed + self.total_episodes)
                    if self.ql_y_source == "true":
                        self._active_local_actor._oracle_idx = self.current_team_id
                    self._active_local_actor.reset_episode()
                else:
                    self._active_local_actor = None

        if self._ep_kind == "plan":
            t0 = time.time()
            env_snap = self.env_model.snapshot(reward_mode=self.reward_mode, reward_scale=self.reward_scale)
            use_vg = (self.cfg.get("leaf", "vg") == "vg") and (self.plan_episodes >= int(self.cfg.get("n_warm", 20)))
            leaf = None
            if use_vg:
                vg_f = self.V_G.numpy()
                vg_f.set_cond(self._plan_z)
                fs = self._plan_team.fs
                leaf = lambda st_key, st_sd: vg_f(fs.value_features(st_key), st_sd)
            a, q_root, _ = self.planner.search(
                tuple(int(v) for v in key), env_snap, self._plan_team, self._plan_sd,
                self.rng, leaf_value=leaf, tracker=self._plan_team, root_sd=self._plan_sd,
            )
            self._plan_step_times.append((time.time() - t0) * 1000.0)
            self._ep_q_root.append(np.asarray(q_root, dtype=np.float32))
            return a

        if not self.built or self._active_local_actor is None:
            return int(self.rng.integers(self.dom.num_actions))
        return self._active_local_actor.act(None, obs, eps=self._eps(), rng=self.rng)

    def observe_train(self, tr, progress):
        self.total_steps += 1
        tid = int(tr.team_id) if tr.team_id >= 0 else self.current_team_id
        joint = (int(tr.action),) + tuple(int(m) for m in tr.mates)
        self.env_model.remember(tr.key, joint, tr.next_key, tr.terminated)

        if tr.episode_start:
            self.init_keys.append(torch.as_tensor(tr.key, dtype=torch.long))

        if self._ep_kind == "plan" and self._plan_team is not None:
            self._plan_sd = self._plan_team.advance(tuple(int(v) for v in tr.key), self._plan_sd, tr.mates)

        r01 = float(self.dom.train_reward(tr)) if self.reward_mode == "capture" else float(tr.reward) * self.reward_scale
        self._ep_act.append(int(tr.action))
        self._ep_rew.append(r01)
        self._ep_mates.append(tuple(int(m) for m in tr.mates))
        self._ep_term.append(1.0 if tr.terminated else 0.0)
        self._ep_keys.append(tr.next_key)
        self._ep_obs.append(np.asarray(tr.next_obs, dtype=np.float32))

        if tr.terminated or tr.truncated:
            self._finish_episode(tid, bool(tr.terminated))

        warmup = int(self.cfg.get("warmup_steps", 2000))
        if not self.built:
            if self.total_steps >= warmup and len(self.real_buffer) >= 2:
                self._initial_build()
            return

        cfg = self.cfg
        if self.context_only:
            if self.total_steps % int(cfg.get("env_update_every", 40)) == 0:
                self.last.update(self.env_model.train_steps(
                    int(cfg.get("env_steps_per_update", 1)), int(cfg.get("env_batch", 64)),
                ))
            if self.total_steps % int(cfg.get("q_omega_update_every", 80)) == 0:
                self._train_q_omega_context_steps(int(cfg.get("q_omega_steps_per_update", 1)))
            if not self.single_team_mode:
                svd_up_step = int(cfg.get("svd_upgrade_step", 60000))
                if (not self.svd_upgraded) and self.total_steps >= svd_up_step and len(self.real_buffer) >= 8:
                    self._fit_context_svd(reset_scale=True)
                    self.svd_upgraded = True
                elif self.total_steps % int(cfg.get("label_refresh_every", 5000)) == 0:
                    self._refresh_context_svd()
            if self.total_steps % int(cfg.get("ql_update_every", 80)) == 0:
                self._train_ql_context_steps(int(cfg.get("ql_steps_per_update", 1)))
            return

        if self.total_steps % int(cfg.get("env_update_every", 40)) == 0:
            self.last.update(self.env_model.train_steps(int(cfg.get("env_steps_per_update", 1)),
                                                         int(cfg.get("env_batch", 64))))
            freeze_full = (
                self.imagination_active
                and bool(cfg.get("freeze_dg_on_imagine", True))
                and self.dg_freeze_mode == "full"
            )
            if not freeze_full:
                self._train_dg_steps(int(cfg.get("dg_steps_per_update", 2)))
            if self.use_local_channel and (not self.single_team_mode):
                self._train_loc_ev_steps(int(cfg.get("loc_ev_steps_per_update", 2)))

        if self.total_steps % int(cfg.get("q_omega_update_every", 80)) == 0:
            self._train_q_omega_steps(int(cfg.get("q_omega_steps_per_update", 1)))

        if not self.single_team_mode:
            # One-time SVD upgrade once trajectories are rich
            svd_up_step = int(cfg.get("svd_upgrade_step", 60000))
            min_up = int(cfg.get("svd_upgrade_min_plan", 60))
            ready_up = (self.plan_episodes >= min_up) if self.use_vg_mcts else (len(self.real_buffer) >= min_up)
            if (not self.svd_upgraded) and self.total_steps >= svd_up_step and ready_up:
                self._upgrade_svd_basis()

            if self.total_steps % int(cfg.get("label_refresh_every", 5000)) == 0:
                Z_all = self.response.all_codes(self.behavior.Z_real)
                periodic = bool(cfg.get("svd_periodic_refit", False))
                refit_every = int(cfg.get("svd_refit_every", 50000))
                refit = self.response.refresh_labels(
                    self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
                    ema_alpha=float(cfg.get("y_ema_alpha", 0.1)),
                    energy_loss_thresh=float(cfg.get("svd_refit_energy_loss", 0.20)),
                    cooldown=int(cfg.get("svd_refit_cooldown", 100000)),
                    global_step=self.total_steps,
                    periodic_refit=periodic,
                    refit_every=refit_every,
                    recenter_a_bar=bool(cfg.get("svd_recenter_a_bar", False)),
                )
                if refit:
                    self._train_g_omega(int(cfg.get("g_omega_steps", 60)))
                    self._train_local_actor = None
                else:
                    self._train_g_omega(int(cfg.get("g_omega_steps_per_update", 20)))

        # Gated & ramped imagination
        if self.imagine_gate_mode == "nll_plateau":
            nll_every = int(cfg.get("dg_nll_eval_every", 25000))
            if (not self.imagination_active) and (self.total_steps % nll_every == 0):
                self._eval_dg_val_nll()
            if self.use_imagined and (not self.single_team_mode) and (not self.imagination_active):
                fallback_steps = int(cfg.get("imagine_fallback_steps", 1000000))
                if (self.total_steps % nll_every == 0) or (
                    self.total_steps >= fallback_steps
                    and self.total_steps % int(cfg.get("imagine_check_every", 2000)) == 0
                ):
                    self._check_imagination_gate()
        else:
            if self.use_imagined and (not self.single_team_mode) and (not self.imagination_active):
                if self.total_steps % int(cfg.get("imagine_check_every", 2000)) == 0:
                    self._check_imagination_gate()

        if self.use_imagined and (not self.single_team_mode) and self.imagination_active:
            if self.total_steps % int(cfg.get("imagine_every", 50000)) == 0:
                self._outer_imagine_round()

            if self.total_steps % int(cfg.get("img_rollout_every", 2000)) == 0:
                self._generate_imagined_episodes(int(cfg.get("img_episodes_per_update", 24)))

            vg_img_every = int(cfg.get("vg_img_plan_every", 10000))
            if self.use_vg_mcts and vg_img_every > 0 and self.total_steps % vg_img_every == 0 and self.response.K_g > 0:
                self._imagine_vg_plans(int(cfg.get("vg_img_episodes", 4)))

        if (not self.single_team_mode) or self.shared_local_gru:
            if self.total_steps % int(cfg.get("inf_update_every", 40)) == 0:
                self._train_inf_steps(int(cfg.get("inf_steps_per_update", 2)))

        if self.total_steps % int(cfg.get("ql_update_every", 80)) == 0:
            self._train_ql_steps(int(cfg.get("ql_steps_per_update", 1)))

    def _finish_episode(self, tid, terminated):
        T = len(self._ep_act)
        if T == 0:
            return
        rew_arr = np.asarray(self._ep_rew, dtype=np.float32)
        rec = {
            "obs": np.asarray(self._ep_obs, dtype=np.float32),
            "act": np.asarray(self._ep_act, dtype=np.int64),
            "rew": rew_arr,
            "keys": np.asarray(self._ep_keys, dtype=np.int64),
            "mates": np.asarray(self._ep_mates, dtype=np.int64).reshape(T, self.dom.N),
            "term": np.asarray(self._ep_term, dtype=np.float32),
            "terminated": bool(terminated),
            "team_id": tid,
            "anchor_idx": tid,
            "z_code": None,
            "is_real": True,
            "kind": self._ep_kind,
        }
        self.total_episodes += 1
        holdout_mod = int(self.cfg.get("dg_val_holdout_mod", 10))
        is_dg_val = (
            self.imagine_gate_mode == "nll_plateau"
            and self._ep_kind != "plan"
            and holdout_mod > 0
            and (self.total_episodes % holdout_mod == 0)
            and len(self.real_buffer) >= max(2, 2 * self.K_r)
        )
        if is_dg_val:
            self.dg_val_buffer.append(rec)
        else:
            self.real_buffer.add(rec, self.rng)

        # Condition C3: exclude privileged MCTS plan episodes from inference & local replay
        if self._ep_kind != "plan":
            self.inf_real_buffer.add(rec, self.rng)
            self.local_replay.append(rec)
            self.local_replay_steps += T
            loc_cap = int(self.cfg.get("local_replay_steps", 100000))
            while self.local_replay_steps > loc_cap:
                self.local_replay_steps -= len(self.local_replay.popleft()["act"])

        if self.use_vg_mcts and self._ep_kind == "plan":
            g = np.zeros(T, dtype=np.float32)
            acc = 0.0
            for t in range(T - 1, -1, -1):
                acc = float(rew_arr[t]) + self.gamma * acc
                g[t] = acc
            rec["g"] = g
            rec["tail"] = (self.gamma ** np.arange(T, 0, -1)).astype(np.float32)
            if self._ep_q_root and len(self._ep_q_root) == T:
                rec["q_root"] = np.stack(self._ep_q_root, axis=0).astype(np.float32)
            self.vg_replay.append(rec)
            self.vg_replay_steps += T
            vg_cap = int(self.cfg.get("vg_memory_steps", 30000))
            while self.vg_replay_steps > vg_cap:
                self.vg_replay_steps -= len(self.vg_replay.popleft()["act"])
            self.plan_episodes += 1
            if self.built:
                self._update_vg(min(T, int(self.cfg.get("vg_max_steps_per_ep", 32))))

    # ------------------------------------------------------------------ Zone training helpers
    def _all_ep_pools(self):
        return [list(self.real_buffer.by_team[k]) for k in range(self.K_r)] + list(self.img_anchor_pools)

    def _img_ramp(self):
        if (not self.imagination_active) or self.response.K_g == 0:
            return 0.0
        if not any(len(b) > 0 for b in self.img_anchor_eps):
            return 0.0
        ramp = max(1, int(self.cfg.get("img_ramp_steps", 200000)))
        start = self.imagination_start_step if self.imagination_start_step is not None else self.total_steps
        return min(1.0, max(0.05, (self.total_steps - start) / float(ramp)))

    def _current_img_frac(self):
        if (not self.imagination_active) or self.response.K_g == 0:
            return 0.0
        if not any(len(b) > 0 for b in self.img_anchor_eps):
            return 0.0
        raw_max = self.cfg.get("img_batch_frac_max", None)
        ql_img_max = self.response.w_img_max if raw_max is None else float(raw_max)
        return min(1.0, max(0.0, self._img_ramp() * ql_img_max))

    def _inf_model_frac(self):
        if not self.imagination_active:
            return 0.0
        has_mod = (
            any(len(b) > 0 for b in self.real_model_eps)
            or any(len(b) > 0 for b in self.img_anchor_eps)
            or len(self.prior_model_eps) > 0
        )
        if not has_mod:
            return 0.0
        f_max = float(self.cfg.get("inf_model_frac_max", 0.45))
        ramp = max(1, int(self.cfg.get("img_ramp_steps", 200000)))
        start = self.imagination_start_step if self.imagination_start_step is not None else self.total_steps
        frac = min(1.0, max(0.05, (self.total_steps - start) / float(ramp)))
        return f_max * frac

    @staticmethod
    def _kaplan_meier_survival(eps, T_max, horizon, step_decay=1.0):
        """Artificial-truncation survival S_art(t) treating natural termination as right-censoring."""
        surv = np.ones(T_max, dtype=np.float32)
        h_lim = min(int(T_max), int(horizon))
        if int(horizon) < T_max:
            surv[int(horizon):] = 0.0
        if eps:
            lengths = np.asarray([len(e["act"]) for e in eps], dtype=np.int64)
            terms = np.asarray([bool(e.get("terminated", False)) for e in eps], dtype=bool)
            s_cur = 1.0
            for t in range(h_lim):
                if t >= 1:
                    n_risk = int(((lengths > t) | ((lengths == t) & (~terms))).sum())
                    n_trunc = int(((lengths == t) & (~terms)).sum())
                    if n_risk > 0 and n_trunc > 0:
                        s_cur *= max(0.0, 1.0 - float(n_trunc) / float(n_risk))
                surv[t] = s_cur
        if float(step_decay) < 1.0:
            t_idx = np.arange(T_max, dtype=np.float32)
            surv = surv * (float(step_decay) ** t_idx)
        return surv

    def _outer_imagine_round(self):
        if not self.init_keys:
            return
        cfg = self.cfg
        init_t = torch.stack(list(self.init_keys), dim=0).to(self.device)
        if self.response.K_g > 0:
            pool_sz = int(cfg.get("img_pool_size", 64))
            q_eps = float(cfg.get("img_pool_q_eps", 0.15))
            q_horizon = int(cfg.get("img_pool_q_horizon", 25))
            while len(self.img_anchor_eps) < self.response.K_g:
                self.img_anchor_eps.append(deque(maxlen=256))
            self.img_anchor_pools = [
                self.response.build_anchor_start_pool(
                    self.env_model, self.behavior.D_G, self.Q_omega,
                    self.response.Z_img[m], init_t,
                    ref_eps=self._ref_raw_eps, own_img_eps=list(self.img_anchor_eps[m]),
                    pool_size=pool_sz, q_eps=q_eps, q_horizon=q_horizon,
                    u_trunc=self.u_trunc, include_q_omega=True, generator=self.gen,
                )
                for m in range(self.response.K_g)
            ]
            self._train_q_omega_steps(int(cfg.get("imagine_q_steps", 30)))
            kept, old_to_new, n_pruned = self.response.reaudit_and_prune(
                self.env_model, self.behavior.D_G, self.Q_omega, self.g_omega,
                self.behavior.Z_real, init_t, self.opt_g_omega, cfg, generator=self.gen,
            )
            if n_pruned > 0:
                self.img_anchor_pools = [self.img_anchor_pools[m] for m in kept]
                self.img_anchor_eps = [self.img_anchor_eps[m] for m in kept]
                for new_m, (pool_m, eps_m) in enumerate(zip(self.img_anchor_pools, self.img_anchor_eps)):
                    new_ai = self.K_r + new_m
                    for ep in eps_m:
                        ep["anchor_idx"] = new_ai
                    if isinstance(pool_m, list):
                        for item in pool_m:
                            if isinstance(item, dict) and "anchor_idx" in item:
                                item["anchor_idx"] = new_ai
                kept_vg = deque()
                vg_steps = 0
                for e in self.vg_img_replay:
                    ai = int(e.get("anchor_idx", -1))
                    if ai in old_to_new:
                        e["anchor_idx"] = old_to_new[ai]
                        kept_vg.append(e)
                        vg_steps += len(e["act"])
                self.vg_img_replay = kept_vg
                self.vg_img_replay_steps = vg_steps

                kept_img = deque(maxlen=self.img_episodes.maxlen)
                for e in self.img_episodes:
                    ai = int(e.get("anchor_idx", -1))
                    if ai >= self.K_r:
                        if ai in old_to_new:
                            e["anchor_idx"] = old_to_new[ai]
                            kept_img.append(e)
                    else:
                        kept_img.append(e)
                self.img_episodes = kept_img
                self._train_local_actor = None
            self.last["imagined_pruned"] = n_pruned

        if self.response.K_g < int(cfg.get("max_imagined", 12)):
            ep_pools = self._all_ep_pools()
            added = self.response.expand_imagined_teams(
                self.env_model, self.behavior.D_G, self.Q_omega, self.g_omega,
                self.behavior.Z_real, ep_pools, init_t,
                self.opt_q_omega, self.opt_g_omega, cfg,
                regret_fn=self._estimate_regret, ref_eps=self._ref_raw_eps,
                u_trunc=self.u_trunc, generator=self.gen,
            )
            self.img_anchor_pools = ep_pools[self.K_r:]
            for _ in range(added):
                self.img_anchor_eps.append(deque(maxlen=256))
            if (
                added > 0
                and bool(cfg.get("svd_refit_on_add", True))
                and (not self.response.basis_permanently_frozen)
                and (self.response.S_ref is not None)
            ):
                Z_all = self.response.all_codes(self.behavior.Z_real)
                pw_target = self.response.update_prior_weights(ramp=1.0)
                self.response.fit_svd(
                    self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
                    pw_target, self.response.S_ref, reset_scale=False,
                    global_step=self.total_steps, freeze_basis=False,
                )
                self.response.svd_refits += 1
                self._train_g_omega(int(cfg.get("g_omega_steps", 60)))
                self._train_local_actor = None
            self.last["imagined_added"] = added
        self.response.update_prior_weights(ramp=self._img_ramp())

    def _eval_dg_val_nll(self):
        if not self.dg_val_buffer or not self.built:
            return None
        bs = min(len(self.dg_val_buffer), int(self.cfg.get("dg_val_batch_episodes", 64)))
        idxs = self.rng.choice(len(self.dg_val_buffer), size=bs, replace=False)
        eps = [self.dg_val_buffer[int(i)] for i in idxs]
        keys_arr, lengths = pad_sequences([e["keys"][:-1] for e in eps], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in eps], dtype=np.int64)
        B, T = mates_arr.shape[:2]
        keys_seq = torch.as_tensor(keys_arr, dtype=torch.long, device=self.device)
        mates_seq = torch.as_tensor(mates_arr, dtype=torch.long, device=self.device)
        lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        mask = (torch.arange(T, device=self.device)[None, :] < lengths_t[:, None]).float()
        team_ids = torch.as_tensor([e["team_id"] for e in eps], dtype=torch.long, device=self.device)
        was_train = self.behavior.D_G.training
        self.behavior.D_G.eval()
        with torch.no_grad():
            tm_feats = self.env_model.teammate_features(keys_seq)
            _, ce_mean, _ = self.behavior.loss_dg_seq(tm_feats, mates_seq, team_ids, mask, lambda_z=0.0)
        if was_train:
            self.behavior.D_G.train()
        nll_val = float(ce_mean.item()) / float(max(1, self.dom.N))
        alpha = float(self.cfg.get("dg_nll_ema_alpha", 0.3))
        self._dg_nll_ema = nll_val if self._dg_nll_ema is None else ((1.0 - alpha) * self._dg_nll_ema + alpha * nll_val)
        win = int(self.cfg.get("dg_nll_window", 100000))
        self._dg_nll_hist.append((int(self.total_steps), float(self._dg_nll_ema)))
        self._dg_nll_hist = [(s, v) for s, v in self._dg_nll_hist if (int(self.total_steps) - s) <= 2 * win + 50000]
        self.last["dg_val_nll"] = nll_val
        self.last["dg_nll_ema"] = float(self._dg_nll_ema)
        return nll_val

    def _check_imagination_gate(self):
        cfg = self.cfg
        if self.imagine_gate_mode == "nll_plateau":
            min_steps = int(cfg.get("imagine_min_steps", 700000))
            if self.total_steps < min_steps:
                return False
            fallback_steps = int(cfg.get("imagine_fallback_steps", 1000000))
            win = int(cfg.get("dg_nll_window", 100000))
            rel_thresh = float(cfg.get("dg_nll_rel_drop_thresh", 0.01))
            consec_req = int(cfg.get("dg_nll_consec_required", 2))
            reason = None
            if self._dg_nll_ema is not None and self.total_steps != self._dg_nll_last_checked_step:
                self._dg_nll_last_checked_step = int(self.total_steps)
                older = [v for s, v in self._dg_nll_hist if (int(self.total_steps) - s) >= win]
                if older:
                    old_v = float(older[-1])
                    cur_v = float(self._dg_nll_ema)
                    rel_drop = (old_v - cur_v) / max(abs(old_v), 1e-8)
                    self.last["dg_nll_rel_drop"] = float(rel_drop)
                    if rel_drop < rel_thresh:
                        self._dg_nll_consec += 1
                    else:
                        self._dg_nll_consec = 0
                    self.last["dg_nll_consec"] = int(self._dg_nll_consec)
                    if self._dg_nll_consec >= consec_req:
                        reason = "plateau"
            if reason is None and self.total_steps >= fallback_steps:
                reason = "fallback"
            if reason is None:
                return False
            self.gate_reason = reason
            self.gate_open_step = int(self.total_steps)
            self.last["gate_reason"] = reason
            self.last["gate_open_step"] = int(self.total_steps)
        else:
            if self.total_steps < int(cfg.get("imagine_min_steps", 200000)):
                return False
            if self.use_vg_mcts and self.plan_episodes < int(cfg.get("imagine_min_plan_eps", 100)):
                return False
            pred_acc = self.env_model.predator_movement_accuracy(512)
            rew_loss = float(self.last.get("reward_loss", float("nan")))
            dg_acc = float(self.last.get("dg_acc", 0.0))
            loss_vg = float(self.last.get("loss_vg", 1.0))
            if math.isnan(pred_acc) or pred_acc < float(cfg.get("imagine_pred_acc_thresh", 0.90)):
                return False
            if math.isnan(rew_loss) or rew_loss > float(cfg.get("imagine_rew_loss_thresh", 0.05)):
                return False
            if math.isnan(dg_acc) or dg_acc < float(cfg.get("imagine_dg_acc_thresh", 0.78)):
                return False
            if self.use_vg_mcts and (math.isnan(loss_vg) or loss_vg > float(cfg.get("imagine_vg_loss_thresh", 0.08))):
                return False

            if self.dg_freeze_on_plateau:
                if self._dg_acc_ema is None or self._dg_acc_ema < float(cfg.get("imagine_dg_acc_thresh", 0.80)):
                    return False
                win = int(cfg.get("dg_plateau_window", 100000))
                delta = float(cfg.get("dg_plateau_delta", 0.008))
                max_st = int(cfg.get("dg_plateau_max_steps", 550000))
                self._dg_acc_hist.append((int(self.total_steps), float(self._dg_acc_ema)))
                self._dg_acc_hist = [(s, v) for s, v in self._dg_acc_hist if (int(self.total_steps) - s) <= 2 * win]
                if int(self.total_steps) < max_st:
                    older = [v for s, v in self._dg_acc_hist if (int(self.total_steps) - s) >= win]
                    if (not older) or ((float(self._dg_acc_ema) - float(older[-1])) >= delta):
                        return False
            self.gate_reason = "acc_plateau"
            self.gate_open_step = int(self.total_steps)
            self.last["gate_reason"] = self.gate_reason
            self.last["gate_open_step"] = int(self.total_steps)

        self.imagination_active = True
        self.imagination_start_step = self.total_steps
        self._activate_dg_freeze()
        self._calibrate_u_trunc()
        if bool(cfg.get("ref_refresh_on_imagine", True)):
            S_ref_new = self._sample_ref_episodes()
            if S_ref_new is not None:
                Z_all = self.response.all_codes(self.behavior.Z_real)
                self.response.fit_svd(
                    self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
                    self.response.p_w, S_ref_new, reset_scale=False,
                    global_step=self.total_steps, freeze_basis=False,
                )
                self.response.svd_refits += 1
                self._train_g_omega(int(cfg.get("g_omega_steps", 60)))
        if self.init_keys and self.response.S_ref is not None:
            init_t = torch.stack(list(self.init_keys), dim=0).to(self.device)
            ep_pools = self._all_ep_pools()
            total_added = 0
            for _ in range(int(cfg.get("init_imagine_rounds", 1))):
                added = self.response.expand_imagined_teams(
                    self.env_model, self.behavior.D_G, self.Q_omega, self.g_omega,
                    self.behavior.Z_real, ep_pools, init_t,
                    self.opt_q_omega, self.opt_g_omega, cfg,
                    regret_fn=self._estimate_regret, ref_eps=self._ref_raw_eps,
                    u_trunc=self.u_trunc, generator=self.gen,
                )
                total_added += added
                if added == 0:
                    break
            self.img_anchor_pools = ep_pools[self.K_r:]
            self.img_anchor_eps = [deque(maxlen=256) for _ in range(self.response.K_g)]
            if total_added > 0:
                Z_all = self.response.all_codes(self.behavior.Z_real)
                pw_target = self.response.update_prior_weights(ramp=1.0)
                self.response.fit_svd(
                    self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
                    pw_target, self.response.S_ref, reset_scale=False,
                    global_step=self.total_steps,
                    freeze_basis=(not bool(cfg.get("svd_periodic_refit", False))),
                )
                self.response.svd_refits += 1
                self._train_g_omega(int(cfg.get("g_omega_steps", 60)))
        self._generate_imagined_episodes(int(cfg.get("init_img_episodes", 64)), explore_eps=0.35)
        self.response.update_prior_weights(ramp=self._img_ramp())
        return True

    def _activate_dg_freeze(self):
        if bool(self.cfg.get("freeze_dg_on_imagine", True)) and self.dg_freeze_mode == "kl_retention":
            self._dg_frozen_ref = copy.deepcopy(self.behavior.D_G).to(self.device)
            self._dg_frozen_ref.eval()
            for p in self._dg_frozen_ref.parameters():
                p.requires_grad_(False)
            self.behavior.Z_real.requires_grad_(False)

    def _train_dg_steps(self, n_steps):
        if len(self.real_buffer) == 0:
            return
        bs = int(self.cfg.get("dg_batch_episodes", 32))
        lam_z = float(self.cfg.get("lambda_z", 1e-3))
        use_kl_ret = (
            self.imagination_active
            and bool(self.cfg.get("freeze_dg_on_imagine", True))
            and self.dg_freeze_mode == "kl_retention"
            and self._dg_frozen_ref is not None
            and self.response.K_g > 0
            and self.lambda_dg_kl > 0.0
        )
        losses, accs, kl_losses = [], [], []
        self.behavior.D_G.train()
        trainable_params = [
            p for p in (list(self.behavior.D_G.parameters()) + [self.behavior.Z_real]) if p.requires_grad
        ]
        for _ in range(int(n_steps)):
            eps = self.real_buffer.sample(bs, hist_frac=self.hist_real_frac, rng=self.rng)
            if not eps:
                continue
            keys_arr, lengths = pad_sequences([e["keys"][:-1] for e in eps], dtype=np.int64)
            mates_arr, _ = pad_sequences([e["mates"] for e in eps], dtype=np.int64)
            B, T = mates_arr.shape[:2]
            keys_seq = torch.as_tensor(keys_arr, dtype=torch.long, device=self.device)
            mates_seq = torch.as_tensor(mates_arr, dtype=torch.long, device=self.device)
            lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
            mask = (torch.arange(T, device=self.device)[None, :] < lengths_t[:, None]).float()
            team_ids = torch.as_tensor([e["team_id"] for e in eps], dtype=torch.long, device=self.device)
            z_override = None
            if self.dg_d4_equiv:
                g = torch.randint(D4_ORDER, (B,), device=self.device, generator=self.gen)
                sz = int(self.spec.world_size[0])
                keys_seq = transform_keys(keys_seq, g, sz)
                mates_seq = transform_actions(mates_seq, g)
                z_override = transform_z(self.behavior.Z_real[team_ids], g)
            with torch.no_grad():
                tm_feats = self.env_model.teammate_features(keys_seq)
            loss, _, acc = self.behavior.loss_dg_seq(
                tm_feats, mates_seq, team_ids, mask, lambda_z=lam_z, z_override=z_override,
            )

            if use_kl_ret:
                img_pools = [
                    (m, self.img_anchor_pools[m])
                    for m in range(self.response.K_g)
                    if m < len(self.img_anchor_pools) and len(self.img_anchor_pools[m]) > 0
                ]
                if img_pools:
                    picks = self.rng.integers(len(img_pools), size=min(8, max(len(img_pools), 4)))
                    img_eps, z_list = [], []
                    for pi in picks:
                        m, pool = img_pools[int(pi)]
                        ep_i = pool[int(self.rng.integers(len(pool)))]
                        if len(ep_i.get("mates", ())) > 0:
                            img_eps.append(ep_i)
                            z_list.append(self.response.Z_img[m].detach())
                    if img_eps:
                        k_img_arr, len_img = pad_sequences([e["keys"][:-1] for e in img_eps], dtype=np.int64)
                        m_img_arr, _ = pad_sequences([e["mates"] for e in img_eps], dtype=np.int64)
                        T_i = m_img_arr.shape[1]
                        k_img_t = torch.as_tensor(k_img_arr, dtype=torch.long, device=self.device)
                        m_img_t = torch.as_tensor(m_img_arr, dtype=torch.long, device=self.device)
                        len_i_t = torch.as_tensor(len_img, dtype=torch.long, device=self.device)
                        mask_img = (torch.arange(T_i, device=self.device)[None, :] < len_i_t[:, None]).float()
                        z_img_b = torch.stack(z_list, dim=0)
                        with torch.no_grad():
                            tm_img = self.env_model.teammate_features(k_img_t)
                            mo_img = F.one_hot(m_img_t, self.dom.num_actions).float()
                            logits_old, _, _ = self._dg_frozen_ref.forward_seq(tm_img, mo_img, z_img_b)
                            p_old = torch.softmax(logits_old, dim=-1)
                        logits_new, _, _ = self.behavior.D_G.forward_seq(tm_img, mo_img, z_img_b)
                        log_p_new = F.log_softmax(logits_new, dim=-1)
                        kl_tok = (p_old * (p_old.clamp_min(1e-8).log() - log_p_new)).sum(dim=-1).mean(dim=-1)
                        loss_kl = (kl_tok * mask_img).sum() / mask_img.sum().clamp_min(1.0)
                        loss = loss + self.lambda_dg_kl * loss_kl
                        kl_losses.append(float(loss_kl.item()))

            self.opt_dg.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
            self.opt_dg.step()
            losses.append(float(loss.item()))
            accs.append(float(acc.item()))
        if kl_losses:
            self.last["loss_dg_kl"] = float(np.mean(kl_losses))
        if losses:
            self.last["loss_dg"] = float(np.mean(losses))
            dg_acc_val = float(np.mean(accs))
            self.last["dg_acc"] = dg_acc_val
            self._dg_acc_ema = (
                dg_acc_val if self._dg_acc_ema is None else (0.95 * self._dg_acc_ema + 0.05 * dg_acc_val)
            )
            self._dg_ndec = None

    def _train_loc_ev_steps(self, n_steps):
        if self.opt_loc_ev is None or self.behavior.D_loc_ev is None or len(self.real_buffer) == 0:
            return
        bs = int(self.cfg.get("loc_ev_batch", 24))
        lam_m = float(self.cfg.get("lambda_loc_masked", 1.0))
        losses = []
        self.behavior.D_loc_ev.train()
        for _ in range(int(n_steps)):
            non_empty_img = (
                [bkt for bkt in self.img_anchor_eps if len(bkt) > 0]
                if (self.loc_ev_balanced_img and self.imagination_active and self.response.K_g > 0)
                else []
            )
            if non_empty_img:
                n_real_ev = bs // 2
                n_img_ev = bs - n_real_ev
                real_src = self.inf_real_buffer if len(self.inf_real_buffer) > 0 else self.real_buffer
                eps = real_src.sample(n_real_ev, hist_frac=self.hist_real_frac, rng=self.rng)
                for _ in range(n_img_ev):
                    bkt = non_empty_img[int(self.rng.integers(len(non_empty_img)))]
                    eps.append(bkt[int(self.rng.integers(len(bkt)))])
            else:
                eps = self._sample_episode_batch(bs, for_ql=False)
            if not eps:
                continue
            b = self._collate_episodes(eps)
            B, T = b["act"].shape
            N = self.dom.N
            if self.dg_d4_equiv:
                g = torch.randint(D4_ORDER, (B,), device=self.device, generator=self.gen)
                g = torch.where(b["is_real"], g, torch.zeros_like(g))
                sz = int(self.spec.world_size[0])
                with torch.no_grad():
                    keys_full_use = transform_keys(b["keys_full"], g, sz)
                    mates_use = transform_actions(b["mates"], g)
                    obs_full_use = self.env_model.local_obs(keys_full_use)
                    z_codes_use = transform_z(b["z_codes"].detach(), g)
                    ctx_m, C_m, has_m = seq_masked_inputs(self.geom, obs_full_use, b["lengths"])
                    phi_full = self.env_model.sim.teammate_feats(
                        keys_full_use[:, :T].reshape(B * T, -1)
                    )[:, 1:N + 1].float().reshape(B, T, N, -1)
            else:
                mates_use = b["mates"]
                z_codes_use = b["z_codes"]
                with torch.no_grad():
                    ctx_m, C_m, has_m = seq_masked_inputs(self.geom, b["obs_full"], b["lengths"])
                    phi_full = self.env_model.sim.teammate_feats(
                        b["keys_full"][:, :T].reshape(B * T, -1)
                    )[:, 1:N + 1].float().reshape(B, T, N, -1)
            loss, _, _ = self.behavior.loss_local_channel(
                phi_full, mates_use, b["mask"], ctx_m, C_m, has_m, z_codes_use, lam_masked=lam_m,
            )
            self.opt_loc_ev.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.behavior.D_loc_ev.parameters(), 10.0)
            self.opt_loc_ev.step()
            losses.append(float(loss.item()))
        if losses:
            self.last["loss_loc_ev"] = float(np.mean(losses))

    def _update_vg(self, n_steps):
        eps = list(self.vg_replay) + list(self.vg_img_replay)
        if not eps:
            return
        B = int(self.cfg.get("vg_batch", 32))
        lengths = np.array([len(e["act"]) for e in eps], dtype=np.float64)
        pr = lengths / lengths.sum()
        dev = self.device
        Z_all = self.response.all_codes(self.behavior.Z_real).detach()
        vg_z_noise = float(self.cfg.get("vg_z_noise", 0.05))
        losses = []
        for _ in range(int(n_steps)):
            ei = self.rng.choice(len(eps), size=B, p=pr)
            recs = [eps[int(i)] for i in ei]
            ts = np.array([int(self.rng.integers(len(e["act"]))) for e in recs], dtype=np.int64)
            z_list = []
            for e in recs:
                if e.get("z_code") is not None:
                    z_list.append(torch.as_tensor(e["z_code"], dtype=torch.float32, device=dev))
                else:
                    z_list.append(Z_all[int(e["anchor_idx"])])
            z_ep = torch.stack(z_list, dim=0)

            with torch.no_grad():
                keys_seq, _, s_seq, z_sg = self.Q_omega._warmup_episodes(self.env_model, self.behavior.D_G, recs, z_ep)
                row_idx = torch.arange(B, device=dev)
                t_idx = torch.as_tensor(ts, dtype=torch.long, device=dev)
                len_t = torch.as_tensor([len(e["act"]) for e in recs], dtype=torch.long, device=dev)
                keys_t = keys_seq[row_idx, t_idx]
                keys_l = torch.as_tensor(np.asarray([e["keys"][-1] for e in recs]), dtype=torch.long, device=dev)
                sd_t = s_seq[row_idx, t_idx].reshape(B, -1)
                sd_l = s_seq[row_idx, len_t].reshape(B, -1)
                feats = self.env_model.value_features(keys_t)
                feats_l = self.env_model.value_features(keys_l)
                g = torch.as_tensor(np.asarray([e["g"][t] for e, t in zip(recs, ts)]), dtype=torch.float32, device=dev)
                tail = torch.as_tensor(np.asarray([e["tail"][t] for e, t in zip(recs, ts)]), dtype=torch.float32, device=dev)
                trunc = torch.as_tensor([0.0 if e["terminated"] else 1.0 for e in recs], dtype=torch.float32, device=dev)
                v_tail = self.V_G.value_target(feats_l, z_sg, sd_l)
                if self.reward_mode == "capture":
                    v_tail = v_tail.clamp(0.0, 1.0)
                target = g + tail * trunc * v_tail

            z_noisy = z_sg + vg_z_noise * torch.randn(z_sg.shape, device=dev, generator=self.gen)
            self.V_G.train()
            pred = self.V_G.value(feats, z_noisy, sd_t)
            loss = F.mse_loss(pred, target)
            self.V_G.step_loss(loss)
            losses.append(float(loss.item()))
        if losses:
            self.last["loss_vg"] = float(np.mean(losses))

    def _train_q_omega_steps(self, n_steps):
        Z_all = self.response.all_codes(self.behavior.Z_real)
        ep_pools = self._all_ep_pools()
        plan_eps = list(self.vg_replay) if (self.use_vg_mcts and self.vg_replay) else None
        losses = []
        for _ in range(int(n_steps)):
            l = self.Q_omega.train_step(
                self.env_model, self.behavior.D_G, Z_all, ep_pools,
                self.response.p_w, self.opt_q_omega,
                gamma=self.gamma, reward_scale=self.reward_scale, reward_mode=self.reward_mode,
                batch_size=int(self.cfg.get("q_omega_batch", 128)),
                ep_batch=int(self.cfg.get("q_omega_ep_batch", 16)),
                n_step=int(self.cfg.get("q_omega_nstep", 5)),
                n_mc=int(self.cfg.get("q_omega_mc", 4)),
                tau_ema=float(self.cfg.get("q_omega_tau", 0.02)),
                target_mode=self.q_omega_target_mode,
                mcts_weight=float(self.cfg.get("q_omega_mcts_weight", 0.5)),
                plan_eps=plan_eps,
                generator=self.gen,
                use_real_mates=self.use_real_mates,
            )
            if not math.isnan(l):
                losses.append(l)
        if losses:
            self.last["loss_q_omega"] = float(np.mean(losses))

    def _train_g_omega(self, n_steps):
        if n_steps <= 0 or not self.response.basis_frozen or self.response.S_ref is None:
            return
        Z_all = self.response.all_codes(self.behavior.Z_real)
        sigma0 = self.behavior.prior_sigma()
        z_pr = sigma0 * torch.randn((32, self.z_dim), device=self.device, generator=self.gen)
        with torch.no_grad():
            y_pr, _ = self.response.project(self.Q_omega, self.behavior.D_G, self.env_model, z_pr)
        loss = self.g_omega.train_steps(
            torch.cat([Z_all, z_pr], dim=0),
            torch.cat([self.response.Y_bar, y_pr], dim=0),
            self.opt_g_omega, n_steps=n_steps, generator=self.gen,
        )
        self.last["loss_g_omega"] = loss

    def _sample_ref_episodes(self):
        ref_n = int(self.cfg.get("ref_size", 512))
        ref_mode = str(self.cfg.get("ref_sample_mode", "recent_step_balanced"))
        if ref_mode == "recent_step_balanced":
            team_lists = [list(self.real_buffer.by_team[k]) for k in range(self.K_r)]
            max_eps_per_team = max(4, int(self.cfg.get("ref_max_episodes", 64)) // max(1, self.K_r))
            S_ref, ref_raw = ResponseSpace.build_step_balanced_ref(
                team_lists, max_steps=ref_n, max_recent_eps_per_team=max_eps_per_team,
                num_actions=self.dom.num_actions, num_teammates=self.dom.N,
                device=self.device, rng=self.rng,
            )
            if ref_raw:
                self._ref_raw_eps = ref_raw
            return S_ref
        selected = []
        # Interleave across teams, preferring planning + recent episodes
        by_team = [[] for _ in range(self.K_r)]
        for e in self.vg_replay:
            tid = int(e.get("team_id", -1))
            if 0 <= tid < self.K_r:
                by_team[tid].append(e)
        for k in range(self.K_r):
            for e in self.real_buffer.by_team[k]:
                by_team[k].append(e)
        max_len = max((len(lst) for lst in by_team), default=0)
        for idx in range(max_len):
            for lst in by_team:
                if idx < len(lst):
                    selected.append(lst[idx])
        if not selected:
            return None
        self._ref_raw_eps = [
            {"keys": e["keys"], "mates": e["mates"]}
            for e in selected[:64] if len(e.get("mates", ())) > 0
        ]
        return ResponseSpace.build_ref_episodes(
            selected, max_steps=ref_n, num_actions=self.dom.num_actions,
            num_teammates=self.dom.N, device=self.device,
        )

    def _upgrade_svd_basis(self):
        S_ref = self._sample_ref_episodes()
        if S_ref is None:
            return
        Z_all = self.response.all_codes(self.behavior.Z_real)
        periodic = bool(self.cfg.get("svd_periodic_refit", False))
        self.response.fit_svd(
            self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
            self.response.p_w, S_ref, reset_scale=True,
            global_step=self.total_steps, freeze_basis=(not periodic),
        )
        self.response.svd_refits += 1
        self.svd_upgraded = True
        self._train_g_omega(int(self.cfg.get("g_omega_steps", 60)))
        self._train_local_actor = None

    @torch.no_grad()
    def _estimate_regret(self, Z_cand):
        """r(z) = E[V_G(s_0, z, 0)] - G_loc(z) via fast batched GPU rollouts (no MCTS)."""
        if not self.init_keys or len(Z_cand) == 0:
            return np.zeros(len(Z_cand), dtype=np.float32)
        dev = self.device
        E = int(self.cfg.get("variant_regret_episodes", 4))
        H = min(40, int(self.cfg.get("img_horizon", 40)))
        C = int(Z_cand.shape[0])
        R = C * E
        z_rep = Z_cand.detach().repeat_interleave(E, dim=0)
        init_list = list(self.init_keys)
        k0_idx = self.rng.integers(len(init_list), size=R)
        cur = torch.stack([init_list[int(i)] for i in k0_idx], dim=0).to(dev)

        self.V_G.eval()
        self.Q_omega.eval()
        s_eval = self._ql_s_net()
        s_eval.eval()
        self.Q_L.eval()
        self.behavior.D_G.eval()

        sd0 = torch.zeros(R, self.dom.N * self.dg_gru_hidden, device=dev)
        if self.use_vg_mcts:
            v0 = self.V_G.value(self.env_model.value_features(cur), z_rep, sd0)
        else:
            v0 = self.Q_omega.value_target(self.env_model.state_features(cur), sd0, z_rep)
        if self.reward_mode == "capture":
            v0 = v0.clamp(0.0, 1.0)

        Z_exec, Y_exec, pw_exec = self._exec_anchors()
        v_anc = s_eval.embed_v(Z_exec)
        h_id = torch.zeros(1, R, self.id_hidden, device=dev)
        h_c = torch.zeros(1, R, self.c_hidden, device=dev)
        prev_a = torch.zeros(R, 1, self.dom.num_actions, device=dev)
        s_dg = self.behavior.D_G.zero_state(R, device=dev)
        A = self.dom.num_actions

        ret = torch.zeros(R, device=dev)
        alive = torch.ones(R, dtype=torch.bool, device=dev)
        disc = 1.0
        for _ in range(H):
            if not alive.any():
                break
            o = self.env_model.local_obs(cur)[:, None]
            h_id_out, h_id = s_eval.encode_history(o, prev_a, h_id)
            if self.shared_local_gru:
                uQ = h_id_out
            else:
                uQ, h_c = encode_q_seq(self.Q_L, o, prev_a, h_c)
            if self.infer_mode == "direct_regression":
                y_h, _, _ = posterior_expectation(
                    s_eval, h_id_out[:, 0], Z_exec, Y_exec, pw_exec, kappa=0.0, infer_mode=self.infer_mode,
                )
                q_vals = q_head(self.Q_L, uQ[:, 0], y_h)
            else:
                w = posterior_weights(
                    s_eval, h_id_out[:, 0], Z_exec, pw_exec, v_anc=v_anc,
                    K_r=self.K_r, post_img_max=self.post_img_max,
                )
                q_vals = q_posterior_exact(self.Q_L, uQ[:, 0], Y_exec, w)
            a = q_vals.argmax(dim=-1)
            prev_a = F.one_hot(a[:, None], A).float()

            tm_f = self.env_model.teammate_features(cur)
            mates, _ = self.behavior.D_G.sample_from_state(tm_f, s_dg, z_rep, generator=self.gen)
            s_dg = self.behavior.D_G.advance_step(tm_f, F.one_hot(mates, A).float(), z_rep, s_dg)
            cur, r_step, tm_step, _ = self.env_model.step(
                cur, torch.cat([a[:, None], mates], dim=-1), reward_mode=self.reward_mode,
                reward_scale=self.reward_scale, return_disagreement=False, generator=self.gen,
            )
            ret += disc * r_step * alive.float()
            alive &= ~tm_step
            disc *= self.gamma

        sd_end = s_dg.reshape(R, -1)
        if self.use_vg_mcts:
            tail = self.V_G.value(self.env_model.value_features(cur), z_rep, sd_end)
        else:
            tail = self.Q_omega.value_target(self.env_model.state_features(cur), sd_end, z_rep)
        if self.reward_mode == "capture":
            tail = tail.clamp(0.0, 1.0)
        g_loc = ret + disc * alive.float() * tail
        return (v0 - g_loc).reshape(C, E).mean(dim=1).cpu().numpy()

    def _imagine_vg_plans(self, n_episodes):
        """Lightweight CPU MCTS planning episodes on Z_img to ground V_G on imagined anchors."""
        if n_episodes <= 0 or not self.init_keys or self.response.K_g == 0:
            return
        env_snap = self.env_model.snapshot(reward_mode=self.reward_mode, reward_scale=self.reward_scale)
        ndec = self._numpy_dec()
        vg_f = self.V_G.numpy()
        fs = self.dom.fast_sim()
        img_planner = RecUCTPlanner(
            iterations=int(self.cfg.get("vg_img_mcts_iterations", 80)),
            cp=self.planner.cp, gamma=self.gamma,
            max_depth=self.planner.max_depth, rollout_depth=self.planner.rollout_depth,
            num_actions=self.dom.num_actions,
            value_clip=((0.0, 1.0) if self.reward_mode == "capture" else None),
        )
        Z_img = self.response.Z_img.detach().cpu().numpy()
        H = int(self.cfg.get("img_horizon", 40))
        init_list = list(self.init_keys)
        total_steps = 0
        for _ in range(int(n_episodes)):
            ig = int(self.rng.integers(self.response.K_g))
            z_g = Z_img[ig]
            ai = self.K_r + ig
            team = DualLatentTeamSim(
                ndec.at(z_g), fs, self.spec.world_size, self.spec.view_radius, self.dom.feat_scale, self.spec.env,
            )
            key = tuple(int(v) for v in init_list[int(self.rng.integers(len(init_list)))].numpy())
            sd = team.zero()
            vg_f.set_cond(z_g)
            leaf = lambda st_key, st_sd: vg_f(fs.value_features(st_key), st_sd)
            keys, acts, rew, mates_l, term = [key], [], [], [], False
            for _ in range(H):
                a, _, _ = img_planner.search(key, env_snap, team, sd, self.rng,
                                             leaf_value=leaf, tracker=team, root_sd=sd)
                cum = np.cumsum(team.probs(key, sd), axis=-1)
                u = self.rng.random(len(cum))
                mates = tuple(min(int(np.searchsorted(c, x)), self.dom.num_actions - 1) for c, x in zip(cum, u))
                nk, r, term = env_snap.step(key, (a,) + mates, self.rng)
                sd = team.advance(key, sd, mates)
                key = nk
                keys.append(key)
                acts.append(a)
                rew.append(float(r))
                mates_l.append(mates)
                if term:
                    break
            T = len(acts)
            if T < 2:
                continue
            g = np.zeros(T, dtype=np.float32)
            acc = 0.0
            for t in range(T - 1, -1, -1):
                acc = rew[t] + self.gamma * acc
                g[t] = acc
            self.vg_img_replay.append({
                "keys": np.asarray(keys, dtype=np.int64),
                "act": np.asarray(acts, dtype=np.int64),
                "rew": np.asarray(rew, dtype=np.float32),
                "mates": np.asarray(mates_l, dtype=np.int64).reshape(T, self.dom.N),
                "terminated": bool(term),
                "anchor_idx": ai,
                "z_code": z_g.astype(np.float32),
                "g": g,
                "tail": (self.gamma ** np.arange(T, 0, -1)).astype(np.float32),
            })
            self.vg_img_replay_steps += T
            total_steps += T
        cap = int(self.cfg.get("vg_img_memory_steps", 15000))
        while self.vg_img_replay_steps > cap:
            self.vg_img_replay_steps -= len(self.vg_img_replay.popleft()["act"])
        if total_steps > 0:
            self._update_vg(min(total_steps, 32))

    @torch.no_grad()
    def _calibrate_u_trunc(self):
        if len(self.real_buffer) == 0 or self.env_model.E <= 1:
            return
        eps = self.real_buffer.sample(min(8, len(self.real_buffer)), hist_frac=0.0, rng=self.rng)
        if not eps:
            return
        keys_l, tids_l = [], []
        for e in eps:
            keys_l.append(torch.as_tensor(e["keys"][:-1], dtype=torch.long, device=self.device))
            tids_l.extend([e["team_id"]] * len(e["mates"]))
        keys = torch.cat(keys_l, dim=0)
        tids = torch.as_tensor(tids_l, dtype=torch.long, device=self.device)
        z = self.behavior.Z_real[tids].detach()
        s0 = self.behavior.D_G.zero_state(keys.shape[0], device=self.device)
        mates, _ = self.behavior.D_G.sample_from_state(
            self.env_model.teammate_features(keys), s0, z, generator=self.gen,
        )
        a_l = torch.randint(self.dom.num_actions, (keys.shape[0], 1), device=self.device, generator=self.gen)
        _, u = self.env_model.predict_and_disagreement(keys, torch.cat([a_l, mates], dim=-1))
        self.u_trunc = max(0.05, float(self.cfg.get("u_trunc_mult", 3.0)) * float(torch.quantile(u, 0.95).item()))

    @torch.no_grad()
    def _generate_imagined_episodes(self, n_episodes, explore_eps=None):
        """Roll out complete imagined local episodes in M_hat from real initial states."""
        if n_episodes <= 0 or not self.init_keys:
            return
        dev = self.device
        H = int(self.cfg.get("img_horizon", 40))
        eps = float(self.cfg.get("img_eps", 0.25)) if explore_eps is None else float(explore_eps)
        Z_all = self.response.all_codes(self.behavior.Z_real)
        sigma0 = self.behavior.prior_sigma()

        z_codes, anchor_idxs = [], []
        for _ in range(n_episodes):
            u = float(self.rng.random())
            if self.response.K_g > 0:
                if self.inf_shortcut_fix:
                    p_pr = 0.10 if float(self.lambda_nce) > 0.0 else 0.0
                    if u < p_pr:
                        z_codes.append(sigma0 * torch.randn((self.z_dim,), device=dev, generator=self.gen))
                        anchor_idxs.append(-1)
                    elif u < p_pr + 0.5 * (1.0 - p_pr):
                        ai = int(self.K_r + self.rng.integers(self.response.K_g))
                        z_codes.append(Z_all[ai].detach())
                        anchor_idxs.append(ai)
                    else:
                        ai = int(self.rng.integers(self.response.K_r))
                        z_codes.append(Z_all[ai].detach())
                        anchor_idxs.append(ai)
                else:
                    if u < 0.50:
                        ai = int(self.K_r + self.rng.integers(self.response.K_g))
                        z_codes.append(Z_all[ai].detach())
                        anchor_idxs.append(ai)
                    elif u < 0.85:
                        ai = int(self.rng.integers(self.response.K_r))
                        z_codes.append(Z_all[ai].detach())
                        anchor_idxs.append(ai)
                    else:
                        z_codes.append(sigma0 * torch.randn((self.z_dim,), device=dev, generator=self.gen))
                        anchor_idxs.append(-1)
            else:
                if u < 0.75:
                    ai = int(self.rng.integers(self.response.K_r))
                    z_codes.append(Z_all[ai].detach())
                    anchor_idxs.append(ai)
                else:
                    z_codes.append(sigma0 * torch.randn((self.z_dim,), device=dev, generator=self.gen))
                    anchor_idxs.append(-1)
        Z_ep = torch.stack(z_codes, dim=0)

        init_list = list(self.init_keys)
        s0_idx = self.rng.integers(len(init_list), size=n_episodes)
        keys = torch.stack([init_list[i] for i in s0_idx], dim=0).to(dev)

        Z_exec, Y_exec, pw_exec = self._exec_anchors()
        v_anc_exec = self.s_net.embed_v(Z_exec)

        self.s_net.eval()
        self.Q_L.eval()
        self.behavior.D_G.eval()

        obs_seq = [self.env_model.local_obs(keys).cpu().numpy()]
        key_seq = [keys.cpu().numpy()]
        act_seq, rew_seq, mates_seq, term_seq = [], [], [], []
        active = torch.ones(n_episodes, dtype=torch.bool, device=dev)
        alive_steps = np.zeros(n_episodes, dtype=np.int64)

        h_id = torch.zeros((1, n_episodes, self.id_hidden), device=dev)
        h_c = torch.zeros((1, n_episodes, self.c_hidden), device=dev)
        prev_a = torch.zeros((n_episodes, 1, self.dom.num_actions), device=dev)
        s_dg = self.behavior.D_G.zero_state(n_episodes, device=dev)

        for t in range(H):
            if not active.any():
                break
            obs_t = self.env_model.local_obs(keys)
            h_id_out, h_id = self.s_net.encode_history(obs_t[:, None, :], prev_a, h_id)
            if self.shared_local_gru:
                uQ = h_id_out
            else:
                uQ, h_c = encode_q_seq(self.Q_L, obs_t[:, None, :], prev_a, h_c)
            if self.ql_y_source == "zero" or not self.built:
                q_vals = q_head(self.Q_L, uQ[:, 0], torch.zeros((n_episodes, self.cond_dim), device=dev))
            elif self.infer_mode == "direct_regression":
                y_h, _, _ = posterior_expectation(
                    self.s_net, h_id_out[:, 0], Z_exec, Y_exec, pw_exec, kappa=0.0, infer_mode=self.infer_mode,
                )
                q_vals = q_head(self.Q_L, uQ[:, 0], y_h)
            else:
                w = posterior_weights(
                    self.s_net, h_id_out[:, 0], Z_exec, pw_exec, v_anc=v_anc_exec,
                    K_r=self.K_r, post_img_max=self.post_img_max,
                )
                q_vals = q_posterior_exact(self.Q_L, uQ[:, 0], Y_exec, w)

            greedy_a = q_vals.argmax(dim=-1)
            rand_a = torch.randint(self.dom.num_actions, (n_episodes,), device=dev, generator=self.gen)
            do_rand = torch.rand(n_episodes, device=dev, generator=self.gen) < eps
            a_t = torch.where(do_rand, rand_a, greedy_a)

            tm_feats = self.env_model.teammate_features(keys)
            mates_t, _ = self.behavior.D_G.sample_from_state(tm_feats, s_dg, Z_ep, generator=self.gen)
            s_dg = self.behavior.D_G.advance_step(tm_feats, F.one_hot(mates_t, self.dom.num_actions).float(), Z_ep, s_dg)

            joint = torch.cat([a_t[:, None], mates_t], dim=-1)
            nxt_keys, rew_t, term_t, u_t = self.env_model.step(
                keys, joint, reward_scale=self.reward_scale, reward_mode=self.reward_mode, generator=self.gen,
            )

            high_u = (u_t > self.u_trunc) & (t >= 1)
            step_valid = active & (~high_u)
            alive_steps += step_valid.cpu().numpy().astype(np.int64)

            act_seq.append(a_t.cpu().numpy())
            rew_seq.append(rew_t.cpu().numpy())
            mates_seq.append(mates_t.cpu().numpy())
            term_seq.append((term_t & step_valid).float().cpu().numpy())
            obs_seq.append(self.env_model.local_obs(nxt_keys).cpu().numpy())
            key_seq.append(nxt_keys.cpu().numpy())

            active = step_valid & (~term_t)
            keys = nxt_keys
            prev_a = F.one_hot(a_t[:, None], self.dom.num_actions).float()

        while len(self.img_anchor_eps) < self.response.K_g:
            self.img_anchor_eps.append(deque(maxlen=256))
        added_ais = []
        for b in range(n_episodes):
            L = int(alive_steps[b])
            if L < 2:
                continue
            ai = anchor_idxs[b]
            added_ais.append(ai)
            rec = {
                "obs": np.stack([obs_seq[t][b] for t in range(L + 1)], axis=0).astype(np.float32),
                "act": np.asarray([act_seq[t][b] for t in range(L)], dtype=np.int64),
                "rew": np.asarray([rew_seq[t][b] for t in range(L)], dtype=np.float32),
                "keys": np.stack([key_seq[t][b] for t in range(L + 1)], axis=0).astype(np.int64),
                "mates": np.stack([mates_seq[t][b] for t in range(L)], axis=0).astype(np.int64),
                "term": np.asarray([term_seq[t][b] for t in range(L)], dtype=np.float32),
                "terminated": bool(term_seq[L - 1][b] > 0.5),
                "team_id": -1,
                "anchor_idx": ai,
                "z_code": Z_ep[b].detach().cpu().numpy().astype(np.float32),
                "is_real": False,
            }
            self.img_episodes.append(rec)
            if ai >= self.K_r:
                idx = ai - self.K_r
                if 0 <= idx < len(self.img_anchor_eps):
                    self.img_anchor_eps[idx].append(rec)
            elif 0 <= ai < self.K_r:
                self.real_model_eps[ai].append(rec)
            else:
                self.prior_model_eps.append(rec)
        self.response.record_imagined_episodes(added_ais)
        self.response.update_prior_weights(ramp=self._img_ramp())

    def _sample_episode_batch(self, batch_size, for_ql=False):
        if for_ql:
            self.response.update_prior_weights(ramp=self._img_ramp())
            if len(self.local_replay) > 0:
                real_pool = self.local_replay
            elif len(self.inf_real_buffer) > 0:
                real_pool = list(self.inf_real_buffer.recent)
            else:
                real_pool = list(self.real_buffer.recent)
            if not real_pool:
                return []
            non_empty_img = [b for b in self.img_anchor_eps if len(b) > 0]
            alpha_img = self._current_img_frac() if non_empty_img else 0.0
            n_img = int(self.rng.binomial(batch_size, min(1.0, max(0.0, alpha_img))))
            n_real = batch_size - n_img
            eps = [real_pool[int(i)] for i in self.rng.integers(len(real_pool), size=n_real)] if n_real > 0 else []
            for _ in range(n_img):
                bkt = non_empty_img[int(self.rng.integers(len(non_empty_img)))]
                eps.append(bkt[int(self.rng.integers(len(bkt)))])
            return eps
        return self._sample_zone3_batch(batch_size)[0]

    def _sample_zone3_batch(self, batch_size):
        if self.inf_shortcut_fix:
            K_r = self.K_r
            K_g = self.response.K_g
            K = K_r + K_g
            p_w_np = self.response.p_w.detach().cpu().numpy().astype(np.float64)
            avail = np.array(
                [1.0 if len(self.real_model_eps[k]) > 0 else 0.0 for k in range(K_r)]
                + [1.0 if len(self.img_anchor_eps[m]) > 0 else 0.0 for m in range(K_g)],
                dtype=np.float64,
            )
            q_anc = p_w_np[:K] * avail
            if float(q_anc.sum()) > 0.0:
                q_anc = q_anc / float(q_anc.sum())
            pr_avail = len(self.prior_model_eps) > 0
            has_mod_anc = float(q_anc.sum()) > 0.0
            p_pr_in_mod = (
                0.10 if (pr_avail and float(self.lambda_nce) > 0.0 and has_mod_anc)
                else (1.0 if (pr_avail and not has_mod_anc) else 0.0)
            )
            r_mod = self._inf_model_frac()
            if r_mod > 0.0 and (has_mod_anc or pr_avail):
                p_re = 1.0 - r_mod
                p_mod_anc = r_mod * (1.0 - p_pr_in_mod)
                p_pr = r_mod * p_pr_in_mod
            else:
                p_re, p_mod_anc, p_pr = 1.0, 0.0, 0.0

            probs = np.array([p_re, p_mod_anc, p_pr], dtype=np.float64)
            probs = probs / probs.sum()
            counts = self.rng.multinomial(int(batch_size), probs)
            n_re, n_mod_anc, n_pr = int(counts[0]), int(counts[1]), int(counts[2])

            real_src = self.inf_real_buffer if len(self.inf_real_buffer) > 0 else self.real_buffer
            eps = []
            if n_re > 0:
                eps.extend(real_src.sample(n_re, hist_frac=self.hist_real_frac, rng=self.rng))
            if n_mod_anc > 0 and has_mod_anc:
                ais = self.rng.choice(K, size=n_mod_anc, p=q_anc)
                for ai in ais:
                    ai_i = int(ai)
                    bkt = self.real_model_eps[ai_i] if ai_i < K_r else self.img_anchor_eps[ai_i - K_r]
                    eps.append(bkt[int(self.rng.integers(len(bkt)))])
            if n_pr > 0 and pr_avail:
                idx = self.rng.integers(len(self.prior_model_eps), size=n_pr)
                eps.extend(self.prior_model_eps[int(i)] for i in idx)

            mix_probs = {
                "real_env": float(probs[0]),
                "mod_anc": float(probs[1]),
                "prior": float(probs[2]),
                "q_anc": q_anc.tolist(),
                "p_pr_in_mod": float(p_pr_in_mod),
            }
            return eps, mix_probs

        rm_avail = [b for b in self.real_model_eps if len(b) > 0]
        im_avail = [b for b in self.img_anchor_eps if len(b) > 0] if self.response.K_g > 0 else []
        pr_avail = len(self.prior_model_eps) > 0

        r_mod = self._inf_model_frac()
        if r_mod > 0.0 and (rm_avail or im_avail or pr_avail):
            w_sub = np.array([
                0.40 if rm_avail else 0.0,
                0.45 if im_avail else 0.0,
                0.15 if pr_avail else 0.0,
            ], dtype=np.float64)
            s_sub = float(w_sub.sum())
            if s_sub > 0.0:
                w_sub = r_mod * (w_sub / s_sub)
                p_re, p_rm, p_im, p_pr = 1.0 - r_mod, float(w_sub[0]), float(w_sub[1]), float(w_sub[2])
            else:
                p_re, p_rm, p_im, p_pr = 1.0, 0.0, 0.0, 0.0
        else:
            p_re, p_rm, p_im, p_pr = 1.0, 0.0, 0.0, 0.0

        probs = np.array([p_re, p_rm, p_im, p_pr], dtype=np.float64)
        probs = probs / probs.sum()
        counts = self.rng.multinomial(int(batch_size), probs)
        n_re, n_rm, n_im, n_pr = int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3])

        real_src = self.inf_real_buffer if len(self.inf_real_buffer) > 0 else self.real_buffer
        eps = []
        if n_re > 0:
            eps.extend(real_src.sample(n_re, hist_frac=self.hist_real_frac, rng=self.rng))
        for _ in range(n_rm):
            bkt = rm_avail[int(self.rng.integers(len(rm_avail)))]
            eps.append(bkt[int(self.rng.integers(len(bkt)))])
        for _ in range(n_im):
            bkt = im_avail[int(self.rng.integers(len(im_avail)))]
            eps.append(bkt[int(self.rng.integers(len(bkt)))])
        if n_pr > 0:
            idx = self.rng.integers(len(self.prior_model_eps), size=n_pr)
            eps.extend(self.prior_model_eps[int(i)] for i in idx)

        mix_probs = {"real_env": float(probs[0]), "real_mod": float(probs[1]),
                     "img_mod": float(probs[2]), "prior": float(probs[3])}
        return eps, mix_probs

    def _compute_zone3_weights(self, T, mix_probs, pool_size=64):
        dev = self.device
        H = int(self.cfg.get("img_horizon", 40))
        decay = float(self.cfg.get("img_step_decay", 1.0))
        K_r = self.K_r
        K_g = self.response.K_g
        K = K_r + K_g

        surv_rm = [
            self._kaplan_meier_survival(list(self.real_model_eps[k]), T, H, step_decay=decay)
            for k in range(K_r)
        ]
        surv_im = [
            self._kaplan_meier_survival(list(self.img_anchor_eps[m]), T, H, step_decay=decay)
            for m in range(K_g)
        ]
        surv_pr = self._kaplan_meier_survival(list(self.prior_model_eps), T, H, step_decay=decay)

        if self.inf_shortcut_fix:
            q_anc = np.asarray(mix_probs.get("q_anc", np.zeros(K)), dtype=np.float32)
            p_pr_in_mod = float(mix_probs.get("p_pr_in_mod", 0.0))
            prior_mod_np = np.zeros((T, K), dtype=np.float32)
            for k in range(K_r):
                if q_anc[k] > 0.0:
                    prior_mod_np[:, k] = q_anc[k] * surv_rm[k]
            for m in range(K_g):
                if q_anc[K_r + m] > 0.0:
                    prior_mod_np[:, K_r + m] = q_anc[K_r + m] * surv_im[m]
            train_prior_model_t = torch.as_tensor(prior_mod_np, dtype=torch.float32, device=dev)

            prior_np = prior_mod_np * float(mix_probs.get("mod_anc", 0.0))
            p_re_k = float(mix_probs.get("real_env", 1.0)) / float(max(1, K_r))
            for k in range(K_r):
                prior_np[:, k] += p_re_k
            train_prior_t = torch.as_tensor(prior_np, dtype=torch.float32, device=dev)

            # Model-only negative pool for model-source InfoNCE
            mod_codes, mod_cols = [], []
            has_mod_anc = float(q_anc.sum()) > 0.0
            pr_avail = len(self.prior_model_eps) > 0
            if has_mod_anc or pr_avail:
                q_norm = q_anc.astype(np.float64)
                if has_mod_anc:
                    q_norm = q_norm / q_norm.sum()
                n_pr_pool = int(round(pool_size * p_pr_in_mod)) if pr_avail else 0
                n_anc_pool = pool_size - n_pr_pool if has_mod_anc else 0
                if n_anc_pool > 0:
                    ais = self.rng.choice(K, size=n_anc_pool, p=q_norm)
                    Z_all = self.response.all_codes(self.behavior.Z_real).detach()
                    for ai in ais:
                        ai_i = int(ai)
                        mod_codes.append(Z_all[ai_i])
                        mod_cols.append(surv_rm[ai_i] if ai_i < K_r else surv_im[ai_i - K_r])
                if n_pr_pool > 0:
                    idx = self.rng.integers(len(self.prior_model_eps), size=n_pr_pool)
                    for i in idx:
                        ep_p = self.prior_model_eps[int(i)]
                        mod_codes.append(torch.as_tensor(ep_p["z_code"], dtype=torch.float32, device=dev))
                        mod_cols.append(surv_pr)
            if mod_codes:
                neg_pool_model = torch.stack(mod_codes, dim=0)
                neg_weights_model = torch.as_tensor(np.stack(mod_cols, axis=1), dtype=torch.float32, device=dev)
            else:
                neg_pool_model = None
                neg_weights_model = None
            neg_pool_real = self.behavior.Z_real.detach()
            return {
                "train_prior_t": train_prior_t,
                "train_prior_model_t": train_prior_model_t,
                "neg_pool": (neg_pool_model if neg_pool_model is not None else neg_pool_real),
                "neg_weights": neg_weights_model,
                "neg_pool_real": neg_pool_real,
                "neg_pool_model": neg_pool_model,
                "neg_weights_model": neg_weights_model,
            }

        rm_avail = sum(1 for b in self.real_model_eps if len(b) > 0)
        im_avail = sum(1 for b in self.img_anchor_eps if len(b) > 0) if K_g > 0 else 0

        prior_np = np.zeros((T, K), dtype=np.float32)
        p_re_k = mix_probs["real_env"] / float(max(1, K_r))
        for k in range(K_r):
            prior_np[:, k] = p_re_k
            if mix_probs["real_mod"] > 0.0 and len(self.real_model_eps[k]) > 0 and rm_avail > 0:
                prior_np[:, k] += (mix_probs["real_mod"] / float(rm_avail)) * surv_rm[k]
        for m in range(K_g):
            if mix_probs["img_mod"] > 0.0 and len(self.img_anchor_eps[m]) > 0 and im_avail > 0:
                prior_np[:, K_r + m] = (mix_probs["img_mod"] / float(im_avail)) * surv_im[m]
        train_prior_t = torch.as_tensor(prior_np, dtype=torch.float32, device=dev)

        neg_eps, _ = self._sample_zone3_batch(pool_size)
        Z_r = self.behavior.Z_real.detach()
        codes = []
        nw_cols = []
        ones_t = np.ones(T, dtype=np.float32)
        for e in neg_eps:
            if e["z_code"] is None:
                codes.append(Z_r[e["team_id"]])
            else:
                codes.append(torch.as_tensor(e["z_code"], dtype=torch.float32, device=dev))
            if e.get("is_real", True):
                nw_cols.append(ones_t)
            else:
                ai = int(e.get("anchor_idx", -1))
                if ai >= K_r and (ai - K_r) < len(surv_im):
                    nw_cols.append(surv_im[ai - K_r])
                elif 0 <= ai < K_r:
                    nw_cols.append(surv_rm[ai])
                else:
                    nw_cols.append(surv_pr)
        neg_codes = torch.stack(codes, dim=0)
        neg_weights = torch.as_tensor(np.stack(nw_cols, axis=1), dtype=torch.float32, device=dev)
        return {
            "train_prior_t": train_prior_t,
            "train_prior_model_t": None,
            "neg_pool": neg_codes,
            "neg_weights": neg_weights,
            "neg_pool_real": None,
            "neg_pool_model": None,
            "neg_weights_model": None,
        }

    def _collate_episodes(self, eps):
        dev = self.device
        B = len(eps)
        A = self.dom.num_actions
        obs_arr, lengths = pad_sequences([e["obs"][:-1] for e in eps])
        obs_full_arr, _ = pad_sequences([e["obs"] for e in eps])
        act_arr, _ = pad_sequences([e["act"] for e in eps], dtype=np.int64)
        rew_arr, _ = pad_sequences([e["rew"] for e in eps])
        keys_full_arr, _ = pad_sequences([e["keys"] for e in eps], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in eps], dtype=np.int64)
        term_arr, _ = pad_sequences([e["term"] for e in eps])

        T = act_arr.shape[1]
        obs = torch.as_tensor(obs_arr, dtype=torch.float32, device=dev)
        obs_full = torch.as_tensor(obs_full_arr, dtype=torch.float32, device=dev)
        act = torch.as_tensor(act_arr, dtype=torch.long, device=dev)
        rew = torch.as_tensor(rew_arr, dtype=torch.float32, device=dev)
        keys_full = torch.as_tensor(keys_full_arr, dtype=torch.long, device=dev)
        mates = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
        term = torch.as_tensor(term_arr, dtype=torch.float32, device=dev)
        lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=dev)

        prev_a_full = torch.zeros((B, T + 1, A), dtype=torch.float32, device=dev)
        prev_a_full[:, 1:] = F.one_hot(act, A).float()
        prev_a = prev_a_full[:, :T]

        mask = (torch.arange(T, device=dev)[None, :] < lengths_t[:, None]).float()
        decay = float(self.cfg.get("img_step_decay", 0.97))
        t_pow = (decay ** torch.arange(T, device=dev, dtype=torch.float32))[None, :]
        is_real = torch.as_tensor([e["is_real"] for e in eps], dtype=torch.bool, device=dev)
        step_weights = torch.where(is_real[:, None], torch.ones_like(t_pow), t_pow)

        team_ids = torch.as_tensor([e["team_id"] for e in eps], dtype=torch.long, device=dev)
        anchor_idx = torch.as_tensor([e["anchor_idx"] for e in eps], dtype=torch.long, device=dev)

        z_list = []
        Z_r = self.behavior.Z_real.detach()
        for e in eps:
            if e["z_code"] is None:
                z_list.append(Z_r[e["team_id"]])
            else:
                z_list.append(torch.as_tensor(e["z_code"], dtype=torch.float32, device=dev))
        z_codes = torch.stack(z_list, dim=0)

        return {
            "obs": obs, "obs_full": obs_full, "prev_a": prev_a, "prev_a_full": prev_a_full,
            "act": act, "rew": rew, "keys_full": keys_full, "mates": mates, "term": term,
            "lengths": lengths_t, "mask": mask, "step_weights": step_weights, "is_real": is_real,
            "team_ids": team_ids, "anchor_idx": anchor_idx, "z_codes": z_codes,
        }

    def _build_neg_pool(self, pool_size=128):
        eps = self._sample_episode_batch(pool_size, for_ql=False)
        Z_r = self.behavior.Z_real.detach()
        codes = []
        for e in eps:
            if e["z_code"] is None:
                codes.append(Z_r[e["team_id"]])
            else:
                codes.append(torch.as_tensor(e["z_code"], dtype=torch.float32, device=self.device))
        return torch.stack(codes, dim=0)

    def _train_inf_steps(self, n_steps):
        if len(self.inf_real_buffer) == 0 and len(self.real_buffer) == 0:
            return
        bs = int(self.cfg.get("inf_batch", 32))
        m_neg = int(self.cfg.get("inf_negatives", 32))
        Z_anc = self.response.all_codes(self.behavior.Z_real)
        Y_bar = Z_anc if self.infer_mode == "behavior_mean" else self.response.Y_bar
        eff_dual_beta = (
            0.0
            if (self.imagination_active and bool(self.cfg.get("freeze_dg_on_imagine", True)))
            else self.dual_beta
        )

        self.s_net.train()
        self.behavior.D_L.train()
        stats = []
        for _ in range(int(n_steps)):
            eps, mix_probs = self._sample_zone3_batch(bs)
            batch = self._collate_episodes(eps)
            T = batch["act"].shape[1]
            L_bias = None
            if self.use_local_channel and self.behavior.D_loc_ev is not None:
                L_bias = sequence_L_rec(
                    self.geom, self.behavior.D_loc_ev, batch["obs_full"],
                    batch["lengths"], Z_anc, float(self.cfg.get("loglik_eps", 0.01)),
                )[:, :T]
            z3w = self._compute_zone3_weights(
                T, mix_probs, pool_size=max(bs * 2, 64),
            )
            mates_obs = (
                teammates_local_obs_from_keys(
                    batch["keys_full"][:, :T],
                    self.spec.world_size,
                    self.spec.view_radius,
                    self.dom.N,
                )
                if (self.dl_obs_weight > 0.0 and self.spec.env == "pursuit")
                else None
            )
            loss, info = compute_inf_loss(
                self.s_net, self.behavior, batch, Z_anc, Y_bar, self.response.p_w,
                z3w["neg_pool"], m_neg=m_neg, lam_ce=self.lambda_ce, lam_nce=self.lambda_nce,
                lam_y=self.lambda_y, lam_dl=self.lambda_dl,
                dual_beta=eff_dual_beta, infer_mode=self.infer_mode, L_bias=L_bias,
                generator=self.gen, train_prior_t=z3w["train_prior_t"], neg_weights=z3w["neg_weights"],
                K_r=self.K_r, shortcut_fix=self.inf_shortcut_fix,
                train_prior_model_t=z3w["train_prior_model_t"],
                neg_pool_real=z3w["neg_pool_real"],
                neg_pool_model=z3w["neg_pool_model"],
                neg_weights_model=z3w["neg_weights_model"],
                mates_obs=mates_obs,
                dl_obs_weight=self.dl_obs_weight,
            )
            self.opt_inf.zero_grad()
            if eff_dual_beta > 0.0:
                self.opt_z_dl.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.s_net.parameters()) + list(self.behavior.D_L.parameters()), 10.0,
            )
            self.opt_inf.step()
            if eff_dual_beta > 0.0:
                torch.nn.utils.clip_grad_norm_([self.behavior.Z_real], 5.0)
                self.opt_z_dl.step()
            if self.use_s_net_slow:
                self._polyak_s_net_slow()
            stats.append(info)
        for k in ("loss_ce", "loss_id", "loss_y", "loss_dl"):
            self.last[k] = float(np.mean([s[k] for s in stats]))
        self.last["tau"] = round(float(self.s_net.tau().item()), 4)
        if self.s_net.lam() is not None:
            self.last["lam_ch"] = round(float(self.s_net.lam().item()), 4)

    def _train_ql_steps(self, n_steps):
        if len(self.real_buffer) == 0:
            return
        bs = int(self.cfg.get("ql_batch", 16))
        Smax = int(self.cfg.get("q_target_states", 384))
        n_step = int(self.cfg.get("ql_nstep", 5))
        K_mc = int(self.cfg.get("q_all_samples", 4))
        M_cont = int(self.cfg.get("q_cont_samples", 4))
        chunk = int(self.cfg.get("q_target_chunk", 256))
        target_upd = int(self.cfg.get("ql_target_update", 200))

        Z_anc = self.response.all_codes(self.behavior.Z_real)
        Y_anc = Z_anc if self.infer_mode == "behavior_mean" else self.response.Y_bar
        Z_exec, Y_exec, pw_exec = self._exec_anchors()
        sigma_y = 0.0 if self.single_team_mode else self._sigma_y()

        losses = []
        for _ in range(int(n_steps)):
            eps = self._sample_episode_batch(bs, for_ql=True)
            if not eps:
                continue
            batch = self._collate_episodes(eps)
            T = batch["act"].shape[1]
            valid = batch["mask"].nonzero()
            if len(valid) == 0:
                continue
            if len(valid) > Smax:
                valid = valid[torch.randperm(len(valid), device=self.device, generator=self.gen)[:Smax]]

            L_full = None
            if (not self.single_team_mode) and self.use_local_channel and self.behavior.D_loc_ev is not None:
                L_full = sequence_L_rec(
                    self.geom, self.behavior.D_loc_ev, batch["obs_full"],
                    batch["lengths"], Z_exec, float(self.cfg.get("loglik_eps", 0.01)),
                )

            use_zero_y = (self.ql_y_source == "zero") or self.single_team_mode
            true_cond = Y_anc[batch["anchor_idx"].clamp_min(0)].detach() if (self.ql_y_source == "true" and not self.single_team_mode) else None
            targets = compute_nstep_lookahead_targets(
                self.Q_L_target, self._ql_s_net(), self.V_G, self.env_model, self.behavior.D_G,
                batch, valid, Z_exec, Y_exec, pw_exec, sigma_y=sigma_y, gamma=self.gamma,
                n_step=n_step, K=K_mc, M_cont=M_cont, chunk=chunk,
                local_channel_L=L_full, zero_cond=use_zero_y,
                u_trunc=(self.u_trunc if (self.imagination_active and bool(self.cfg.get("ql_use_u_trunc", True))) else None),
                reward_mode=self.reward_mode, true_cond=true_cond,
                reward_scale=self.reward_scale, tail_source=self.ql_tail_source,
                real_taken_action=self.ql_real_taken_action,
                shaping_weight=self.ql_shaping_weight, Q_omega=self.Q_omega, generator=self.gen,
                use_real_mates=self.use_real_mates, K_r=self.K_r, post_img_max=self.post_img_max,
            )

            with torch.no_grad():
                if use_zero_y:
                    cond = torch.zeros((batch["obs"].shape[0], T, self.cond_dim), device=self.device)
                elif self.ql_y_source == "true":
                    cond = torch.zeros((batch["obs"].shape[0], T, self.cond_dim), device=self.device)
                    has_anc = batch["anchor_idx"] >= 0
                    if has_anc.any():
                        cond[has_anc] = Y_anc[batch["anchor_idx"][has_anc]][:, None, :].expand(-1, T, -1)
                    cond = cond + sigma_y * torch.randn(cond.shape, device=self.device, generator=self.gen)
                else:
                    # Clean anchor coordinates for training Q_L (exact match to OursZR / Section 10.4 clean training)
                    has_anc = batch["anchor_idx"] >= 0
                    cond = torch.zeros((batch["obs"].shape[0], T, self.cond_dim), device=self.device)
                    if has_anc.any():
                        cond[has_anc] = Y_anc[batch["anchor_idx"][has_anc]][:, None, :].expand(-1, T, -1)
                    if (~has_anc).any():
                        if self.infer_mode == "behavior_mean":
                            non_anc_y = batch["z_codes"][~has_anc]
                        else:
                            self.g_omega.eval()
                            non_anc_y = self.g_omega(batch["z_codes"][~has_anc])
                        cond[~has_anc] = non_anc_y[:, None, :].expand(-1, T, -1)
                    cond = cond + sigma_y * torch.randn(cond.shape, device=self.device, generator=self.gen)
                cond = cond.detach()

            self.Q_L.train()
            q_all, _ = self.Q_L(batch["obs"], batch["prev_a"], cond)
            pred = q_all[valid[:, 0], valid[:, 1]]  # [S, A]
            gw = float(self.cfg.get("q_gap_weight", 1.0))
            if self.ql_real_taken_action:
                act_w = torch.ones_like(targets)
                real_s = batch["is_real"][valid[:, 0]]
                if real_s.any():
                    act_w[real_s] = float(self.ql_cf_weight)
                    taken_a = batch["act"][valid[real_s, 0], valid[real_s, 1]]
                    act_w[real_s, taken_a] = 1.0
                act_w = act_w / act_w.mean().clamp_min(1e-8)
                loss = (act_w * ((targets - pred) ** 2)).mean()
            elif gw == 1.0:
                loss = ((targets - pred) ** 2).mean()
            else:
                ym, pm = targets.mean(dim=1, keepdim=True), pred.mean(dim=1, keepdim=True)
                loss = ((ym - pm) ** 2).mean() + gw * (((targets - ym) - (pred - pm)) ** 2).mean()

            self.opt_ql.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_L.parameters(), 10.0)
            self.opt_ql.step()

            self.ql_updates += 1
            if self.ql_updates % target_upd == 0:
                hard_update(self.Q_L_target, self.Q_L)
            losses.append(float(loss.item()))
        if losses:
            self.last["loss_ql"] = float(np.mean(losses))

    def _initial_build(self):
        if self.context_only:
            self._initial_build_context()
            return
        cfg = self.cfg
        self.last.update(self.env_model.train_steps(
            int(cfg.get("init_env_steps", 200)), int(cfg.get("env_batch", 64))))
        self._train_dg_steps(int(cfg.get("init_dg_steps", 200)))
        if self.use_local_channel and (not self.single_team_mode):
            self._train_loc_ev_steps(int(cfg.get("init_loc_ev_steps", 100)))
        self._calibrate_u_trunc()

        self._train_q_omega_steps(int(cfg.get("init_q_omega_steps", 150)))
        if not self.single_team_mode:
            S_ref = self._sample_ref_episodes()
            if S_ref is not None:
                Z_all = self.response.all_codes(self.behavior.Z_real)
                self.response.update_prior_weights()
                self.response.fit_svd(
                    self.Q_omega, self.behavior.D_G, self.env_model, Z_all,
                    self.response.p_w, S_ref, reset_scale=True, global_step=self.total_steps,
                    freeze_basis=False,
                )
                self._train_g_omega(int(cfg.get("init_g_omega_steps", 100)))

            self._train_inf_steps(int(cfg.get("init_inf_steps", 200)))
            hard_update(self.s_net_slow, self.s_net)
            Z_anc = self.response.all_codes(self.behavior.Z_real)
            real_list = self.inf_real_buffer.recent_list(64) or self.real_buffer.recent_list(64)
            if self.kappa > 0.0:
                self.ood_thresh = calibrate_ood_threshold(
                    self._ql_s_net(), self.behavior, real_list, Z_anc, self.response.p_w,
                    self.spec.env, self.spec.world_size, self.spec.view_radius,
                    self.dom.N, self.dom.num_actions, self.device,
                )
        else:
            hard_update(self.s_net_slow, self.s_net)
        self._train_ql_steps(int(cfg.get("init_ql_steps", 60)))
        self.built = True
        self._train_local_actor = None

    # ------------------------------------------------------------------ Context-only ablation helpers
    def _sample_context_ref_states(self):
        ref_n = int(self.ctx_ref_size)
        states = []
        pools = [list(self.real_buffer.by_team[k]) for k in range(self.K_r) if len(self.real_buffer.by_team[k]) > 0]
        if not pools:
            return None
        for i in range(ref_n):
            pool = pools[i % len(pools)]
            ep = pool[int(self.rng.integers(len(pool)))]
            L = len(ep["act"])
            if L <= 0:
                continue
            t = int(self.rng.integers(L))
            states.append(ep["keys"][t])
        if not states:
            return None
        keys_t = torch.as_tensor(np.asarray(states, dtype=np.int64), dtype=torch.long, device=self.device)
        with torch.no_grad():
            return self.env_model.state_features(keys_t).detach()

    @torch.no_grad()
    def _sample_context_codes(self, max_eps=32):
        eps = []
        pools = [list(self.inf_real_buffer.by_team[k]) for k in range(self.K_r) if len(self.inf_real_buffer.by_team[k]) > 0]
        if not pools:
            pools = [list(self.real_buffer.by_team[k]) for k in range(self.K_r) if len(self.real_buffer.by_team[k]) > 0]
        if not pools:
            return None
        per_k = max(2, int(max_eps) // max(1, len(pools)))
        for pool in pools:
            take = min(per_k, len(pool))
            idx = self.rng.choice(len(pool), size=take, replace=False)
            eps.extend(pool[int(i)] for i in idx)
        if not eps:
            return None
        batch = self._collate_context_episodes(eps)
        self.ctx_enc.eval()
        c_seq, _, _ = self.ctx_enc.forward_seq(batch["obs"], batch["prev_a"])
        valid = (batch["mask"] > 0.5).nonzero()
        if len(valid) == 0:
            return None
        if len(valid) > 128:
            perm = torch.randperm(len(valid), device=self.device, generator=self.gen)[:128]
            valid = valid[perm]
        return c_seq[valid[:, 0], valid[:, 1]].detach()

    def _collate_context_episodes(self, eps):
        dev = self.device
        B = len(eps)
        A = self.dom.num_actions
        obs_arr, lengths = pad_sequences([e["obs"][:-1] for e in eps])
        obs_full_arr, _ = pad_sequences([e["obs"] for e in eps])
        act_arr, _ = pad_sequences([e["act"] for e in eps], dtype=np.int64)
        rew_arr, _ = pad_sequences([e["rew"] for e in eps])
        keys_full_arr, _ = pad_sequences([e["keys"] for e in eps], dtype=np.int64)
        mates_arr, _ = pad_sequences([e["mates"] for e in eps], dtype=np.int64)
        term_arr, _ = pad_sequences([e["term"] for e in eps])
        T = act_arr.shape[1]
        obs = torch.as_tensor(obs_arr, dtype=torch.float32, device=dev)
        obs_full = torch.as_tensor(obs_full_arr, dtype=torch.float32, device=dev)
        act = torch.as_tensor(act_arr, dtype=torch.long, device=dev)
        rew = torch.as_tensor(rew_arr, dtype=torch.float32, device=dev)
        keys_full = torch.as_tensor(keys_full_arr, dtype=torch.long, device=dev)
        mates = torch.as_tensor(mates_arr, dtype=torch.long, device=dev)
        term = torch.as_tensor(term_arr, dtype=torch.float32, device=dev)
        lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=dev)
        prev_a_full = torch.zeros((B, T + 1, A), dtype=torch.float32, device=dev)
        prev_a_full[:, 1:] = F.one_hot(act, A).float()
        mask = (torch.arange(T, device=dev)[None, :] < lengths_t[:, None]).float()
        return {
            "obs": obs, "obs_full": obs_full, "prev_a": prev_a_full[:, :T], "prev_a_full": prev_a_full,
            "act": act, "rew": rew, "keys_full": keys_full, "mates": mates, "term": term,
            "lengths": lengths_t, "mask": mask,
        }

    def _fit_context_svd(self, reset_scale=True):
        sf_ref = self._sample_context_ref_states() if (reset_scale or self.ctx_response.sf_ref is None) else None
        C_codes = self._sample_context_codes(max_eps=32)
        if C_codes is None or C_codes.shape[0] < 2:
            return
        self.ctx_response.fit_svd(self.Q_omega, C_codes, sf_ref=sf_ref,
                                  reset_scale=reset_scale, global_step=self.total_steps)
        self._train_local_actor = None

    def _refresh_context_svd(self):
        if self.ctx_response.sf_ref is None or self.ctx_response.V_d is None:
            self._fit_context_svd(reset_scale=True)
            return
        C_codes = self._sample_context_codes(max_eps=32)
        if C_codes is None or C_codes.shape[0] < 2:
            return
        refit = self.ctx_response.refresh_basis(
            self.Q_omega, C_codes,
            ema_alpha=float(self.cfg.get("y_ema_alpha", 0.1)),
            energy_loss_thresh=float(self.cfg.get("svd_refit_energy_loss", 0.40)),
            cooldown=int(self.cfg.get("svd_refit_cooldown", 50000)),
            global_step=self.total_steps,
            periodic_refit=bool(self.cfg.get("svd_periodic_refit", True)),
            refit_every=int(self.cfg.get("svd_refit_every", 50000)),
            recenter_a_bar=bool(self.cfg.get("svd_recenter_a_bar", True)),
        )
        if refit:
            self._train_local_actor = None

    def _train_q_omega_context_steps(self, n_steps):
        """All-action env_model lookahead (default 1-step) with REAL trajectory teammate actions.
        MSE loss jointly trains Q_omega.net and ContextEncoder."""
        if len(self.real_buffer) == 0:
            return
        dev = self.device
        A = self.dom.num_actions
        ep_bs = int(self.cfg.get("q_omega_ep_batch", 16))
        bs = int(self.cfg.get("q_omega_batch", 96))
        n_mc = int(self.cfg.get("q_omega_mc", 4))
        tau_ema = float(self.cfg.get("q_omega_tau", 0.02))
        n_step = max(1, int(self.cfg.get("ctx_q_omega_nstep", self.cfg.get("ctx_nstep", 1))))
        losses = []
        for _ in range(int(n_steps)):
            eps = self.real_buffer.sample(ep_bs, hist_frac=self.hist_real_frac, rng=self.rng)
            eps = [e for e in eps if len(e["act"]) > 0]
            if not eps:
                continue
            batch = self._collate_context_episodes(eps)
            valid = (batch["mask"] > 0.5).nonzero()
            if len(valid) == 0:
                continue
            if len(valid) > bs:
                perm = torch.randperm(len(valid), device=dev, generator=self.gen)[:bs]
                valid = valid[perm]
            bi, ti = valid[:, 0], valid[:, 1]
            S = len(bi)

            with torch.no_grad():
                self.ctx_enc.eval()
                c_seq_ng, h_seq, _ = self.ctx_enc.forward_seq(batch["obs"], batch["prev_a"])
                h_t = h_seq[bi, ti]  # [S, H]
                keys_t = batch["keys_full"][bi, ti]

                SM = S * n_mc
                R = SM * A
                rep = lambda x: x.repeat_interleave(n_mc * A, 0)
                crn = lambda x: x.reshape(SM, *x.shape[2:]).repeat_interleave(A, 0)

                if n_step == 1:
                    mates_t = batch["mates"][bi, ti]  # REAL teammate actions [S, N]
                    cur = rep(keys_t)
                    mates_rep = rep(mates_t)
                    h_rep = rep(h_t)[None].contiguous()
                    a_cur = torch.arange(A, device=dev).repeat(SM)

                    u_dir, order = self.env_model.draw_noise((S, n_mc), generator=self.gen)
                    mem_e = int(torch.randint(self.env_model.E, (1,), device=dev, generator=self.gen).item())
                    u_rep = crn(u_dir) if u_dir is not None else None
                    ord_rep = crn(order) if order is not None else None

                    nxt, r_step, tm_step, _ = self.env_model.step(
                        cur, torch.cat([a_cur[:, None], mates_rep], dim=-1),
                        reward_scale=self.reward_scale, reward_mode=self.reward_mode,
                        member_idx=mem_e, u_dir=u_rep, order=ord_rep,
                        return_disagreement=False, generator=self.gen,
                    )
                    o_nxt = self.env_model.local_obs(nxt)
                    pv_nxt = F.one_hot(a_cur, A).float()
                    c_nxt, _ = self.ctx_enc.step(o_nxt, pv_nxt, h_rep)
                    sf_nxt = self.env_model.state_features(nxt)
                    a_star = self.Q_omega(sf_nxt, None, c_nxt).argmax(dim=-1, keepdim=True)
                    v_nxt = self.Q_omega.forward_target(sf_nxt, None, c_nxt).gather(-1, a_star).squeeze(-1)
                    if self.reward_mode == "capture":
                        v_nxt = v_nxt.clamp(0.0, 1.0)
                    target_q = (r_step + self.gamma * (~tm_step).float() * v_nxt).reshape(S, n_mc, A).mean(dim=1)
                else:
                    cur = rep(keys_t)
                    h_cur = rep(h_t)[None].contiguous()
                    c_cur = rep(c_seq_ng[bi, ti])
                    alive = torch.ones(R, dtype=torch.bool, device=dev)
                    ret = torch.zeros(R, dtype=torch.float32, device=dev)
                    disc = torch.ones(R, dtype=torch.float32, device=dev)
                    t_max_m = batch["mates"].shape[1] - 1
                    lengths_bi = batch["lengths"][bi]
                    for step_j in range(n_step):
                        t_idx = ti + step_j
                        has_step = rep(t_idx < lengths_bi)
                        step_active = alive & has_step
                        if not step_active.any():
                            break
                        if step_j == 0:
                            a_cur = torch.arange(A, device=dev).repeat(SM)
                        else:
                            sf_cur = self.env_model.state_features(cur)
                            a_cur = self.Q_omega(sf_cur, None, c_cur).argmax(dim=-1)
                        mates_step = rep(batch["mates"][bi, t_idx.clamp(max=t_max_m)])
                        u_dir, order = self.env_model.draw_noise((S, n_mc), generator=self.gen)
                        mem_e = int(torch.randint(self.env_model.E, (1,), device=dev, generator=self.gen).item())
                        u_rep = crn(u_dir) if u_dir is not None else None
                        ord_rep = crn(order) if order is not None else None
                        nxt, r_step, tm_step, _ = self.env_model.step(
                            cur, torch.cat([a_cur[:, None], mates_step], dim=-1),
                            reward_scale=self.reward_scale, reward_mode=self.reward_mode,
                            member_idx=mem_e, u_dir=u_rep, order=ord_rep,
                            return_disagreement=False, generator=self.gen,
                        )
                        o_nxt = self.env_model.local_obs(nxt)
                        pv_nxt = F.one_hot(a_cur, A).float()
                        c_nxt, h_nxt = self.ctx_enc.step(o_nxt, pv_nxt, h_cur)
                        ret = ret + torch.where(step_active, disc * r_step, torch.zeros_like(ret))
                        cur = torch.where(step_active[:, None], nxt, cur)
                        c_cur = torch.where(step_active[:, None], c_nxt, c_cur)
                        h_cur = torch.where(step_active[None, :, None], h_nxt, h_cur)
                        disc = torch.where(step_active, disc * self.gamma, disc)
                        alive = torch.where(step_active, ~tm_step, alive)
                    sf_boot = self.env_model.state_features(cur)
                    a_star = self.Q_omega(sf_boot, None, c_cur).argmax(dim=-1, keepdim=True)
                    v_boot = self.Q_omega.forward_target(sf_boot, None, c_cur).gather(-1, a_star).squeeze(-1)
                    if self.reward_mode == "capture":
                        v_boot = v_boot.clamp(0.0, 1.0)
                    target_q = (ret + disc * alive.float() * v_boot).reshape(S, n_mc, A).mean(dim=1)

            self.ctx_enc.train()
            self.Q_omega.net.train()
            c_seq, _, _ = self.ctx_enc.forward_seq(batch["obs"], batch["prev_a"])
            c_t = c_seq[bi, ti]
            sf_t = self.env_model.state_features(keys_t)
            pred_q = self.Q_omega(sf_t, None, c_t)
            loss = ((pred_q - target_q) ** 2).mean()
            self.opt_q_omega.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.Q_omega.net.parameters()) + list(self.ctx_enc.parameters()), 10.0,
            )
            self.opt_q_omega.step()
            self.Q_omega.polyak_update(tau_ema)
            losses.append(float(loss.item()))
        if losses:
            self.last["loss_q_omega"] = float(np.mean(losses))

    def _train_ql_context_steps(self, n_steps):
        """All-action env_model lookahead (default 1-step) for Q_L using real trajectory mates + Q_omega shaping."""
        if len(self.local_replay) == 0 and len(self.real_buffer) == 0:
            return
        dev = self.device
        A = self.dom.num_actions
        bs = int(self.cfg.get("ql_batch", 16))
        Smax = int(self.cfg.get("q_target_states", 256))
        K_mc = int(self.cfg.get("q_all_samples", 4))
        target_upd = int(self.cfg.get("ql_target_update", 200))
        n_step = max(1, int(self.cfg.get("ctx_ql_nstep", self.cfg.get("ctx_nstep", 1))))
        sw = float(self.ql_shaping_weight)
        use_shaping = sw > 0.0
        do_clamp = (self.reward_mode == "capture") and (not use_shaping)
        sigma_y = self.ctx_response.last_sigma_y if self.ctx_response.basis_frozen else 0.05
        pool = self.local_replay if len(self.local_replay) > 0 else list(self.real_buffer.recent)

        losses = []
        for _ in range(int(n_steps)):
            idx = self.rng.integers(len(pool), size=bs)
            eps = [pool[int(i)] for i in idx if len(pool[int(i)]["act"]) > 0]
            if not eps:
                continue
            batch = self._collate_context_episodes(eps)
            valid = (batch["mask"] > 0.5).nonzero()
            if len(valid) == 0:
                continue
            if len(valid) > Smax:
                perm = torch.randperm(len(valid), device=dev, generator=self.gen)[:Smax]
                valid = valid[perm]
            bi, ti = valid[:, 0], valid[:, 1]
            S = len(bi)

            with torch.no_grad():
                self.ctx_enc.eval()
                self.Q_L_target.eval()
                self.Q_omega.eval()
                c_seq, h_seq, _ = self.ctx_enc.forward_seq(batch["obs"], batch["prev_a"])
                y_seq = self.ctx_response.project(self.Q_omega, c_seq)
                uQt, _ = encode_q_seq(self.Q_L_target, batch["obs_full"], batch["prev_a_full"])

                keys_t = batch["keys_full"][bi, ti]
                h_t = h_seq[bi, ti]
                hQ_t = uQt[bi, ti]
                c_t = c_seq[bi, ti]

                SM = S * K_mc
                R = SM * A
                rep = lambda x: x.repeat_interleave(K_mc * A, 0)
                crn = lambda x: x.reshape(SM, *x.shape[2:]).repeat_interleave(A, 0)

                if n_step == 1:
                    mates_t = batch["mates"][bi, ti]
                    cur = rep(keys_t)
                    mates_rep = rep(mates_t)
                    h_rep = rep(h_t)[None].contiguous()
                    hQ_rep = rep(hQ_t)[None].contiguous()
                    a_cur = torch.arange(A, device=dev).repeat(SM)

                    u_dir, order = self.env_model.draw_noise((S, K_mc), generator=self.gen)
                    mem_e = int(torch.randint(self.env_model.E, (1,), device=dev, generator=self.gen).item())
                    u_rep = crn(u_dir) if u_dir is not None else None
                    ord_rep = crn(order) if order is not None else None

                    nxt, r_step, tm_step, _ = self.env_model.step(
                        cur, torch.cat([a_cur[:, None], mates_rep], dim=-1),
                        reward_scale=self.reward_scale, reward_mode=self.reward_mode,
                        member_idx=mem_e, u_dir=u_rep, order=ord_rep,
                        return_disagreement=False, generator=self.gen,
                    )
                    o_nxt = self.env_model.local_obs(nxt)
                    pv_nxt = F.one_hot(a_cur, A).float()
                    c_nxt, _ = self.ctx_enc.step(o_nxt, pv_nxt, h_rep)
                    y_nxt = self.ctx_response.project(self.Q_omega, c_nxt)
                    if sigma_y > 0.0:
                        y_nxt = y_nxt + sigma_y * torch.randn(y_nxt.shape, device=dev, generator=self.gen)
                    uQ_nxt, _ = encode_q_seq(self.Q_L_target, o_nxt[:, None], pv_nxt[:, None], hQ_rep)
                    v_nxt = q_head(self.Q_L_target, uQ_nxt[:, 0], y_nxt).max(dim=-1).values
                    if do_clamp:
                        v_nxt = v_nxt.clamp(0.0, 1.0)

                    if use_shaping:
                        phi_cur = self.Q_omega.value_target(self.env_model.state_features(cur), None, rep(c_t))
                        phi_nxt = torch.where(
                            tm_step,
                            torch.zeros_like(phi_cur),
                            self.Q_omega.value_target(self.env_model.state_features(nxt), None, c_nxt),
                        )
                        r_eff = r_step + sw * (self.gamma * phi_nxt - phi_cur)
                    else:
                        r_eff = r_step
                    targets = (r_eff + self.gamma * (~tm_step).float() * v_nxt).reshape(S, K_mc, A).mean(dim=1)
                else:
                    cur = rep(keys_t)
                    h_cur = rep(h_t)[None].contiguous()
                    hQ_cur = rep(hQ_t)[None].contiguous()
                    c_cur = rep(c_t)
                    y_cur = rep(y_seq[bi, ti])
                    if sigma_y > 0.0:
                        y_cur = y_cur + sigma_y * torch.randn(y_cur.shape, device=dev, generator=self.gen)
                    alive = torch.ones(R, dtype=torch.bool, device=dev)
                    ret = torch.zeros(R, dtype=torch.float32, device=dev)
                    disc = torch.ones(R, dtype=torch.float32, device=dev)
                    t_max_m = batch["mates"].shape[1] - 1
                    lengths_bi = batch["lengths"][bi]
                    for step_j in range(n_step):
                        t_idx = ti + step_j
                        has_step = rep(t_idx < lengths_bi)
                        step_active = alive & has_step
                        if not step_active.any():
                            break
                        if step_j == 0:
                            a_cur = torch.arange(A, device=dev).repeat(SM)
                        else:
                            a_cur = q_head(self.Q_L_target, hQ_cur[0], y_cur).argmax(dim=-1)
                        mates_step = rep(batch["mates"][bi, t_idx.clamp(max=t_max_m)])
                        u_dir, order = self.env_model.draw_noise((S, K_mc), generator=self.gen)
                        mem_e = int(torch.randint(self.env_model.E, (1,), device=dev, generator=self.gen).item())
                        u_rep = crn(u_dir) if u_dir is not None else None
                        ord_rep = crn(order) if order is not None else None
                        nxt, r_step, tm_step, _ = self.env_model.step(
                            cur, torch.cat([a_cur[:, None], mates_step], dim=-1),
                            reward_scale=self.reward_scale, reward_mode=self.reward_mode,
                            member_idx=mem_e, u_dir=u_rep, order=ord_rep,
                            return_disagreement=False, generator=self.gen,
                        )
                        o_nxt = self.env_model.local_obs(nxt)
                        pv_nxt = F.one_hot(a_cur, A).float()
                        c_nxt, h_nxt = self.ctx_enc.step(o_nxt, pv_nxt, h_cur)
                        y_nxt = self.ctx_response.project(self.Q_omega, c_nxt)
                        if sigma_y > 0.0:
                            y_nxt = y_nxt + sigma_y * torch.randn(y_nxt.shape, device=dev, generator=self.gen)
                        _, hQ_nxt = encode_q_seq(self.Q_L_target, o_nxt[:, None], pv_nxt[:, None], hQ_cur)
                        if use_shaping:
                            phi_cur = self.Q_omega.value_target(self.env_model.state_features(cur), None, c_cur)
                            phi_nxt = torch.where(
                                tm_step,
                                torch.zeros_like(phi_cur),
                                self.Q_omega.value_target(self.env_model.state_features(nxt), None, c_nxt),
                            )
                            r_eff = r_step + sw * (self.gamma * phi_nxt - phi_cur)
                        else:
                            r_eff = r_step
                        ret = ret + torch.where(step_active, disc * r_eff, torch.zeros_like(ret))
                        cur = torch.where(step_active[:, None], nxt, cur)
                        c_cur = torch.where(step_active[:, None], c_nxt, c_cur)
                        h_cur = torch.where(step_active[None, :, None], h_nxt, h_cur)
                        hQ_cur = torch.where(step_active[None, :, None], hQ_nxt, hQ_cur)
                        y_cur = torch.where(step_active[:, None], y_nxt, y_cur)
                        disc = torch.where(step_active, disc * self.gamma, disc)
                        alive = torch.where(step_active, ~tm_step, alive)
                    v_boot = q_head(self.Q_L_target, hQ_cur[0], y_cur).max(dim=-1).values
                    if do_clamp:
                        v_boot = v_boot.clamp(0.0, 1.0)
                    targets = (ret + disc * alive.float() * v_boot).reshape(S, K_mc, A).mean(dim=1)

                cond = y_seq.detach()
                if sigma_y > 0.0:
                    cond = cond + sigma_y * torch.randn(cond.shape, device=dev, generator=self.gen)

            self.Q_L.train()
            q_all, _ = self.Q_L(batch["obs"], batch["prev_a"], cond)
            pred = q_all[bi, ti]
            loss = ((targets - pred) ** 2).mean()
            self.opt_ql.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_L.parameters(), 10.0)
            self.opt_ql.step()
            self.ql_updates += 1
            if self.ql_updates % target_upd == 0:
                hard_update(self.Q_L_target, self.Q_L)
            losses.append(float(loss.item()))
        if losses:
            self.last["loss_ql"] = float(np.mean(losses))

    def _initial_build_context(self):
        cfg = self.cfg
        self.last.update(self.env_model.train_steps(
            int(cfg.get("init_env_steps", 200)), int(cfg.get("env_batch", 64)),
        ))
        self._train_q_omega_context_steps(int(cfg.get("init_q_omega_steps", 150)))
        if not self.single_team_mode:
            self._fit_context_svd(reset_scale=True)
        self._train_ql_context_steps(int(cfg.get("init_ql_steps", 60)))
        self.built = True
        self._train_local_actor = None

    # ------------------------------------------------------------------ Evaluation & Diagnostics
    def before_checkpoint(self, global_step):
        if not self.built or global_step == 0 or self.single_team_mode:
            return
        if self.context_only:
            return
        Z_anc = self.response.all_codes(self.behavior.Z_real)
        real_list = self.inf_real_buffer.recent_list(64) or self.real_buffer.recent_list(64)
        if bool(self.cfg.get("calibrate_tau", False)):
            l_fn = None
            if self.use_local_channel and self.behavior.D_loc_ev is not None:
                l_fn = lambda eps: sequence_L_rec(
                    self.geom, self.behavior.D_loc_ev,
                    torch.as_tensor(pad_sequences([e["obs"] for e in eps])[0], dtype=torch.float32, device=self.device),
                    torch.as_tensor([len(e["act"]) for e in eps], dtype=torch.long, device=self.device),
                    Z_anc, float(self.cfg.get("loglik_eps", 0.01)),
                )
            tau = calibrate_temperature(self.s_net, real_list, Z_anc, self.response.p_w,
                                        self.dom.num_actions, self.device, steps=30, L_fn=l_fn)
            self.last["tau"] = round(tau, 4)
        else:
            self.last["tau"] = round(float(self.s_net.tau().item()), 4)

        if self.kappa > 0.0:
            self.ood_thresh = calibrate_ood_threshold(
                self._ql_s_net(), self.behavior, real_list, Z_anc, self.response.p_w,
                self.spec.env, self.spec.world_size, self.spec.view_radius,
                self.dom.N, self.dom.num_actions, self.device,
            )
            self.last["ood_thresh"] = round(self.ood_thresh, 3)
        self._compute_inference_diagnostics(real_list[-min(len(real_list), 32):], Z_anc)

    @torch.no_grad()
    def _compute_inference_diagnostics(self, eps, Z_anc):
        if not eps:
            return
        batch = self._collate_episodes(eps)
        T = batch["act"].shape[1]
        s_eval = self._ql_s_net()
        s_eval.eval()
        h_id, _ = s_eval.encode_history(batch["obs"], batch["prev_a"])
        Y_anc = Z_anc if self.infer_mode == "behavior_mean" else self.response.Y_bar
        L_bias = None
        if self.use_local_channel and self.behavior.D_loc_ev is not None:
            L_bias = sequence_L_rec(
                self.geom, self.behavior.D_loc_ev, batch["obs_full"],
                batch["lengths"], Z_anc, float(self.cfg.get("loglik_eps", 0.01)),
            )[:, :T]
        y_hat, sigma_diag, w = posterior_expectation(
            s_eval, h_id, Z_anc, Y_anc, self.response.p_w,
            kappa=0.0, infer_mode=self.infer_mode, bias=L_bias,
            K_r=self.K_r, post_img_max=self.post_img_max,
        )
        y_true = Y_anc[batch["anchor_idx"]]
        err = ((y_hat - y_true[:, None, :]) ** 2).sum(dim=-1)
        ent = -(w * w.clamp_min(1e-8).log()).sum(dim=-1)
        sig_tr = sigma_diag.sum(dim=-1)

        B = len(eps)
        L = batch["lengths"].clamp_min(1)
        idx_0 = torch.zeros(B, dtype=torch.long, device=self.device)
        idx_mid = (L - 1) // 2
        idx_end = L - 1
        rows = torch.arange(B, device=self.device)
        self.last["y_err_t0"] = round(float(err[rows, idx_0].mean().item()), 4)
        self.last["y_err_mid"] = round(float(err[rows, idx_mid].mean().item()), 4)
        self.last["y_err_end"] = round(float(err[rows, idx_end].mean().item()), 4)
        self.last["post_ent_t0"] = round(float(ent[rows, idx_0].mean().item()), 4)
        self.last["post_ent_end"] = round(float(ent[rows, idx_end].mean().item()), 4)
        self.last["sigma_tr_t0"] = round(float(sig_tr[rows, idx_0].mean().item()), 4)
        self.last["sigma_tr_end"] = round(float(sig_tr[rows, idx_end].mean().item()), 4)

    def make_eval_actor(self, condition, eval_session=None):
        if condition == "L":
            if self.context_only:
                q_om_src = self.Q_omega.target if self.ctx_response.use_target else self.Q_omega.net
                return ContextEncEvalActor(
                    to_cpu_copy(self.ctx_enc),
                    to_cpu_copy(q_om_src),
                    to_cpu_copy(self.Q_L),
                    self.ctx_response.sf_ref,
                    self.ctx_response.V_d,
                    self.ctx_response.a_bar,
                    self.ctx_response.q_scale,
                    self.dom.num_actions,
                    cond_dim=self.cond_dim,
                )
            Z_exec, Y_exec, pw_exec = self._exec_anchors()
            eff_kappa = 0.0 if self.single_team_mode else (self.kappa if self.built else 0.0)
            eff_channel = None if self.single_team_mode else self._channel(cpu=True)
            eff_y_src = "zero" if self.single_team_mode else self.ql_y_source
            return DualLatentEvalActor(
                to_cpu_copy(self._ql_s_net()),
                to_cpu_copy(self.behavior.D_L),
                to_cpu_copy(self.g_omega),
                to_cpu_copy(self.Q_L),
                Z_exec.detach().cpu(),
                Y_exec.detach().cpu(),
                pw_exec.detach().cpu(),
                self.behavior.prior_sigma(),
                self.ood_thresh,
                eff_kappa,
                self.n_particles,
                self.infer_mode,
                eff_y_src,
                self.spec.env,
                self.spec.world_size,
                self.spec.view_radius,
                self.dom.N,
                self.dom.num_actions,
                particle_steps=int(self.cfg.get("particle_steps", 5)),
                particle_lr=float(self.cfg.get("particle_lr", 0.1)),
                channel=eff_channel,
                shared_local_gru=self.shared_local_gru,
                order_to_idx=(self._order_to_idx if eff_y_src == "true" else None),
                K_r=self.K_r,
                post_img_max=self.post_img_max,
            )

        Z_real_np = self.behavior.Z_real.detach().cpu().numpy()
        ndec = self._numpy_dec()
        eta = float(self.cfg.get("eta", 0.25))
        if condition == "GL":
            Y_real = (
                Z_real_np
                if self.infer_mode == "behavior_mean"
                else self.response.Y_bar[:self.K_r].detach().cpu().numpy()
            )
            return DualLatentGLActor(
                to_cpu_copy(self.Q_L), ndec, Z_real_np, Y_real,
                self.spec.world_size, self.spec.view_radius, self.dom.feat_scale,
                self.spec.env, self.dom.N, self.dom.num_actions, eta=eta,
            )
        if condition == "G":
            use_vg = (self.cfg.get("leaf", "vg") == "vg") and (self.plan_episodes >= int(self.cfg.get("n_warm", 20)))
            planner_cfg = {
                "iterations": int(self.cfg.get("mcts_iterations", 120)),
                "cp": float(self.cfg.get("mcts_cp", 1.41)),
                "gamma": self.gamma,
                "max_depth": int(self.cfg.get("mcts_max_depth", 5)),
                "rollout_depth": int(self.cfg.get("rollout_depth", 5)),
                "num_actions": self.dom.num_actions,
                "value_clip": ((0.0, 1.0) if self.reward_mode == "capture" else None),
            }
            return DualLatentGActor(
                self.env_model.snapshot(reward_mode=self.reward_mode, reward_scale=self.reward_scale),
                self.V_G.numpy() if use_vg else None,
                ndec, Z_real_np, planner_cfg,
                self.spec.world_size, self.spec.view_radius, self.dom.feat_scale,
                self.spec.env, self.dom.N, self.dom.num_actions, eta=eta,
            )
        raise ValueError(f"Unknown eval condition: {condition}")

    def diagnostics(self):
        pred_acc = self.env_model.predator_movement_accuracy(512)
        if self.context_only:
            d = {
                "built": self.built,
                "context_only": True,
                "single_team_mode": self.single_team_mode,
                "K_r": self.K_r,
                "K_g": 0,
                "d_eff": int(self.ctx_response.d_eff),
                "svd_energy": round(self.ctx_response.last_svd_energy, 4),
                "rel_residual": round(self.ctx_response.last_rel_residual, 4),
                "svd_refits": int(self.ctx_response.svd_refits),
                "ctx_ref_size": int(self.ctx_response.sf_ref.shape[0]) if self.ctx_response.sf_ref is not None else 0,
                "recent_real_eps": len(self.real_buffer.recent),
                "local_replay_eps": len(self.local_replay),
                "eps": round(self._eps(), 3),
                "env_move_acc": round(self.env_model.movement_accuracy(), 3),
                "pred_move_acc": round(pred_acc, 4) if not math.isnan(pred_acc) else float("nan"),
            }
            d.update(self.last)
            return d
        min_ep = int(self.cfg.get("variant_min_episodes", 64))
        mcts_ms = float(np.mean(self._plan_step_times)) if self._plan_step_times else float("nan")
        s_ref_obj = self.response.S_ref
        has_ref_mask = isinstance(s_ref_obj, dict) and ("mask" in s_ref_obj)
        d = {
            "built": self.built,
            "single_team_mode": self.single_team_mode,
            "inf_shortcut_fix": self.inf_shortcut_fix,
            "shared_local_gru": self.shared_local_gru,
            "use_vg_mcts": self.use_vg_mcts,
            "use_s_net_slow": self.use_s_net_slow,
            "use_real_mates": self.use_real_mates,
            "dg_d4_equiv": self.dg_d4_equiv,
            "loc_ev_balanced_img": self.loc_ev_balanced_img,
            "post_img_max": self.post_img_max,
            "imagine_full_profile": bool(self.cfg.get("imagine_full_profile", True)),
            "ref_sample_mode": str(self.cfg.get("ref_sample_mode", "recent_step_balanced")),
            "ref_n_valid": int(s_ref_obj["mask"].sum().item()) if has_ref_mask else 0,
            "ref_n_eps": int(s_ref_obj["mask"].shape[0]) if has_ref_mask else 0,
            "imagination_active": self.imagination_active,
            "imagine_gate_mode": self.imagine_gate_mode,
            "gate_open_step": self.gate_open_step if self.gate_open_step is not None else -1,
            "gate_reason": self.gate_reason or "",
            "dg_nll_ema": round(self._dg_nll_ema, 4) if self._dg_nll_ema is not None else float("nan"),
            "dg_val_eps": len(self.dg_val_buffer),
            "dg_freeze_mode": self.dg_freeze_mode,
            "dg_frozen": bool(
                self.imagination_active
                and bool(self.cfg.get("freeze_dg_on_imagine", True))
                and self.dg_freeze_mode == "full"
            ),
            "z_frozen": bool(self.imagination_active and bool(self.cfg.get("freeze_dg_on_imagine", True))),
            "dg_acc_ema": round(self._dg_acc_ema, 4) if self._dg_acc_ema is not None else float("nan"),
            "img_frac": round(self._current_img_frac(), 4),
            "p_w_img": round(float(self.response.p_w[self.K_r:].sum().item()) if self.response.K_g > 0 else 0.0, 4),
            "K_r": self.K_r,
            "K_g": self.response.K_g,
            "K_g_mature": self.response.mature_count(min_ep),
            "plan_episodes": self.plan_episodes,
            "svd_upgraded": self.svd_upgraded,
            "d_eff": self.response.d_eff,
            "svd_energy": round(self.response.last_svd_energy, 4),
            "rel_residual": round(self.response.last_rel_residual, 4),
            "svd_refits": self.response.svd_refits,
            "svd_y_disp_rel": round(self.response.last_y_disp_rel, 4),
            "recent_real_eps": len(self.real_buffer.recent),
            "inf_real_eps": len(self.inf_real_buffer.recent),
            "hist_real_eps": len(self.real_buffer.hist),
            "local_replay_eps": len(self.local_replay),
            "vg_replay_eps": len(self.vg_replay),
            "img_eps": len(self.img_episodes),
            "real_mod_eps": sum(len(b) for b in self.real_model_eps),
            "img_anc_eps": sum(len(b) for b in self.img_anchor_eps),
            "prior_mod_eps": len(self.prior_model_eps),
            "eps": round(self._eps(), 3),
            "env_move_acc": round(self.env_model.movement_accuracy(), 3),
            "pred_move_acc": round(pred_acc, 4) if not math.isnan(pred_acc) else float("nan"),
            "mcts_ms_per_step": round(mcts_ms, 2) if not math.isnan(mcts_ms) else float("nan"),
        }
        d.update(self.last)
        return d

    def save_final(self, out_dir):
        if not bool(self.cfg.get("save_model", False)):
            return None
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "model_final.pt")
        if self.context_only:
            ctx_resp = {
                "sf_ref": self.ctx_response.sf_ref.detach().cpu() if self.ctx_response.sf_ref is not None else None,
                "V_d": self.ctx_response.V_d.detach().cpu() if self.ctx_response.V_d is not None else None,
                "a_bar": self.ctx_response.a_bar.detach().cpu() if self.ctx_response.a_bar is not None else None,
                "q_scale": float(self.ctx_response.q_scale),
                "d_eff": int(self.ctx_response.d_eff),
                "svd_refits": int(self.ctx_response.svd_refits),
                "last_svd_energy": float(self.ctx_response.last_svd_energy),
                "last_rel_residual": float(self.ctx_response.last_rel_residual),
            }
            payload = {
                "cfg": dict(self.cfg),
                "context_only": True,
                "K_r": int(self.K_r),
                "total_steps": int(self.total_steps),
                "seed": int(self.seed),
                "train_labels": list(self.train_labels),
                "train_orders": {k: list(v) for k, v in self.train_orders.items()},
                "ctx_enc": {k: v.detach().cpu() for k, v in self.ctx_enc.state_dict().items()},
                "Q_omega": {k: v.detach().cpu() for k, v in self.Q_omega.state_dict().items()},
                "Q_L": {k: v.detach().cpu() for k, v in self.Q_L.state_dict().items()},
                "env_move_nets": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.env_model.move_nets],
                "env_reward_nets": [{k: v.detach().cpu() for k, v in r.state_dict().items()} for r in self.env_model.reward_nets],
                "ctx_response": ctx_resp,
                "sample_real_eps": self.real_buffer.recent_list(64),
            }
            torch.save(payload, path)
            return path
        s_ref = None
        if self.response.S_ref is not None:
            s_ref = {k: v.detach().cpu() for k, v in self.response.S_ref.items()}
        resp_state = {
            "Z_img": self.response.Z_img.detach().cpu(),
            "img_counts": list(self.response.img_counts),
            "V_d": self.response.V_d.detach().cpu() if self.response.V_d is not None else None,
            "a_bar": self.response.a_bar.detach().cpu() if self.response.a_bar is not None else None,
            "q_scale": float(self.response.q_scale),
            "d_eff": int(self.response.d_eff),
            "p_w": self.response.p_w.detach().cpu(),
            "Y_exact": self.response.Y_exact.detach().cpu(),
            "Y_bar": self.response.Y_bar.detach().cpu(),
            "basis_frozen": bool(self.response.basis_frozen),
            "basis_permanently_frozen": bool(self.response.basis_permanently_frozen),
            "svd_refits": int(self.response.svd_refits),
            "last_svd_energy": float(self.response.last_svd_energy),
            "last_rel_residual": float(self.response.last_rel_residual),
            "S_ref": s_ref,
        }
        payload = {
            "cfg": dict(self.cfg),
            "K_r": int(self.K_r),
            "total_steps": int(self.total_steps),
            "seed": int(self.seed),
            "train_labels": list(self.train_labels),
            "train_orders": {k: list(v) for k, v in self.train_orders.items()},
            "behavior": {k: v.detach().cpu() for k, v in self.behavior.state_dict().items()},
            "V_G": {k: v.detach().cpu() for k, v in self.V_G.vg.state_dict().items()},
            "V_G_target": {k: v.detach().cpu() for k, v in self.V_G.vg_target.state_dict().items()},
            "Q_omega": {k: v.detach().cpu() for k, v in self.Q_omega.state_dict().items()},
            "g_omega": {k: v.detach().cpu() for k, v in self.g_omega.state_dict().items()},
            "s_net": {k: v.detach().cpu() for k, v in self.s_net.state_dict().items()},
            "s_net_slow": {k: v.detach().cpu() for k, v in self.s_net_slow.state_dict().items()},
            "Q_L": {k: v.detach().cpu() for k, v in self.Q_L.state_dict().items()},
            "env_move_nets": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.env_model.move_nets],
            "env_reward_nets": [{k: v.detach().cpu() for k, v in r.state_dict().items()} for r in self.env_model.reward_nets],
            "response": resp_state,
            "ref_raw_eps": list(self._ref_raw_eps[:64]),
            "sample_real_eps": self.real_buffer.recent_list(64),
            "init_keys": (torch.stack(list(self.init_keys)[-256:], dim=0).cpu() if self.init_keys else None),
            "u_trunc": float(self.u_trunc),
            "ood_thresh": float(self.ood_thresh),
            "imagination_active": bool(self.imagination_active),
            "imagination_start_step": (int(self.imagination_start_step) if self.imagination_start_step is not None else None),
            "gate_open_step": (int(self.gate_open_step) if self.gate_open_step is not None else None),
            "gate_reason": self.gate_reason,
        }
        torch.save(payload, path)
        return path
