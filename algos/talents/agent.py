"""TALENTS baseline adapted to Pursuit (§3.5.1, §3.5.3).

Phase A (0..500k): POAM-style local recurrent PPO on real training teams while collecting trajectories.
At 500k:
  1. Train recurrent VAE (z_dim=8, seq_len=50, beta 0->0.05, lowest val recon), freeze.
  2. K-means clustering on segment latent means, K chosen by silhouette in [2, 10].
  3. Fit per-cluster Gaussian (mean, regularized cov & Cholesky).
  4. Activate learnable cluster biases on actor (weight init 2.0, bias init 0) & critic (bias init 0).
  5. Train a local RecTeamDecoder (stop-grad episode z_mean) on LocalGeometry.events.
Phase B (500k..3M):
  - Pick cluster with probability proportional to inverse return rank (uniform if any unmeasured).
  - Sample z ~ N(mu_k, Sigma_k), play against decoder-generated teammates in real env.
Evaluation:
  - condition="L" (local-obs version): regret-based online cluster identification using local
    RecTeamDecoder + LocalGeometry.events (strictly ignores global state).
  - condition="G" (privileged reference only, never mixed into L averages): regret-based online
    cluster identification using GlobalBehaviorDecoder + true teammate actions.
"""
import copy
import os

import numpy as np
import torch

from algos.dual_latent.behavior_space import NumpyRecGlobalDecoder
from algos.dual_latent.env_ensemble import teammate_features_np
from algos.gen_teammates.kmeans import select_kmeans_silhouette
from algos.gen_teammates.ppo_base import GenTeammatePPOAgent
from algos.gen_teammates.vae import (
    encode_segments_mu,
    slice_episode_segments,
    train_teammate_vae,
)
from algos.ours.local_channel import LocalGeometry
from algos.ours.local_channel_rec import _ll, masked_inputs, seq_masked_inputs
from algos.ours.recurrent_models import RecTeamDecoder
from algos.common.fastsim import FastSim
from core.agent_api import EvalActor
from core.nets import pad_sequences


def _train_local_decoder(episodes, ep_z_means, train_ep_idx, val_ep_idx, spec, cfg, rng, device):
    """Train RecTeamDecoder on LocalGeometry.events conditioned on stop-grad episode z_mean."""
    dev = torch.device(device)
    N = int(spec.num_teammates)
    A = int(spec.num_actions)
    z_dim = int(cfg.get("z_dim", 8))
    gru_hidden = int(cfg.get("loc_dec_gru_hidden", 32))
    feat_scale = float(cfg.get("feat_scale", 0.25))
    eps = float(cfg.get("loc_dec_eps", 0.01))
    n_steps = int(cfg.get("loc_dec_steps", 1000))
    batch_size = int(cfg.get("loc_dec_batch", 64))
    lr = float(cfg.get("loc_dec_lr", 1e-3))

    geom = LocalGeometry(spec.world_size, spec.view_radius, N, device=dev)
    dec = RecTeamDecoder(
        latent_dim=z_dim, num_slots=N, hidden=(64, 64),
        gru_hidden=gru_hidden, feat_scale=feat_scale, feature_dim=8, num_actions=A,
    ).to(dev)
    opt = torch.optim.Adam(dec.parameters(), lr=lr)

    def _loss_on_eps(idxs):
        sub_obs = [episodes[i]["obs"] for i in idxs]
        obs_arr, lengths = pad_sequences(sub_obs)
        # lengths from pad_sequences is T+1; number of transitions is T
        steps_arr = np.maximum(lengths - 1, 0)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=dev)
        steps_t = torch.as_tensor(steps_arr, dtype=torch.long, device=dev)
        z_t = torch.as_tensor(ep_z_means[idxs], dtype=torch.float32, device=dev)
        ctx, C, has = seq_masked_inputs(geom, obs_t, steps_t)
        B, T = ctx.shape[0], ctx.shape[1]
        if T == 0:
            return None, 0.0
        ce = ctx.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        Ce = C.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        zz = z_t[:, None, :].expand(B, N, z_dim).reshape(B * N, z_dim)
        sl = torch.arange(N, device=dev).repeat(B)
        lg, _ = dec.seq(ce, Ce, zz, sl)
        ll = _ll(lg, Ce, eps).reshape(B, N, T).permute(0, 2, 1)
        hs = has.float()
        denom = hs.sum()
        if denom.item() < 1.0:
            return None, 0.0
        return -(ll * hs).sum() / denom, float(denom.item())

    tr_idx = [i for i in train_ep_idx if len(episodes[i]["obs"]) >= 2]
    val_idx = [i for i in val_ep_idx if len(episodes[i]["obs"]) >= 2]
    if not val_idx:
        val_idx = tr_idx[:min(32, len(tr_idx))]
    elif len(val_idx) > 512:
        v_pick = rng.choice(len(val_idx), size=512, replace=False)
        val_idx = [val_idx[int(i)] for i in sorted(v_pick)]

    for _ in range(n_steps):
        dec.train()
        pick = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=(len(tr_idx) < batch_size))
        loss, cnt = _loss_on_eps(pick)
        if loss is None or cnt <= 0:
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 5.0)
        opt.step()

    dec.eval()
    with torch.no_grad():
        tot_loss, tot_cnt = 0.0, 0.0
        for s0 in range(0, len(val_idx), 64):
            l_v, c_v = _loss_on_eps(val_idx[s0:s0 + 64])
            if l_v is not None and c_v > 0:
                tot_loss += float(l_v.item()) * c_v
                tot_cnt += c_v
        val_nll = tot_loss / max(tot_cnt, 1.0)

    for p in dec.parameters():
        p.requires_grad_(False)
    return dec, float(val_nll)


class TalentsEvalActor(EvalActor):
    """Picklable CPU TALENTS actor supporting condition='L' (local events) and 'G' (global ref)."""

    episode_independent = True

    def __init__(self, condition, actor, obs_dim, num_actions, n_agents,
                 world_size, view_radius, feat_scale=0.25, greedy=True,
                 cluster_means=None, loc_dec=None, glob_ndec=None,
                 loc_dec_eps=0.01, regret_eta=0.2, regret_clip=1.0):
        self.condition = str(condition)
        self.actor = actor
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.n_agents = int(n_agents)
        self.n_mates = int(n_agents) - 1
        self.world_size = tuple(int(v) for v in world_size)
        self.view_radius = int(view_radius)
        self.feat_scale = float(feat_scale)
        self.greedy = bool(greedy)
        self.loc_dec_eps = float(loc_dec_eps)
        self.regret_eta = float(regret_eta)
        self.regret_clip = float(regret_clip)

        self.cluster_means = (
            np.asarray(cluster_means, dtype=np.float64)
            if cluster_means is not None and len(cluster_means) > 0 else None
        )
        self.K = int(len(self.cluster_means)) if self.cluster_means is not None else 0
        self.loc_dec = loc_dec
        self.glob_ndec = glob_ndec
        self.geom = LocalGeometry(self.world_size, self.view_radius, self.n_mates, device="cpu")
        self.fs = FastSim(self.world_size) if self.condition == "G" else None

        self.ego_id = torch.zeros(1, self.n_agents, dtype=torch.float32)
        self.ego_id[0, 0] = 1.0
        self._z_tensor = (
            torch.as_tensor(self.cluster_means, dtype=torch.float32)
            if self.K > 0 else None
        )
        self._zdecs = (
            [self.glob_ndec.at(self.cluster_means[k]) for k in range(self.K)]
            if (self.condition == "G" and self.K > 0 and self.glob_ndec is not None) else None
        )
        self.rng = np.random.default_rng(0)
        self.reset_episode()

    def reset_team(self, seed):
        self.rng = np.random.default_rng(int(seed) % (2 ** 31))

    def reset_episode(self):
        self.h_a = self.actor.init_hidden(1)
        self.last_act = torch.zeros(1, self.num_actions, dtype=torch.float32)
        self.prev_obs = None
        self.cum_regret = np.zeros(self.K, dtype=np.float64) if self.K > 0 else None
        self.k_hat = 0 if self.K > 0 else None
        if self.K > 0 and self.condition == "L" and self.loc_dec is not None:
            self.s_loc = torch.zeros(self.K * self.n_mates, self.loc_dec.Hd, dtype=torch.float32)
        else:
            self.s_loc = None
        if self._zdecs is not None:
            self.s_glob = [zd.zero() for zd in self._zdecs]
        else:
            self.s_glob = None

    @torch.no_grad()
    def _update_local_id(self, obs_t):
        if self.K == 0 or self.loc_dec is None or self.prev_obs is None:
            self.prev_obs = obs_t
            return
        ctx, C, has, _ = masked_inputs(self.geom, self.prev_obs, obs_t)
        K, N = self.K, self.n_mates
        ce = ctx[:, None].expand(1, K, N, ctx.shape[-1]).reshape(K * N, -1)
        Ce = C[:, None].expand(1, K, N, C.shape[-1]).reshape(K * N, -1)
        zz = self._z_tensor[:, None, :].expand(K, N, self._z_tensor.shape[1]).reshape(K * N, -1)
        sl = torch.arange(N).repeat(K)
        logits = self.loc_dec.step_logits(self.s_loc, ce, zz, sl)
        ll = _ll(logits, Ce, self.loc_dec_eps).reshape(K, N)
        self.s_loc = self.loc_dec.step_state(self.s_loc, ce, Ce, zz, sl)

        has_f = has[0].float()
        n_ev = float(has_f.sum().item())
        if n_ev > 0.0:
            loss_k = (-(ll * has_f[None, :]).sum(dim=-1) / n_ev).numpy().astype(np.float64)
            regret_k = np.minimum(self.regret_clip, loss_k - loss_k.min())
            self.cum_regret += regret_k
            w = np.exp(-self.regret_eta * self.cum_regret)
            self.k_hat = int(np.argmax(w))
        self.prev_obs = obs_t

    @torch.no_grad()
    def act(self, key, obs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, self.obs_dim)
        if self.condition == "L":
            # Strictly local: ignore `key` completely.
            self._update_local_id(obs_t)
        act_in = torch.cat([obs_t, self.last_act, self.ego_id], dim=-1)
        logits, self.h_a = self.actor.forward_step(act_in, self.h_a, cluster_id=self.k_hat)
        if self.greedy:
            a = int(logits[0].argmax().item())
        else:
            probs = torch.softmax(logits[0], dim=-1).numpy()
            a = int(self.rng.choice(self.num_actions, p=probs))
        self.last_act.zero_()
        self.last_act[0, a] = 1.0
        return a

    def observe(self, key, action, mates, next_key):
        if self.condition != "G" or self._zdecs is None or self.K == 0:
            return
        feats = teammate_features_np(
            self.fs, tuple(key), self.world_size[0], self.world_size[1],
            self.view_radius, self.n_mates, self.feat_scale,
        )
        mates_arr = np.asarray(mates, dtype=np.int64)
        idx = np.arange(self.n_mates)
        losses = np.empty(self.K, dtype=np.float64)
        for k, zd in enumerate(self._zdecs):
            probs = zd.probs(self.s_glob[k], feats)
            p_taken = (1.0 - self.loc_dec_eps) * probs[idx, mates_arr] + self.loc_dec_eps / self.num_actions
            losses[k] = -float(np.mean(np.log(np.maximum(p_taken, 1e-30))))
            self.s_glob[k] = zd.advance(self.s_glob[k], feats, mates_arr)
        regret_k = np.minimum(self.regret_clip, losses - losses.min())
        self.cum_regret += regret_k
        w = np.exp(-self.regret_eta * self.cum_regret)
        self.k_hat = int(np.argmax(w))

    def episode_stats(self):
        return {"pred_cluster": int(self.k_hat) if self.k_hat is not None else -1}


class TalentsAgent(GenTeammatePPOAgent):
    name = "talents"
    conditions = ("L", "G")

    def __init__(self, cfg, spec, seed, device="cpu"):
        tcfg = dict(cfg)
        tcfg.setdefault("z_dim", 8)
        tcfg.setdefault("seq_len", 50)
        tcfg.setdefault("beta_max", 0.05)
        tcfg.setdefault("selection_mode", "min_val_recon")
        tcfg.setdefault("k_min", 2)
        tcfg.setdefault("k_max", 10)
        tcfg.setdefault("loc_dec_steps", 1000)
        tcfg.setdefault("loc_dec_batch", 64)
        tcfg.setdefault("loc_dec_lr", 1e-3)
        tcfg.setdefault("loc_dec_eps", 0.01)
        tcfg.setdefault("regret_eta", 0.2)
        tcfg.setdefault("regret_clip", 1.0)
        super().__init__(tcfg, spec, seed, device=device)

        self.z_dim = int(self.cfg["z_dim"])
        self.loc_dec = None
        self.loc_dec_val_nll = float("nan")
        self.num_clusters = 0
        self.cluster_means = None
        self.cluster_covs = None
        self.cluster_chols = None
        self.cluster_ret_sum = None
        self.cluster_ret_cnt = None
        self.cluster_team_hist = None
        self.cluster_silhouette = float("nan")

    def _on_phase_a_complete(self):
        self.vae, self.vae_stats = train_teammate_vae(
            self.phase_a_trajs, self.spec, self.cfg, self.rng, device=self.device,
        )
        # Encode all Phase A segments for clustering & episode z_mean for local decoder
        seq_len = int(self.cfg["seq_len"])
        all_segs = slice_episode_segments(self.phase_a_trajs, seq_len)
        mu_all = encode_segments_mu(
            self.vae, all_segs, self.spec, self.feat_scale, batch_size=128, device=self.device,
        )

        # K-means + silhouette selection (K in [k_min, k_max])
        km = select_kmeans_silhouette(
            mu_all,
            k_min=int(self.cfg.get("k_min", 2)),
            k_max=int(self.cfg.get("k_max", 10)),
            rng=self.rng,
        )
        K = int(km["k"])
        labels = km["labels"]
        self.num_clusters = K
        self.cluster_silhouette = float(km["silhouette"])
        self.cluster_means = np.asarray(km["centers"], dtype=np.float64)
        self.cluster_covs = np.zeros((K, self.z_dim, self.z_dim), dtype=np.float64)
        self.cluster_chols = np.zeros((K, self.z_dim, self.z_dim), dtype=np.float64)
        for k in range(K):
            pts = mu_all[labels == k]
            if len(pts) >= 2:
                cov = np.cov(pts, rowvar=False)
                if cov.ndim == 0:
                    cov = np.full((self.z_dim, self.z_dim), float(cov))
                cov = cov + 1e-4 * np.eye(self.z_dim, dtype=np.float64)
            else:
                cov = 0.05 * np.eye(self.z_dim, dtype=np.float64)
            self.cluster_covs[k] = cov
            self.cluster_chols[k] = np.linalg.cholesky(cov)

        self.cluster_ret_sum = np.zeros(K, dtype=np.float64)
        self.cluster_ret_cnt = np.zeros(K, dtype=np.int64)

        # Diagnostic-only cluster -> team_id counts (never used in training)
        hist = {}
        for seg, lab in zip(all_segs, labels):
            k_s = str(int(lab))
            t_s = str(int(seg["team_id"]))
            hist.setdefault(k_s, {})
            hist[k_s][t_s] = hist[k_s].get(t_s, 0) + 1
        self.cluster_team_hist = hist

        # Activate learnable cluster biases & register with PPO optimizers
        self.actor.set_clusters(K)
        self.critic.set_clusters(K)
        self.opt_actor.add_param_group({"params": [self.actor.bias_weight, self.actor.action_bias]})
        self.opt_critic.add_param_group({"params": [self.critic.value_bias]})

        # Average segment mu per episode for stop-grad local decoder training
        n_eps = len(self.phase_a_trajs)
        ep_z_sum = np.zeros((n_eps, self.z_dim), dtype=np.float64)
        ep_z_cnt = np.zeros((n_eps, 1), dtype=np.float64)
        for seg, mu in zip(all_segs, mu_all):
            ei = int(seg["ep_idx"])
            ep_z_sum[ei] += mu
            ep_z_cnt[ei, 0] += 1.0
        ep_z_means = ep_z_sum / np.maximum(ep_z_cnt, 1.0)

        self.loc_dec, self.loc_dec_val_nll = _train_local_decoder(
            self.phase_a_trajs, ep_z_means,
            self.vae_stats["train_ep_idx"], self.vae_stats["val_ep_idx"],
            self.spec, self.cfg, self.rng, self.device,
        )
        self.last["talents_k"] = K
        self.last["talents_sil"] = round(self.cluster_silhouette, 4)
        self.last["talents_loc_val_nll"] = round(self.loc_dec_val_nll, 5)
        self.phase_a_trajs.clear()

    def _sample_episode_z_and_cluster(self):
        K = self.num_clusters
        if np.any(self.cluster_ret_cnt == 0):
            k = int(self.rng.integers(K))
        else:
            mean_ret = self.cluster_ret_sum / self.cluster_ret_cnt
            order = np.argsort(mean_ret)  # lowest return first
            ranks = np.empty(K, dtype=np.float64)
            for pos, cid in enumerate(order):
                ranks[cid] = float(K - pos)  # inverse rank weight
            probs = ranks / ranks.sum()
            k = int(self.rng.choice(K, p=probs))
        z = self.cluster_means[k] + self.cluster_chols[k] @ self.rng.standard_normal(self.z_dim)
        return z.astype(np.float64), k

    def _on_generated_episode_end(self, cluster_id, ep_return):
        if cluster_id is not None and 0 <= int(cluster_id) < self.num_clusters:
            c = int(cluster_id)
            self.cluster_ret_sum[c] += float(ep_return)
            self.cluster_ret_cnt[c] += 1

    def make_eval_actor(self, condition, eval_session=None):
        if condition not in ("L", "G"):
            raise ValueError(f"TALENTS supports conditions ('L', 'G'), got {condition!r}")
        act_cpu = copy.deepcopy(self.actor).cpu().eval()
        for p in act_cpu.parameters():
            p.requires_grad_(False)
        loc_cpu = None
        if condition == "L" and self.loc_dec is not None:
            loc_cpu = copy.deepcopy(self.loc_dec).cpu().eval()
            for p in loc_cpu.parameters():
                p.requires_grad_(False)
        glob_ndec = (
            NumpyRecGlobalDecoder(self.vae.decoder)
            if (condition == "G" and self.vae is not None) else None
        )
        return TalentsEvalActor(
            condition=condition,
            actor=act_cpu,
            obs_dim=self.obs_dim,
            num_actions=self.num_actions,
            n_agents=self.n_agents,
            world_size=self.spec.world_size,
            view_radius=self.spec.view_radius,
            feat_scale=self.feat_scale,
            greedy=self.eval_greedy,
            cluster_means=self.cluster_means,
            loc_dec=loc_cpu,
            glob_ndec=glob_ndec,
            loc_dec_eps=float(self.cfg.get("loc_dec_eps", 0.01)),
            regret_eta=float(self.cfg.get("regret_eta", 0.2)),
            regret_clip=float(self.cfg.get("regret_clip", 1.0)),
        )

    def diagnostics(self):
        d = super().diagnostics()
        d["talents_k"] = int(self.num_clusters)
        if self.cluster_ret_cnt is not None:
            d["talents_cluster_cnt"] = [int(x) for x in self.cluster_ret_cnt]
        return d

    def save_final(self, out_dir):
        if not bool(self.cfg.get("save_model", False)):
            return None
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "model_final.pt")
        payload = {
            "cfg": dict(self.cfg),
            "seed": int(self.seed),
            "total_steps": int(self.total_steps),
            "phase_b": bool(self.phase_b),
            "num_clusters": int(self.num_clusters),
            "cluster_means": self.cluster_means,
            "cluster_covs": self.cluster_covs,
            "cluster_team_hist": self.cluster_team_hist,
            "cluster_silhouette": float(self.cluster_silhouette),
            "loc_dec_val_nll": float(self.loc_dec_val_nll),
            "vae_stats": {k: v for k, v in self.vae_stats.items() if not isinstance(v, list)},
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "vae": ({k: v.detach().cpu() for k, v in self.vae.state_dict().items()}
                    if self.vae is not None else None),
            "loc_dec": ({k: v.detach().cpu() for k, v in self.loc_dec.state_dict().items()}
                        if self.loc_dec is not None else None),
        }
        torch.save(payload, path)
        return path
