"""Shared POAM-style recurrent PPO base for GAMMA and TALENTS (§3.5.1).

Reuses `_MLPBase`, `_RunningMeanStd`, `_init_module`, `_init_rnn` from `algos/poam/agent.py`
with `embed_dim = 0` (local history only), plus optional TALENTS cluster biases.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from algos.dual_latent.behavior_space import NumpyRecGlobalDecoder
from algos.gen_teammates.teammate import make_generated_team
from algos.poam.agent import _MLPBase, _RunningMeanStd, _init_module, _init_rnn
from core.agent_api import Agent


class LocalRecActor(nn.Module):
    """POAM-style recurrent actor without encoder embedding; optional TALENTS cluster bias."""

    def __init__(self, input_dim, hidden_dim, n_actions,
                 use_rnn=True, use_obs_norm=True, use_orthogonal=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        self.use_rnn = bool(use_rnn)
        self.base = _MLPBase(
            input_dim, self.hidden_dim, n_hidden_layers=1,
            use_feature_norm=use_obs_norm, use_orthogonal=use_orthogonal,
        )
        if self.use_rnn:
            self.rnn = _init_rnn(nn.GRUCell(self.hidden_dim, self.hidden_dim), use_orthogonal)
            self.rnn_norm = nn.LayerNorm(self.hidden_dim)
        else:
            self.rnn = _init_module(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.rnn_norm = None
        self.fc2 = _init_module(nn.Linear(self.hidden_dim, self.n_actions))

        self.num_clusters = 0
        self.bias_weight = None
        self.action_bias = None

    def set_clusters(self, k):
        """Activate TALENTS learnable cluster action bias (weight init 2.0, biases init 0.0)."""
        k = int(k)
        dev = self.fc2.weight.device
        self.num_clusters = k
        self.bias_weight = nn.Parameter(torch.tensor(2.0, dtype=torch.float32, device=dev))
        self.action_bias = nn.Parameter(torch.zeros(k, self.n_actions, dtype=torch.float32, device=dev))

    def init_hidden(self, batch_size, device=None):
        w = self.fc2.weight
        dev = w.device if device is None else device
        return torch.zeros(int(batch_size), self.hidden_dim, dtype=w.dtype, device=dev)

    def forward_step(self, obs_in, h_in, cluster_id=None):
        x = F.relu(self.base(obs_in))
        if self.use_rnn:
            h_out = self.rnn(x, h_in)
            h_norm = self.rnn_norm(h_out)
        else:
            h_norm = h_out = F.relu(self.rnn(x))
        logits = self.fc2(h_norm)
        if cluster_id is not None and self.action_bias is not None:
            logits = logits + self.bias_weight * self.action_bias[cluster_id]
        return logits, h_out

    def forward_seq(self, obs_in_seq, cluster_ids=None):
        """obs_in_seq [B, T, D], cluster_ids [B] long or None -> logits [B, T, A]."""
        B, T, _ = obs_in_seq.shape
        h = self.init_hidden(B, device=obs_in_seq.device)
        outs = []
        for t in range(T):
            logits, h = self.forward_step(obs_in_seq[:, t], h, cluster_id=cluster_ids)
            outs.append(logits)
        return torch.stack(outs, dim=1)


class LocalRecCritic(nn.Module):
    """POAM-style recurrent V-critic without encoder embedding; optional TALENTS cluster bias."""

    def __init__(self, input_dim, hidden_dim,
                 use_rnn=True, use_obs_norm=True, use_orthogonal=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_rnn = bool(use_rnn)
        self.base = _MLPBase(
            input_dim, self.hidden_dim, n_hidden_layers=1,
            use_feature_norm=use_obs_norm, use_orthogonal=use_orthogonal,
        )
        if self.use_rnn:
            self.rnn = _init_rnn(nn.GRUCell(self.hidden_dim, self.hidden_dim), use_orthogonal)
            self.rnn_norm = nn.LayerNorm(self.hidden_dim)
        else:
            self.rnn = _MLPBase(
                self.hidden_dim, self.hidden_dim, n_hidden_layers=0,
                use_feature_norm=use_obs_norm, use_orthogonal=use_orthogonal,
            )
            self.rnn_norm = None
        self.v_out = _init_module(nn.Linear(self.hidden_dim, 1), gain=1.0)

        self.num_clusters = 0
        self.value_bias = None

    def set_clusters(self, k):
        k = int(k)
        dev = self.v_out.weight.device
        self.num_clusters = k
        self.value_bias = nn.Parameter(torch.zeros(k, dtype=torch.float32, device=dev))

    def init_hidden(self, batch_size, device=None):
        w = self.v_out.weight
        dev = w.device if device is None else device
        return torch.zeros(int(batch_size), self.hidden_dim, dtype=w.dtype, device=dev)

    def forward_seq(self, critic_in_seq, cluster_ids=None):
        """critic_in_seq [B, T, D], cluster_ids [B] long or None -> values [B, T]."""
        B, T, _ = critic_in_seq.shape
        h = self.init_hidden(B, device=critic_in_seq.device)
        vals = []
        for t in range(T):
            x = self.base(critic_in_seq[:, t])
            if self.use_rnn:
                h = self.rnn(x, h)
                h_norm = self.rnn_norm(h)
            else:
                h_norm = h = self.rnn(x)
            v = self.v_out(h_norm).squeeze(-1)
            if cluster_ids is not None and self.value_bias is not None:
                v = v + self.value_bias[cluster_ids]
            vals.append(v)
        return torch.stack(vals, dim=1)


class GenTeammatePPOAgent(Agent):
    """Two-phase training loop: Phase A (real teams + collect trajectories) -> Phase B (VAE decoder teams)."""

    last_episode_kind = "local"

    def __init__(self, cfg, spec, seed, device="cpu"):
        self.cfg = dict(cfg)
        self.spec = spec
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        self.obs_dim = int(spec.obs_dim)
        self.num_actions = int(spec.num_actions)
        self.n_mates = int(spec.num_teammates)
        self.n_agents = 1 + self.n_mates
        self.gamma = float(cfg.get("gamma", spec.gamma))
        self.feat_scale = float(cfg.get("feat_scale", 0.25))

        # POAM PPO hyperparameters
        self.hidden_dim = int(cfg.get("hidden_dim", 64))
        self.use_rnn = bool(cfg.get("use_rnn", True))
        self.use_obs_norm = bool(cfg.get("use_obs_norm", True))
        self.use_orthogonal_init = bool(cfg.get("use_orthogonal_init", True))
        self.lr = float(cfg.get("lr", 0.0005))
        self.optim_eps = float(cfg.get("optim_eps", 1e-5))
        self.grad_norm_clip = float(cfg.get("grad_norm_clip", 10.0))
        self.epochs = int(cfg.get("epochs", 5))
        self.n_minibatch = int(cfg.get("n_minibatch", 1))
        self.eps_clip = float(cfg.get("eps_clip", 0.1))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.05))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.standardise_rewards = bool(cfg.get("standardise_rewards", True))
        self.use_adv_std = bool(cfg.get("use_adv_std", True))
        self.clip_value_loss = bool(cfg.get("clip_value_loss", False))
        self.batch_episodes = int(cfg.get("batch_episodes", 128))
        self.max_batch_steps = int(cfg.get("max_batch_steps", 6400))
        self.eval_greedy = bool(cfg.get("eval_greedy", True))
        self.vae_train_step = int(cfg.get("vae_train_step", 500000))

        actor_in_dim = self.obs_dim + self.num_actions + self.n_agents
        self.actor = LocalRecActor(
            actor_in_dim, self.hidden_dim, self.num_actions,
            use_rnn=self.use_rnn, use_obs_norm=self.use_obs_norm,
            use_orthogonal=self.use_orthogonal_init,
        ).to(self.device)
        self.critic = LocalRecCritic(
            actor_in_dim, self.hidden_dim,
            use_rnn=self.use_rnn, use_obs_norm=self.use_obs_norm,
            use_orthogonal=self.use_orthogonal_init,
        ).to(self.device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.lr, eps=self.optim_eps)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.lr, eps=self.optim_eps)
        self.rew_ms = _RunningMeanStd(shape=(1,), device=self.device) if self.standardise_rewards else None

        self._ego_id_vec = torch.zeros(1, self.n_agents, dtype=torch.float32, device=self.device)
        self._ego_id_vec[0, 0] = 1.0

        self.phase_b = False
        self.vae = None
        self.ndec = None
        self.vae_stats = {}
        self.phase_a_trajs = []

        self.rollout_buf = []
        self.rollout_steps = 0
        self.total_steps = 0
        self.total_episodes = 0
        self.gen_episodes = 0
        self.updates = 0
        self.last = {}
        self.train_labels = []
        self.train_orders = {}

        self._tr_h_a = None
        self._tr_last_act = None
        self._cur_cluster_id = None
        self._cur_team_id = -1
        self._ep_obs = []
        self._ep_act = []
        self._ep_rew = []
        self._ep_term = []
        self._ep_keys = []
        self._ep_mates = []
        self._ep_ret_raw = 0.0

    def begin_training(self, train_labels, train_orders):
        self.train_labels = list(train_labels)
        self.train_orders = dict(train_orders) if isinstance(train_orders, dict) else {}

    def set_team(self, team_idx, label):
        self._cur_team_id = int(team_idx)

    # Subclass hooks
    def _sample_episode_z_and_cluster(self):
        raise NotImplementedError

    def _on_phase_a_complete(self):
        raise NotImplementedError

    def _on_generated_episode_end(self, cluster_id, ep_return):
        pass

    def episode_teammates(self):
        if not self.phase_b:
            self._cur_cluster_id = None
            return None
        z, cid = self._sample_episode_z_and_cluster()
        self._cur_cluster_id = cid
        return make_generated_team(
            self.ndec, z, self.spec.world_size, self.spec.view_radius, feat_scale=self.feat_scale,
        )

    @torch.no_grad()
    def act_train(self, key, obs, episode_start):
        if episode_start or self._tr_h_a is None:
            self._tr_h_a = self.actor.init_hidden(1, device=self.device)
            self._tr_last_act = torch.zeros(1, self.num_actions, dtype=torch.float32, device=self.device)
            self._ep_obs = [np.asarray(obs, dtype=np.float32)]
            self._ep_act = []
            self._ep_rew = []
            self._ep_term = []
            self._ep_keys = []
            self._ep_mates = []
            self._ep_ret_raw = 0.0

        self.actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, self.obs_dim)
        act_in = torch.cat([obs_t, self._tr_last_act, self._ego_id_vec], dim=-1)
        logits, self._tr_h_a = self.actor.forward_step(act_in, self._tr_h_a, cluster_id=self._cur_cluster_id)
        a = int(Categorical(logits=logits[0]).sample().item())
        self._tr_last_act.zero_()
        self._tr_last_act[0, a] = 1.0
        return a

    def observe_train(self, tr, progress):
        self.total_steps += 1
        self._ep_act.append(int(tr.action))
        self._ep_rew.append(float(tr.reward))
        self._ep_term.append(1.0 if tr.terminated else 0.0)
        self._ep_obs.append(np.asarray(tr.next_obs, dtype=np.float32))
        self._ep_ret_raw += float(tr.reward)
        if not self.phase_b:
            self._ep_keys.append(np.asarray(tr.key, dtype=np.int16))
            self._ep_mates.append(np.asarray(tr.mates, dtype=np.int8))

        if tr.terminated or tr.truncated:
            T = len(self._ep_act)
            if T > 0:
                ep = {
                    "obs": np.asarray(self._ep_obs, dtype=np.float32),
                    "act": np.asarray(self._ep_act, dtype=np.int64),
                    "rew": np.asarray(self._ep_rew, dtype=np.float32),
                    "term": np.asarray(self._ep_term, dtype=np.float32),
                    "len": int(T),
                    "cluster_id": self._cur_cluster_id,
                }
                self.rollout_buf.append(ep)
                self.rollout_steps += T
                self.total_episodes += 1
                if not self.phase_b:
                    self.phase_a_trajs.append({
                        "keys": np.asarray(self._ep_keys, dtype=np.int16),
                        "mates": np.asarray(self._ep_mates, dtype=np.int8),
                        "obs": np.asarray(self._ep_obs, dtype=np.float32),
                        "team_id": int(self._cur_team_id),
                    })
                else:
                    self.gen_episodes += 1
                    self._on_generated_episode_end(self._cur_cluster_id, self._ep_ret_raw)

            if len(self.rollout_buf) >= self.batch_episodes or self.rollout_steps >= self.max_batch_steps:
                self._update()

            if (not self.phase_b) and self.total_steps >= self.vae_train_step and len(self.phase_a_trajs) >= 2:
                # Flush remaining Phase A episodes before activating cluster biases
                if self.rollout_buf:
                    self._update()
                self._on_phase_a_complete()
                self.ndec = NumpyRecGlobalDecoder(self.vae.decoder)
                self.phase_b = True
                self.last_episode_kind = "generated"

    def _collate_rollout(self):
        eps = self.rollout_buf
        B = len(eps)
        T_max = max(e["len"] for e in eps)
        dev = self.device

        obs = torch.zeros(B, T_max + 1, self.obs_dim, dtype=torch.float32, device=dev)
        last_act = torch.zeros(B, T_max + 1, self.num_actions, dtype=torch.float32, device=dev)
        act = torch.zeros(B, T_max, dtype=torch.long, device=dev)
        rew = torch.zeros(B, T_max, dtype=torch.float32, device=dev)
        step_mask = torch.zeros(B, T_max, dtype=torch.float32, device=dev)
        next_mask = torch.zeros(B, T_max, dtype=torch.float32, device=dev)
        has_c = all(e["cluster_id"] is not None for e in eps)
        cids = (
            torch.as_tensor([int(e["cluster_id"]) for e in eps], dtype=torch.long, device=dev)
            if has_c else None
        )

        for i, e in enumerate(eps):
            L = e["len"]
            obs[i, :L + 1] = torch.as_tensor(e["obs"], device=dev)
            a_t = torch.as_tensor(e["act"], dtype=torch.long, device=dev)
            act[i, :L] = a_t
            last_act[i, 1:L + 1] = F.one_hot(a_t, self.num_actions).float()
            rew[i, :L] = torch.as_tensor(e["rew"], device=dev)
            step_mask[i, :L] = 1.0
            next_mask[i, :L] = 1.0 - torch.as_tensor(e["term"], device=dev)

        ego_id = self._ego_id_vec[None, :, :].expand(B, T_max + 1, -1)
        policy_in = torch.cat([obs, last_act, ego_id], dim=-1)
        return {
            "B": B, "T": T_max, "policy_in": policy_in, "cids": cids,
            "act": act, "rew": rew, "step_mask": step_mask, "next_mask": next_mask,
        }

    def _update(self):
        if not self.rollout_buf:
            return
        batch = self._collate_rollout()
        B, T = batch["B"], batch["T"]
        step_mask = batch["step_mask"]
        next_mask = batch["next_mask"]
        cids = batch["cids"]
        rew = batch["rew"]
        if self.rew_ms is not None:
            valid_r = rew[step_mask > 0.5]
            self.rew_ms.update(valid_r)
            rew = (rew - self.rew_ms.mean) / torch.sqrt(self.rew_ms.var.clamp_min(1e-8))

        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            old_values = self.critic.forward_seq(batch["policy_in"], cluster_ids=cids)
            logits_old = self.actor.forward_seq(batch["policy_in"][:, :T], cluster_ids=cids)
            old_log_probs = Categorical(logits=logits_old).log_prob(batch["act"])

            target_returns = torch.zeros(B, T, dtype=torch.float32, device=self.device)
            gae = torch.zeros(B, dtype=torch.float32, device=self.device)
            for t in reversed(range(T)):
                delta = rew[:, t] + self.gamma * old_values[:, t + 1] * next_mask[:, t] - old_values[:, t]
                gae = delta + self.gamma * self.gae_lambda * next_mask[:, t] * gae
                target_returns[:, t] = gae + old_values[:, t]
            advantages = target_returns - old_values[:, :T]
            if self.use_adv_std:
                valid_adv = advantages[step_mask > 0.5]
                if valid_adv.numel() > 1:
                    advantages = (advantages - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-5)

        old_v_step = old_values[:, :T]
        act_losses, ent_vals, crit_losses = [], [], []

        for _ in range(self.epochs):
            perm = self.rng.permutation(B)
            mb_size = max(1, B // self.n_minibatch)
            for start in range(0, B, mb_size):
                idx = torch.as_tensor(perm[start:start + mb_size], dtype=torch.long, device=self.device)
                if idx.numel() == 0:
                    continue
                cid_sub = cids[idx] if cids is not None else None

                self.actor.train()
                logits = self.actor.forward_seq(batch["policy_in"][idx, :T], cluster_ids=cid_sub)
                dist = Categorical(logits=logits)
                log_pi = dist.log_prob(batch["act"][idx])
                entropy = dist.entropy()
                m_sub = step_mask[idx]
                m_denom = m_sub.sum().clamp_min(1.0)
                ratio = torch.exp(log_pi - old_log_probs[idx])
                adv_sub = advantages[idx]
                surr1 = ratio * adv_sub
                surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_sub
                actor_loss = -((torch.min(surr1, surr2) + self.entropy_coef * entropy) * m_sub).sum() / m_denom

                self.opt_actor.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_norm_clip)
                self.opt_actor.step()

                self.critic.train()
                curr_v = self.critic.forward_seq(batch["policy_in"][idx, :T], cluster_ids=cid_sub)
                td_err = target_returns[idx] - curr_v
                v_loss = 0.5 * (td_err ** 2)
                if self.clip_value_loss:
                    ov = old_v_step[idx]
                    clipped_v = ov + (curr_v - ov).clamp(-self.eps_clip, self.eps_clip)
                    v_loss = torch.max(v_loss, 0.5 * ((target_returns[idx] - clipped_v) ** 2))
                critic_loss = (v_loss * m_sub).sum() / m_denom

                self.opt_critic.zero_grad()
                (0.5 * critic_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_norm_clip)
                self.opt_critic.step()

                act_losses.append(float(actor_loss.item()))
                ent_vals.append(float((entropy * m_sub).sum().item() / m_denom.item()))
                crit_losses.append(float(critic_loss.item()))

        self.updates += 1
        self.rollout_buf.clear()
        self.rollout_steps = 0
        self.last.update({
            "actor_loss": round(float(np.mean(act_losses)), 5) if act_losses else float("nan"),
            "critic_loss": round(float(np.mean(crit_losses)), 5) if crit_losses else float("nan"),
            "entropy": round(float(np.mean(ent_vals)), 5) if ent_vals else float("nan"),
        })

    def before_checkpoint(self, global_step):
        pass

    def eval_candidates(self, condition, eval_session=None):
        return None

    def diagnostics(self):
        d = {
            "phase_b": bool(self.phase_b),
            "ppo_updates": int(self.updates),
            "total_episodes": int(self.total_episodes),
            "gen_episodes": int(self.gen_episodes),
        }
        for k, v in self.vae_stats.items():
            if not isinstance(v, list):
                d[k] = v
        d.update(self.last)
        return d
