"""POAM baseline (Wang et al., NeurIPS 2024; official repo: carolinewang01/naht) for N=1.

Faithfully ports POAM from EPyMARL (`third_party/naht`) under `mpe/poam.yaml` defaults:
  - Recurrent GRU Encoder + 2-head MLP Decoder predicting uncontrolled teammates'
    local observations (MSE) and actions (CE), trained independently with Adam.
  - Recurrent Policy (`RNNPOAMAgent`) & Recurrent V-Critic (`POAMCritic`) receiving
    concat([detached_e_t, obs_t, last_action_t, agent_id_0]), trained with PPO + GAE.
  - At evaluation (`condition="L"`), strictly local: uses only ego local obs and own
    previous action (`key` is ignored).
"""
import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from core.agent_api import Agent, EvalActor
from env.pursuit.local_obs import local_obs_from_key


def _init_weights(module, weight_init, bias_init, gain=0.01):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def _init_module(m, gain=0.01):
    return _init_weights(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain)


def _init_rnn(rnn_module, use_orthogonal=True):
    for name, param in rnn_module.named_parameters():
        if "bias" in name:
            nn.init.constant_(param, 0)
        elif "weight" in name:
            if use_orthogonal:
                nn.init.orthogonal_(param)
            else:
                nn.init.xavier_uniform_(param)
    return rnn_module


class _RunningMeanStd:
    """Running mean/variance tracker matching EPyMARL `RunningMeanStd`."""

    def __init__(self, epsilon=1e-4, shape=(1,), device="cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = float(epsilon)

    @torch.no_grad()
    def update(self, arr):
        flat = arr.reshape(-1, 1)
        if flat.shape[0] < 2:
            return
        b_mean = torch.mean(flat, dim=0)
        b_var = torch.var(flat, dim=0, unbiased=False)
        b_cnt = flat.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean = self.mean + delta * b_cnt / tot
        m2 = self.var * self.count + b_var * b_cnt + (delta ** 2) * self.count * b_cnt / tot
        self.var = m2 / tot
        self.count = tot


class _MLPBase(nn.Module):
    """Port of `utils/mlp.py` (`MLPBase` + `MLPLayer` with LayerNorm + ReLU)."""

    def __init__(self, input_dim, hidden_dim, n_hidden_layers=1,
                 use_feature_norm=True, use_orthogonal=True):
        super().__init__()
        self._use_feature_norm = bool(use_feature_norm)
        init_method = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        gain = nn.init.calculate_gain("relu")

        def _lin(d_in, d_out):
            return _init_weights(
                nn.Linear(d_in, d_out), init_method, lambda x: nn.init.constant_(x, 0), gain=gain
            )

        if self._use_feature_norm:
            self.feature_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Sequential(_lin(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.fc2 = nn.ModuleList([
            nn.Sequential(_lin(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
            for _ in range(int(n_hidden_layers))
        ])

    def forward(self, x):
        if self._use_feature_norm:
            x = self.feature_norm(x)
        x = self.fc1(x)
        for layer in self.fc2:
            x = layer(x)
        return x


class PoamEncoder(nn.Module):
    """Port of `utils/encoder_decoder.py::Encoder`."""

    def __init__(self, input_dim, hidden_dim, output_dim, n_hidden_layers=1, use_orthogonal=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rnn = _init_rnn(nn.GRUCell(input_dim, self.hidden_dim), use_orthogonal)
        self.fc_list = nn.ModuleList([
            _init_module(nn.Linear(self.hidden_dim, self.hidden_dim))
            for _ in range(int(n_hidden_layers))
        ])
        self.embedding = _init_module(nn.Linear(self.hidden_dim, int(output_dim)))

    def init_hidden(self, batch_size, device=None):
        w = self.embedding.weight
        dev = w.device if device is None else device
        return torch.zeros(int(batch_size), self.hidden_dim, dtype=w.dtype, device=dev)

    def forward_step(self, x, hidden):
        h = self.rnn(x, hidden)
        h_out = h
        for fc in self.fc_list:
            h_out = F.relu(fc(h_out))
        emb = self.embedding(h_out)
        return emb, h

    def forward_seq(self, x_seq):
        """x_seq: [B, T, input_dim] -> embeddings [B, T, output_dim]."""
        B, T, _ = x_seq.shape
        h = self.init_hidden(B, device=x_seq.device)
        embs = []
        for t in range(T):
            emb, h = self.forward_step(x_seq[:, t], h)
            embs.append(emb)
        return torch.stack(embs, dim=1)


class PoamDecoder(nn.Module):
    """Port of `utils/encoder_decoder.py::Decoder` predicting teammate obs & actions."""

    def __init__(self, input_dim, hidden_dim, obs_out_dim, act_out_dim, n_hidden_layers=1):
        super().__init__()
        self.fc1 = _init_module(nn.Linear(input_dim, hidden_dim))
        self.fc1_list = nn.ModuleList([
            _init_module(nn.Linear(hidden_dim, hidden_dim)) for _ in range(int(n_hidden_layers))
        ])
        self.out1 = _init_module(nn.Linear(hidden_dim, obs_out_dim))

        self.fc2 = _init_module(nn.Linear(input_dim, hidden_dim))
        self.fc2_list = nn.ModuleList([
            _init_module(nn.Linear(hidden_dim, hidden_dim)) for _ in range(int(n_hidden_layers))
        ])
        self.out2 = _init_module(nn.Linear(hidden_dim, act_out_dim))

    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        for fc in self.fc1_list:
            h1 = F.relu(fc(h1))
        pred_obs = self.out1(h1)

        h2 = F.relu(self.fc2(x))
        for fc in self.fc2_list:
            h2 = F.relu(fc(h2))
        pred_act_logits = self.out2(h2)
        return pred_obs, pred_act_logits


class PoamActor(nn.Module):
    """Port of `RNNPOAMAgent` head for N=1 controlled agent."""

    def __init__(self, input_dim, embed_dim, hidden_dim, n_actions,
                 use_rnn=True, use_obs_norm=True, use_orthogonal=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_rnn = bool(use_rnn)
        self.base = _MLPBase(
            input_dim + embed_dim, self.hidden_dim, n_hidden_layers=1,
            use_feature_norm=use_obs_norm, use_orthogonal=use_orthogonal,
        )
        if self.use_rnn:
            self.rnn = _init_rnn(nn.GRUCell(self.hidden_dim, self.hidden_dim), use_orthogonal)
            self.rnn_norm = nn.LayerNorm(self.hidden_dim)
        else:
            self.rnn = _init_module(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.rnn_norm = None
        self.fc2 = _init_module(nn.Linear(self.hidden_dim, int(n_actions)))

    def init_hidden(self, batch_size, device=None):
        w = self.fc2.weight
        dev = w.device if device is None else device
        return torch.zeros(int(batch_size), self.hidden_dim, dtype=w.dtype, device=dev)

    def forward_step(self, emb, obs_in, h_in):
        x = F.relu(self.base(torch.cat([emb.detach(), obs_in], dim=-1)))
        if self.use_rnn:
            h_out = self.rnn(x, h_in)
            h_norm = self.rnn_norm(h_out)
        else:
            h_norm = h_out = F.relu(self.rnn(x))
        return self.fc2(h_norm), h_out

    def forward_seq(self, embs, obs_in_seq):
        """embs: [B, T, E], obs_in_seq: [B, T, D] -> logits [B, T, A]."""
        B, T, _ = obs_in_seq.shape
        h = self.init_hidden(B, device=obs_in_seq.device)
        outs = []
        for t in range(T):
            logits, h = self.forward_step(embs[:, t], obs_in_seq[:, t], h)
            outs.append(logits)
        return torch.stack(outs, dim=1)


class PoamCritic(nn.Module):
    """Port of `POAMCritic` for N=1 controlled agent."""

    def __init__(self, input_dim, embed_dim, hidden_dim,
                 use_rnn=True, use_obs_norm=True, use_orthogonal=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_rnn = bool(use_rnn)
        self.base = _MLPBase(
            input_dim + embed_dim, self.hidden_dim, n_hidden_layers=1,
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

    def init_hidden(self, batch_size, device=None):
        w = self.v_out.weight
        dev = w.device if device is None else device
        return torch.zeros(int(batch_size), self.hidden_dim, dtype=w.dtype, device=dev)

    def forward_seq(self, embs, critic_in_seq):
        """embs: [B, T, E], critic_in_seq: [B, T, D] -> values [B, T]."""
        B, T, _ = critic_in_seq.shape
        h = self.init_hidden(B, device=critic_in_seq.device)
        vals = []
        for t in range(T):
            x = self.base(torch.cat([embs[:, t].detach(), critic_in_seq[:, t]], dim=-1))
            if self.use_rnn:
                h = self.rnn(x, h)
                h_norm = self.rnn_norm(h)
            else:
                h_norm = h = self.rnn(x)
            vals.append(self.v_out(h_norm).squeeze(-1))
        return torch.stack(vals, dim=1)


class PoamEvalActor(EvalActor):
    """Strictly local POAM actor for evaluation (CPU copy, picklable for mp.Pool)."""

    condition = "L"
    episode_independent = True

    def __init__(self, encoder, actor, obs_dim, num_actions, n_agents, greedy=True):
        self.encoder = encoder
        self.actor = actor
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.n_agents = int(n_agents)
        self.greedy = bool(greedy)
        self.ego_id = torch.zeros(1, self.n_agents, dtype=torch.float32)
        self.ego_id[0, 0] = 1.0
        self.rng = np.random.default_rng(0)
        self.h_e = None
        self.h_a = None
        self.last_act = None

    def reset_team(self, seed):
        self.rng = np.random.default_rng(int(seed) % (2 ** 31))

    def reset_episode(self):
        self.h_e = self.encoder.init_hidden(1)
        self.h_a = self.actor.init_hidden(1)
        self.last_act = torch.zeros(1, self.num_actions, dtype=torch.float32)

    @torch.no_grad()
    def act(self, key, obs):
        # Strictly local: ignore `key` completely.
        obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, self.obs_dim)
        enc_in = torch.cat([obs_t, self.last_act], dim=-1)
        emb, self.h_e = self.encoder.forward_step(enc_in, self.h_e)
        act_in = torch.cat([obs_t, self.last_act, self.ego_id], dim=-1)
        logits, self.h_a = self.actor.forward_step(emb, act_in, self.h_a)
        if self.greedy:
            a = int(logits[0].argmax().item())
        else:
            probs = torch.softmax(logits[0], dim=-1).numpy()
            a = int(self.rng.choice(self.num_actions, p=probs))
        self.last_act.zero_()
        self.last_act[0, a] = 1.0
        return a


class PoamAgent(Agent):
    """On-policy POAM agent (N=1 controlled + N_mates uncontrolled teammates)."""

    name = "poam"
    conditions = ("L",)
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

        # POAM hyperparameters (matching third_party/naht/src/config/algs/mpe/poam.yaml + default_mpe_pp.yaml)
        self.hidden_dim = int(cfg.get("hidden_dim", 64))
        self.ed_hidden_dim = int(cfg.get("ed_hidden_dim", 64))
        self.embed_dim = int(cfg.get("embed_dim", 64))
        self.n_ed_hidden_layers = int(cfg.get("n_ed_hidden_layers", 1))
        self.use_rnn = bool(cfg.get("use_rnn", True))
        self.use_obs_norm = bool(cfg.get("use_obs_norm", True))
        self.use_orthogonal_init = bool(cfg.get("use_orthogonal_init", True))

        self.lr = float(cfg.get("lr", 0.0005))
        self.ed_lr = float(cfg.get("ed_lr", 0.0005))
        self.optim_eps = float(cfg.get("optim_eps", 1e-5))
        self.grad_norm_clip = float(cfg.get("grad_norm_clip", 10.0))
        self.ed_grad_norm_clip = float(cfg.get("ed_grad_norm_clip", 5.0))

        self.epochs = int(cfg.get("epochs", 5))
        self.n_minibatch = int(cfg.get("n_minibatch", 1))
        self.ed_epochs = int(cfg.get("ed_epochs", 1))
        self.n_ed_minibatch = int(cfg.get("n_ed_minibatch", 1))
        self.eps_clip = float(cfg.get("eps_clip", 0.1))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.05))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.standardise_rewards = bool(cfg.get("standardise_rewards", True))
        self.use_adv_std = bool(cfg.get("use_adv_std", True))
        self.clip_value_loss = bool(cfg.get("clip_value_loss", False))

        self.batch_episodes = int(cfg.get("batch_episodes", 128))
        self.max_batch_steps = int(cfg.get("max_batch_steps", 6400))
        self.eval_greedy = bool(cfg.get("eval_greedy", True))

        enc_in_dim = self.obs_dim + self.num_actions
        actor_in_dim = self.obs_dim + self.num_actions + self.n_agents
        dec_in_dim = self.embed_dim + self.n_agents

        self.encoder = PoamEncoder(
            enc_in_dim, self.ed_hidden_dim, self.embed_dim,
            n_hidden_layers=self.n_ed_hidden_layers, use_orthogonal=self.use_orthogonal_init,
        ).to(self.device)
        self.decoder = PoamDecoder(
            dec_in_dim, self.ed_hidden_dim, self.obs_dim, self.num_actions,
            n_hidden_layers=self.n_ed_hidden_layers,
        ).to(self.device)
        self.actor = PoamActor(
            actor_in_dim, self.embed_dim, self.hidden_dim, self.num_actions,
            use_rnn=self.use_rnn, use_obs_norm=self.use_obs_norm, use_orthogonal=self.use_orthogonal_init,
        ).to(self.device)
        self.critic = PoamCritic(
            actor_in_dim, self.embed_dim, self.hidden_dim,
            use_rnn=self.use_rnn, use_obs_norm=self.use_obs_norm, use_orthogonal=self.use_orthogonal_init,
        ).to(self.device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.lr, eps=self.optim_eps)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.lr, eps=self.optim_eps)
        self.opt_ed = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.ed_lr, eps=self.optim_eps,
        )
        self.rew_ms = _RunningMeanStd(shape=(1,), device=self.device) if self.standardise_rewards else None

        self._ego_id_vec = torch.zeros(1, self.n_agents, dtype=torch.float32, device=self.device)
        self._ego_id_vec[0, 0] = 1.0
        self._mate_id_eye = torch.eye(self.n_agents, dtype=torch.float32, device=self.device)[1:1 + self.n_mates]

        # On-policy rollout buffer and active episode state
        self.rollout_buf = []
        self.rollout_steps = 0
        self.total_steps = 0
        self.total_episodes = 0
        self.updates = 0
        self.last = {}
        self.train_labels = []
        self.train_orders = {}

        self._tr_h_e = None
        self._tr_h_a = None
        self._tr_last_act = None
        self._ep_obs = []
        self._ep_act = []
        self._ep_rew = []
        self._ep_term = []
        self._ep_mates_obs = []
        self._ep_mates_act = []

    def begin_training(self, train_labels, train_orders):
        self.train_labels = list(train_labels)
        self.train_orders = dict(train_orders) if isinstance(train_orders, dict) else {}

    def set_team(self, team_idx, label):
        pass

    @torch.no_grad()
    def act_train(self, key, obs, episode_start):
        if episode_start or self._tr_h_e is None:
            self._tr_h_e = self.encoder.init_hidden(1, device=self.device)
            self._tr_h_a = self.actor.init_hidden(1, device=self.device)
            self._tr_last_act = torch.zeros(1, self.num_actions, dtype=torch.float32, device=self.device)
            self._ep_obs = [np.asarray(obs, dtype=np.float32)]
            self._ep_act = []
            self._ep_rew = []
            self._ep_term = []
            self._ep_mates_obs = []
            self._ep_mates_act = []

        self.encoder.eval()
        self.actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, self.obs_dim)
        enc_in = torch.cat([obs_t, self._tr_last_act], dim=-1)
        emb, self._tr_h_e = self.encoder.forward_step(enc_in, self._tr_h_e)
        act_in = torch.cat([obs_t, self._tr_last_act, self._ego_id_vec], dim=-1)
        logits, self._tr_h_a = self.actor.forward_step(emb, act_in, self._tr_h_a)
        a = int(Categorical(logits=logits[0]).sample().item())
        self._tr_last_act.zero_()
        self._tr_last_act[0, a] = 1.0
        return a

    def _teammate_obs(self, key):
        if self.spec.env != "pursuit":
            raise NotImplementedError(f"PoamAgent currently supports Pursuit teammate obs, got env={self.spec.env!r}")
        ws, vr = tuple(self.spec.world_size), int(self.spec.view_radius)
        return np.stack(
            [local_obs_from_key(key, ws, vr, agent_id=j) for j in range(1, 1 + self.n_mates)],
            axis=0,
        ).astype(np.float32)

    def observe_train(self, tr, progress):
        self.total_steps += 1
        self._ep_act.append(int(tr.action))
        self._ep_rew.append(float(tr.reward))
        self._ep_term.append(1.0 if tr.terminated else 0.0)
        self._ep_obs.append(np.asarray(tr.next_obs, dtype=np.float32))
        self._ep_mates_obs.append(self._teammate_obs(tr.key))
        self._ep_mates_act.append(np.asarray(tr.mates, dtype=np.int64))

        if tr.terminated or tr.truncated:
            T = len(self._ep_act)
            if T > 0:
                ep = {
                    "obs": np.asarray(self._ep_obs, dtype=np.float32),                 # [T+1, O]
                    "act": np.asarray(self._ep_act, dtype=np.int64),                   # [T]
                    "rew": np.asarray(self._ep_rew, dtype=np.float32),                 # [T]
                    "term": np.asarray(self._ep_term, dtype=np.float32),               # [T]
                    "mates_obs": np.asarray(self._ep_mates_obs, dtype=np.float32),     # [T, N, O]
                    "mates_act": np.asarray(self._ep_mates_act, dtype=np.int64),       # [T, N]
                    "len": int(T),
                }
                self.rollout_buf.append(ep)
                self.rollout_steps += T
                self.total_episodes += 1
            if len(self.rollout_buf) >= self.batch_episodes or self.rollout_steps >= self.max_batch_steps:
                self._update()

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
        mates_obs = torch.zeros(B, T_max, self.n_mates, self.obs_dim, dtype=torch.float32, device=dev)
        mates_act = torch.zeros(B, T_max, self.n_mates, dtype=torch.long, device=dev)

        for i, e in enumerate(eps):
            L = e["len"]
            obs[i, :L + 1] = torch.as_tensor(e["obs"], device=dev)
            a_t = torch.as_tensor(e["act"], dtype=torch.long, device=dev)
            act[i, :L] = a_t
            last_act[i, 1:L + 1] = F.one_hot(a_t, self.num_actions).float()
            rew[i, :L] = torch.as_tensor(e["rew"], device=dev)
            step_mask[i, :L] = 1.0
            next_mask[i, :L] = 1.0 - torch.as_tensor(e["term"], device=dev)
            mates_obs[i, :L] = torch.as_tensor(e["mates_obs"], device=dev)
            mates_act[i, :L] = torch.as_tensor(e["mates_act"], device=dev)

        ego_id = self._ego_id_vec[None, :, :].expand(B, T_max + 1, -1)
        enc_in = torch.cat([obs, last_act], dim=-1)             # [B, T+1, O+A]
        policy_in = torch.cat([obs, last_act, ego_id], dim=-1)  # [B, T+1, O+A+N_ag]
        return {
            "B": B, "T": T_max, "enc_in": enc_in, "policy_in": policy_in,
            "act": act, "rew": rew, "step_mask": step_mask, "next_mask": next_mask,
            "mates_obs": mates_obs, "mates_act": mates_act,
        }

    def _update_ed(self, batch, idx):
        self.encoder.train()
        self.decoder.train()
        B = len(idx)
        T = batch["T"]
        enc_in = batch["enc_in"][idx, :T]         # [b, T, O+A]
        m_obs = batch["mates_obs"][idx]           # [b, T, N_m, O]
        m_act = batch["mates_act"][idx]           # [b, T, N_m]
        mask = batch["step_mask"][idx]            # [b, T]
        mask_n = mask[:, :, None].expand(B, T, self.n_mates)

        embs = self.encoder.forward_seq(enc_in)   # [b, T, E]
        embs_rep = embs[:, :, None, :].expand(B, T, self.n_mates, self.embed_dim)
        ids_rep = self._mate_id_eye[None, None, :, :].expand(B, T, self.n_mates, self.n_agents)
        dec_in = torch.cat([embs_rep, ids_rep], dim=-1)

        pred_obs, pred_act_logits = self.decoder(dec_in)
        obs_loss = ((pred_obs - m_obs) ** 2).mean(dim=-1)
        obs_loss = (obs_loss * mask_n).sum() / mask_n.sum().clamp_min(1.0)
        act_ce = F.cross_entropy(
            pred_act_logits.reshape(-1, self.num_actions), m_act.reshape(-1), reduction="none",
        ).view(B, T, self.n_mates)
        act_loss = (act_ce * mask_n).sum() / mask_n.sum().clamp_min(1.0)
        loss = obs_loss + act_loss

        self.opt_ed.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.decoder.parameters()), self.ed_grad_norm_clip,
        )
        self.opt_ed.step()
        return float(obs_loss.item()), float(act_loss.item()), float(loss.item())

    def _update(self):
        if not self.rollout_buf:
            return
        batch = self._collate_rollout()
        B, T = batch["B"], batch["T"]
        step_mask = batch["step_mask"]
        next_mask = batch["next_mask"]
        rew = batch["rew"]
        if self.rew_ms is not None:
            valid_r = rew[step_mask > 0.5]
            self.rew_ms.update(valid_r)
            rew = (rew - self.rew_ms.mean) / torch.sqrt(self.rew_ms.var.clamp_min(1e-8))

        self.encoder.eval()
        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            embs_all = self.encoder.forward_seq(batch["enc_in"])               # [B, T+1, E]
            old_values = self.critic.forward_seq(embs_all, batch["policy_in"]) # [B, T+1]
            logits_old = self.actor.forward_seq(embs_all[:, :T], batch["policy_in"][:, :T])
            old_log_probs = Categorical(logits=logits_old).log_prob(batch["act"])

            # GAE return computation (matching poam_learner.py)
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
        ed_obs_losses, ed_act_losses, ed_losses = [], [], []

        for _ in range(self.epochs):
            perm = self.rng.permutation(B)
            mb_size = max(1, B // self.n_minibatch)
            for start in range(0, B, mb_size):
                idx = torch.as_tensor(perm[start:start + mb_size], dtype=torch.long, device=self.device)
                if idx.numel() == 0:
                    continue
                with torch.no_grad():
                    mb_embs = self.encoder.forward_seq(batch["enc_in"][idx])

                # Actor update
                self.actor.train()
                logits = self.actor.forward_seq(mb_embs[:, :T], batch["policy_in"][idx, :T])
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

                # Critic update
                self.critic.train()
                curr_v = self.critic.forward_seq(mb_embs[:, :T], batch["policy_in"][idx, :T])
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

                # Encoder-Decoder update
                for _ed in range(self.ed_epochs):
                    n_sub = idx.numel()
                    ed_mb = max(1, n_sub // self.n_ed_minibatch)
                    sub_perm = idx[torch.as_tensor(self.rng.permutation(n_sub), dtype=torch.long, device=self.device)]
                    for s0 in range(0, n_sub, ed_mb):
                        ed_idx = sub_perm[s0:s0 + ed_mb]
                        ol, al, el = self._update_ed(batch, ed_idx)
                        ed_obs_losses.append(ol)
                        ed_act_losses.append(al)
                        ed_losses.append(el)

        self.updates += 1
        self.rollout_buf.clear()
        self.rollout_steps = 0
        self.last = {
            "poam_actor_loss": round(float(np.mean(act_losses)), 5) if act_losses else float("nan"),
            "poam_critic_loss": round(float(np.mean(crit_losses)), 5) if crit_losses else float("nan"),
            "poam_entropy": round(float(np.mean(ent_vals)), 5) if ent_vals else float("nan"),
            "poam_ed_obs_loss": round(float(np.mean(ed_obs_losses)), 5) if ed_obs_losses else float("nan"),
            "poam_ed_act_loss": round(float(np.mean(ed_act_losses)), 5) if ed_act_losses else float("nan"),
            "poam_ed_loss": round(float(np.mean(ed_losses)), 5) if ed_losses else float("nan"),
        }

    def before_checkpoint(self, global_step):
        pass

    def eval_candidates(self, condition, eval_session=None):
        return None

    def make_eval_actor(self, condition, eval_session=None):
        if condition != "L":
            raise ValueError(f"POAM only supports condition 'L', got {condition!r}")
        enc_cpu = copy.deepcopy(self.encoder).cpu().eval()
        act_cpu = copy.deepcopy(self.actor).cpu().eval()
        for m in (enc_cpu, act_cpu):
            for p in m.parameters():
                p.requires_grad_(False)
        return PoamEvalActor(
            enc_cpu, act_cpu, self.obs_dim, self.num_actions, self.n_agents, greedy=self.eval_greedy,
        )

    def diagnostics(self):
        d = {
            "poam_updates": int(self.updates),
            "poam_episodes": int(self.total_episodes),
            "poam_buf_eps": len(self.rollout_buf),
            "poam_buf_steps": int(self.rollout_steps),
        }
        d.update(self.last)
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
            "updates": int(self.updates),
            "encoder": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
            "decoder": {k: v.detach().cpu() for k, v in self.decoder.state_dict().items()},
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
        }
        torch.save(payload, path)
        return path
