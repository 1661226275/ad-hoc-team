"""RecBayes-MF (Ribeiro et al., 2026), brief reimplementation from the paper (code not released).

RecBayes = a recurrent Bayesian classifier p_hat(k | history) over known team-tasks, trained on
labelled trajectories (a_{t-1}, z_t), plus one best-response policy per class; the executed
policy is the classifier-weighted mixture (eq. 3):
        pi_t(a) = sum_k pi_k(a | history) * p_hat(k | history).
The MF variant trains the best responses with PPO. Networks follow the paper's Figure 4 with the
convolutional front-end replaced by a linear layer (our observation is a flat vector):
encoder -> GRU -> MLP with two hidden layers.

Run under our protocol (design doc 3, section 6.1): the only label available is the session
index, so each session is one class. During a session the class's best response is trained with
recurrent PPO; at every checkpoint the classifier is retrained from scratch on all trajectories
collected so far. PPO hyper-parameters are common defaults (the paper's file is not public).
"""
from collections import deque
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.agent_api import Agent, EvalActor
from core.nets import to_cpu_copy, pad_sequences


class RecurrentBody(nn.Module):
    """encoder (FC) -> GRU -> MLP with two hidden layers."""

    def __init__(self, obs_dim, hidden=64, mlp_hidden=128, num_actions=4):
        super().__init__()
        self.enc = nn.Linear(obs_dim + num_actions, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU())

    def forward(self, obs, prev_a, h0=None):
        x = F.relu(self.enc(torch.cat([obs, prev_a], dim=-1)))
        u, h = self.gru(x, h0)
        return self.mlp(u), h


class ActorCritic(nn.Module):

    def __init__(self, obs_dim, hidden=64, mlp_hidden=128, num_actions=4):
        super().__init__()
        self.num_actions = num_actions
        self.body = RecurrentBody(obs_dim, hidden, mlp_hidden, num_actions)
        self.pi = nn.Linear(mlp_hidden, num_actions)
        self.v = nn.Linear(mlp_hidden, 1)

    def forward(self, obs, prev_a, h0=None):
        x, h = self.body(obs, prev_a, h0)
        return self.pi(x), self.v(x).squeeze(-1), h


class Classifier(nn.Module):

    def __init__(self, obs_dim, num_classes, hidden=64, mlp_hidden=128, num_actions=4):
        super().__init__()
        self.body = RecurrentBody(obs_dim, hidden, mlp_hidden, num_actions)
        self.out = nn.Linear(mlp_hidden, num_classes)

    def forward(self, obs, prev_a, h0=None):
        x, h = self.body(obs, prev_a, h0)
        return self.out(x), h


class RecBayesActor(EvalActor):
    condition = "L"
    episode_independent = True

    def __init__(self, policies, classifier):
        self.policies, self.classifier = policies, classifier
        self.num_actions = policies[0].num_actions

    def reset_team(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset_episode(self):
        self.hp = [None] * len(self.policies)
        self.hc = None
        self.prev = torch.zeros(1, 1, self.num_actions)

    @torch.no_grad()
    def act(self, key, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        if self.classifier is not None and len(self.policies) > 1:
            logits, self.hc = self.classifier(o, self.prev, self.hc)
            w = F.softmax(logits[0, 0], dim=-1).numpy()
        else:
            w = np.ones(len(self.policies)) / len(self.policies)
        mix = np.zeros(self.num_actions)
        for k, pol in enumerate(self.policies):
            logits, _, self.hp[k] = pol(o, self.prev, self.hp[k])
            mix += w[k] * F.softmax(logits[0, 0], dim=-1).numpy()
        mix = mix / mix.sum()
        a = int(self.rng.choice(self.num_actions, p=mix))
        self.prev = F.one_hot(torch.tensor([[a]]), self.num_actions).float()
        return a


class RecBayesAgent(Agent):
    name = "recbayes"
    conditions = ("L",)

    def __init__(self, cfg, spec, seed, device="cpu"):
        self.cfg, self.spec = cfg, spec
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.policies = []                 # frozen best responses of finished sessions (CPU)
        self.trajectories = []             # per class: list of {"obs", "act"} episodes
        self.classifier = None             # CPU, over the classes present when it was trained
        self.clf_classes = 0
        self._clf_net = None
        self._clf_opt = None
        self._clf_n_classes = 0
        self.session = -1
        self.last = {}

    # --------------------------------------------------------------------------- PPO

    def begin_session(self, session_idx):
        cfg = self.cfg
        self.session = session_idx
        self.net = ActorCritic(self.spec.obs_dim, cfg["hidden"], cfg["mlp_hidden"],
                               self.spec.num_actions).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        max_traj = int(cfg.get("max_trajectories_per_class", 0))
        self.trajectories.append(deque(maxlen=max_traj) if max_traj > 0 else [])
        self.segments = []
        self.rollout_len = 0
        self._new_segment(None)
        self.session_done = False

    def _new_segment(self, h0):
        self.seg = {"h0": h0, "obs": [], "prev_a": [], "act": [], "logp": [], "val": [], "rew": [],
                    "boot": 0.0, "terminated": False}

    def act_train(self, key, obs, episode_start):
        if episode_start:
            self.h = None
            self.prev = torch.zeros(1, 1, self.spec.num_actions, device=self.device)
            self.ep = {"obs": [obs], "act": []}
            if self.seg["obs"]:
                self._close_segment(0.0, True)
            self._new_segment(None)
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
            logits, v, h = self.net(o, self.prev, self.h)
            dist = torch.distributions.Categorical(logits=logits[0, 0])
            a = dist.sample()
        self.seg["obs"].append(np.asarray(obs, dtype=np.float32))
        self.seg["prev_a"].append(self.prev[0, 0].cpu().numpy())
        self.seg["act"].append(int(a))
        self.seg["logp"].append(float(dist.log_prob(a)))
        self.seg["val"].append(float(v[0, 0]))
        self.h = h
        self.prev = F.one_hot(a.view(1, 1), self.spec.num_actions).float()
        return int(a)

    def _value_of(self, obs):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
            _, v, _ = self.net(o, self.prev, self.h)
        return float(v[0, 0])

    def _close_segment(self, bootstrap, terminated):
        self.seg["boot"] = bootstrap
        self.seg["terminated"] = terminated
        self.segments.append(self.seg)

    def observe_train(self, tr, progress):
        cfg = self.cfg
        self.seg["rew"].append(tr.reward * cfg["reward_scale"])
        self.ep["obs"].append(tr.next_obs)
        self.ep["act"].append(tr.action)
        self.rollout_len += 1
        ep_over = tr.terminated or tr.truncated
        if ep_over:
            self.trajectories[self.session].append({"obs": np.asarray(self.ep["obs"], dtype=np.float32),
                                                    "act": np.asarray(self.ep["act"], dtype=np.int64)})
            self._close_segment(0.0 if tr.terminated else self._value_of(tr.next_obs), tr.terminated)
            self._new_segment(None)
        if self.rollout_len >= cfg["rollout_steps"]:
            if not ep_over and self.seg["obs"]:
                h_carry = self.h
                self._close_segment(self._value_of(tr.next_obs), False)
                self._new_segment(h_carry)
            self._ppo_update()
            self.segments = []
            self.rollout_len = 0

    def _ppo_update(self):
        cfg, dev = self.cfg, self.device
        segs = [s for s in self.segments if s["act"]]
        if not segs:
            return
        advs, rets = [], []
        for s in segs:                                          # GAE within each segment
            T = len(s["act"])
            vals = np.asarray(s["val"] + [s["boot"]], dtype=np.float32)
            adv = np.zeros(T, dtype=np.float32)
            last = 0.0
            for t in range(T - 1, -1, -1):
                delta = s["rew"][t] + cfg["gamma"] * vals[t + 1] - vals[t]
                last = delta + cfg["gamma"] * cfg["gae_lambda"] * last
                adv[t] = last
            advs.append(adv)
            rets.append(adv + vals[:-1])
        flat = np.concatenate(advs)
        mean, std = flat.mean(), flat.std() + 1e-8
        obs, lengths = pad_sequences([np.asarray(s["obs"]) for s in segs])
        prev_a, _ = pad_sequences([np.asarray(s["prev_a"]) for s in segs])
        act, _ = pad_sequences([np.asarray(s["act"]) for s in segs], dtype=np.int64)
        logp, _ = pad_sequences([np.asarray(s["logp"], dtype=np.float32) for s in segs])
        adv, _ = pad_sequences([(a - mean) / std for a in advs])
        ret, _ = pad_sequences(rets)
        T = obs.shape[1]
        h0 = torch.cat([s["h0"] if s["h0"] is not None else torch.zeros(1, 1, cfg["hidden"], device=dev)
                        for s in segs], dim=1)
        obs, prev_a = torch.as_tensor(obs, device=dev), torch.as_tensor(prev_a, device=dev)
        act, logp = torch.as_tensor(act, device=dev), torch.as_tensor(logp, device=dev)
        adv, ret = torch.as_tensor(adv, device=dev), torch.as_tensor(ret, device=dev)
        mask = (torch.arange(T, device=dev)[None, :] < torch.as_tensor(lengths, device=dev)[:, None]).float()
        for _ in range(cfg["ppo_epochs"]):
            logits, v, _ = self.net(obs, prev_a, h0)
            dist = torch.distributions.Categorical(logits=logits)
            new_logp = dist.log_prob(act)
            ratio = torch.exp(new_logp - logp)
            pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv)
            vf = (v - ret) ** 2
            ent = dist.entropy()
            loss = ((pg + cfg["vf_coef"] * vf - cfg["ent_coef"] * ent) * mask).sum() / mask.sum()
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.opt.step()
        self.last["ppo_loss"] = loss.item()
        self.last["entropy"] = float(((ent * mask).sum() / mask.sum()).detach())

    def end_session(self):
        self.policies.append(to_cpu_copy(self.net))
        self.session_done = True

    # --------------------------------------------------------------------- classifier

    def before_checkpoint(self, pct):
        if pct == 0:
            return                       # model of the previous session end: nothing new to fit
        classes = [k for k, trajs in enumerate(self.trajectories) if trajs]
        if len(classes) < 2:
            self.classifier, self.clf_classes = None, len(classes)
            return
        cfg, dev = self.cfg, self.device
        warm = bool(cfg.get("clf_warm_start", False))
        if warm and self._clf_net is not None and self._clf_n_classes == len(classes):
            clf = self._clf_net
            opt = self._clf_opt
            n_steps = int(cfg.get("clf_update_steps", 80))
        else:
            clf = Classifier(self.spec.obs_dim, len(classes), cfg["hidden"], cfg["mlp_hidden"],
                             self.spec.num_actions).to(dev)
            opt = torch.optim.Adam(clf.parameters(), lr=cfg["clf_lr"])
            n_steps = int(cfg["clf_steps"])
            if warm:
                self._clf_net, self._clf_opt, self._clf_n_classes = clf, opt, len(classes)
        clf.train()
        for _ in range(n_steps):
            ks = self.rng.integers(len(classes), size=cfg["clf_batch"])         # class-balanced batches
            eps = [self.trajectories[classes[k]][int(self.rng.integers(len(self.trajectories[classes[k]])))]
                   for k in ks]
            obs, lengths = pad_sequences([e["obs"] for e in eps])
            act, _ = pad_sequences([e["act"] for e in eps], dtype=np.int64)
            T1 = obs.shape[1]
            obs = torch.as_tensor(obs, device=dev)
            prev_a = torch.zeros(len(eps), T1, self.spec.num_actions, device=dev)
            prev_a[:, 1:] = F.one_hot(torch.as_tensor(act, device=dev), self.spec.num_actions).float()
            mask = (torch.arange(T1, device=dev)[None, :] < torch.as_tensor(lengths, device=dev)[:, None]).float()
            logits, _ = clf(obs, prev_a)
            y = torch.as_tensor(ks, device=dev)[:, None].expand(-1, T1)
            ce = F.cross_entropy(logits.reshape(-1, len(classes)), y.reshape(-1), reduction="none").view(len(eps), T1)
            loss = (ce * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (((logits.argmax(-1) == y).float() * mask).sum() / mask.sum()).item()
        self.classifier, self.clf_classes = to_cpu_copy(clf), len(classes)
        self.last["clf_loss"], self.last["clf_acc"] = loss.item(), acc

    def before_dense_checkpoint(self, pct):
        """The evaluation policy needs a classifier fitted to the current trajectories. Fitting it
        draws from self.rng and torch's generators, so their states are restored afterwards; the
        next regular checkpoint refits from scratch, so training is unchanged."""
        rng_state = self.rng.bit_generator.state
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        last = dict(self.last)
        saved_clf = (self._clf_net, self._clf_opt, self._clf_n_classes)
        self._clf_net = self._clf_opt = None
        self._clf_n_classes = 0
        try:
            self.before_checkpoint(pct)
        finally:
            self._clf_net, self._clf_opt, self._clf_n_classes = saved_clf
        self.rng.bit_generator.state = rng_state
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        self.last = last

    # --------------------------------------------------------------------- evaluation

    def make_eval_actor(self, condition, eval_session):
        policies = list(self.policies)
        if not self.session_done and (len(policies) == 0 or self.trajectories[self.session]):
            policies.append(to_cpu_copy(self.net))          # best response being trained in this session
        clf = self.classifier if self.clf_classes == len(policies) else None
        return RecBayesActor(policies, clf)

    def save_final(self, out_dir):
        if not bool(self.cfg.get("save_model", False)):
            return None
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "model_final.pt")
        policies = list(self.policies)
        if not self.session_done and (len(policies) == 0 or (self.session >= 0 and self.trajectories[self.session])):
            policies.append(to_cpu_copy(self.net))
        payload = {
            "cfg": dict(self.cfg),
            "policies": [p.state_dict() for p in policies],
            "classifier": self.classifier.state_dict() if self.classifier is not None else None,
            "clf_classes": int(self.clf_classes),
        }
        torch.save(payload, path)
        return path

    def diagnostics(self):
        d = {"classes": len(self.policies), "trajectories": [len(t) for t in self.trajectories]}
        d.update(self.last)
        return d
