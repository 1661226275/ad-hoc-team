"""PLASTIC-Policy, local rewrite (design doc 3, section 6.1).

The original identifies the team from the full state and the teammates' actions, which is not
possible under local observation. Here each session trains one recurrent DQN on local
observations (FC 64 -> GRU 64 -> FC |A|; DQN hyper-parameters of the TEAMSTER code) and stores it
in a policy library. In experiment 1 every evaluation team is played with the policy of the
session it was trained in, i.e. the method is told the team identity (an advantage for it).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.common.recurrent import EpisodeBuffer, EpisodeRecorder, batchify
from core.agent_api import Agent, EvalActor, linear_annealing
from core.nets import hard_update, to_cpu_copy


class DRQN(nn.Module):

    def __init__(self, obs_dim, num_actions, hidden=64):
        super().__init__()
        self.num_actions = num_actions
        self.fc = nn.Linear(obs_dim + num_actions, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, num_actions)

    def forward(self, obs, prev_a, h0=None):
        x = F.relu(self.fc(torch.cat([obs, prev_a], dim=-1)))
        u, h = self.gru(x, h0)
        return self.out(u), h


class RecurrentGreedyActor(EvalActor):
    condition = "L"

    def __init__(self, net):
        self.net = net

    def reset_episode(self):
        self.h = None
        self.prev = torch.zeros(1, 1, self.net.num_actions)

    @torch.no_grad()
    def act(self, key, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        q, self.h = self.net(o, self.prev, self.h)
        a = int(q[0, 0].argmax())
        self.prev = F.one_hot(torch.tensor([[a]]), self.net.num_actions).float()
        return a


class PlasticPolicyLocalAgent(Agent):
    name = "plastic_policy"
    conditions = ("L",)

    def __init__(self, cfg, spec, seed, device="cpu"):
        self.cfg, self.spec = cfg, spec
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.library = []            # frozen policies, index = session
        self.session = -1

    def begin_session(self, session_idx):
        cfg = self.cfg
        self.session = session_idx
        self.net = DRQN(self.spec.obs_dim, self.spec.num_actions, cfg["hidden"]).to(self.device)
        self.target = DRQN(self.spec.obs_dim, self.spec.num_actions, cfg["hidden"]).to(self.device)
        hard_update(self.target, self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        self.buffer = EpisodeBuffer(cfg["memory_size"], self.rng)
        self.recorder = EpisodeRecorder()
        self.session_steps = 0
        self.updates = 0
        self.last_loss = None

    def act_train(self, key, obs, episode_start):
        if episode_start:
            self.recorder.reset(obs)
            self.h = None
            self.prev = torch.zeros(1, 1, self.spec.num_actions, device=self.device)
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
            q, self.h = self.net(o, self.prev, self.h)
        eps = linear_annealing(self.session_steps, self.cfg["final_exploration_timestep"],
                               self.cfg["start_exploration_rate"], self.cfg["end_exploration_rate"])
        a = int(self.rng.integers(self.spec.num_actions)) if self.rng.random() < eps else int(q[0, 0].argmax())
        self.prev = F.one_hot(torch.tensor([[a]], device=self.device), self.spec.num_actions).float()
        return a

    def observe_train(self, tr, progress):
        self.session_steps += 1
        self.recorder.add(tr.action, tr.reward * self.cfg["reward_scale"], tr.next_obs)
        if tr.terminated or tr.truncated:
            self.buffer.add(self.recorder.finish(tr.terminated))
        if len(self.buffer) > 0:
            self._update()

    def _update(self):
        cfg = self.cfg
        b = batchify(self.buffer.sample(cfg["batch_size"]), self.spec.num_actions, self.device)
        T = b["T"]
        with torch.no_grad():
            q_next, _ = self.target(b["obs"], b["prev_a"])
            y = b["rew"] + cfg["gamma"] * (1.0 - b["term"]) * q_next[:, 1:].max(-1).values
        q, _ = self.net(b["obs"], b["prev_a"])
        q_taken = q[:, :T].gather(-1, b["act"].unsqueeze(-1)).squeeze(-1)
        loss = (((y - q_taken) ** 2) * b["mask"]).sum() / b["mask"].sum()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % cfg["target_update"] == 0:
            hard_update(self.target, self.net)
        self.last_loss = loss.item()

    def end_session(self):
        self.library.append(to_cpu_copy(self.net))

    def make_eval_actor(self, condition, eval_session):
        # eval_session: the session whose team is being evaluated (identity given, doc 3 section 6.1)
        if eval_session is not None and eval_session < len(self.library):
            return RecurrentGreedyActor(self.library[eval_session])
        return RecurrentGreedyActor(to_cpu_copy(self.net))

    def eval_candidates(self, condition, eval_session):
        """Teams the method never trained with (experiment 2): every policy of the library plus the
        one being trained; the runner reports the best in hindsight, i.e. the upper bound of a
        policy-library method with perfect identification (doc 3, section 6.1)."""
        if eval_session is not None:
            return None
        cands = {f"session{j + 1}": RecurrentGreedyActor(net) for j, net in enumerate(self.library)}
        if len(self.library) <= self.session:                  # current session not stored yet
            cands["current"] = RecurrentGreedyActor(to_cpu_copy(self.net))
        return cands

    def diagnostics(self):
        return {"library_size": len(self.library), "loss_td": self.last_loss, "episodes": len(self.buffer)}
