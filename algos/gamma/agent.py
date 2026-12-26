"""GAMMA baseline adapted to Pursuit (§3.5.1–3.5.2).

Phase A (0..500k): POAM-style local recurrent PPO on real training teams while collecting trajectories.
At 500k: train recurrent VAE once (z_dim=16, seq_len=100, beta 0->1, lowest val recon with KL < 32), freeze.
Phase B (500k..3M): sample z ~ N(0, I_16) per episode, play against decoder-generated teammates in real env.
Evaluation (condition="L"): strictly local recurrent PPO policy only.
"""
import copy
import os

import numpy as np
import torch

from algos.gen_teammates.ppo_base import GenTeammatePPOAgent
from algos.gen_teammates.vae import train_teammate_vae
from core.agent_api import EvalActor


class GammaEvalActor(EvalActor):
    condition = "L"
    episode_independent = True

    def __init__(self, actor, obs_dim, num_actions, n_agents, greedy=True):
        self.actor = actor
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.n_agents = int(n_agents)
        self.greedy = bool(greedy)
        self.ego_id = torch.zeros(1, self.n_agents, dtype=torch.float32)
        self.ego_id[0, 0] = 1.0
        self.rng = np.random.default_rng(0)
        self.h_a = None
        self.last_act = None

    def reset_team(self, seed):
        self.rng = np.random.default_rng(int(seed) % (2 ** 31))

    def reset_episode(self):
        self.h_a = self.actor.init_hidden(1)
        self.last_act = torch.zeros(1, self.num_actions, dtype=torch.float32)

    @torch.no_grad()
    def act(self, key, obs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, self.obs_dim)
        act_in = torch.cat([obs_t, self.last_act, self.ego_id], dim=-1)
        logits, self.h_a = self.actor.forward_step(act_in, self.h_a, cluster_id=None)
        if self.greedy:
            a = int(logits[0].argmax().item())
        else:
            probs = torch.softmax(logits[0], dim=-1).numpy()
            a = int(self.rng.choice(self.num_actions, p=probs))
        self.last_act.zero_()
        self.last_act[0, a] = 1.0
        return a


class GammaAgent(GenTeammatePPOAgent):
    name = "gamma"
    conditions = ("L",)

    def __init__(self, cfg, spec, seed, device="cpu"):
        gcfg = dict(cfg)
        gcfg.setdefault("z_dim", 16)
        gcfg.setdefault("seq_len", 100)
        gcfg.setdefault("beta_max", 1.0)
        gcfg.setdefault("kl_cap", 32.0)
        gcfg.setdefault("selection_mode", "gamma_kl_cap")
        super().__init__(gcfg, spec, seed, device=device)
        self.z_dim = int(self.cfg["z_dim"])

    def _on_phase_a_complete(self):
        self.vae, self.vae_stats = train_teammate_vae(
            self.phase_a_trajs, self.spec, self.cfg, self.rng, device=self.device,
        )
        # Keep disk/RAM footprint small during Phase B
        self.phase_a_trajs.clear()

    def _sample_episode_z_and_cluster(self):
        z = self.rng.standard_normal(self.z_dim).astype(np.float64)
        return z, None

    def make_eval_actor(self, condition, eval_session=None):
        if condition != "L":
            raise ValueError(f"GAMMA only supports condition 'L', got {condition!r}")
        act_cpu = copy.deepcopy(self.actor).cpu().eval()
        for p in act_cpu.parameters():
            p.requires_grad_(False)
        return GammaEvalActor(
            act_cpu, self.obs_dim, self.num_actions, self.n_agents, greedy=self.eval_greedy,
        )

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
            "vae_stats": {k: v for k, v in self.vae_stats.items() if not isinstance(v, list)},
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "vae": ({k: v.detach().cpu() for k, v in self.vae.state_dict().items()}
                    if self.vae is not None else None),
        }
        torch.save(payload, path)
        return path
