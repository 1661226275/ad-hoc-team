"""ODITS (Gu et al., ICLR 2022), brief reimplementation from the paper (no public code).

Modules follow the paper's Figure 7:
  f    teamwork-situation encoder   (s_t, a^{-i}_t)                 -> N(mu_c, sigma_c)
  g    hypernetwork                 c -> weights of G (absolute value: dG/du >= 0)
  G    integrating network          u (utility of the chosen action) -> joint value estimate
  f*   proxy encoder                b_t = (o_t, r_{t-1}, a_{t-1}, o_{t-1}) -> N(mu_z, sigma_z)
  g*   proxy decoder (hypernet)     z -> last layer of M
  M    marginal-utility network     FC 64 -> ReLU -> GRU 64 -> FC |A|   (DRQN)
  q_xi variational posterior        (c, b) -> N(mu_q, sigma_q)
Loss (eq. 9):  L_Q + lambda * L_MI,
  L_Q  = ( r + gamma * max_a' G_target(u_{t+1}(a'), c_{t+1}) - G(u_t(a_t), c_t) )^2      (eq. 5)
  L_MI = KL[ p(z | b) || q_xi(z | c, b) ]                                                 (eq. 8)
Hyper-parameters are the paper's Predator-Prey values (RMSprop 5e-4, alpha 0.99, lambda 1e-3,
|z| = |c| = 1). Execution uses only f*, g*, M (local observation).

Adaptation to the session protocol (design doc 3, section 6.1): one set of networks is trained
continuously across sessions, each session interacts with one team only, and the replay keeps the
episodes of all sessions. Epsilon decays 1.0 -> 0.05 over the first `eps_anneal_steps` steps
(paper: 50k steps of a much longer run), then stays constant.

L_MI verification switches (ad hot team/AHT_ODITS互信息损失验证实验_预注册计划_2026-12-09.md; user 2026-12-09).
Every default keeps the previous behaviour bit for bit:
  mi_q_input    cb (default, eq. 8 as written: q_xi(z | c, b)) | c (Figure 7: q_xi(z | c)) | b (q_xi(z | b))
                | none (a learned unconditional Gaussian r(z)). The q_xi network is the same MLP in every mode,
                only its input changes.
  mi_c_shuffle  none (default) | batch (the c fed to q_xi is permuted over all valid (episode, t) entries of the
                minibatch) | episode (permuted over the valid steps of the same episode). Only q_xi's input is
                shuffled; G always integrates the true c.
  mi_detach_c   false (default: L_MI's gradient also reaches f) | true (eq. 9: L_MI updates f* and q_xi only).
  update_every  step (default: one update per real step) | episode (pymarl style, as ODITS: one update per finished
                episode, once the replay holds `min_episodes` episodes).
  buffer_episodes  None (default: all episodes kept) | maximum number of stored episodes.
  mi_diag       false (default) | true: window means of the KL, of the spread / scale of mu_z and mu_c, of q_xi's
                sensitivity to c (KL between q_xi with the true and with a permuted c), and every `mi_diag_every`
                updates the gradient norms of L_Q and L_MI on f*'s parameters.
  save_model    false (default) | true: the final networks are saved to <run dir>/model_final.pt.
  z_off         false (default) | true: control without the proxy pathway (user 2026-12-09, plan 9.6): g* reads
                z = 0 everywhere (training, target, execution), so M's last layer is a learned constant (the bias of
                g*) and M is a plain DRQN; f* is still evaluated (same random-number use as the other arms) but
                never reaches the utilities. Used with lambda_mi = 0.
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.common.recurrent import EpisodeBuffer, EpisodeRecorder, batchify
from core.agent_api import Agent, EvalActor
from core.nets import to_cpu_copy, pad_sequences

from env.registry import state_vector
LOGVAR_MIN, LOGVAR_MAX = -6.0, 2.0


class GaussianEncoder(nn.Module):
    """FC 128 -> BN -> LeakyReLU -> FC 2|z| -> BN -> LeakyReLU, read as (mean, log-variance)."""

    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.latent = latent
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(),
                                 nn.Linear(hidden, 2 * latent), nn.BatchNorm1d(2 * latent), nn.LeakyReLU())

    def forward(self, x):
        out = self.net(x)
        return out[:, :self.latent], out[:, self.latent:].clamp(LOGVAR_MIN, LOGVAR_MAX)


def sample(mu, logvar):
    return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)


def gaussian_kl(mu_p, lv_p, mu_q, lv_q):
    """KL[N(mu_p, var_p) || N(mu_q, var_q)], summed over latent dimensions."""
    return 0.5 * (lv_q - lv_p + (torch.exp(lv_p) + (mu_p - mu_q) ** 2) / torch.exp(lv_q) - 1.0).sum(-1)


class OditsNet(nn.Module):

    def __init__(self, obs_dim, state_dim, num_teammates, hidden=64, enc_hidden=128, latent=1, mix_hidden=128,
                 num_actions=4, q_input="cb", z_off=False):
        super().__init__()
        self.z_off = bool(z_off)
        A = self.num_actions = num_actions
        self.hidden, self.latent, self.mix_hidden = hidden, latent, mix_hidden
        assert q_input in ("cb", "c", "b", "none"), q_input
        self.q_input = q_input
        self.b_dim = 2 * obs_dim + 1 + A
        # marginal utility network M (last layer generated by g*)
        self.m_fc = nn.Linear(obs_dim + A, hidden)
        self.m_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.g_star = nn.Linear(latent, hidden * A + A)
        # encoders
        self.f_star = GaussianEncoder(self.b_dim, enc_hidden, latent)
        self.f = GaussianEncoder(state_dim + num_teammates * A, enc_hidden, latent)
        # integrating network G: 1 -> mix_hidden -> 1, parameters from g
        self.g = nn.Linear(latent, 3 * mix_hidden + 1)
        if q_input == "none":
            self.q_prior = nn.Parameter(torch.zeros(2 * latent))        # (mean, log-variance) of r(z)
        else:
            q_in = {"cb": latent + self.b_dim, "c": latent, "b": self.b_dim}[q_input]
            self.q_xi = nn.Sequential(nn.Linear(q_in, enc_hidden), nn.LeakyReLU(),
                                      nn.Linear(enc_hidden, 2 * latent))

    def q_params(self, c, b):
        """(mean, log-variance) of q_xi(z | .) for c [..., |c|], b [..., b_dim]; the input follows q_input."""
        if self.q_input == "none":
            out = self.q_prior.expand(*b.shape[:-1], 2 * self.latent)
        else:
            x = {"cb": lambda: torch.cat([c, b], dim=-1), "c": lambda: c, "b": lambda: b}[self.q_input]()
            out = self.q_xi(x)
        return out[..., :self.latent], out[..., self.latent:].clamp(LOGVAR_MIN, LOGVAR_MAX)

    def utilities(self, obs, prev_a, z, h0=None):
        """obs [B, T, O], prev_a [B, T, A], z [B, T, |z|] -> u [B, T, A], h"""
        x = F.relu(self.m_fc(torch.cat([obs, prev_a], dim=-1)))
        feat, h = self.m_gru(x, h0)
        if self.z_off:                                                  # control: no proxy pathway
            z = torch.zeros_like(z)
        p = self.g_star(z)
        A = self.num_actions
        W = p[..., :self.hidden * A].reshape(*z.shape[:-1], self.hidden, A)
        b = p[..., self.hidden * A:]
        return torch.matmul(feat.unsqueeze(-2), W).squeeze(-2) + b, h

    def integrate(self, u, c):
        """u [...], c [..., |c|] -> G(u; c) [...]; weights are made non-negative (monotone in u)."""
        p = self.g(c)
        H = self.mix_hidden
        w1, b1, w2, b2 = p[..., :H].abs(), p[..., H:2 * H], p[..., 2 * H:3 * H].abs(), p[..., 3 * H]
        # mean (not sum) over the hidden units: with |c| = 1 the generating layer has fan-in 1, so its
        # default initialisation yields O(1) weights; summing 128 of them gives the mixer a gain of
        # ~30, which made the bootstrapped targets diverge. The mean keeps the gain O(1); the
        # function class is unchanged (a constant factor absorbed by the generated weights).
        return (F.relu(u.unsqueeze(-1) * w1 + b1) * w2).mean(-1) + b2


def _grad_norm(grads):
    sq = [(g ** 2).sum() for g in grads if g is not None]
    return torch.sqrt(sum(sq)).item() if sq else 0.0


def build_b(obs, prev_a, rew):
    """b_t = (o_t, r_{t-1}, a_{t-1}, o_{t-1}) for t = 0..T; zeros where t-1 does not exist.
    obs [B, T+1, O], prev_a [B, T+1, A], rew [B, T]."""
    B = obs.shape[0]
    prev_obs = torch.cat([torch.zeros_like(obs[:, :1]), obs[:, :-1]], dim=1)
    prev_r = torch.cat([torch.zeros(B, 1, device=obs.device), rew], dim=1).unsqueeze(-1)
    return torch.cat([obs, prev_r, prev_a, prev_obs], dim=-1)


class OditsActor(EvalActor):
    """Execution (Algorithm 2): z from the proxy encoder, greedy on the conditional utility.
    The mean of z is used instead of a sample (deterministic evaluation)."""
    condition = "L"

    def __init__(self, net, reward_scale, step_reward=-1.0):
        self.net, self.reward_scale, self.step_reward = net, reward_scale, step_reward

    def reset_episode(self):
        self.h = None
        self.prev_a = torch.zeros(1, 1, self.net.num_actions)
        self.prev_obs = None
        self.prev_r = 0.0

    @torch.no_grad()
    def act(self, key, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        po = torch.zeros_like(o) if self.prev_obs is None else self.prev_obs
        b = torch.cat([o, torch.full((1, 1, 1), self.prev_r), self.prev_a, po], dim=-1)
        mu, _ = self.net.f_star(b.view(1, -1))
        u, self.h = self.net.utilities(o, self.prev_a, mu.view(1, 1, -1), self.h)
        a = int(u[0, 0].argmax())
        self.prev_a = F.one_hot(torch.tensor([[a]]), self.net.num_actions).float()
        self.prev_obs = o
        # b_t contains r_{t-1}, and no reward is given at execution time. Pursuit: an episode only
        # continues while the prey is free, so the previous reward is always the step reward (-1).
        # LBF: the step reward is 0 except on the step a food is loaded, which is approximated by 0.
        self.prev_r = self.step_reward * self.reward_scale
        return a


class OditsAgent(Agent):
    name = "odits"
    conditions = ("L",)

    def __init__(self, cfg, spec, seed, device="cpu"):
        self.cfg, self.spec = cfg, spec
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.state_dim = spec.state_dim
        self.q_input = cfg.get("mi_q_input", "cb")
        self.c_shuffle = cfg.get("mi_c_shuffle", "none")
        assert self.c_shuffle in ("none", "batch", "episode"), self.c_shuffle
        assert not (self.c_shuffle != "none" and self.q_input in ("b", "none")), "q_xi does not read c"
        self.detach_c = bool(cfg.get("mi_detach_c", False))
        self.update_every = cfg.get("update_every", "step")
        assert self.update_every in ("step", "episode"), self.update_every
        self.min_episodes = int(cfg.get("min_episodes", 1))
        self.mi_diag = bool(cfg.get("mi_diag", False))
        self.mi_diag_every = int(cfg.get("mi_diag_every", 50))
        self.z_off = bool(cfg.get("z_off", False))
        self.net = OditsNet(spec.obs_dim, self.state_dim, spec.num_teammates, cfg["hidden"], cfg["enc_hidden"],
                            cfg["latent_dim"], num_actions=spec.num_actions, q_input=self.q_input,
                            z_off=self.z_off).to(self.device)
        self.target = copy.deepcopy(self.net)
        self.opt = torch.optim.RMSprop(self.net.parameters(), lr=cfg["lr"], alpha=0.99)
        # all sessions are kept unless buffer_episodes is set
        self.buffer = EpisodeBuffer(None, self.rng, max_episodes=cfg.get("buffer_episodes"))
        self.recorder = EpisodeRecorder(extra_keys=("state", "mates"))
        self.total_steps = 0
        self.updates = 0
        self.last = {}
        # separate streams: the shuffles never depend on whether diagnostics are on, and neither touches self.rng
        self.shuffle_rng = np.random.default_rng([int(seed), 7101])
        self.diag_rng = np.random.default_rng([int(seed), 7102])
        self._diag_sum, self._diag_n = {}, {}

    def _eps(self):
        e0, e1 = self.cfg["eps"]
        frac = min(1.0, self.total_steps / self.cfg["eps_anneal_steps"])
        return e0 + (e1 - e0) * frac

    def act_train(self, key, obs, episode_start):
        if episode_start:
            self.recorder.reset(obs)
            self.h = None
            self.prev_a = torch.zeros(1, 1, self.spec.num_actions, device=self.device)
            self.prev_obs = torch.zeros(1, 1, self.spec.obs_dim, device=self.device)
            self.prev_r = 0.0
        self.net.eval()
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
            b = torch.cat([o, torch.full((1, 1, 1), self.prev_r, device=self.device), self.prev_a, self.prev_obs], -1)
            mu, lv = self.net.f_star(b.view(1, -1))
            z = sample(mu, lv)
            u, self.h = self.net.utilities(o, self.prev_a, z.view(1, 1, -1), self.h)
        a = int(self.rng.integers(self.spec.num_actions)) if self.rng.random() < self._eps() else int(u[0, 0].argmax())
        self.prev_a = F.one_hot(torch.tensor([[a]], device=self.device), self.spec.num_actions).float()
        self.prev_obs = o
        return a

    def observe_train(self, tr, progress):
        self.total_steps += 1
        r = tr.reward * self.cfg["reward_scale"]
        self.prev_r = float(r)
        mates = np.zeros(self.spec.num_teammates * self.spec.num_actions, dtype=np.float32)
        for n, a in enumerate(tr.mates):
            mates[n * self.spec.num_actions + a] = 1.0
        self.recorder.add(tr.action, r, tr.next_obs, state=state_vector(self.spec, tr.key),
                          mates=mates)
        done = tr.terminated or tr.truncated
        if done:
            self.buffer.add(self.recorder.finish(tr.terminated))
        if self.update_every == "step":
            if len(self.buffer) > 0:
                self._update()
        elif done and len(self.buffer) >= self.min_episodes:
            self._update()

    def _shuffle_c(self, c, valid):
        """Permute the c fed to q_xi (mi_c_shuffle). Valid steps form a prefix of every row of `valid`."""
        if self.c_shuffle == "none":
            return c
        out = c.clone()
        if self.c_shuffle == "batch":
            flat = c[valid]
            perm = torch.as_tensor(self.shuffle_rng.permutation(flat.shape[0]), device=c.device)
            out[valid] = flat[perm]
        else:
            for i, n in enumerate(valid.sum(1).tolist()):
                if n > 1:
                    perm = torch.as_tensor(self.shuffle_rng.permutation(int(n)), device=c.device)
                    out[i, :n] = c[i, :n][perm]
        return out

    def _diag_add(self, **vals):
        for k, v in vals.items():
            self._diag_sum[k] = self._diag_sum.get(k, 0.0) + float(v)
            self._diag_n[k] = self._diag_n.get(k, 0) + 1

    def _mi_diagnostics(self, net, loss_q, loss_mi, mu_z, lv_z, mu_c, lv_c, c_q, b_q, valid, mu_q, lv_q):
        with torch.no_grad():
            mz, lz, mc, lc = mu_z[valid], lv_z[valid], mu_c[valid], lv_c[valid]
            vals = {"kl": loss_mi.item(), "var_mu_z": mz.var(0).mean().item(),
                    "sigma_z": torch.exp(0.5 * lz).mean().item(), "var_mu_c": mc.var(0).mean().item(),
                    "sigma_c": torch.exp(0.5 * lc).mean().item(),
                    "sigma_q": torch.exp(0.5 * lv_q[valid]).mean().item()}
            if self.q_input in ("cb", "c"):
                # q_xi's dependence on c: KL between q_xi with the true c and with c permuted over the batch
                flat = c_q[valid]
                perm = torch.as_tensor(self.diag_rng.permutation(flat.shape[0]), device=flat.device)
                mp, lp = net.q_params(flat[perm], b_q[valid])
                vals["q_c_sens"] = gaussian_kl(mu_q[valid], lv_q[valid], mp, lp).mean().item()
        if self.updates % self.mi_diag_every == 0:
            params = [p for p in net.f_star.parameters() if p.requires_grad]
            gq = torch.autograd.grad(loss_q, params, retain_graph=True, allow_unused=True)
            gm = torch.autograd.grad(loss_mi, params, retain_graph=True, allow_unused=True)
            nq, nm = _grad_norm(gq), _grad_norm(gm)                         # 0 when no gradient reaches f*
            vals.update({"gn_q_fstar": nq, "gn_mi_fstar": nm,
                         "gn_ratio": self.cfg["lambda_mi"] * nm / max(nq, 1e-12)})
        self._diag_add(**vals)

    def _update(self):
        cfg, dev, net = self.cfg, self.device, self.net
        batch = self.buffer.sample(cfg["batch_size"])
        b = batchify(batch, self.spec.num_actions, dev)
        T, B = b["T"], len(batch)
        # global inputs of f for t = 0..T-1; at t = T (last observation) the teammates' actions are unknown
        state, _ = pad_sequences([e["state"] for e in batch])
        mates, _ = pad_sequences([e["mates"] for e in batch])
        state = torch.as_tensor(state, device=dev)
        mates = torch.as_tensor(mates, device=dev)
        valid = b["mask"].bool()                                           # [B, T]
        net.train()
        bt = build_b(b["obs"], b["prev_a"], b["rew"])                      # [B, T+1, b_dim]

        def encode_all(model):
            # proxy encoder on every step 0..T, situation encoder on steps 0..T-1 (valid entries only for BN)
            full_valid = torch.cat([valid, torch.zeros(B, 1, dtype=torch.bool, device=dev)], 1)
            full_valid[torch.arange(B, device=dev), torch.as_tensor(b["lengths"] - 1, device=dev)] = True
            mu_z = torch.zeros(B, T + 1, model.latent, device=dev); lv_z = torch.zeros_like(mu_z)
            m, l = model.f_star(bt[full_valid])
            mu_z[full_valid], lv_z[full_valid] = m, l
            mu_c = torch.zeros(B, T, model.latent, device=dev); lv_c = torch.zeros_like(mu_c)
            m, l = model.f(torch.cat([state, mates], -1)[valid])
            mu_c[valid], lv_c[valid] = m, l
            return mu_z, lv_z, mu_c, lv_c

        mu_z, lv_z, mu_c, lv_c = encode_all(net)
        z = sample(mu_z, lv_z)
        c = sample(mu_c, lv_c)
        u, _ = net.utilities(b["obs"], b["prev_a"], z)
        u_taken = u[:, :T].gather(-1, b["act"].unsqueeze(-1)).squeeze(-1)
        q = net.integrate(u_taken, c)
        with torch.no_grad():
            self.target.eval()
            tmu_z, _, tmu_c, _ = encode_all(self.target)
            tu, _ = self.target.utilities(b["obs"], b["prev_a"], tmu_z)
            u_next = tu[:, 1:].max(-1).values                               # G is monotone in u
            # c_{t+1}: situation at the next step; beyond the last recorded step reuse the last one
            c_next = torch.cat([tmu_c[:, 1:], tmu_c[:, -1:]], dim=1)
            idx = torch.as_tensor(np.maximum(b["lengths"] - 2, 0), device=dev)
            last_c = tmu_c[torch.arange(B, device=dev), idx]
            is_last = (torch.arange(T, device=dev)[None, :] == idx[:, None])
            c_next = torch.where(is_last.unsqueeze(-1), last_c.unsqueeze(1).expand(-1, T, -1), c_next)
            y = b["rew"] + cfg["gamma"] * (1.0 - b["term"]) * self.target.integrate(u_next, c_next)
        loss_q = (((y - q) ** 2) * b["mask"]).sum() / b["mask"].sum()
        # MI regulariser: KL[p(z|b) || q_xi(z|.)] on valid steps (q_xi's input: mi_q_input, mi_c_shuffle)
        c_q = self._shuffle_c(c.detach() if self.detach_c else c, valid)
        b_q = bt[:, :T]
        mu_q, lv_q = net.q_params(c_q, b_q)
        kl = gaussian_kl(mu_z[:, :T], lv_z[:, :T], mu_q, lv_q)
        loss_mi = (kl * b["mask"]).sum() / b["mask"].sum()
        loss = loss_q + cfg["lambda_mi"] * loss_mi
        if self.mi_diag:
            self._mi_diagnostics(net, loss_q, loss_mi, mu_z[:, :T], lv_z[:, :T], mu_c, lv_c, c_q, b_q, valid,
                                 mu_q, lv_q)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % cfg["target_update"] == 0:
            self.target.load_state_dict(net.state_dict())
        self.last = {"loss_q": loss_q.item(), "loss_mi": loss_mi.item()}

    def make_eval_actor(self, condition, eval_session):
        return OditsActor(to_cpu_copy(self.net), self.cfg["reward_scale"],
                          step_reward=-1.0 if self.spec.env == "pursuit" else 0.0)

    def diagnostics(self):
        d = {"episodes": len(self.buffer), "eps": round(self._eps(), 3)}
        d.update(self.last)
        if self.mi_diag:
            d["updates"] = self.updates
            d.update({f"w_{k}": self._diag_sum[k] / self._diag_n[k] for k in self._diag_sum})
            self._diag_sum, self._diag_n = {}, {}
        return d

    def save_final(self, out_dir):
        """Final networks and what is needed to rebuild them (scripts/probe_odits_mi.py)."""
        if not self.cfg.get("save_model", False):
            return None
        path = os.path.join(out_dir, "model_final.pt")
        torch.save({"net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                    "init": {"obs_dim": self.spec.obs_dim, "state_dim": self.state_dim,
                             "num_teammates": self.spec.num_teammates, "hidden": self.cfg["hidden"],
                             "enc_hidden": self.cfg["enc_hidden"], "latent": self.cfg["latent_dim"],
                             "num_actions": self.spec.num_actions, "q_input": self.q_input, "z_off": self.z_off},
                    "cfg": dict(self.cfg), "updates": self.updates, "total_steps": self.total_steps}, path)
        return path
