"""Probabilistic ensemble environment model M_hat (Section 4 of theory doc v0.2).

Joint-action conditioned transition, reward, and known local-observation function O_hat:
  - PursuitEnsembleModel: GPU-batched E-member MLP ensemble built on TorchPursuitSim,
    with recent ring buffer + historical reservoir replay and teammate local-obs extraction.
  - DomainEnsembleModel:  Fallback wrapper around domain.env_model / domain.torch_sim for LBF/CMU.
"""
import numpy as np
import torch
import torch.nn.functional as F

from algos.common.fastsim import FastSim, NUM_ENTITIES as FS_NUM_ENTITIES
from algos.common.torch_sim import NUM_AGENTS, NUM_ENTITIES, TorchPursuitSim
from core.nets import MLP, NumpyMLP, np_softmax


def _obs_wrap(d, size):
    """Exact match to TorchPursuitSim._obs_delta_table: (b - a) % size, minus size if > size // 2."""
    m = d % size
    return m - size if m > size // 2 else m


def compute_reward_torch(term, reward_mode="capture", reward_scale=0.01):
    if reward_mode == "capture":
        return term.float()
    return torch.where(term, 100.0, -1.0) * float(reward_scale)


def compute_reward_scalar(term, reward_mode="capture", reward_scale=0.01):
    if reward_mode == "capture":
        return 1.0 if term else 0.0
    return (100.0 if term else -1.0) * float(reward_scale)


def teammate_features_np(fs, key, w, h, r, num_teammates, feat_scale):
    """Compute [N, 24] float64 teammate features matching PursuitEnsembleModel.teammate_features."""
    N = int(num_teammates)
    sx = float(max(w - 1, 1))
    sy = float(max(h - 1, 1))
    r_f = float(max(r, 1))
    tm_obs_dim = 2 + 3 * (N + 1)
    out = np.zeros((N, 8 + 2 + tm_obs_dim), dtype=np.float64)
    ex_all = [int(key[2 * e]) for e in range(FS_NUM_ENTITIES)]
    ey_all = [int(key[2 * e + 1]) for e in range(FS_NUM_ENTITIES)]
    for n in range(N):
        aid = n + 1
        rel = np.asarray(fs.rel_agent(key, aid), dtype=np.float64) * float(feat_scale)
        ax = ex_all[aid]
        ay = ey_all[aid]
        out[n, :8] = rel
        out[n, 8] = ax / sx
        out[n, 9] = ay / sy
        out[n, 10] = ax / sx
        out[n, 11] = ay / sy
        slot = 12
        for e in range(FS_NUM_ENTITIES):
            if e == aid:
                continue
            dx = _obs_wrap(ex_all[e] - ax, w)
            dy = _obs_wrap(ey_all[e] - ay, h)
            if abs(dx) <= r and abs(dy) <= r:
                out[n, slot] = 1.0
                out[n, slot + 1] = dx / r_f
                out[n, slot + 2] = dy / r_f
            slot += 3
    return out


class FrozenEnsembleEnvModel:
    """Picklable numpy-only snapshot of PursuitEnsembleModel compatible with RecUCTPlanner."""

    def __init__(self, world_size, move_nets, reward_nets, sample=True,
                 reward_mode="capture", reward_scale=0.01):
        self.world_size = tuple(int(v) for v in world_size)
        self.move_nets = move_nets
        self.reward_nets = reward_nets
        self.sample = bool(sample)
        self.reward_mode = reward_mode
        self.reward_scale = float(reward_scale)
        self.fs = FastSim(self.world_size)
        self._move_cache = {}
        self._term_cache = {}

    def __getstate__(self):
        return {
            "world_size": self.world_size,
            "move_nets": self.move_nets,
            "reward_nets": self.reward_nets,
            "sample": self.sample,
            "reward_mode": self.reward_mode,
            "reward_scale": self.reward_scale,
        }

    def __setstate__(self, d):
        self.__init__(
            d["world_size"], d["move_nets"], d["reward_nets"], d.get("sample", True),
            d.get("reward_mode", "capture"), d.get("reward_scale", 0.01),
        )

    def clear_cache(self):
        self._move_cache.clear()
        self._term_cache.clear()

    def movement(self, key, joint):
        ck = (key, joint)
        out = self._move_cache.get(ck)
        if out is None:
            X = self.fs.transition_features(key, joint)
            probs = np.mean([np_softmax(m(X)) for m in self.move_nets], axis=0)
            out = np.cumsum(probs, axis=1) if self.sample else probs.argmax(axis=1).tolist()
            if len(self._move_cache) > 500_000:
                self._move_cache.clear()
            self._move_cache[ck] = out
        return out

    def predict_terminal(self, key):
        out = self._term_cache.get(key)
        if out is None:
            if not self.reward_nets:
                out = self.fs.is_terminal(key)
            else:
                rf = np.asarray(self.fs.rel_prey(key), dtype=np.float64)
                probs = np.mean([np_softmax(rnet(rf)) for rnet in self.reward_nets], axis=0)
                out = bool(probs[1] > probs[0])
            if len(self._term_cache) > 500_000:
                self._term_cache.clear()
            self._term_cache[key] = out
        return out

    def step(self, key, joint, rng):
        """Simulated transition -> (next_key, reward in {0, 1}, terminal) for RecUCTPlanner."""
        if not isinstance(key, tuple):
            key = tuple(int(v) for v in key)
        mv = self.movement(key, joint)
        if self.sample:
            u = rng.random(FS_NUM_ENTITIES)
            dirs = [int(np.searchsorted(mv[e], u[e])) if u[e] < mv[e][-1] else 4 for e in range(FS_NUM_ENTITIES)]
        else:
            dirs = mv
        nxt = self.fs.remove_collisions(key, self.fs.apply_directions(key, dirs), rng)
        term = self.predict_terminal(nxt)
        return nxt, compute_reward_scalar(term, self.reward_mode, self.reward_scale), term


class PursuitEnsembleModel:
    """E-member probabilistic ensemble for Pursuit on GPU/CPU."""

    def __init__(self, world_size, view_radius, num_teammates=3, ensemble_size=5,
                 env_layers=(256, 256), lr=1e-3, reward_lr=1e-2, memory_size=200000,
                 hist_memory_size=100000, hist_frac=0.3, device="cpu", seed=0):
        self.w, self.h = int(world_size[0]), int(world_size[1])
        self.r = int(view_radius)
        self.N = int(num_teammates)
        self.num_agents = self.N + 1
        self.num_actions = 4
        self.key_len = 2 * (self.num_agents + 1)
        self.E = int(ensemble_size)
        self.device = torch.device(device)
        self.sim = TorchPursuitSim((self.w, self.h), self.r, device=self.device, compile=False)
        self.feat_scale = 1.0 / max(self.w // 2, 1)
        self.rng = np.random.default_rng(seed)

        # state_features: rel_prey (8) + normalized full key (10) = 18
        self.state_feat_dim = 8 + self.key_len
        # teammate_features: rel_agent (8) + normalized own pos (2) + teammate local_obs (2 + 3 * (N + 1) = 14) = 24
        self.tm_obs_dim = 2 + 3 * (self.N + 1)
        self.tm_feat_dim = 8 + 2 + self.tm_obs_dim

        in_dim = NUM_ENTITIES + 8 + NUM_AGENTS * self.num_actions  # 29
        self.move_nets = [MLP([in_dim, *env_layers, 5]).to(self.device) for _ in range(self.E)]
        self.reward_nets = [MLP([8, 64, 2]).to(self.device) for _ in range(self.E)]
        self.move_opts = [torch.optim.Adam(m.parameters(), lr=lr) for m in self.move_nets]
        self.rew_opts = [torch.optim.Adam(r.parameters(), lr=reward_lr) for r in self.reward_nets]

        # Recent ring buffer
        self.memory_size = int(memory_size)
        self._keys = np.zeros((self.memory_size, self.key_len), dtype=np.int16)
        self._joint = np.zeros((self.memory_size, self.num_agents), dtype=np.int16)
        self._next = np.zeros((self.memory_size, self.key_len), dtype=np.int16)
        self._term = np.zeros(self.memory_size, dtype=bool)
        self._size = 0
        self._ptr = 0

        # Historical reservoir buffer (Vitter reservoir sampling)
        self.hist_memory_size = int(hist_memory_size)
        self.hist_frac = float(hist_frac)
        self._hist_keys = np.zeros((self.hist_memory_size, self.key_len), dtype=np.int16)
        self._hist_joint = np.zeros((self.hist_memory_size, self.num_agents), dtype=np.int16)
        self._hist_next = np.zeros((self.hist_memory_size, self.key_len), dtype=np.int16)
        self._hist_term = np.zeros(self.hist_memory_size, dtype=bool)
        self._hist_size = 0
        self._hist_seen = 0

        self._term_keys = []
        self._nonterm_keys = []
        self._rew_cap = min(self.memory_size, 50000)

        scale = np.array([max(self.w - 1, 1), max(self.h - 1, 1)] * NUM_ENTITIES, dtype=np.float32)
        self._key_scale = torch.as_tensor(scale, device=self.device)
        self._pos_scale = torch.tensor([max(self.w - 1, 1), max(self.h - 1, 1)],
                                       dtype=torch.float32, device=self.device)
        self._tm_others = [
            torch.tensor([e for e in range(NUM_ENTITIES) if e != (n + 1)], dtype=torch.long, device=self.device)
            for n in range(self.N)
        ]
        self.num_updates = 0
        self._frozen = None

    def __len__(self):
        return self._size

    @staticmethod
    def movement_labels(keys, next_keys, w, h):
        """Vectorized movement class labels matching FastSim.movement_labels priority order.
        keys, next_keys: [B, 10] long tensors -> [B, 5] long tensor in {0..4}."""
        old = keys.reshape(-1, NUM_ENTITIES, 2)
        nxt = next_keys.reshape(-1, NUM_ENTITIES, 2)
        sx, sy = old[..., 0], old[..., 1]
        tx, ty = nxt[..., 0], nxt[..., 1]
        dxf = (tx - sx) % w
        dxb = (sx - tx) % w
        dyf = (ty - sy) % h
        dyb = (sy - ty) % h
        labels = torch.zeros_like(sx)
        labels = torch.where(dyb < dyf, 4, labels)
        labels = torch.where(dyf < dyb, 3, labels)
        labels = torch.where(dxb < dxf, 2, labels)
        labels = torch.where(dxf < dxb, 1, labels)
        return labels

    def remember(self, key, joint, next_key, terminal):
        self._keys[self._ptr] = key
        self._joint[self._ptr] = joint
        self._next[self._ptr] = next_key
        self._term[self._ptr] = bool(terminal)
        self._ptr = (self._ptr + 1) % self.memory_size
        self._size = min(self._size + 1, self.memory_size)

        if self.hist_memory_size > 0:
            if self._hist_seen < self.hist_memory_size:
                slot = self._hist_seen
                self._hist_size = self._hist_seen + 1
            else:
                j = int(self.rng.integers(self._hist_seen + 1))
                slot = j if j < self.hist_memory_size else -1
            if slot >= 0:
                self._hist_keys[slot] = key
                self._hist_joint[slot] = joint
                self._hist_next[slot] = next_key
                self._hist_term[slot] = bool(terminal)
            self._hist_seen += 1

        nk = np.asarray(next_key, dtype=np.int16)
        if terminal:
            if len(self._term_keys) < self._rew_cap:
                self._term_keys.append(nk)
            else:
                self._term_keys[int(self.rng.integers(self._rew_cap))] = nk
        else:
            if len(self._nonterm_keys) < self._rew_cap:
                self._nonterm_keys.append(nk)
            else:
                self._nonterm_keys[int(self.rng.integers(self._rew_cap))] = nk

    def _sample_transitions(self, bs):
        if self._hist_size > 0 and self.hist_frac > 0.0:
            bs_hist = min(self._hist_size, int(round(bs * self.hist_frac)))
        else:
            bs_hist = 0
        bs_rec = bs - bs_hist
        if bs_hist > 0 and bs_rec > 0:
            ih = self.rng.integers(self._hist_size, size=bs_hist)
            ir = self.rng.integers(self._size, size=bs_rec)
            keys_np = np.concatenate([self._hist_keys[ih], self._keys[ir]], axis=0)
            joint_np = np.concatenate([self._hist_joint[ih], self._joint[ir]], axis=0)
            next_np = np.concatenate([self._hist_next[ih], self._next[ir]], axis=0)
        elif bs_hist > 0:
            ih = self.rng.integers(self._hist_size, size=bs_hist)
            keys_np, joint_np, next_np = self._hist_keys[ih], self._hist_joint[ih], self._hist_next[ih]
        else:
            ir = self.rng.integers(self._size, size=bs)
            keys_np, joint_np, next_np = self._keys[ir], self._joint[ir], self._next[ir]
        keys = torch.as_tensor(keys_np, dtype=torch.long, device=self.device)
        joint = torch.as_tensor(joint_np, dtype=torch.long, device=self.device)
        nxt = torch.as_tensor(next_np, dtype=torch.long, device=self.device)
        return keys, joint, nxt

    def train_steps(self, n_steps, batch_size=64):
        if self._size == 0:
            return {"move_loss": float("nan"), "reward_loss": float("nan")}
        move_losses, rew_losses = [], []
        bs = min(self._size, int(batch_size))
        for _ in range(int(n_steps)):
            for e in range(self.E):
                keys, joint, nxt = self._sample_transitions(bs)
                X = self.sim.transition_features(keys, joint).reshape(-1, 29)
                Y = self.movement_labels(keys, nxt, self.w, self.h).reshape(-1)
                self.move_nets[e].train()
                loss = F.cross_entropy(self.move_nets[e](X), Y)
                self.move_opts[e].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.move_nets[e].parameters(), 10.0)
                self.move_opts[e].step()
                move_losses.append(loss.item())

                if self._term_keys and self._nonterm_keys:
                    half = max(1, bs // 2)
                    ti = self.rng.integers(len(self._term_keys), size=half)
                    ni = self.rng.integers(len(self._nonterm_keys), size=half)
                    t_k = torch.as_tensor(np.stack([self._term_keys[i] for i in ti]),
                                          dtype=torch.long, device=self.device)
                    n_k = torch.as_tensor(np.stack([self._nonterm_keys[i] for i in ni]),
                                          dtype=torch.long, device=self.device)
                    rk = torch.cat([t_k, n_k], dim=0)
                    rf = self.sim.rel_prey(rk).float()
                    ry = torch.cat([torch.ones(half, dtype=torch.long, device=self.device),
                                    torch.zeros(half, dtype=torch.long, device=self.device)], dim=0)
                    self.reward_nets[e].train()
                    rloss = F.cross_entropy(self.reward_nets[e](rf), ry)
                    self.rew_opts[e].zero_grad()
                    rloss.backward()
                    self.rew_opts[e].step()
                    rew_losses.append(rloss.item())
            self.num_updates += 1
        self._frozen = None
        return {
            "move_loss": float(np.mean(move_losses)) if move_losses else float("nan"),
            "reward_loss": float(np.mean(rew_losses)) if rew_losses else float("nan"),
        }

    # ------------------------------------------------------------------ features & local obs
    def keys_tensor(self, keys):
        return torch.as_tensor(keys, dtype=torch.long, device=self.device).reshape(-1, self.key_len)

    def local_obs(self, keys):
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        return self.sim.local_obs(flat).reshape(*lead, self.tm_obs_dim)

    def teammate_local_obs(self, keys):
        """Exact local observations for teammates agent_id = 1..N: [..., N, 14],
        matching env.pursuit.local_obs.local_obs_from_key."""
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        R = flat.shape[0]
        ex_all = flat[:, 0::2]  # [R, 5]
        ey_all = flat[:, 1::2]  # [R, 5]
        out = torch.zeros((R, self.N, self.tm_obs_dim), dtype=torch.float32, device=self.device)
        sx = float(max(self.w - 1, 1))
        sy = float(max(self.h - 1, 1))
        for n in range(self.N):
            aid = n + 1
            ax = flat[:, 2 * aid]
            ay = flat[:, 2 * aid + 1]
            out[:, n, 0] = ax.float() / sx
            out[:, n, 1] = ay.float() / sy
            others = self._tm_others[n]
            dx = self.sim.odx[ax[:, None], ex_all[:, others]]  # [R, 4]
            dy = self.sim.ody[ay[:, None], ey_all[:, others]]  # [R, 4]
            vis = (dx.abs() <= self.r) & (dy.abs() <= self.r)
            v = vis.float()
            out[:, n, 2::3] = v
            out[:, n, 3::3] = v * dx.float() / self.r
            out[:, n, 4::3] = v * dy.float() / self.r
        return out.reshape(*lead, self.N, self.tm_obs_dim)

    def value_features(self, keys):
        """[..., 8]: raw unscaled rel_prey features matching FastSim.value_features for VGRec."""
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        return self.sim.rel_prey(flat).float().reshape(*lead, 8)

    def snapshot(self, single_member=True, reward_mode="capture", reward_scale=0.01):
        """Return a picklable CPU FrozenEnsembleEnvModel for RecUCTPlanner."""
        key = (bool(single_member), str(reward_mode), float(reward_scale))
        if self._frozen is None or getattr(self, "_frozen_key", None) != key:
            if single_member:
                e = int(self.num_updates % self.E)
                m_nets = [NumpyMLP.from_torch(self.move_nets[e])]
                r_nets = [NumpyMLP.from_torch(self.reward_nets[e])] if self._term_keys else None
            else:
                m_nets = [NumpyMLP.from_torch(m) for m in self.move_nets]
                r_nets = [NumpyMLP.from_torch(r) for r in self.reward_nets] if self._term_keys else None
            self._frozen = FrozenEnsembleEnvModel(
                (self.w, self.h), m_nets, r_nets, sample=True,
                reward_mode=reward_mode, reward_scale=reward_scale,
            )
            self._frozen_key = key
        return self._frozen

    def state_features(self, keys):
        """[..., 18]: scaled relative prey features + normalized absolute positions."""
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        rel = self.sim.rel_prey(flat).float() * self.feat_scale
        abs_k = flat.float() / self._key_scale
        return torch.cat([rel, abs_k], dim=-1).reshape(*lead, self.state_feat_dim)

    def teammate_features(self, keys):
        """[..., N, 24]: per teammate j=1..N, [rel_agent_j * scale (8), pos_j / (w-1) (2), tm_local_obs_j (14)]."""
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        R = flat.shape[0]
        rel = self.sim.rel_agents(flat)[:, 1:self.N + 1].float() * self.feat_scale
        pos = flat[:, 2:2 * (self.N + 1)].reshape(R, self.N, 2).float() / self._pos_scale
        tm_obs = self.teammate_local_obs(flat)
        return torch.cat([rel, pos, tm_obs], dim=-1).reshape(*lead, self.N, self.tm_feat_dim)

    def draw_noise(self, prefix, generator=None):
        return self.sim.draw_noise(prefix, generator=generator)

    # ------------------------------------------------------------------ ensemble inference & rollout
    @torch.no_grad()
    def predict_and_disagreement(self, keys, joint):
        """Returns (probs_all [E, R, 5, 5], disagreement [R]).
        Disagreement is the JS-divergence across ensemble members averaged over entities."""
        R = keys.shape[0]
        X = self.sim.transition_features(keys, joint).reshape(-1, 29)
        probs_list = []
        for net in self.move_nets:
            net.eval()
            p = torch.softmax(net(X), dim=-1).reshape(R, NUM_ENTITIES, 5)
            probs_list.append(p)
        probs_all = torch.stack(probs_list, dim=0)  # [E, R, 5, 5]
        p_bar = probs_all.mean(dim=0)               # [R, 5, 5]
        eps = 1e-8
        kl = (probs_all * (probs_all.clamp_min(eps).log() - p_bar[None].clamp_min(eps).log())).sum(-1)
        u = kl.mean(dim=(0, 2))                     # [R]
        return probs_all, u

    @torch.no_grad()
    def step(self, keys, joint, reward_scale=0.01, reward_mode="capture", member_idx=None,
             u_dir=None, order=None, return_disagreement=True, generator=None):
        """Stepped transition in M_hat.
        When `return_disagreement=False`, evaluates ONLY ONE ensemble member for 5x faster GPU rollouts.
        Returns (next_keys [R, 10], reward [R], terminal [R], disagreement [R])."""
        R = keys.shape[0]
        dev = self.device
        if u_dir is None:
            u_dir = torch.rand(R, NUM_ENTITIES, device=dev, generator=generator)
        if order is None:
            order = torch.argsort(torch.rand(R, NUM_ENTITIES, device=dev, generator=generator), dim=1)

        if not return_disagreement:
            if isinstance(member_idx, int):
                e = member_idx % self.E
            elif member_idx is None:
                e = int(torch.randint(self.E, (1,), device=dev, generator=generator).item())
            else:
                e = int(member_idx.reshape(-1)[0].item()) % self.E
            X = self.sim.transition_features(keys, joint).reshape(-1, 29)
            self.move_nets[e].eval()
            p_sel = torch.softmax(self.move_nets[e](X), dim=-1).reshape(R, NUM_ENTITIES, 5)
            cum = torch.cumsum(p_sel, dim=-1)
            dirs = (cum < u_dir[..., None]).sum(-1).clamp(max=4)
            nxt = self.sim.remove_collisions(keys, self.sim.apply_directions(keys, dirs), order)
            if self._term_keys:
                rf = self.sim.rel_prey(nxt).float()
                self.reward_nets[e].eval()
                r_sel = self.reward_nets[e](rf)
                term = r_sel[:, 1] > r_sel[:, 0]
            else:
                term = self.sim.is_terminal(nxt)
            u = torch.zeros(R, device=dev)
        else:
            probs_all, u = self.predict_and_disagreement(keys, joint)
            if member_idx is None:
                member_idx = torch.randint(self.E, (R,), device=dev, generator=generator)
            elif isinstance(member_idx, int):
                member_idx = torch.full((R,), member_idx % self.E, dtype=torch.long, device=dev)
            p_sel = probs_all[member_idx, torch.arange(R, device=dev)]  # [R, 5, 5]
            cum = torch.cumsum(p_sel, dim=-1)
            dirs = (cum < u_dir[..., None]).sum(-1).clamp(max=4)
            nxt = self.sim.remove_collisions(keys, self.sim.apply_directions(keys, dirs), order)

            if self._term_keys:
                rf = self.sim.rel_prey(nxt).float()
                r_scores = torch.stack([rnet(rf) for rnet in self.reward_nets], dim=0)  # [E, R, 2]
                r_sel = r_scores[member_idx, torch.arange(R, device=dev)]
                term = r_sel[:, 1] > r_sel[:, 0]
            else:
                term = self.sim.is_terminal(nxt)

        rew = compute_reward_torch(term, reward_mode=reward_mode, reward_scale=reward_scale)
        return nxt, rew, term, u

    @torch.no_grad()
    def movement_accuracy(self, n=512):
        if self._size == 0:
            return float("nan")
        idx = self.rng.choice(self._size, size=min(self._size, n), replace=False)
        keys = torch.as_tensor(self._keys[idx], dtype=torch.long, device=self.device)
        joint = torch.as_tensor(self._joint[idx], dtype=torch.long, device=self.device)
        nxt = torch.as_tensor(self._next[idx], dtype=torch.long, device=self.device)
        probs_all, _ = self.predict_and_disagreement(keys, joint)
        pred = probs_all.mean(0).argmax(-1)
        lab = self.movement_labels(keys, nxt, self.w, self.h)
        return float((pred == lab).float().mean().item())

    @torch.no_grad()
    def predator_movement_accuracy(self, n=512):
        """Argmax accuracy over controlled predators (entities 0..N), excluding random prey."""
        if self._size == 0:
            return float("nan")
        idx = self.rng.choice(self._size, size=min(self._size, n), replace=False)
        keys = torch.as_tensor(self._keys[idx], dtype=torch.long, device=self.device)
        joint = torch.as_tensor(self._joint[idx], dtype=torch.long, device=self.device)
        nxt = torch.as_tensor(self._next[idx], dtype=torch.long, device=self.device)
        probs_all, _ = self.predict_and_disagreement(keys, joint)
        pred = probs_all.mean(0)[:, :self.num_agents].argmax(-1)
        lab = self.movement_labels(keys, nxt, self.w, self.h)[:, :self.num_agents]
        return float((pred == lab).float().mean().item())

    @torch.no_grad()
    def reward_accuracy(self, n=256):
        if not self._term_keys or not self._nonterm_keys:
            return float("nan")
        half = max(1, min(n // 2, len(self._term_keys), len(self._nonterm_keys)))
        ti = self.rng.integers(len(self._term_keys), size=half)
        ni = self.rng.integers(len(self._nonterm_keys), size=half)
        t_k = torch.as_tensor(np.stack([self._term_keys[i] for i in ti]), dtype=torch.long, device=self.device)
        n_k = torch.as_tensor(np.stack([self._nonterm_keys[i] for i in ni]), dtype=torch.long, device=self.device)
        rk = torch.cat([t_k, n_k], dim=0)
        rf = self.sim.rel_prey(rk).float()
        ry = torch.cat([torch.ones(half, dtype=torch.long, device=self.device),
                        torch.zeros(half, dtype=torch.long, device=self.device)], dim=0)
        probs = torch.stack([torch.softmax(rnet(rf), dim=-1) for rnet in self.reward_nets], dim=0).mean(0)
        return float((probs.argmax(-1) == ry).float().mean().item())


class DomainEnsembleModel:
    """Ensemble wrapper for non-Pursuit domains (LBF, CMU) using algos.common.domain."""

    def __init__(self, domain, cfg, device="cpu", seed=0):
        self.domain = domain
        self.N = domain.N
        self.num_agents = domain.num_agents
        self.num_actions = domain.num_actions
        self.key_len = domain.key_len
        self.E = int(cfg.get("ensemble_size", 3))
        self.device = torch.device(device)
        self.sim = domain.torch_sim(self.device)
        self.feat_scale = float(domain.feat_scale)
        mcfg = {
            "lr": cfg.get("env_lr", 1e-3),
            "env_layers": cfg.get("env_layers", [256, 256]),
            "batch_size": cfg.get("env_batch", 32),
            "memory_size": cfg.get("env_memory", 30000),
        }
        self.models = [domain.env_model(mcfg, sample=True, seed=seed + 100 + e) for e in range(self.E)]
        self.rng = np.random.default_rng(seed)
        self.state_feat_dim = domain.vphi_dim
        self.tm_feat_dim = domain.phi_dim
        self._size = 0
        self.num_updates = 0
        self._frozen = None

    def __len__(self):
        return self._size

    def remember(self, key, joint, next_key, terminal):
        for m in self.models:
            m.remember(key, joint, next_key, terminal)
        self._size += 1

    def train_steps(self, n_steps, batch_size=64):
        if self._size == 0:
            return {"move_loss": float("nan")}
        losses = []
        for _ in range(int(n_steps)):
            for m in self.models:
                info = m.replay()
                if "move_loss" in info:
                    losses.append(info["move_loss"])
            self.num_updates += 1
        self._frozen = None
        return {"move_loss": float(np.mean(losses)) if losses else float("nan")}

    def keys_tensor(self, keys):
        return self.sim.keys_tensor(keys)

    def local_obs(self, keys):
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        out = self.sim.local_obs(flat)
        return out.reshape(*lead, out.shape[-1])

    def value_features(self, keys):
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        return self.sim.value_feats(flat).float().reshape(*lead, self.state_feat_dim)

    def snapshot(self, **kwargs):
        return self.models[0].snapshot()

    def state_features(self, keys):
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        return (self.sim.value_feats(flat).float() * self.feat_scale).reshape(*lead, self.state_feat_dim)

    def teammate_features(self, keys):
        lead = keys.shape[:-1]
        flat = keys.reshape(-1, self.key_len)
        return (self.sim.teammate_feats(flat)[:, 1:self.N + 1].float() * self.feat_scale).reshape(
            *lead, self.N, self.tm_feat_dim
        )

    def draw_noise(self, prefix, generator=None):
        return self.sim.draw_noise(prefix, generator=generator)

    @torch.no_grad()
    def step(self, keys, joint, reward_scale=0.01, reward_mode="capture", member_idx=None,
             u_dir=None, order=None, return_disagreement=True, generator=None):
        idx = member_idx if isinstance(member_idx, int) else int(self.rng.integers(self.E))
        m = self.models[idx % self.E]
        self.sim.set_env_model(m)
        nxt, r, term = self.sim.step(keys, joint, generator=generator)
        u = torch.zeros(keys.shape[0], device=self.device)
        rew = r.float() if reward_mode == "capture" else r * float(reward_scale)
        return nxt, rew, term, u

    def movement_accuracy(self, n=256):
        return self.models[0].movement_accuracy(n)

    def predator_movement_accuracy(self, n=256):
        return self.movement_accuracy(n)


def make_ensemble_model(domain, cfg, device, seed):
    if domain.env == "pursuit":
        return PursuitEnsembleModel(
            domain.world_size,
            domain.view_radius,
            num_teammates=domain.N,
            ensemble_size=cfg.get("ensemble_size", 5),
            env_layers=cfg.get("env_layers", (256, 256)),
            lr=cfg.get("env_lr", 1e-3),
            reward_lr=cfg.get("env_reward_lr", 1e-2),
            memory_size=cfg.get("env_memory", 200000),
            hist_memory_size=cfg.get("env_hist_memory", 100000),
            hist_frac=cfg.get("env_hist_frac", 0.3),
            device=device,
            seed=seed + 11,
        )
    return DomainEnsembleModel(domain, cfg, device=device, seed=seed + 11)
