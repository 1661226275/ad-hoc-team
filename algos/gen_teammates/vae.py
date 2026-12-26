"""Recurrent Teammate VAE shared by GAMMA and TALENTS (§3.5.1).

Uses GlobalBehaviorDecoder from algos/dual_latent/behavior_space.py as the decoder
so generated teammates match the exact same input/state semantics.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.common.torch_sim import TorchPursuitSim
from algos.dual_latent.behavior_space import GlobalBehaviorDecoder

_SIM_CACHE = {}


def _get_sim(world_size, view_radius, device):
    dev = torch.device(device)
    key = (tuple(int(v) for v in world_size), int(view_radius), str(dev))
    sim = _SIM_CACHE.get(key)
    if sim is None:
        sim = TorchPursuitSim(key[0], key[1], device=dev)
        _SIM_CACHE[key] = sim
    return sim


@torch.no_grad()
def pursuit_teammate_features_batch(keys_seq, world_size, view_radius, num_teammates, feat_scale=0.25):
    """Exact match to PursuitEnsembleModel.teammate_features: [..., 10] -> [..., N, 24]."""
    keys_t = torch.as_tensor(keys_seq, dtype=torch.long)
    dev = keys_t.device
    lead = keys_t.shape[:-1]
    key_len = keys_t.shape[-1]
    N = int(num_teammates)
    w, h = int(world_size[0]), int(world_size[1])
    r = int(view_radius)
    sim = _get_sim((w, h), r, dev)

    flat = keys_t.reshape(-1, key_len)
    R = flat.shape[0]
    rel = sim.rel_agents(flat)[:, 1:N + 1].float() * float(feat_scale)

    sx = float(max(w - 1, 1))
    sy = float(max(h - 1, 1))
    pos_scale = torch.tensor([sx, sy], dtype=torch.float32, device=dev)
    pos = flat[:, 2:2 * (N + 1)].reshape(R, N, 2).float() / pos_scale

    tm_obs_dim = 2 + 3 * (N + 1)
    ex_all = flat[:, 0::2]
    ey_all = flat[:, 1::2]
    tm_obs = torch.zeros((R, N, tm_obs_dim), dtype=torch.float32, device=dev)
    n_ent = N + 2
    for n in range(N):
        aid = n + 1
        ax = flat[:, 2 * aid]
        ay = flat[:, 2 * aid + 1]
        tm_obs[:, n, 0] = ax.float() / sx
        tm_obs[:, n, 1] = ay.float() / sy
        others = [e for e in range(n_ent) if e != aid]
        dx = sim.odx[ax[:, None], ex_all[:, others]]
        dy = sim.ody[ay[:, None], ey_all[:, others]]
        vis = (dx.abs() <= r) & (dy.abs() <= r)
        v = vis.float()
        tm_obs[:, n, 2::3] = v
        tm_obs[:, n, 3::3] = v * dx.float() / float(r)
        tm_obs[:, n, 4::3] = v * dy.float() / float(r)

    return torch.cat([rel, pos, tm_obs], dim=-1).reshape(*lead, N, 8 + 2 + tm_obs_dim)


class TeammateVAE(nn.Module):
    """Recurrent encoder -> Gaussian latent z -> GlobalBehaviorDecoder."""

    def __init__(self, tm_feat_dim, num_teammates, num_actions, z_dim=16,
                 enc_hidden=128, dec_hidden=64):
        super().__init__()
        self.tm_feat_dim = int(tm_feat_dim)
        self.N = int(num_teammates)
        self.A = int(num_actions)
        self.z_dim = int(z_dim)
        self.enc_hidden = int(enc_hidden)
        self.dec_hidden = int(dec_hidden)

        enc_in = self.N * (self.tm_feat_dim + self.A)
        self.enc_fc = nn.Linear(enc_in, self.enc_hidden)
        self.enc_gru = nn.GRU(self.enc_hidden, self.enc_hidden, batch_first=True)
        self.fc_mu = nn.Linear(self.enc_hidden, self.z_dim)
        self.fc_logvar = nn.Linear(self.enc_hidden, self.z_dim)

        self.decoder = GlobalBehaviorDecoder(
            tm_feat_dim=self.tm_feat_dim,
            z_dim=self.z_dim,
            num_teammates=self.N,
            num_actions=self.A,
            gru_hidden=self.dec_hidden,
        )

    def encode(self, tm_feats, mates_oh, lengths):
        """tm_feats [B, L, N, F], mates_oh [B, L, N, A], lengths [B] -> (mu [B, Z], logvar [B, Z])."""
        B, L, N, _ = tm_feats.shape
        x = torch.cat([tm_feats, mates_oh], dim=-1).reshape(B, L, -1)
        x = F.relu(self.enc_fc(x))
        out, _ = self.enc_gru(x)
        idx = (lengths - 1).clamp(min=0, max=L - 1)
        h_last = out[torch.arange(B, device=out.device), idx]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last).clamp(-10.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, tm_feats, mates_oh, lengths, sample_z=True):
        mu, logvar = self.encode(tm_feats, mates_oh, lengths)
        z = self.reparameterize(mu, logvar) if sample_z else mu
        logits, _, _ = self.decoder.forward_seq(tm_feats, mates_oh, z)
        return logits, mu, logvar


def slice_episode_segments(episodes, seq_len):
    """Slice episodes into non-overlapping segments of at most `seq_len` steps.

    Each returned item: dict(keys [L, K], mates [L, N], ep_idx, team_id, len).
    """
    seq_len = int(seq_len)
    segs = []
    for ei, ep in enumerate(episodes):
        keys = ep["keys"]
        mates = ep["mates"]
        T = len(mates)
        if T == 0:
            continue
        tid = int(ep.get("team_id", -1))
        for s0 in range(0, T, seq_len):
            s1 = min(T, s0 + seq_len)
            if s1 <= s0:
                continue
            segs.append({
                "keys": np.asarray(keys[s0:s1], dtype=np.int64),
                "mates": np.asarray(mates[s0:s1], dtype=np.int64),
                "ep_idx": int(ei),
                "team_id": tid,
                "len": int(s1 - s0),
            })
    return segs


def _collate_segments(segs, spec, feat_scale, device):
    B = len(segs)
    L_max = max(s["len"] for s in segs)
    key_len = segs[0]["keys"].shape[1]
    N = int(spec.num_teammates)
    A = int(spec.num_actions)

    keys = np.zeros((B, L_max, key_len), dtype=np.int64)
    mates = np.zeros((B, L_max, N), dtype=np.int64)
    lengths = np.zeros((B,), dtype=np.int64)
    for i, s in enumerate(segs):
        L = s["len"]
        keys[i, :L] = s["keys"]
        mates[i, :L] = s["mates"]
        lengths[i] = L

    dev = torch.device(device)
    keys_t = torch.as_tensor(keys, dtype=torch.long, device=dev)
    mates_t = torch.as_tensor(mates, dtype=torch.long, device=dev)
    lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=dev)
    tm_feats = pursuit_teammate_features_batch(
        keys_t, spec.world_size, spec.view_radius, N, feat_scale=feat_scale,
    )
    mates_oh = F.one_hot(mates_t, A).float()
    mask = (torch.arange(L_max, device=dev)[None, :] < lengths_t[:, None]).float()
    return tm_feats, mates_t, mates_oh, lengths_t, mask


def _elbo_terms(logits, mates_t, mask, mu, logvar):
    B, L, N, A = logits.shape
    ce_elem = F.cross_entropy(
        logits.reshape(-1, A), mates_t.reshape(-1), reduction="none",
    ).view(B, L, N)
    mask_n = mask[:, :, None]
    recon_sum = (ce_elem * mask_n).sum(dim=(1, 2)).mean()
    denom = (mask.sum() * float(N)).clamp_min(1.0)
    recon_mean = (ce_elem * mask_n).sum() / denom
    acc = ((logits.argmax(dim=-1) == mates_t).float() * mask_n).sum() / denom
    kl = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()
    return recon_sum, recon_mean, acc, kl


@torch.no_grad()
def _eval_vae(vae, val_segs, spec, feat_scale, batch_size, device):
    vae.eval()
    tot_ce = 0.0
    tot_acc = 0.0
    tot_kl = 0.0
    tot_items = 0.0
    tot_seqs = 0
    for s0 in range(0, len(val_segs), batch_size):
        chunk = val_segs[s0:s0 + batch_size]
        tm_feats, mates_t, mates_oh, lengths_t, mask = _collate_segments(chunk, spec, feat_scale, device)
        logits, mu, logvar = vae(tm_feats, mates_oh, lengths_t, sample_z=False)
        _, recon_mean, acc, kl = _elbo_terms(logits, mates_t, mask, mu, logvar)
        n_items = float(mask.sum().item()) * float(spec.num_teammates)
        tot_ce += float(recon_mean.item()) * n_items
        tot_acc += float(acc.item()) * n_items
        tot_kl += float(kl.item()) * len(chunk)
        tot_items += n_items
        tot_seqs += len(chunk)
    return (
        tot_ce / max(tot_items, 1.0),
        tot_acc / max(tot_items, 1.0),
        tot_kl / max(tot_seqs, 1),
    )


@torch.no_grad()
def encode_segments_mu(vae, segs, spec, feat_scale, batch_size=128, device="cpu"):
    """Encode all segments to deterministic latent means mu [M, z_dim] (numpy float64)."""
    vae.eval()
    out = []
    for s0 in range(0, len(segs), batch_size):
        chunk = segs[s0:s0 + batch_size]
        tm_feats, _, mates_oh, lengths_t, _ = _collate_segments(chunk, spec, feat_scale, device)
        mu, _ = vae.encode(tm_feats, mates_oh, lengths_t)
        out.append(mu.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(out, axis=0) if out else np.zeros((0, vae.z_dim), dtype=np.float64)


def train_teammate_vae(episodes, spec, cfg, rng, device="cpu"):
    """Train TeammateVAE once at the end of Phase A (80/20 episode holdout).

    Returns (frozen_vae, stats_dict).
    """
    n_eps = len(episodes)
    assert n_eps >= 2, f"Need at least 2 episodes to train TeammateVAE, got {n_eps}"
    perm = rng.permutation(n_eps)
    n_val = max(1, int(round(0.2 * n_eps)))
    if n_eps - n_val < 1:
        n_val = 1
    val_ep_idx = sorted(int(i) for i in perm[:n_val])
    tr_ep_idx = sorted(int(i) for i in perm[n_val:])

    seq_len = int(cfg.get("seq_len", 100))
    feat_scale = float(cfg.get("feat_scale", 0.25))
    tr_segs = slice_episode_segments([episodes[i] for i in tr_ep_idx], seq_len)
    val_segs = slice_episode_segments([episodes[i] for i in val_ep_idx], seq_len)
    if not tr_segs:
        raise ValueError("No valid training segments collected for TeammateVAE")
    if not val_segs:
        val_segs = tr_segs[:min(16, len(tr_segs))]

    N = int(spec.num_teammates)
    A = int(spec.num_actions)
    tm_feat_dim = 8 + 2 + (2 + 3 * (N + 1))
    z_dim = int(cfg.get("z_dim", 16))
    enc_hidden = int(cfg.get("vae_hidden", 128))
    dec_hidden = int(cfg.get("dec_hidden", 64))
    vae_steps = int(cfg.get("vae_steps", 5000))
    batch_size = int(cfg.get("vae_batch", 64))
    lr = float(cfg.get("vae_lr", 2e-3))
    beta_max = float(cfg.get("beta_max", 1.0))
    beta_anneal_frac = float(cfg.get("beta_anneal_frac", 0.5))
    val_every = max(1, int(cfg.get("val_every", 200)))
    val_max_segs = int(cfg.get("val_max_segs", 512))
    selection_mode = str(cfg.get("selection_mode", "min_val_recon"))
    kl_cap = float(cfg.get("kl_cap", 32.0))

    if val_max_segs > 0 and len(val_segs) > val_max_segs:
        v_pick = rng.choice(len(val_segs), size=val_max_segs, replace=False)
        val_eval_segs = [val_segs[int(i)] for i in sorted(v_pick)]
    else:
        val_eval_segs = val_segs

    dev = torch.device(device)
    vae = TeammateVAE(
        tm_feat_dim=tm_feat_dim, num_teammates=N, num_actions=A,
        z_dim=z_dim, enc_hidden=enc_hidden, dec_hidden=dec_hidden,
    ).to(dev)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, vae_steps), eta_min=lr * 0.15)
    beta_anneal_steps = max(1, int(round(beta_anneal_frac * vae_steps)))

    best_under_cap = None   # (val_ce, step, val_acc, val_kl, state_dict)
    best_any = None         # (val_kl, val_ce, step, val_acc, state_dict)
    best_recon = None       # (val_ce, step, val_acc, val_kl, state_dict)

    n_tr = len(tr_segs)
    for step in range(1, vae_steps + 1):
        vae.train()
        idx = rng.integers(n_tr, size=min(batch_size, n_tr))
        chunk = [tr_segs[int(i)] for i in idx]
        tm_feats, mates_t, mates_oh, lengths_t, mask = _collate_segments(chunk, spec, feat_scale, dev)
        logits, mu, logvar = vae(tm_feats, mates_oh, lengths_t, sample_z=True)
        recon_sum, _, _, kl = _elbo_terms(logits, mates_t, mask, mu, logvar)
        beta = beta_max * min(1.0, float(step) / float(beta_anneal_steps))
        loss = recon_sum + beta * kl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
        opt.step()
        sched.step()

        if step == 1 or step % val_every == 0 or step == vae_steps:
            val_ce, val_acc, val_kl = _eval_vae(vae, val_eval_segs, spec, feat_scale, max(batch_size, 64), dev)
            sd = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
            if best_recon is None or val_ce < best_recon[0]:
                best_recon = (val_ce, step, val_acc, val_kl, sd)
            if selection_mode == "gamma_kl_cap":
                if val_kl < kl_cap and (best_under_cap is None or val_ce < best_under_cap[0]):
                    best_under_cap = (val_ce, step, val_acc, val_kl, sd)
                if best_any is None or val_kl < best_any[0]:
                    best_any = (val_kl, val_ce, step, val_acc, sd)

    if selection_mode == "gamma_kl_cap":
        if best_under_cap is not None:
            sel_ce, sel_step, sel_acc, sel_kl, sel_sd = best_under_cap
            sel_rule = "kl_cap"
        else:
            sel_kl, sel_ce, sel_step, sel_acc, sel_sd = best_any
            sel_rule = "min_kl_fallback"
    else:
        sel_ce, sel_step, sel_acc, sel_kl, sel_sd = best_recon
        sel_rule = "min_val_recon"

    vae.load_state_dict({k: v.to(dev) for k, v in sel_sd.items()})
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    stats = {
        "vae_val_ce": round(float(sel_ce), 5),
        "vae_val_acc": round(float(sel_acc), 5),
        "vae_val_kl": round(float(sel_kl), 5),
        "vae_best_step": int(sel_step),
        "vae_sel_rule": sel_rule,
        "vae_n_train_eps": len(tr_ep_idx),
        "vae_n_val_eps": len(val_ep_idx),
        "vae_n_train_segs": len(tr_segs),
        "vae_n_val_segs": len(val_segs),
        "train_ep_idx": tr_ep_idx,
        "val_ep_idx": val_ep_idx,
    }
    return vae, stats
