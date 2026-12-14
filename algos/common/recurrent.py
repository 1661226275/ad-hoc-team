"""Shared pieces of the model-free recurrent baselines: episode replay and batch assembly."""
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from core.nets import pad_sequences


class EpisodeRecorder:
    """Accumulates one episode from the stream of training transitions."""

    def __init__(self, extra_keys=()):
        self.extra_keys = extra_keys
        self.reset(None)

    def reset(self, first_obs):
        self.obs = [first_obs] if first_obs is not None else []
        self.act, self.rew = [], []
        self.extra = {k: [] for k in self.extra_keys}

    def add(self, action, reward, next_obs, **extra):
        self.act.append(action)
        self.rew.append(reward)
        self.obs.append(next_obs)
        for k in self.extra_keys:
            self.extra[k].append(extra[k])

    def finish(self, terminated, **meta):
        ep = {"obs": np.asarray(self.obs, dtype=np.float32), "act": np.asarray(self.act, dtype=np.int64),
              "rew": np.asarray(self.rew, dtype=np.float32), "terminated": bool(terminated)}
        for k in self.extra_keys:
            ep[k] = np.asarray(self.extra[k], dtype=np.float32)
        ep.update(meta)
        return ep


class EpisodeBuffer:
    """Replay of whole episodes; `max_steps` bounds the number of stored transitions, `max_episodes` the number of
    stored episodes (None = unbounded)."""

    def __init__(self, max_steps, rng, max_episodes=None):
        self.max_steps, self.rng, self.max_episodes = max_steps, rng, max_episodes
        self.episodes = deque()
        self.steps = 0

    def add(self, ep):
        self.episodes.append(ep)
        self.steps += len(ep["act"])
        while self.max_steps is not None and self.steps > self.max_steps and len(self.episodes) > 1:
            self.steps -= len(self.episodes.popleft()["act"])
        while self.max_episodes is not None and len(self.episodes) > self.max_episodes:
            self.steps -= len(self.episodes.popleft()["act"])

    def __len__(self):
        return len(self.episodes)

    def sample(self, n):
        idx = self.rng.integers(len(self.episodes), size=min(n, len(self.episodes)))
        return [self.episodes[int(i)] for i in idx]


def batchify(batch, num_actions, device):
    """List of episodes -> padded tensors.
    obs [B, T+1, O], prev_a [B, T+1, A] (zeros at t = 0), act [B, T], rew [B, T],
    mask [B, T] (valid transitions), term [B, T] (1 on a terminal transition)."""
    obs, lengths = pad_sequences([e["obs"] for e in batch])
    act, _ = pad_sequences([e["act"] for e in batch], dtype=np.int64)
    rew, _ = pad_sequences([e["rew"] for e in batch])
    T = act.shape[1]
    obs = torch.as_tensor(obs, device=device)
    act = torch.as_tensor(act, device=device)
    rew = torch.as_tensor(rew, device=device)
    steps = torch.as_tensor(lengths - 1, device=device)
    ar = torch.arange(T, device=device)[None, :]
    mask = (ar < steps[:, None]).float()
    terminated = torch.as_tensor([float(e["terminated"]) for e in batch], device=device)[:, None]
    term = (ar == (steps[:, None] - 1)).float() * terminated
    prev_a = torch.zeros(obs.shape[0], T + 1, num_actions, device=device)
    prev_a[:, 1:] = F.one_hot(act, num_actions).float()
    return {"obs": obs, "prev_a": prev_a, "act": act, "rew": rew, "mask": mask, "term": term, "T": T,
            "lengths": lengths}
