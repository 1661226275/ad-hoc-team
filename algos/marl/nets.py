"""Networks of the MARL teammate pool (PyMARL conventions).

Agent input = local observation (14) + one-hot of the agent's previous action (4); no agent index (parameter
sharing, slot permutation in the environment). Recurrent agents: fc -> GRUCell -> fc; feed-forward: fc -> fc -> fc.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Agent(nn.Module):

    def __init__(self, in_dim, n_actions, hidden=64, recurrent=True):
        super().__init__()
        self.hidden, self.recurrent = hidden, recurrent
        self.fc1 = nn.Linear(in_dim, hidden)
        self.rnn = nn.GRUCell(hidden, hidden) if recurrent else nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, n_actions)

    def init_hidden(self, n, device=None):
        return torch.zeros(n, self.hidden, device=device)

    def forward(self, x, h):
        z = F.relu(self.fc1(x))
        h = self.rnn(z, h) if self.recurrent else F.relu(self.rnn(z))
        return self.fc2(h), h

    def unroll(self, x, h0=None):
        """x (B, T, n, in) -> outputs (B, T, n, out); hidden reset only at the start (whole episodes)."""
        B, T, n, _ = x.shape
        h = self.init_hidden(B * n, x.device) if h0 is None else h0
        outs = []
        for t in range(T):
            o, h = self.forward(x[:, t].reshape(B * n, -1), h)
            outs.append(o.view(B, n, -1))
        return torch.stack(outs, 1)


class VDNMixer(nn.Module):
    def forward(self, qs, state):
        return qs.sum(-1, keepdim=True)


class QMixer(nn.Module):
    """QMIX (Rashid et al., 2018): monotonic mixing with state-conditioned hypernetworks (PyMARL defaults)."""

    def __init__(self, n_agents, state_dim, embed=32, hyper=64):
        super().__init__()
        self.n, self.embed = n_agents, embed
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, n_agents * embed))
        self.hyper_wf = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, embed))
        self.hyper_b1 = nn.Linear(state_dim, embed)
        self.v = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, qs, state):
        """qs (..., n), state (..., S) -> (..., 1)."""
        lead = qs.shape[:-1]
        qs = qs.reshape(-1, 1, self.n)
        s = state.reshape(-1, state.shape[-1])
        w1 = torch.abs(self.hyper_w1(s)).view(-1, self.n, self.embed)
        b1 = self.hyper_b1(s).view(-1, 1, self.embed)
        hid = F.elu(torch.bmm(qs, w1) + b1)
        wf = torch.abs(self.hyper_wf(s)).view(-1, self.embed, 1)
        y = torch.bmm(hid, wf) + self.v(s).view(-1, 1, 1)
        return y.view(*lead, 1)


class StateCritic(nn.Module):
    """MAPPO centralised critic V(s) (shared team reward, so one value for all agents)."""

    def __init__(self, state_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)
