"""Small network helpers shared by all algorithms."""
import numpy as np
import torch
import torch.nn as nn

from core import flops as _flops


class MLP(nn.Module):
    """Plain ReLU MLP: sizes = [in, h1, ..., out], no activation on the output."""

    def __init__(self, sizes):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def numpy(self):
        return NumpyMLP.from_torch(self)


class NumpyMLP:
    """Frozen numpy copy of an MLP for fast single-sample inference inside planners.
    Picklable, so it can be shipped to evaluation worker processes."""

    def __init__(self, weights):
        self.weights = weights          # list of (W [in, out], b [out])

    @staticmethod
    def from_torch(mlp):
        ws = []
        for m in mlp.net:
            if isinstance(m, nn.Linear):
                ws.append((m.weight.detach().cpu().numpy().T.astype(np.float64).copy(),
                           m.bias.detach().cpu().numpy().astype(np.float64).copy()))
        return NumpyMLP(ws)

    def __call__(self, x):
        if _flops.ENABLED:
            macs = self.__dict__.get("_macs")
            if macs is None:
                macs = self.__dict__["_macs"] = sum(W.shape[0] * W.shape[1] for W, _ in self.weights)
            _flops.add(2 * macs * (x.shape[0] if getattr(x, "ndim", 1) > 1 else 1))
        h = x
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(self.weights):
            h = h @ W + b
            if i < last:
                np.maximum(h, 0.0, out=h)
        return h


def np_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def hard_update(target, source):
    target.load_state_dict(source.state_dict())


def to_cpu_copy(module):
    """Deep CPU copy of a module in eval mode with gradients disabled."""
    import copy
    m = copy.deepcopy(module).to("cpu")
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def pad_sequences(seqs, pad_value=0.0, dtype=np.float32):
    """List of arrays [T_i, ...] -> array [B, T_max, ...] and lengths."""
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    t_max = int(lengths.max())
    first = np.asarray(seqs[0])
    out = np.full((len(seqs), t_max) + first.shape[1:], pad_value, dtype=dtype)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out, lengths


def length_mask(lengths, t_max, device):
    """[B, T] float mask, 1 where t < length."""
    ar = torch.arange(t_max, device=device)[None, :]
    return (ar < torch.as_tensor(lengths, device=device)[:, None]).float()
