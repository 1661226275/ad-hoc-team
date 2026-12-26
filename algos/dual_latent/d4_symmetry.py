"""Exact D4 dihedral symmetry group operations for square Pursuit torus (w == h).

Group elements (order 8), with centered square reflection c = size - 1:
  0: e    (x' = x,     y' = y)     M = [[ 1,  0], [ 0,  1]]
  1: r90  (x' = c - y, y' = x)     M = [[ 0, -1], [ 1,  0]]
  2: r180 (x' = c - x, y' = c - y) M = [[-1,  0], [ 0, -1]]
  3: r270 (x' = y,     y' = c - x) M = [[ 0,  1], [-1,  0]]
  4: fx   (x' = c - x, y' = y)     M = [[-1,  0], [ 0,  1]]
  5: fy   (x' = x,     y' = c - y) M = [[ 1,  0], [ 0, -1]]
  6: fd1  (x' = y,     y' = x)     M = [[ 0,  1], [ 1,  0]]
  7: fd2  (x' = c - y, y' = c - x) M = [[ 0, -1], [-1,  0]]

Action indices match env.pursuit.utils.agent_directions() / local_channel.MOVES:
  0: RIGHT (1, 0), 1: LEFT (-1, 0), 2: DOWN (0, 1), 3: UP (0, -1).
"""
import torch

D4_ORDER = 8

# ACTION_PERM[g, a] = transformed action index when applying group element g
ACTION_PERM = torch.tensor([
    [0, 1, 2, 3],  # 0: e
    [2, 3, 1, 0],  # 1: r90
    [1, 0, 3, 2],  # 2: r180
    [3, 2, 0, 1],  # 3: r270
    [1, 0, 2, 3],  # 4: fx
    [0, 1, 3, 2],  # 5: fy
    [2, 3, 0, 1],  # 6: fd1
    [3, 2, 1, 0],  # 7: fd2
], dtype=torch.long)

# 2D orthogonal representation matrices M_g (index 0..7)
_M_LIST = torch.tensor([
    [[1.0, 0.0], [0.0, 1.0]],    # 0: e
    [[0.0, -1.0], [1.0, 0.0]],   # 1: r90
    [[-1.0, 0.0], [0.0, -1.0]],  # 2: r180
    [[0.0, 1.0], [-1.0, 0.0]],   # 3: r270
    [[-1.0, 0.0], [0.0, 1.0]],   # 4: fx
    [[1.0, 0.0], [0.0, -1.0]],   # 5: fy
    [[0.0, 1.0], [1.0, 0.0]],    # 6: fd1
    [[0.0, -1.0], [-1.0, 0.0]],  # 7: fd2
], dtype=torch.float32)

# 1D characters: det(M_g) and hv(g) (axis-swap parity, +1 on V4 = {e, r180, fx, fy})
_DET_SIGN = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
_HV_SIGN = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=torch.float32)


def transform_keys(keys, g, size):
    """Apply D4 elements g [B] (long in 0..7) to Pursuit keys [B, ..., 2*E] (long)."""
    c = int(size) - 1
    orig_shape = keys.shape
    B = int(orig_shape[0])
    E = int(orig_shape[-1]) // 2
    xy = keys.reshape(B, *orig_shape[1:-1], E, 2)
    x = xy[..., 0]
    y = xy[..., 1]
    cx = c - x
    cy = c - y

    # Build [8, B, ..., E, 2] then select per batch row b using g[b]
    cand_x = torch.stack([x, cy, cx, y, cx, x, y, cy], dim=0)
    cand_y = torch.stack([y, x, cy, cx, y, cy, x, cx], dim=0)
    cands = torch.stack([cand_x, cand_y], dim=-1)  # [8, B, ..., E, 2]

    g_dev = torch.as_tensor(g, dtype=torch.long, device=keys.device).reshape(B)
    # Permute to [B, 8, ...] for clean gather
    perm_dims = (1, 0, *range(2, cands.dim()))
    cands_b = cands.permute(*perm_dims)  # [B, 8, ..., E, 2]
    idx = g_dev.reshape(B, *([1] * (cands_b.dim() - 1))).expand(B, 1, *cands_b.shape[2:])
    out = cands_b.gather(1, idx).squeeze(1)
    return out.reshape(orig_shape)


def transform_actions(actions, g):
    """Apply D4 elements g [B] (long in 0..7) to actions [B, ...] (long in 0..3)."""
    orig_shape = actions.shape
    B = int(orig_shape[0])
    g_dev = torch.as_tensor(g, dtype=torch.long, device=actions.device).reshape(B)
    perm = ACTION_PERM.to(actions.device)[g_dev]  # [B, 4]
    flat = actions.reshape(B, -1)
    out = perm.gather(1, flat)
    return out.reshape(orig_shape)


def transform_z(z, g):
    """Differentiable orthogonal D4 representation rho(g) on latent codes z [B, ..., z_dim]."""
    orig_shape = z.shape
    B = int(orig_shape[0])
    z_dim = int(orig_shape[-1])
    g_dev = torch.as_tensor(g, dtype=torch.long, device=z.device).reshape(B)
    n_pairs = max(1, (z_dim - 4) // 2)
    p_dim = 2 * n_pairs
    M_g = _M_LIST.to(device=z.device, dtype=z.dtype)[g_dev]  # [B, 2, 2]

    # Transform first 2*n_pairs dims as 2D vectors under M_g
    z_lead = z[..., :p_dim].reshape(B, -1, 2)  # [B, M, 2] where M includes middle dims * n_pairs
    z_pair_out = torch.einsum("bij,bmj->bmi", M_g, z_lead).reshape(*orig_shape[:-1], p_dim)

    parts = [z_pair_out]
    rem = z_dim - p_dim
    if rem > 0:
        tail = z[..., p_dim:]
        signs = torch.ones((B, rem), dtype=z.dtype, device=z.device)
        signs[:, 0] = _DET_SIGN.to(device=z.device, dtype=z.dtype)[g_dev]
        if rem >= 2:
            signs[:, 1] = _HV_SIGN.to(device=z.device, dtype=z.dtype)[g_dev]
        view_shape = (B, *([1] * (z.dim() - 2)), rem)
        parts.append(tail * signs.reshape(view_shape))
    return torch.cat(parts, dim=-1)


def d4_orbit_codes(Z_real):
    """Generate non-identity D4 orbit codes [(7 * K_r), z_dim] for Z_real [K_r, z_dim]."""
    K_r = int(Z_real.shape[0])
    out = []
    for gi in range(1, D4_ORDER):
        g = torch.full((K_r,), gi, dtype=torch.long, device=Z_real.device)
        out.append(transform_z(Z_real, g))
    return torch.cat(out, dim=0)
