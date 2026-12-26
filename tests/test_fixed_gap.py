"""Unit tests for FixedGap (FX*/FY*) and motivation-only NearGap (NGR/NGL) teammates."""
import itertools

import numpy as np
import pytest

from env.pursuit.state import PursuitState
from env.pursuit.teammates.handcoded import TEAMMATE_CLASSES, _torus_prey_bfs, make_teammate
from env.pursuit.utils import agent_directions, move


def _make_state(agents, prey, ws=(8, 8)):
    return PursuitState(tuple(agents), (tuple(prey),), tuple(ws))


def test_all_fixed_and_near_gap_registered():
    for name in ("FXR", "FXL", "FXD", "FXU", "FYR", "FYL", "FYU", "FMR", "FML", "FMD", "FMU", "NGR", "NGL"):
        assert name in TEAMMATE_CLASSES
        tm = make_teammate(name, 1, (8, 8))
        assert tm.short == name


@pytest.mark.parametrize("name", ("FXR", "FXL", "FXD", "FXU", "FYR", "FYL", "FYU", "FMR", "FML", "FMD", "FMU", "NGR", "NGL"))
def test_permutation_invariance_over_teammates(name):
    rng = np.random.default_rng(42)
    ws = (8, 8)
    for _ in range(40):
        cells = rng.choice(64, size=5, replace=False)
        pts = [(int(c % 8), int(c // 8)) for c in cells]
        ego, mates, prey = pts[0], pts[1:4], pts[4]
        base_state = _make_state([ego] + mates, prey, ws)
        base_act = {
            mates[i]: make_teammate(name, i + 1, ws).policy(base_state)
            for i in range(3)
        }
        for perm in itertools.permutations(range(3)):
            p_mates = [mates[i] for i in perm]
            st = _make_state([ego] + p_mates, prey, ws)
            for j in range(3):
                got = make_teammate(name, j + 1, ws).policy(st)
                np.testing.assert_allclose(got, base_act[p_mates[j]], atol=1e-12)


def test_exact_sort_key_tie_breaking():
    # Prey at (0, 0). Gap R => target dirs [L(1), D(2), U(3)] = [(7,0), (0,1), (0,7)].
    # Place 3 teammates symmetrically at (1,1), (7,1), (1,7): all equidistant to all non-local ties.
    # Sort key = 8 * ((y - yp) % 8) + ((x - xp) % 8):
    #   (1,1) -> 9, (7,1) -> 15, (1,7) -> 57.
    ws = (8, 8)
    prey = (0, 0)
    ego = (4, 4)
    mates = [(1, 7), (7, 1), (1, 1)]  # intentionally unsorted
    st = _make_state([ego] + mates, prey, ws)

    bfs = _torus_prey_bfs(ws)
    target_dirs = [1, 2, 3]  # L, D, U
    sorted_m = sorted(mates, key=lambda p: 8 * (p[1] % 8) + (p[0] % 8))
    assert sorted_m == [(1, 1), (7, 1), (1, 7)]
    costs = [[bfs[td][p[0]][p[1]] for td in target_dirs] for p in sorted_m]
    best_c, best_p = None, None
    for perm in itertools.permutations(range(3)):
        tot = sum(costs[i][perm[i]] for i in range(3))
        if best_c is None or tot < best_c:
            best_c, best_p = tot, perm
    # Verify teammate at (1, 1) (index 3 in agents) moves toward target_dirs[best_p[0]] using FX order (R,L,D,U)
    t_dir = target_dirs[best_p[0]]
    p_got = make_teammate("FXR", 3, ws).policy(st)
    cur_d = bfs[t_dir][1][1]
    dirs = agent_directions()
    exp_a = None
    for a in (0, 1, 2, 3):
        nxt = move((1, 1), dirs[a], ws)
        if nxt not in st.occupied_cells and bfs[t_dir][nxt[0]][nxt[1]] < cur_d:
            exp_a = a
            break
    assert exp_a is not None
    assert p_got[exp_a] == 1.0


def test_fx_vs_fy_axis_preference():
    # Mate 1 at (6, 6) heading to target (0, 1) (D of prey (0, 0)) with FXR vs FYR
    # Wait: construct a clean state where mate 1 is definitely assigned (0, 1) or (1, 0) and needs diagonal step.
    ws = (8, 8)
    prey = (0, 0)
    ego = (4, 4)
    # Gap R -> targets L(7,0), D(0,1), U(0,7). Put mate2 at (7,0), mate3 at (0,7), mate1 at (2,3) -> must go to D(0,1).
    st = _make_state([ego, (2, 3), (7, 0), (0, 7)], prey, ws)
    p_fx = make_teammate("FXR", 1, ws).policy(st)
    p_fy = make_teammate("FYR", 1, ws).policy(st)
    # FX checks R, L, D, U -> chooses LEFT (1) toward (1, 3)
    # FY checks D, U, R, L -> chooses UP (3) toward (2, 2)
    assert p_fx[1] == 1.0
    assert p_fy[3] == 1.0


def test_target_cell_moves_onto_prey():
    ws = (8, 8)
    prey = (3, 3)
    ego = (0, 0)
    # Put mates on L(2,3), D(3,4), U(3,2) with FXR (gap is R(4,3))
    st = _make_state([ego, (2, 3), (3, 4), (3, 2)], prey, ws)
    assert make_teammate("FXR", 1, ws).policy(st)[0] == 1.0  # RIGHT onto prey
    assert make_teammate("FXR", 2, ws).policy(st)[3] == 1.0  # UP onto prey
    assert make_teammate("FXR", 3, ws).policy(st)[2] == 1.0  # DOWN onto prey


def test_blocked_fallback_uniform():
    ws = (8, 8)
    prey = (0, 0)
    # Box mate 1 at (3, 3) with ego and other mates, wait only 4 entities so can't box all 4 dirs unless prey is adjacent too
    # Neighbors of (1, 0): (2,0), (0,0)=prey, (1,1), (1,7)
    st = _make_state([(2, 0), (1, 0), (1, 1), (1, 7)], prey, ws)
    # Mate 1 is at (1,0) which is gap R for FXR -> must move away from prey, but ALL 4 neighbors are occupied!
    p = make_teammate("FXR", 1, ws).policy(st)
    np.testing.assert_allclose(p, np.full(4, 0.25), atol=1e-12)


def test_near_gap_switches_per_teammate_with_joint_assignment():
    ws = (8, 8)
    prey = (3, 3)
    ego = (0, 0)
    # Mate 1 at (3, 6) has dist 3 (>2) -> GR; Mate 2 at (3, 5) has dist 2 (<=2) -> FXR/FXL joint assign;
    # Mate 3 at (4, 3) sits on R(4,3) (dist 1 <= 2).
    st = _make_state([ego, (3, 6), (3, 5), (4, 3)], prey, ws)
    gr = make_teammate("GR", 1, ws).policy(st)
    ngr1 = make_teammate("NGR", 1, ws).policy(st)
    ngl1 = make_teammate("NGL", 1, ws).policy(st)
    np.testing.assert_allclose(ngr1, gr, atol=1e-12)
    np.testing.assert_allclose(ngl1, gr, atol=1e-12)

    # Mate 3 at (4,3) with NGR (gap R) must NOT capture prey; with NGL (gap L) (4,3) IS a target cell -> moves LEFT onto prey!
    fxr3 = make_teammate("FXR", 3, ws).policy(st)
    fxl3 = make_teammate("FXL", 3, ws).policy(st)
    ngr3 = make_teammate("NGR", 3, ws).policy(st)
    ngl3 = make_teammate("NGL", 3, ws).policy(st)
    np.testing.assert_allclose(ngr3, fxr3, atol=1e-12)
    np.testing.assert_allclose(ngl3, fxl3, atol=1e-12)
    assert ngl3[1] == 1.0  # LEFT onto prey
    assert ngr3[1] == 0.0  # must vacate R gap instead of capturing


def test_fixed_gap_uniform_fm_shortest_path_capture_and_blocked():
    ws = (8, 8)
    prey = (0, 0)
    ego = (4, 4)
    # Same diagonal state as test_fx_vs_fy_axis_preference: mate 1 at (2, 3) heading to D(0, 1).
    # Shortest unblocked moves are LEFT(1) and UP(3); FMR splits uniformly (0.5, 0.5).
    st = _make_state([ego, (2, 3), (7, 0), (0, 7)], prey, ws)
    p_fx = make_teammate("FXR", 1, ws).policy(st)
    p_fy = make_teammate("FYR", 1, ws).policy(st)
    p_fm = make_teammate("FMR", 1, ws).policy(st)
    assert p_fx[1] == 1.0
    assert p_fy[3] == 1.0
    np.testing.assert_allclose(p_fm, [0.0, 0.5, 0.0, 0.5], atol=1e-12)

    # Target-cell capture moves directly onto prey.
    st_cap = _make_state([(0, 0), (2, 3), (3, 4), (3, 2)], (3, 3), ws)
    assert make_teammate("FMR", 1, ws).policy(st_cap)[0] == 1.0
    assert make_teammate("FMR", 2, ws).policy(st_cap)[3] == 1.0
    assert make_teammate("FMR", 3, ws).policy(st_cap)[2] == 1.0

    # Blocked fallback returns uniform random over 4 actions.
    st_blk = _make_state([(2, 0), (1, 0), (1, 1), (1, 7)], (0, 0), ws)
    np.testing.assert_allclose(make_teammate("FMR", 1, ws).policy(st_blk), np.full(4, 0.25), atol=1e-12)


def test_fixed_gap_uniform_fm_pure_behavior_shift_tv_sanity():
    rng = np.random.default_rng(123)
    ws = (8, 8)
    names = ("FMR", "FXR", "FYR", "FXL", "TA")
    tms = {n: [make_teammate(n, i + 1, ws) for i in range(3)] for n in names}
    pols = {n: [] for n in names}
    for _ in range(500):
        cells = rng.choice(64, size=5, replace=False)
        pts = [(int(c % 8), int(c // 8)) for c in cells]
        st = _make_state(pts[:4], pts[4], ws)
        for n in names:
            for mi in range(3):
                pols[n].append(tms[n][mi].policy(st))
    arr = {n: np.asarray(pols[n]) for n in names}

    def tv(a, b):
        return float(0.5 * np.abs(arr[a] - arr[b]).sum(axis=-1).mean())

    tv_fxr = tv("FMR", "FXR")
    tv_fyr = tv("FMR", "FYR")
    tv_fxl = tv("FMR", "FXL")
    tv_ta = tv("FMR", "TA")
    assert 0.20 < tv_fxr < 0.45, f"unexpected TV(FMR, FXR)={tv_fxr}"
    assert 0.20 < tv_fyr < 0.45, f"unexpected TV(FMR, FYR)={tv_fyr}"
    assert tv_fxr < tv_fxl, f"expected TV(FMR, FXR) < TV(FMR, FXL), got {tv_fxr} vs {tv_fxl}"
    assert tv_fxr < tv_ta, f"expected TV(FMR, FXR) < TV(FMR, TA), got {tv_fxr} vs {tv_ta}"
