"""Experimental protocol (design doc 3): sequences, type mapping, checkpoints, evaluation sets, seeds."""
import zlib

import numpy as np

# Letter -> real teammate type. Pursuit: A, B, C follow the team order of the TEAMSTER code
# (teammate aware, greedy, probabilistic destinations); D is GP.
# LBF (user, 2026-11-28, after the pre-check of doc 3, section 9.3): H1 and H2 are judged one type by the same-type
# test (A3'), so H2 takes letter F (it first appears in EFG of experiment 1, where G stays new) and TA takes B.
TYPE_MAP = {
    "pursuit": {"A": "TA", "B": "GR", "C": "PD", "D": "GP"},
    "lbf": {"A": "H1", "B": "TA", "C": "H3", "D": "H4", "E": "GR", "F": "H2", "G": "PD"},
    # CMU navigation (TEAMSTER section 5.1; code order teammate aware, greedy, probabilistic destinations)
    "isr": {"A": "TA", "B": "GR", "C": "PD"},
}

_EXP2_PURSUIT = ["AAA", "BBB", "AAB", "BCC", "DDD", "ACD"]
_EXP2_TEST_PURSUIT = ["ABB", "ABC", "ACC", "ABD", "CDD"]
SEQUENCES = {
    "exp1": {"pursuit": ["AAA", "BBB", "AAB", "CCC", "BCD"],
             "lbf": ["AAA", "BBB", "AAB", "CCC", "BCD", "EEE", "EFG"],
             "isr": ["AA", "BB", "AB", "CC", "BC"]},           # ISR: PROVISIONAL (2 teammates, K = 3), pre-check only
    "exp2": {"pursuit": _EXP2_PURSUIT,
             "lbf": _EXP2_PURSUIT + ["EEE", "DEF", "GGG", "CFG"]},
}
TEST_TEAMS = {
    "exp2": {"pursuit": _EXP2_TEST_PURSUIT,
             "lbf": _EXP2_TEST_PURSUIT + ["ADE", "BEE", "CEF", "AFG", "BGG"]},
}
# Ablations train on the sequence of experiment 2 and are evaluated as in both experiments
# (design doc 3, section 7).
SEQUENCES["ablation"] = SEQUENCES["exp2"]
TEST_TEAMS["ablation"] = TEST_TEAMS["exp2"]
# Stage-1 sample-efficiency runs (restructure of 2026-11-30, experiment 1): one session with one team,
# the fixed letter -> type table (A = TA, B = GR), only the current team evaluated.
STAGE1_TEAMS = ("AAA", "BBB", "AAB")
for _t in STAGE1_TEAMS:
    SEQUENCES[f"s1_{_t}"] = {"pursuit": [_t]}

# Zero-shot protocol H (design doc 3, section 1.0, 2026-12-08): three homogeneous training sessions AAA -> BBB -> CCC,
# every one of the 20 compositions of A..D tested at every checkpoint. The letter -> type table rotates with the seed
# (type_rotation), so seed s holds out the real type of letter D: seed 0 GP, 1 TA, 2 GR, 3 PD (each type once in
# 4 seeds) and the training order rotates too. Teams with D always have u >= 1; mixes of A..C have u = 0 once their
# types are in the library; segment A = the end of session 1 (one anchor), segment B = sessions 2 and 3.
ZS_COMPOSITIONS = tuple("".join(c) for c in __import__("itertools").combinations_with_replacement("ABCD", 3))
SEQUENCES["zsH"] = {"pursuit": ["AAA", "BBB", "CCC"]}
TEST_TEAMS["zsH"] = {"pursuit": list(ZS_COMPOSITIONS)}

CHECKPOINT_PCTS = tuple(range(0, 101, 10))


def checkpoint_pcts(step_pct=10):
    """Checkpoints of a session: 0%, step_pct%, ..., 100% (default every 10%, doc 3 section 3.3)."""
    step_pct = int(step_pct)
    assert step_pct > 0 and 100 % step_pct == 0, "checkpoint step must divide 100"
    return tuple(range(0, 101, step_pct))


def real_types(team_str, env="pursuit", rotation=0):
    """'AAB' -> ('TA', 'TA', 'GR'). `rotation` cyclically shifts the letter->type table (exp2)."""
    letters = sorted(TYPE_MAP[env])
    types = [TYPE_MAP[env][l] for l in letters]
    table = {l: types[(i + rotation) % len(types)] for i, l in enumerate(letters)}
    return tuple(table[c] for c in team_str)


def stable_seed(*parts):
    """Deterministic 32-bit seed from ints / strings (independent of PYTHONHASHSEED)."""
    ints = [zlib.crc32(p.encode()) if isinstance(p, str) else int(p) for p in parts]
    return int(np.random.SeedSequence(ints).generate_state(1)[0])


def session_order(seed, session_idx, team_types):
    """Random assignment of team members to teammate indices 1..N at the start of a session."""
    rng = np.random.default_rng(stable_seed(seed, "session-order", session_idx))
    perm = rng.permutation(len(team_types))
    return tuple(team_types[int(i)] for i in perm)


def type_rotation(experiment, env, seed):
    """Experiment 2, ablations, and ODITS hand-coded protocols rotate the letter -> type table with the seed
    (seed s shifts it by s positions), so that 'unseen teammate' results do not depend on which type happens to
    be held out. Experiment 1 keeps the fixed table."""
    return int(seed) % len(TYPE_MAP[env]) if experiment in ("exp2", "ablation", "zsH", "odits_h", "odits_lbf") else 0


def _exp1_plan(seq, session_idx, pct):
    if pct == 0:
        return [(session_idx, seq[session_idx])]
    return [(j, seq[j]) for j in range(session_idx + 1)]


def _exp2_plan(tests, session_idx, pct):
    if pct == 0 and session_idx > 0:
        return []
    return [(None, t) for t in tests]


def eval_plan(experiment, env, session_idx, pct):
    """Teams evaluated at a checkpoint -> list of (eval_session or None, team_str).

    exp1: session s (0-based) evaluates the training teams of sessions 0..s; at 0% only the
          current team (the earlier ones were just measured at 100% of the previous session).
    exp2: the fixed test teams (eval_session None); 0% only in the first session.
    ablation: both of the above, on the training sequence of experiment 2.
    s1_<team>: stage-1 run (one session), the current team.
    """
    if experiment == "exp1":
        return _exp1_plan(SEQUENCES["exp1"][env], session_idx, pct)
    if experiment == "exp2":
        return _exp2_plan(TEST_TEAMS["exp2"][env], session_idx, pct)
    if experiment == "ablation":
        return (_exp1_plan(SEQUENCES["ablation"][env], session_idx, pct)
                + _exp2_plan(TEST_TEAMS["ablation"][env], session_idx, pct))
    if experiment.startswith("s1_"):
        return _exp1_plan(SEQUENCES[experiment][env], session_idx, pct)
    if experiment in ("zsH", "zsM", "zsMi"):
        return _exp2_plan(TEST_TEAMS[experiment][env], session_idx, pct)
    raise ValueError(experiment)


def n_unseen(experiment, env, session_idx, pct, team_str):
    """Label u of a test team (doc 3, section 5.3): number of its members whose type has not been
    added to the library yet, counted from the true letters. A type counts as added at the end of
    the session that introduces it: checkpoints inside session s use the value at the end of
    session s - 1, the 100% checkpoint the value at the end of session s."""
    seq = SEQUENCES[experiment][env]
    done = session_idx + (1 if pct == 100 else 0)
    if experiment in INTERLEAVED:        # every training policy is met in every block: seen after the first block
        seen = set("".join(seq)) if done >= 1 else set()
    else:
        seen = set("".join(seq[:done]))
    return sum(1 for c in team_str if c not in seen)


def eval_episode_seed(seed, team_str, episode_idx):
    """Seed of one evaluation episode: fixes teammate ordering, initial state and the environment's
    random stream. Shared by every method and every checkpoint of the same run seed."""
    return stable_seed(seed, "eval", team_str, episode_idx)


# Zero-shot protocol M (design doc 3, section 1.0; user decisions 2026-12-08): the MARL teammate pool, ODITS-style
# split (Gu et al. 2022, appendix A.4) of the 15 screened policies into 8 training and 7 test policies
# (scripts/screen_marl_pool.py -> results_zs/marl_pool/screen.json, or $AHT_MARL_SPLIT). Letters A..H are the training
# policies, I..O the test policies; the letter -> policy table is permuted with the seed (letter_table), so the order
# of the 8 homogeneous training sessions AAA -> ... -> HHH and the members of the fixed mixed teams vary over seeds.
# Test teams (24; user 2026-12-08: mixed teams reduced to 9): the 8 training and 7 test policies as homogeneous teams,
# plus 3 mixed teams of three different policies for each of
#   u = 0: three training policies (a composition never trained on),
#   u = 1: two training policies + one test policy,
#   u = 2: one training policy + two test policies.
# Coverage: the u = 0 teams contain every training policy; the u = 1 and u = 2 teams together contain every training
# and every test policy. Mixed teams are drawn once from a fixed stream and are the same letters in every seed and
# method (the letter -> policy table is permuted per seed, so the policies behind them differ over seeds).
ZSM_TRAIN_LETTERS = "ABCDEFGH"
ZSM_TEST_LETTERS = "IJKLMNO"
ZSM_MIXED_PER_U = 3


def _zsm_test_teams():
    tr, te = ZSM_TRAIN_LETTERS, ZSM_TEST_LETTERS
    assert ZSM_MIXED_PER_U == 3 and len(tr) == 8 and len(te) == 7
    rng = np.random.default_rng(stable_seed("zsM-mixed-9"))
    p = [tr[int(i)] for i in rng.permutation(len(tr))]
    u0 = [p[0:3], p[3:6], p[6:8] + [p[int(rng.integers(6))]]]            # every training policy at least once
    r = [tr[int(i)] for i in rng.permutation(len(tr))]
    q = [te[int(i)] for i in rng.permutation(len(te))]
    u1 = [[r[0], r[1], q[0]], [r[2], r[3], q[1]], [r[4], r[5], q[2]]]
    extra_pair = [q[int(rng.integers(3))], q[3 + int(rng.integers(4))]]   # one more pair, not one already used
    u2 = [[r[6], q[3], q[4]], [r[7], q[5], q[6]], [r[int(rng.integers(6))]] + extra_pair]
    mixed = ["".join(sorted(m)) for m in u0 + u1 + u2]
    return [l * 3 for l in tr] + [l * 3 for l in te] + mixed


SEQUENCES["zsM"] = {"pursuit": [l * 3 for l in ZSM_TRAIN_LETTERS]}
TEST_TEAMS["zsM"] = {"pursuit": _zsm_test_teams()}
# Interleaved control of protocol M (user 2026-12-08): same policies, test teams, letter table and reference lines;
# every training episode's team is one of the training policies drawn at random, the label given to the method;
# blocks of T real steps (8 x T in all, as the session form) end with the library integration (core/runner.py).
SEQUENCES["zsMi"] = SEQUENCES["zsM"]
TEST_TEAMS["zsMi"] = TEST_TEAMS["zsM"]
INTERLEAVED = {"zsMi"}


def zsm_split_path():
    import os
    return os.environ.get("AHT_MARL_SPLIT") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_zs", "marl_pool", "screen.json")


_TABLES = {}


def letter_table(experiment, env, seed):
    """Letter -> real teammate type of a run. Protocol M / odits_m: the train / test split of the screened MARL
    policies, each group permuted with the seed; every other experiment: TYPE_MAP rotated by type_rotation."""
    if experiment in ("zsM", "zsMi", "odits_m"):
        import json
        path = zsm_split_path()
        key = (path, int(seed))
        if key not in _TABLES:
            with open(path) as f:
                split = json.load(f)["split"]
            train, test = list(split["train"]), list(split["test"])
            assert len(train) == len(ZSM_TRAIN_LETTERS) and len(test) == len(ZSM_TEST_LETTERS), \
                f"{path}: protocol M needs {len(ZSM_TRAIN_LETTERS)} training and {len(ZSM_TEST_LETTERS)} test policies"
            rng = np.random.default_rng(stable_seed(seed, "zsM-letters"))
            train = [train[int(i)] for i in rng.permutation(len(train))]
            test = [test[int(i)] for i in rng.permutation(len(test))]
            _TABLES[key] = dict(zip(ZSM_TRAIN_LETTERS + ZSM_TEST_LETTERS, train + test))
        return dict(_TABLES[key])
    rotation = type_rotation(experiment, env, seed)
    return {l: real_types(l, env, rotation)[0] for l in sorted(TYPE_MAP[env])}


def team_types(experiment, env, seed, team_str):
    """'AAB' -> the real types of the team in this run (letter_table)."""
    table = letter_table(experiment, env, seed)
    return tuple(table[c] for c in team_str)


# ------------------------------------------------------------------ ODITS-style continuous training pools (no sessions)
_ODITS_M_TRAIN = [l * 3 for l in ZSM_TRAIN_LETTERS]
_ODITS_M_TEST = [l * 3 for l in ZSM_TEST_LETTERS]
_ODITS_M_ALL = _zsm_test_teams()

_ODITS_H_TRAIN = ["AAA", "BBB", "CCC"]
_ODITS_H_HOM = ["AAA", "BBB", "CCC", "DDD"]
_ODITS_H_ALL = list(ZS_COMPOSITIONS)

_ODITS_LBF_TRAIN = ["AAA", "BBB", "CCC", "DDD", "EEE"]
_ODITS_LBF_HOM = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
_ODITS_LBF_ALL = _ODITS_LBF_HOM + ["ADE", "BEE", "CEF", "AFG", "BGG"]

TRAIN_TEAMS = {
    "odits_m": {"pursuit": _ODITS_M_TRAIN},
    "odits_h": {"pursuit": _ODITS_H_TRAIN},
    "odits_lbf": {"lbf": _ODITS_LBF_TRAIN},
}

EVAL_TEAMS = {
    "odits_m": {
        "pursuit": {
            "test": _ODITS_M_TEST,
            "hom": _ODITS_M_TRAIN + _ODITS_M_TEST,
            "all": _ODITS_M_ALL,
        }
    },
    "odits_h": {
        "pursuit": {
            "test": ["DDD"],
            "hom": _ODITS_H_HOM,
            "all": _ODITS_H_ALL,
        }
    },
    "odits_lbf": {
        "lbf": {
            "test": ["FFF", "GGG"],
            "hom": _ODITS_LBF_HOM,
            "all": _ODITS_LBF_ALL,
        }
    },
}


def train_teams(experiment, env):
    """Flat list of training teams for ODITS-style continuous training (fallback to SEQUENCES)."""
    if experiment in TRAIN_TEAMS and env in TRAIN_TEAMS[experiment]:
        return list(TRAIN_TEAMS[experiment][env])
    if experiment in SEQUENCES and env in SEQUENCES[experiment]:
        return list(SEQUENCES[experiment][env])
    raise ValueError(f"Unknown training pool for experiment={experiment}, env={env}")


def eval_teams(experiment, env, eval_set="all"):
    """List of (team_str, n_unseen) pairs for checkpoint evaluation."""
    tr = train_teams(experiment, env)
    seen_letters = set("".join(tr))
    if experiment in EVAL_TEAMS and env in EVAL_TEAMS[experiment]:
        sets = EVAL_TEAMS[experiment][env]
        if eval_set not in sets:
            raise ValueError(f"Unknown eval_set={eval_set} for {experiment}/{env}; choose from {list(sets)}")
        teams = list(sets[eval_set])
    elif experiment in TEST_TEAMS and env in TEST_TEAMS[experiment]:
        teams = list(TEST_TEAMS[experiment][env]) if eval_set == "test" else list(dict.fromkeys(tr + TEST_TEAMS[experiment][env]))
    else:
        teams = list(tr)
    return [(t, sum(1 for c in t if c not in seen_letters)) for t in teams]


def load_split(split_file, split_id):
    """Load a split entry from a JSON manifest file (path relative to experiment1/ or absolute)."""
    import json
    import os
    path = str(split_file)
    if not os.path.isabs(path):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, path)
    with open(path) as f:
        data = json.load(f)
    splits = data.get("splits", data)
    if split_id not in splits:
        raise KeyError(f"Unknown split_id={split_id!r} in {path}")
    entry = dict(splits[split_id])
    entry["_path"] = path
    entry["_split_id"] = split_id
    return entry


def parse_team_label(team_str, type_map=None):
    """Parse a team label ('P1+P2+P3' policy-ID format or legacy 'ABC' + type_map) into policy ID tuple."""
    if "+" in team_str:
        return tuple(team_str.split("+"))
    if type_map is not None:
        return tuple(type_map[c] for c in team_str)
    raise ValueError(f"Cannot resolve team string {team_str!r} without '+' separator or type_map")


def resolve_split(cfg):
    """If cfg defines split_file & split_id, return (train_teams, eval_pairs, type_map_or_None, entry); else None."""
    sf = cfg.get("split_file")
    sid = cfg.get("split_id")
    if not (sf and sid):
        return None
    entry = load_split(sf, sid)
    tmap = dict(entry["type_map"]) if entry.get("type_map") else None
    tr = list(entry.get("train_teams", []))
    ev_raw = list(entry.get("eval_teams", []))
    dev_raw = list(entry.get("dev_teams", []))
    ev_all = list(dict.fromkeys(ev_raw + dev_raw))
    seen_policies = set(p for t in tr for p in parse_team_label(t, tmap))
    ev = [(t, sum(1 for p in parse_team_label(t, tmap) if p not in seen_policies)) for t in ev_all]
    entry["_dev_teams_set"] = set(dev_raw)
    entry["_team_types_map"] = {
        t: parse_team_label(t, tmap) for t in list(dict.fromkeys(tr + ev_all))
    }
    return tr, ev, tmap, entry
