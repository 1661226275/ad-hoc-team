"""Result files for ODITS-style continuous training: one flat `eval.csv`,
plus `diagnostics.jsonl`, `train_log.csv`, `policy_sweep.csv`, and `meta.json`.
"""
import csv
import json
import os

COLUMNS = ["experiment", "env", "method", "seed", "condition",
           "global_step", "eval_team", "n_unseen",
           "episode_idx", "return", "steps", "eval_role"]


class ResultWriter:

    def __init__(self, root, experiment, env, method, seed):
        self.dir = os.path.join(root, experiment, env, method, f"seed{seed}")
        os.makedirs(self.dir, exist_ok=True)
        self.meta = {"experiment": experiment, "env": env, "method": method, "seed": seed}
        self._eval_path = os.path.join(self.dir, "eval.csv")
        self._diag_path = os.path.join(self.dir, "diagnostics.jsonl")
        self._train_path = os.path.join(self.dir, "train_log.csv")
        self._sweep_path = os.path.join(self.dir, "policy_sweep.csv")
        self._pending_rows = []
        self._eval_started = False
        self._sweep_started = False
        with open(self._eval_path, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
            self._eval_started = True
        open(self._diag_path, "w").close()
        with open(self._train_path, "w", newline="") as f:
            csv.writer(f).writerow(["global_step", "team", "kind", "return", "steps", "captured"])

    def add_eval(self, **row):
        full = dict(self.meta)
        full.update(row)
        self._pending_rows.append([full.get(c, "") if full.get(c, "") is not None else "" for c in COLUMNS])

    def flush(self):
        if not self._pending_rows:
            return
        with open(self._eval_path, "a" if self._eval_started else "w", newline="") as f:
            w = csv.writer(f)
            if not self._eval_started:
                w.writerow(COLUMNS)
                self._eval_started = True
            w.writerows(self._pending_rows)
        self._pending_rows = []

    def write_meta(self, meta):
        """Run description: type rotation, letter -> real type table, config."""
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1, default=_jsonable)

    def read_meta(self):
        path = os.path.join(self.dir, "meta.json")
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            return json.load(f)

    def add_sweep(self, rows):
        """All candidate policies of a hindsight-best evaluation:
        rows of (global_step, condition, eval_team, candidate, chosen, episode_idx, return, steps)."""
        with open(self._sweep_path, "a" if self._sweep_started else "w", newline="") as f:
            w = csv.writer(f)
            if not self._sweep_started:
                w.writerow(["global_step", "condition", "eval_team",
                            "candidate", "chosen", "episode_idx", "return", "steps"])
                self._sweep_started = True
            w.writerows(rows)

    def add_diag(self, record):
        with open(self._diag_path, "a") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")

    def add_train_episode(self, global_step, team, kind, ret, steps, captured):
        with open(self._train_path, "a", newline="") as f:
            csv.writer(f).writerow([global_step, team, kind, ret, steps, int(captured)])


def _jsonable(o):
    import numpy as np
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
