"""Job queue of the full Pursuit run (exp1 + exp2 + ablations, agreed 2026-11-13).

    python -m scripts.queue_full --results results_full --seeds 0 1 2 3 --gpus 2 5 6 7 8 --per-gpu 2

Meant to run inside tmux (scripts/launch_full.sh). Behaviour:
  * seed-major order: every job of seed s is started before any job of seed s+1; inside a seed the
    longest jobs go first. Seed s+1 only fills slots that seed s leaves free.
  * at most `per_gpu` jobs per GPU and at most `cpu_budget` busy cores (1 + eval workers per job).
  * code snapshot: at the first start the code (algos, core, env, scripts, configs) is copied to
    <results>/_queue/code and every job runs from there, so later edits of the working copy never
    change a queued run. `--refresh-code` replaces the snapshot (only affects jobs not started yet).
  * resumable: a job counts as done when its meta.json says completed (reference: its csv exists);
    restarting the controller skips done jobs and re-adopts jobs whose process is still alive.
    A job interrupted mid-run restarts from scratch.
  * a failed job is retried `--retries` times, then left failed; the queue goes on.
  * after all jobs of a seed are done, `scripts.report_full` summarises the seeds finished so far.
  * create <results>/_queue/STOP to stop launching new jobs (running ones continue).
  * job fields (JSON lists): "gpu_needed" false = CPU job outside the GPU slots; "device" (default cuda:0
    for GPU jobs, cpu otherwise); "group" + --group-max NAME=K = at most K running jobs of that group.
    A job that cannot start (GPUs full, group full) does not block the jobs after it.
  * --code-name: directory of the snapshot under _queue/ (a new name leaves the old snapshot in place for
    jobs still running from it, e.g. when a new controller adopts them).
  * job field "results": the job's own results root (default --results; the queue directory stays under
    --results). Several worlds can share one queue this way.
  * --gpu-gate GPUS=STATUS_JSON (repeatable): those GPUs take no job until every job listed in that other
    queue's status.json is done or failed (e.g. wait for another experiment on GPUs 4-9).
  * --avoid-foreign: never place a job on a GPU that runs a compute process this controller did not start.
Status: <results>/_queue/status.txt (table), status.json, queue.log; job logs in _queue/logs/.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("algos", "core", "env", "scripts", "configs")

# (name, method, experiment, extra --set overrides, eval workers, rough hours per run)
ABLATIONS = {
    "ours_concat": ["ours.q_condition=concat"],
    "ours_teamlib": ["ours.library=team"],
    "ours_td": ["ours.q_target=td", "ours.shaping=false"],
}


def job_specs(seed, ours_exp2=False):
    jobs = [("reference", "reference", e, [], 8, 0.05) for e in ("exp1", "exp2", "ablation")]
    jobs += [
        ("teamster", "teamster", "exp2", [], 10, 6.0),
        ("teamster", "teamster", "exp1", [], 10, 5.0),
        ("ours", "ours", "ablation", [], 6, 2.5),          # ablation default, also exp2's Ours
        ("ours_concat", "ours", "ablation", ABLATIONS["ours_concat"], 6, 2.5),
        ("ours_teamlib", "ours", "ablation", ABLATIONS["ours_teamlib"], 6, 2.3),
        ("ours", "ours", "exp1", [], 6, 2.0),
        ("ours_td", "ours", "ablation", ABLATIONS["ours_td"], 6, 1.8),
    ]
    if ours_exp2:
        jobs.append(("ours", "ours", "exp2", [], 6, 2.4))
    for m, h in (("odits", 0.7), ("plastic_policy", 0.4), ("recbayes", 0.3)):
        jobs += [(m, m, "exp2", [], 4, h), (m, m, "exp1", [], 4, h * 0.8)]
    out = []
    for name, method, exp, sets, workers, hours in jobs:
        out.append({"id": f"s{seed}:{exp}:{name}", "seed": seed, "name": name, "method": method,
                    "experiment": exp, "sets": sets, "workers": workers, "hours": hours,
                    "gpu_needed": method != "reference"})
    return out


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Queue:

    def __init__(self, args):
        self.args = args
        self.results = Path(args.results).resolve()
        self.qdir = self.results / "_queue"
        self.logs = self.qdir / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.code = self.qdir / args.code_name
        self.group_max = {}
        for item in args.group_max:
            k, v = item.split("=", 1)
            self.group_max[k] = int(v)
        self.status_path = self.qdir / "status.json"
        if args.jobs:                            # explicit job list (scripts/make_tune_jobs.py), list order = priority
            self.jobs = json.loads(Path(args.jobs).read_text())
        else:
            self.jobs = [j for s in args.seeds for j in job_specs(s, args.ours_exp2)]
        for j in self.jobs:
            if j.get("results"):
                j["results"] = str(Path(j["results"]).resolve())
            if any(s.startswith("split_id=") for s in j.get("sets", [])):
                assert f"experiment={j['experiment']}" in j["sets"], (
                    f"Job {j['id']} sets must include experiment={j['experiment']} to match out_dir()"
                )
        self.gates = []
        for item in args.gpu_gate:
            gs, path = item.split("=", 1)
            self.gates.append(({int(g) for g in gs.split(",")}, Path(path).resolve()))
        self.state = {}
        if self.status_path.exists():
            self.state = json.loads(self.status_path.read_text())
        for j in self.jobs:
            self.state.setdefault(j["id"], {"state": "pending", "attempts": 0})
        self.reported = set(self.state.get("_reported", {}).get("seeds", []))

    # ------------------------------------------------------------------ helpers
    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.qdir / "queue.log", "a") as f:
            f.write(line + "\n")

    def snapshot_code(self):
        if self.code.exists() and not self.args.refresh_code:
            return
        tmp = self.qdir / "code.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        for d in CODE_DIRS:
            shutil.copytree(ROOT / d, tmp / d, ignore=ignore)
        if self.code.exists():
            shutil.rmtree(self.code)
        tmp.rename(self.code)
        self.log(f"code snapshot -> {self.code}")

    def config(self, job):
        return job.get("config") or f"configs/pursuit_full_{job['experiment']}.yaml"

    def job_results(self, job):
        return Path(job["results"]) if job.get("results") else self.results

    def out_dir(self, job):
        res = self.job_results(job)
        env = job.get("env", "pursuit")                  # LBF jobs carry env: lbf (scripts/make_lbf_jobs.py)
        if job["method"] == "reference":
            return res / job["experiment"] / env / "_reference" / f"seed{job['seed']}"
        return res / job["experiment"] / env / job["name"] / f"seed{job['seed']}"

    def is_done(self, job):
        d = self.out_dir(job)
        if job["method"] == "reference":
            return (d / "reference.csv").exists()
        meta = d / "meta.json"
        try:
            return bool(json.loads(meta.read_text()).get("completed"))
        except Exception:
            return False

    def command(self, job):
        cmd = [sys.executable, "-B", "-m", "scripts.run", "--method", job["method"], "--config", self.config(job),
               "--seed", str(job["seed"]), "--results", str(self.job_results(job)),
               "--set", f"eval_workers={job['workers']}"]
        if job["method"] != "reference":
            dev = job.get("device") or ("cuda:0" if job["gpu_needed"] else "cpu")
            cmd += ["--device", dev, "--name", job["name"]]
        for s in job["sets"] + list(self.args.set):
            cmd += ["--set", s]
        return cmd

    @staticmethod
    def alive(pid):
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        try:   # zombie / reused pid check
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                return b"scripts.run" in f.read()
        except OSError:
            return False

    def save(self):
        self.state["_reported"] = {"seeds": sorted(self.reported)}
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.status_path)
        rows = [f"updated {now()}   results {self.results}",
                f"{'job':34s} {'state':9s} {'gpu':>3s} {'try':>3s} {'started':19s} {'finished':19s} {'hours':>5s}"]
        counts = {}
        for j in self.jobs:
            st = self.state[j["id"]]
            counts[st["state"]] = counts.get(st["state"], 0) + 1
            hrs = ""
            if st.get("start_ts"):
                hrs = f"{((st.get('end_ts') or time.time()) - st['start_ts']) / 3600:5.2f}"
            rows.append(f"{j['id']:34s} {st['state']:9s} {str(st.get('gpu', '')):>3s} {st['attempts']:3d} "
                        f"{st.get('start', ''):19s} {st.get('end', ''):19s} {hrs:>5s}")
        rows.insert(1, "  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
        notes = getattr(self, "gate_note", {})
        if notes:
            rows.insert(2, "gpus: " + "  ".join(f"{g}: {v}" for g, v in sorted(notes.items())))
        (self.qdir / "status.txt").write_text("\n".join(rows) + "\n")

    # --------------------------------------------------------------- main loop
    def running(self):
        return [j for j in self.jobs if self.state[j["id"]]["state"] == "running"]

    def start(self, job, gpu):
        st = self.state[job["id"]]
        st["attempts"] += 1
        log_path = self.logs / f"{job['id'].replace(':', '_')}.log"
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        env.setdefault("AHT_MARL_POOL", str(ROOT / "results_zs" / "marl_runs"))
        env.setdefault("AHT_MARL_SPLIT", str(ROOT / "results_zs" / "marl_pool" / "screen.json"))
        env["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None else ""
        with open(log_path, "a") as out:
            out.write(f"\n===== {now()} attempt {st['attempts']} gpu {gpu}\n{' '.join(self.command(job))}\n")
            out.flush()
            p = subprocess.Popen(self.command(job), cwd=self.code, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        self.procs[job["id"]] = p
        st.update(state="running", pid=p.pid, gpu=gpu, start=now(), start_ts=time.time(), end="", end_ts=None,
                  log=str(log_path))
        self.log(f"start  {job['id']} gpu={gpu} pid={p.pid} attempt={st['attempts']}")

    def check(self, job):
        st = self.state[job["id"]]
        p = self.procs.get(job["id"])
        if p is not None:
            code = p.poll()
            if code is None:
                return
        else:                                   # adopted from an earlier controller
            if self.alive(st["pid"]):
                return
            code = None
        self.procs.pop(job["id"], None)
        st.update(end=now(), end_ts=time.time(), exit=code)
        if self.is_done(job):
            st["state"] = "done"
            self.log(f"done   {job['id']} ({(st['end_ts'] - st['start_ts']) / 3600:.2f} h)")
        elif st["attempts"] <= self.args.retries:
            st["state"] = "pending"
            self.log(f"FAILED {job['id']} exit={code}; will retry")
        else:
            st["state"] = "failed"
            self.log(f"FAILED {job['id']} exit={code}; giving up (see {st.get('log')})")

    def gpu_available(self):
        """GPUs that may take a job this round: not gated, and (--avoid-foreign) no foreign compute process."""
        ok = set(self.args.gpus)
        self.gate_note = {}
        for gpus, path in self.gates:
            try:
                st = json.loads(path.read_text())
                open_jobs = [k for k, v in st.items() if not k.startswith("_") and isinstance(v, dict)
                             and v.get("state") in ("pending", "running")]
            except Exception:
                open_jobs = ["?"]
            if open_jobs:
                ok -= gpus
                for g in gpus:
                    self.gate_note[g] = f"gated ({len(open_jobs)} open in {path.parent.parent.name})"
        if self.args.avoid_foreign:
            mine = {self.state[j["id"]].get("pid") for j in self.running()}
            try:
                idx = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30).stdout
                bus = {l.split(",")[1].strip(): int(l.split(",")[0]) for l in idx.strip().splitlines()}
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
                                      capture_output=True, text=True, timeout=30).stdout
                for l in apps.strip().splitlines():
                    pid, b = int(l.split(",")[0]), l.split(",")[1].strip()
                    g = bus.get(b)
                    if g in ok and pid not in mine:
                        ok.discard(g)
                        self.gate_note[g] = f"foreign pid {pid}"
            except Exception as e:                # cannot query: be conservative, keep the gates only
                self.log(f"nvidia-smi query failed: {e}")
        return ok

    def pick(self, avail=None):
        if (self.qdir / "STOP").exists():
            return None
        running = self.running()
        busy = sum(1 + j["workers"] for j in running)
        avail = set(self.args.gpus) if avail is None else avail
        per_gpu = {g: 0 for g in self.args.gpus if g in avail}
        for j in running:
            if self.state[j["id"]].get("gpu") in per_gpu:
                per_gpu[self.state[j["id"]]["gpu"]] += 1
        groups = {}
        for j in running:
            if j.get("group"):
                groups[j["group"]] = groups.get(j["group"], 0) + 1
        for job in self.jobs:                    # list order = priority (seed-major, longest first)
            if self.state[job["id"]]["state"] != "pending":
                continue
            g = job.get("group")
            if g and groups.get(g, 0) >= self.group_max.get(g, 1 << 30):
                continue                         # group full: later jobs may still start
            if running and busy + 1 + job["workers"] > self.args.cpu_budget:
                return None
            if not job["gpu_needed"]:
                return job, None
            allowed = job.get("allowed_gpus")
            cand_gpus = {g: c for g, c in per_gpu.items() if allowed is None or g in allowed}
            if not cand_gpus:
                continue
            gpu = min(cand_gpus, key=lambda g: (cand_gpus[g], self.args.gpus.index(g)))
            if cand_gpus[gpu] >= self.args.per_gpu:
                continue                         # GPUs full: a later job may still start
            return job, gpu
        return None

    def report(self):
        if self.args.jobs:                       # custom job lists are summarised by their own scripts
            return
        for seed in self.args.seeds:
            if seed in self.reported:
                continue
            if all(self.state[j["id"]]["state"] == "done" for j in self.jobs if j["seed"] == seed):
                seeds = sorted(set(self.reported) | {seed})
                cmd = [sys.executable, "-B", "-m", "scripts.report_full", "--results", str(self.results),
                       "--seeds", *map(str, seeds)]
                self.log(f"report seeds {seeds}")
                with open(self.logs / "report.log", "a") as out:
                    out.write(f"\n===== {now()} {' '.join(cmd)}\n")
                    out.flush()
                    # the working copy's report script (may be improved while the runs go on)
                    code = subprocess.call(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
                self.log(f"report exit={code}")
                self.reported.add(seed)

    def run(self):
        self.snapshot_code()
        self.procs = {}
        for job in self.jobs:                    # resume
            st = self.state[job["id"]]
            if st["state"] == "done" or self.is_done(job):
                st["state"] = "done"
            elif st["state"] == "running" and st.get("pid") and self.alive(st["pid"]):
                self.log(f"adopt  {job['id']} pid={st['pid']}")
            elif st["state"] == "running":       # its process died with the old controller
                st["state"] = "pending"
            elif st["state"] == "failed" and self.args.retry_failed:
                st.update(state="pending", attempts=0)
        self.save()
        self.log(f"queue: {len(self.jobs)} jobs, seeds {self.args.seeds}, gpus {self.args.gpus} x {self.args.per_gpu}, "
                 f"cpu budget {self.args.cpu_budget}")
        while True:
            for job in self.running():
                self.check(job)
            avail = self.gpu_available()
            while True:
                nxt = self.pick(avail)
                if nxt is None:
                    break
                self.start(*nxt)
                if nxt[1] is not None:            # count our new process as ours at the next check
                    avail.add(nxt[1])
            self.save()
            self.report()
            states = [self.state[j["id"]]["state"] for j in self.jobs]
            if not any(s in ("running", "pending") for s in states):
                break
            if not self.running() and (self.qdir / "STOP").exists():
                self.log("STOP file present and nothing running; exiting")
                break
            time.sleep(self.args.poll)
        self.save()
        self.log(f"queue finished: {sum(s == 'done' for s in states)} done, {sum(s == 'failed' for s in states)} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--gpus", type=int, nargs="+", default=[2, 5, 6, 7, 8])
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--cpu-budget", type=int, default=140)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--retry-failed", action="store_true", help="put failed jobs back in the queue")
    ap.add_argument("--ours-exp2", action="store_true", help="also run Ours on exp2 separately")
    ap.add_argument("--refresh-code", action="store_true")
    ap.add_argument("--poll", type=float, default=30)
    ap.add_argument("--set", action="append", default=[], help="extra override for every job (smoke tests)")
    ap.add_argument("--jobs", default=None, help="JSON job list instead of the full-run jobs (ignores --seeds)")
    ap.add_argument("--code-name", default="code", help="snapshot directory under <results>/_queue")
    ap.add_argument("--gpu-gate", action="append", default=[], metavar="GPUS=STATUS_JSON",
                    help="comma-separated GPUs that stay closed until the queue of that status.json is finished")
    ap.add_argument("--avoid-foreign", action="store_true",
                    help="skip GPUs that run compute processes not started by this controller")
    ap.add_argument("--group-max", action="append", default=[], metavar="GROUP=K",
                    help="at most K running jobs of a job group (job field 'group')")
    args = ap.parse_args()
    Queue(args).run()


if __name__ == "__main__":
    main()
