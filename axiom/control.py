"""
control.py - the "Free GPUs" and "Control" pages of the dashboard.

Shared by the coordinator (dashboard on the coordinator node), serve_dashboard.py
(viewer on visu01) and `scout.py harvest --loop`. One file is the single source
of truth for the harvesting settings:

    run_dir/harvest.json   enabled, interval, max GPUs, excluded GPU types, ...,
                           pending requests from the dashboard (harvest now,
                           release a job, cancel pending jobs), the executor's
                           heartbeat and the action log
    run_dir/cluster.json   last cluster snapshot (nodes, free GPUs, job limits, plan)
    run_dir/control.key    secret key: only a browser that has it may change anything

Exactly one process EXECUTES (talks to Slurm): the first one alive that can run
sbatch/squeue - normally the coordinator, else the viewer or scout on visu01.
Others defer to it while its heartbeat is fresh. Every change goes through a
file lock, so two processes never submit for the same free GPUs.
"""
from __future__ import annotations

import argparse
import fcntl
import hmac
import json
import os
import secrets
import shutil
import socket
import sys
import threading
import time
from collections import deque
from contextlib import redirect_stdout
from io import StringIO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scout  # noqa: E402

EXECUTOR_TTL = 90          # seconds without heartbeat before another process takes over
LOOP_S = 5
CLUSTER_EVERY = 20
SETTABLE = {"enabled": bool, "interval": float, "max_gpus": int, "max_per_node": int,
            "exclude_gpus": list, "partitions": str, "exclude_partitions": str, "time": str, "max_jobs": int,
            "rotate_every": int, "rotate_caps": str, "use_cpus": bool, "cpu_min_cores": int,
            "rotate_slower_ok": float, "rescue_after": float, "rotate_copy_max": float, "rotate_copy_target": float}


def load_key(run_dir: str) -> str:
    path = os.path.join(run_dir, "control.key")
    if not os.path.exists(path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(18))
    with open(path) as f:
        return f.read().strip()


def default_state():
    return {"enabled": False, "interval": 300.0, "max_gpus": 0, "max_per_node": 0, "exclude_gpus": [],
            "partitions": "", "exclude_partitions": "", "time": "2-00:00:00", "max_jobs": 0, "released": {},
            "requests": [], "log": [], "executor": {}, "last_harvest": 0.0, "next_harvest": 0.0,
            "use_cpus": True, "cpu_min_cores": 16, "rotate_slower_ok": 0.0, "rescue_after": 90.0}


class Control:
    def __init__(self, run_dir, model_dir=None, data_dir=None, who="?", execute=True, done_fn=None):
        self.run_dir = os.path.abspath(run_dir)
        self.run = os.path.basename(self.run_dir.rstrip("/"))
        self.who = f"{who}@{socket.gethostname()}"
        self.key = load_key(self.run_dir)
        self.state_path = os.path.join(self.run_dir, "harvest.json")
        self.cluster_path = os.path.join(self.run_dir, "cluster.json")
        self.lock_path = os.path.join(self.run_dir, "harvest.lock")
        self.done_fn = done_fn or self._done_from_state
        self.slurm_ok = all(shutil.which(c) for c in ("squeue", "sbatch", "scontrol", "scancel"))
        self._cluster, self._cluster_t, self._mlock = None, 0.0, threading.Lock()
        cfg = {}
        try:
            with open(os.path.join(self.run_dir, "run_config.json")) as f:
                cfg = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        # environment for worker.slurm (sbatch exports it)
        os.environ.setdefault("IDLE_ROOT", ROOT)
        os.environ["RUN_DIR"] = self.run_dir
        os.environ["MODEL_DIR"] = os.path.abspath(model_dir or cfg.get("model_dir") or
                                                  os.path.join(ROOT, "models", "Ministral-8B-Instruct-2410"))
        os.environ["DATA_DIR"] = os.path.abspath(data_dir or cfg.get("data_dir") or
                                                 os.path.join(ROOT, "data", "sft_ministral_2048"))
        os.environ.setdefault("VENV", os.environ.get("VIRTUAL_ENV") or os.path.join(ROOT, "venv"))
        os.environ.setdefault("WORKER_ARGS", "")
        os.makedirs(os.path.join(self.run_dir, "logs"), exist_ok=True)
        seeded = self._read()                    # written by scout start/harvest: same worker setup everywhere
        for key, env in (("model_dir", "MODEL_DIR"), ("data_dir", "DATA_DIR")):
            if seeded.get(key) and not (model_dir if key == "model_dir" else data_dir):
                os.environ[env] = seeded[key]
        if seeded.get("venv"):
            os.environ["VENV"] = seeded["venv"]
        if seeded.get("worker_args") is not None and "worker_args" in seeded:
            os.environ["WORKER_ARGS"] = seeded["worker_args"]
        with self._locked():
            if not os.path.exists(self.state_path):
                self._write(default_state())
        if execute and self.slurm_ok:
            threading.Thread(target=self.loop, daemon=True).start()

    # ------------------------------------------------------------- state io --
    def _locked(self):
        class L:
            def __enter__(s):
                s.f = open(self.lock_path, "a+")
                fcntl.flock(s.f, fcntl.LOCK_EX)
                return s

            def __exit__(s, *a):
                fcntl.flock(s.f, fcntl.LOCK_UN)
                s.f.close()
        return L()

    def _read(self):
        try:
            with open(self.state_path) as f:
                st = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            st = {}
        out = default_state()
        out.update(st)
        return out

    def _write(self, st):
        tmp = f"{self.state_path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, self.state_path)

    def update(self, fn):
        """Read-modify-write harvest.json under the file lock."""
        with self._locked():
            st = self._read()
            fn(st)
            self._write(st)
            return st

    def log(self, st, msg, kind="info"):
        st["log"] = (st.get("log") or [])[-199:] + [{"t": time.time(), "kind": kind, "msg": msg, "by": self.who}]

    def _done_from_state(self):
        try:
            with open(os.path.join(self.run_dir, "state.json")) as f:
                return json.load(f)["run"]["status"].startswith("finished")
        except Exception:
            return False

    def args_from(self, st):
        now = time.time()
        return scout.default_args(skip_nodes={n for n, until in (st.get("released") or {}).items() if until > now},
                                  venv=os.environ["VENV"], worker_args=os.environ["WORKER_ARGS"],
                                  max_gpus=int(st.get("max_gpus") or 0), max_per_node=int(st.get("max_per_node") or 0),
                                  exclude_gpus=",".join(st.get("exclude_gpus") or []),
                                  partitions=st.get("partitions") or "",
                                  exclude_partitions=st.get("exclude_partitions") or "",
                                  time=st.get("time") or "2-00:00:00", max_jobs=int(st.get("max_jobs") or 0),
                                  cpu_min_cores=int(st.get("cpu_min_cores") or 16),
                                  model_dir=os.environ["MODEL_DIR"], data_dir=os.environ["DATA_DIR"])

    # ------------------------------------------------------------- executor --
    def is_executor(self, st, now):
        ex = st.get("executor") or {}
        return ex.get("who") == self.who or not ex.get("ok") or now - ex.get("beat", 0) > EXECUTOR_TTL

    def loop(self):
        while True:
            try:
                self.tick()
            except Exception as e:                       # never let the control thread die
                print("control loop error:", repr(e), flush=True)
            time.sleep(LOOP_S)

    def tick(self):
        now = time.time()
        st = self._read()
        if not self.is_executor(st, now):
            return
        todo = {}

        def claim(st):
            if not self.is_executor(st, now):
                return
            st["executor"] = {"who": self.who, "beat": now, "ok": True}
            todo["reqs"], st["requests"] = st.get("requests") or [], []
            # in rotation mode the coordinator fetches GPUs itself every N steps
            todo["harvest"] = (st["enabled"] and not self.done_fn() and not int(st.get("rotate_every") or 0) and
                               (now >= st.get("next_harvest", 0) or any(r["op"] == "harvest_now" for r in todo["reqs"])))
            todo["harvest_forced"] = any(r["op"] == "harvest_now" for r in todo["reqs"])
            todo["st"] = dict(st)
        self.update(claim)
        if "st" not in todo:
            return
        msgs = []
        for r in todo["reqs"]:
            msgs += self.do_request(r)
        if todo["harvest"] or (todo["harvest_forced"] and not self.done_fn()):
            msgs += self.do_harvest(todo["st"])
        if now - self._cluster_t > CLUSTER_EVERY:
            self.cluster(refresh=True)
        if msgs or todo["harvest"] or todo["harvest_forced"]:
            def finish(st):
                for kind, m in msgs:
                    self.log(st, m, kind)
                if todo["harvest"] or todo["harvest_forced"]:
                    st["last_harvest"] = time.time()
                    st["next_harvest"] = time.time() + max(30.0, float(st.get("interval") or 300))
            self.update(finish)

    def do_harvest(self, st):
        buf = StringIO()
        try:
            with self._locked(), redirect_stdout(buf):
                # the coordinator knows it is alive; any other executor must check it first, or a
                # crashed run would keep collecting GPUs
                scout.harvest_once(self.args_from(st), self.run, self.run_dir,
                                   check_coord=not self.who.startswith("coordinator@"))
        except Exception as e:
            return [("error", f"harvest failed: {type(e).__name__}: {getattr(e, 'stderr', '') or e}")]
        self._cluster_t = 0
        return [("harvest", line.strip()) for line in buf.getvalue().splitlines() if line.strip()]

    def do_request(self, r):
        op, arg = r.get("op"), r.get("arg")
        import subprocess
        try:
            if op == "release":
                jobs = {j["id"]: j for j in scout.my_jobs(f"sw-{self.run}-")}
                if arg not in jobs or not jobs[arg]["name"].endswith("-w"):
                    return [("error", f"job {arg} is not a worker job of run {self.run}")]
                j = jobs[arg]
                if j["state"] == "PENDING":
                    subprocess.run(["scancel", arg], check=True)
                    return [("release", f"cancelled pending job {arg}")]
                subprocess.run(["scancel", "--signal=TERM", "--full", arg], check=True)
                hold = 2 * 3600

                def mark(st):
                    now = time.time()
                    rel = {n: u for n, u in (st.get("released") or {}).items() if u > now}
                    rel[j["node"]] = now + hold
                    st["released"] = rel
                self.update(mark)
                return [("release", f"job {arg} on {j['node']}: workers asked to save their sole units and leave; "
                                    f"{j['node']} is not re-taken for {hold // 3600} h")]
            if op == "cancel_pending":
                ids = [j["id"] for j in scout.my_jobs(f"sw-{self.run}-")
                       if j["state"] == "PENDING" and j["name"].endswith("-w")]
                if ids:
                    subprocess.run(["scancel", *ids], check=True)
                return [("release", f"cancelled {len(ids)} pending worker job(s)")]
            if op == "harvest_now":
                return []
            if op == "launch_gen":
                return self.launch_gen(None if arg["gen"] is None else int(arg["gen"]), arg["nodes"])
            if op == "include":
                return self.launch_gen("manual", {arg["node"]: {"k": int(arg.get("k") or 1), "kind": arg.get("kind", "gpu")}})
            if op == "abort_gen":
                ids = [j["id"] for j in scout.my_jobs(f"sw-{self.run}-")
                       if j["state"] == "PENDING" and j["id"] in ((self._read().get("gens") or {}).get(
                           "rescue" if arg is None else str(arg)) or [])]
                if ids:
                    subprocess.run(["scancel", *ids], check=True)
                return [("rotate", f"{'rescue' if arg is None else f'generation {arg}'} cancelled: "
                                   f"{len(ids)} pending job(s) removed")]
        except Exception as e:
            return [("error", f"{op} {arg or ''} failed: {e}")]
        return [("error", f"unknown request {op}")]

    def launch_gen(self, gen, nodes):
        """Submit the jobs of a planned pipeline: nodes = {node: {k, kind}} (an int = k GPUs, older form).
        gen None = rescue: the workers join the current pipeline at once (no SWARM_GEN)."""
        st = self._read()
        args = self.args_from(st)
        if os.path.exists(os.path.join(self.run_dir, "axiom_config.json")):
            if gen != "manual":
                return [("error", "an Axiom run only takes computers by hand (Include)")]
            return self.include_axiom(args, nodes)
        msgs, ids = [], []
        label = "rescue" if gen is None else "include" if gen == "manual" else f"generation {gen}"
        with self._locked():
            gfree = {g["node"]: g for g in scout.free_gpus(args)}
            cfree = {g["node"]: g for g in scout.free_cpus(args)}
            for node, spec in nodes.items():
                spec = spec if isinstance(spec, dict) else {"k": int(spec), "kind": "gpu"}
                g = (cfree if spec.get("kind") == "cpu" else gfree).get(node)
                if not g:
                    msgs.append(("error", f"{label}: {node} is no longer free, skipped"))
                    continue
                buf = StringIO()
                env = ({} if gen is None else {"SWARM_MANUAL": "1"} if gen == "manual" else {"SWARM_GEN": str(gen)})
                with redirect_stdout(buf):
                    k = 1 if spec.get("kind") == "cpu" else min(int(spec["k"]), g["free"])
                    jid = scout.submit_worker(args, self.run, self.run_dir, g, k, extra_env=env)
                if jid:
                    ids.append(jid)
                msgs += [("rotate", f"{label}: {line.strip()}") for line in buf.getvalue().splitlines() if line.strip()]

        def rec(st):
            key = "rescue" if gen is None else str(gen)
            if gen is None or gen == "manual":          # several of them over time: append
                st.setdefault("gens", {})[key] = st.get("gens", {}).get(key, []) + ids
            else:
                st.setdefault("gens", {})[key] = ids
        self.update(rec)
        return msgs

    def include_axiom(self, args, nodes):
        """Include in an Axiom run: one more job of idle workers on the node. The leaders scan the registered
        workers at every step, so the next random routes can use them."""
        import launch
        msgs = []
        plan_path = os.path.join(self.run_dir, "plan.json")
        if not os.path.exists(plan_path) or not launch.jobs_of(self.run):
            return [("error", f"include: {self.run} is not running: start it first")]
        with self._locked():
            inv = scout.nodes()
            gfree = {g["node"]: g for g in scout.free_gpus(args, inv=inv, jobs=[])}
            for node, spec in nodes.items():
                g = gfree.get(node)
                if spec.get("kind") == "cpu" or not g:
                    msgs.append(("error", f"include: {node} " + ("has no GPU" if spec.get("kind") == "cpu" else "is no longer free")))
                    continue
                ram = int(inv[node].get("freemem", 0) * 0.95)
                k = min(int(spec["k"]), g["free"], ram // launch.WORKER_RAM_MB)
                if k < 1:
                    msgs.append(("error", f"include: not enough free memory on {node}"))
                    continue
                buf = StringIO()
                a = argparse.Namespace(run=self.run, venv=args.venv, dry_run=False)
                with redirect_stdout(buf):
                    launch.submit_workers(a, self.run_dir, {"workers": [dict(g, k=k, job_mem_mb=min(g["mem_mb"] * k, ram))]})
                msgs += [("rotate", f"include: {x.strip()}") for x in buf.getvalue().splitlines() if x.strip()]
        self._cluster_t = 0
        return msgs

    # -------------------------------------------------------------- cluster --
    def cluster(self, refresh=False):
        """Snapshot of the cluster as the Free GPUs page shows it."""
        if not self.slurm_ok:
            try:
                with open(self.cluster_path) as f:
                    snap = json.load(f)
                snap["stale_s"] = time.time() - snap.get("t", 0)
                return snap
            except (FileNotFoundError, json.JSONDecodeError):
                return {"available": False, "reason": "no Slurm commands on this node and no cluster snapshot yet "
                                                      "(it appears once a process that can run squeue executes)"}
        with self._mlock:
            if not refresh and self._cluster and time.time() - self._cluster_t < 10:
                return self._cluster
            try:
                snap = self._build_cluster()
            except Exception as e:
                snap = {"available": False, "reason": f"{type(e).__name__}: {getattr(e, 'stderr', '') or e}"}
            self._cluster, self._cluster_t = snap, time.time()
        try:
            tmp = self.cluster_path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(snap, f)
            os.replace(tmp, self.cluster_path)
        except OSError:
            pass
        return snap

    def _build_cluster(self):
        st = self._read()
        args = self.args_from(st)
        inv = scout.nodes()
        everything = scout.all_jobs()
        plan = scout.plan_jobs(args, self.run, everything, inv)
        eligible = {g["node"]: g for g in scout.free_gpus(args, inv=inv, jobs=everything)}
        cpu_nodes = scout.free_cpus(args, inv=inv, jobs=everything)
        import launch
        axiom = os.path.exists(os.path.join(self.run_dir, "axiom_config.json"))
        mine, asked = {}, {}
        for j in everything:
            if j["name"].startswith(("sw-", "ax-")) and j["name"].endswith(("-w", "-owner")):
                if j["state"] == "RUNNING" and j["name"].startswith((f"sw-{self.run}-", f"ax-{self.run}-")):
                    mine[j["node"]] = mine.get(j["node"], 0) + max(1, j["gpus"])
                elif j["state"] == "PENDING":
                    nd = j["req"] or j["node"]
                    asked[nd] = asked.get(nd, 0) + max(1, j["gpus"])
        nodes = []
        for n in sorted(inv.values(), key=lambda n: n["node"]):
            if not n["total"]:
                continue
            bad = any(b in n["state"] for b in scout.BAD_STATES)
            why = ("node " + n["state"]) if bad else ("excluded GPU type" if any(
                t.lower() in (n["gpu"] or "").lower() for t in (st.get("exclude_gpus") or [])) else
                (f"{asked[n['node']]} GPU(s) already requested by a waiting job" if asked.get(n["node"]) else
                 "no usable partition" if n["node"] not in eligible and n["total"] > n["used"] else ""))
            if not bad and n["node"] in args.skip_nodes:
                why = "released from the dashboard (not re-taken for 2 h)"
            if axiom and n["node"] in eligible:            # a worker also needs host memory, which often runs out before the GPUs
                fit = int(n.get("freemem", 0) * 0.95) // launch.WORKER_RAM_MB
                if fit < 1:
                    eligible.pop(n["node"]); why = why or "GPUs free, but no memory left on this node"
                else:
                    eligible[n["node"]]["free"] = min(eligible[n["node"]]["free"], fit)
            nodes.append({"node": n["node"], "gpu": n["gpu"], "total": n["total"], "used": n["used"],
                          "free": max(0, n["total"] - n["used"]) if not bad else 0, "state": n["state"],
                          "partitions": [p for p in n["partitions"] if p not in scout.NEVER],
                          "cpus_idle": n["cpus_idle"], "mine": mine.get(n["node"], 0),
                          "eligible": eligible.get(n["node"], {}).get("free", 0),
                          "partition": eligible.get(n["node"], {}).get("partition"), "why": why})
        b = plan["budget"]
        lim = b["limits"]
        run_jobs = [{"id": j["id"], "state": j["state"], "node": j["node"] or j["req"], "gpus": j["gpus"],
                     "partition": j["partition"], "reason": j["reason"], "kind": j["name"].rsplit("-", 1)[-1],
                     "used": j.get("used"), "left": j.get("left")}
                    for j in everything if j["name"].startswith((f"sw-{self.run}-", f"ax-{self.run}-"))]
        run_gpus = plan["run_gpus"] + sum(j["gpus"] for j in everything if j["name"].startswith(f"ax-{self.run}-")
                                          and j["state"] == "RUNNING")
        return {"available": True, "axiom_include": True, "t": time.time(), "by": self.who, "nodes": nodes,
                "budget": {"max_jobs": lim["max_jobs"], "max_submit": lim["max_submit"], "max_gpus": lim["max_gpus"],
                           "source": lim["source"], "running": b["running"], "pending": b["pending"],
                           "slots": b["slots"] if b["slots"] < 10 ** 5 else None,
                           "blocked": [{"id": j["id"], "name": j["name"], "reason": j["reason"]} for j in b["blocked"]]},
                "plan": [{"node": g["node"], "gpu": g["gpu"], "k": k, "partition": g["partition"],
                          "limit_min": g["limit"]} for g, k in plan["picks"]],
                "left": plan["left"], "run_gpus": run_gpus, "run_jobs": run_jobs,
                "cpu_nodes": [{"node": c["node"], "cores": c["cores"], "mem_mb": c["mem_mb"], "partition": c["partition"]}
                              for c in cpu_nodes],
                "other_jobs": sum(1 for j in everything if not j["name"].startswith((f"sw-{self.run}-", f"ax-{self.run}-")))}

    # ------------------------------------------------------------------ api --
    def control_view(self):
        st = self._read()
        now = time.time()
        ex = st.get("executor") or {}
        alive = ex.get("ok") and now - ex.get("beat", 0) <= EXECUTOR_TTL
        return {"enabled": st["enabled"], "interval": st["interval"], "max_gpus": st["max_gpus"],
                "max_per_node": st["max_per_node"], "exclude_gpus": st["exclude_gpus"],
                "partitions": st["partitions"], "exclude_partitions": st["exclude_partitions"], "time": st["time"],
                "max_jobs": st["max_jobs"], "last_harvest": st["last_harvest"], "next_harvest": st["next_harvest"],
                "rotate_every": int(st.get("rotate_every") or 0), "rotate_caps": st.get("rotate_caps") or "auto",
                "use_cpus": bool(st.get("use_cpus", True)), "cpu_min_cores": int(st.get("cpu_min_cores") or 16),
                "rotate_slower_ok": float(st.get("rotate_slower_ok") or 0), "rescue_after": float(st.get("rescue_after", 90) or 0),
                "rotate_copy_max": float(st.get("rotate_copy_max", 900) or 0),
                "rotate_copy_target": float(st.get("rotate_copy_target", 300) or 0),
                "pending_requests": len(st.get("requests") or []), "log": (st.get("log") or [])[-120:],
                "executor": {"who": ex.get("who"), "age": now - ex.get("beat", 0) if ex else None, "alive": bool(alive)},
                "this": {"who": self.who, "slurm": self.slurm_ok}, "done": self.done_fn(), "run": self.run}

    def authorized(self, headers, query):
        k = headers.get("X-Key") or (query.get("key") or [""])[0]
        return bool(k) and hmac.compare_digest(k, self.key)

    def api(self, method, path, query, headers, body):
        """-> (code, dict) or None if the path is not ours."""
        if path.startswith("/api/axiom/"):            # Configuration page (axiom_config.py)
            from axiom_config import AxiomConfig
            return AxiomConfig(self.run_dir).api(method, path, query, body, self.authorized(headers, query),
                                                 guard=True)
        if path == "/api/cluster":
            return 200, self.cluster(refresh="refresh" in query)
        if path == "/api/control" and method == "GET":
            return 200, self.control_view()
        if path.startswith("/api/control/"):
            if method != "POST":
                return 405, {"error": "POST only"}
            if not self.authorized(headers, query):
                return 403, {"error": "missing or wrong control key: open the link written in "
                                      f"runs/{self.run}/dashboard.url"}
            try:
                data = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return 400, {"error": "bad json"}
            action = path.rsplit("/", 1)[-1]
            if action == "set":
                changes = {}
                for k, typ in SETTABLE.items():
                    if k in data:
                        v = data[k]
                        if typ is list:
                            v = [str(x) for x in (v or [])]
                        elif typ is bool:
                            v = bool(v)
                        else:
                            v = typ(v)
                        changes[k] = v

                def apply(st):
                    was = st["enabled"]
                    st.update(changes)
                    if changes.get("enabled") and not was:
                        st["next_harvest"] = 0               # fetch right away
                    desc = ", ".join(f"{k}={v}" for k, v in changes.items())
                    kind = ("start" if changes.get("enabled") else "stop") if "enabled" in changes else "settings"
                    self.log(st, f"{'START fetching nodes' if kind == 'start' else 'STOP fetching nodes' if kind == 'stop' else 'settings changed'}"
                                 f" ({desc}) from the dashboard", kind)
                self.update(apply)
                self._cluster_t = 0
                return 200, self.control_view()
            if action == "rotate_now":
                def rq(st):
                    st["rotate_now"] = time.time()
                    self.log(st, "request 'switch to a new pipeline now' from the dashboard", "request")
                self.update(rq)
                return 200, self.control_view()
            if action == "include":
                node, kind = str(data.get("node") or ""), "cpu" if data.get("kind") == "cpu" else "gpu"
                k = max(1, int(data.get("k") or 1))
                if not node:
                    return 400, {"error": "node missing"}

                def inc(st):
                    st["requests"] = (st.get("requests") or []) + [
                        {"op": "include", "arg": {"node": node, "kind": kind, "k": k}, "t": time.time()}]
                    self.log(st, f"request 'include {node} ({k} GPU{'s' if k > 1 else ''})' from the dashboard" if kind == "gpu"
                             else f"request 'include CPU node {node}' from the dashboard", "request")
                self.update(inc)
                return 200, self.control_view()
            if action == "exclude":
                wid = str(data.get("wid") or "")
                if not wid:
                    return 400, {"error": "wid missing"}

                def exc(st):
                    st["exclude"] = dict(st.get("exclude") or {}, **{wid: time.time()})
                    self.log(st, f"request 'exclude worker {wid}' from the dashboard", "request")
                self.update(exc)
                return 200, self.control_view()
            if action in ("harvest_now", "release", "cancel_pending"):
                def req(st):
                    st["requests"] = (st.get("requests") or []) + [{"op": action, "arg": data.get("job"), "t": time.time()}]
                    self.log(st, f"request '{action}{' ' + data['job'] if data.get('job') else ''}' from the dashboard",
                             "request")
                self.update(req)
                return 200, self.control_view()
            return 404, {"error": f"unknown action {action}"}
        return None


def dashboard_url(host, port, key):
    return f"http://{host}:{port}/?key={key}"
