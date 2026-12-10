"""
scout.py - find the free GPUs of the cluster and put them to work (run on visu01).

    python swarm/scout.py inventory                       # what is free right now
    python swarm/scout.py start   --run r1                # coordinator job + one worker per free GPU
    python swarm/scout.py harvest --run r1 --loop 300     # keep grabbing GPUs as they free up
    python swarm/scout.py status  --run r1                # jobs of the run + dashboard URL
    python swarm/scout.py stop    --run r1                # scancel everything of the run

How "free" is computed, per node:  total GPUs (CfgTRES) - used GPUs (AllocTRES)
- our own pending worker GPUs already aimed at that node; nodes that are
down / drain / draining / reserved are skipped.

Job limits (AssocMaxJobsLimit & co): the cluster caps the number of jobs per user,
not the number of GPUs. So ONE job per NODE takes all its free GPUs (k GPUs = k
worker processes, see slurm/worker.slurm). The budget of new jobs is
    max running jobs - ALL your running and pending jobs (not only the swarm's)
read from sacctmgr (association + QOS: MaxJobs, MaxSubmit, MaxTRES gres/gpu), or
from --max-jobs, or LEARNED from squeue: if any of your jobs pends with a
*MaxJobs* reason, what runs now is the limit. When slots are scarce, they go to
the nodes that bring the most compute (free GPUs x GPU speed). --coord-local runs
the coordinator on the login node to save one slot.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BAD_STATES = ("down", "drain", "drng", "fail", "maint", "resv", "boot", "unk", "npc", "plnd", "inval",
              "not_responding", "power", "reboot")
CPU_PARTITIONS = ["bigmem", "cpufat", "allcpu", "cpu"]
NEVER = {"all"}                       # meta-partition (down on this cluster)


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def parse_time(s: str) -> int:
    """Slurm time 'D-HH:MM:SS' / 'HH:MM:SS' / 'MM:SS' / 'infinite' -> minutes."""
    if s in ("infinite", "UNLIMITED"):
        return 10 ** 7
    d = 0
    if "-" in s:
        d, s = s.split("-", 1)
        d = int(d)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts = [0] + parts
    h, m, sec = parts
    return d * 1440 + h * 60 + m + (1 if sec else 0)


def fmt_time(minutes: int) -> str:
    d, rem = divmod(minutes, 1440)
    h, m = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:00"


def partitions():
    """partition -> {'up': bool, 'limit': minutes}"""
    out = {}
    for line in sh(["sinfo", "-h", "-o", "%P %a %l"]).splitlines():
        p, avail, lim = line.split()
        out[p.rstrip("*")] = {"up": avail == "up", "limit": parse_time(lim), "default": p.endswith("*")}
    return out


def gpu_total(gres: str):
    m = re.search(r"gpu:([^:(,\s]+):(\d+)", gres)
    if m:
        return m.group(1), int(m.group(2))
    m = re.search(r"gpu:(\d+)", gres)
    return ("gpu", int(m.group(1))) if m else (None, 0)


def gpu_used(gres_used: str) -> int:
    m = re.search(r"gpu:(?:[^:(,\s]+:)?(\d+)", gres_used)
    return int(m.group(1)) if m else 0


def nodes():
    """node -> dict(gpu type, total, used, state, partitions, cpus idle, mem MB).
    Primary source: `scontrol show node -o` (one key=value line per node, robust);
    fallback: `sinfo -N -O ...`."""
    try:
        res = nodes_scontrol(sh(["scontrol", "show", "node", "-o"]))
        if res:
            return res
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
        print("scontrol parsing failed, falling back to sinfo:", e, file=sys.stderr)
    return nodes_sinfo()


def nodes_scontrol(text: str):
    res = {}
    for line in text.splitlines():
        kv = dict(re.findall(r"(\w+)=(\S*)", line))
        name = kv.get("NodeName")
        if not name:
            continue
        gpu, total = gpu_total(kv.get("Gres", ""))
        m = re.search(r"gres/gpu=(\d+)", kv.get("CfgTRES", ""))
        if m:
            total = int(m.group(1))
        m = re.search(r"gres/gpu=(\d+)", kv.get("AllocTRES", ""))
        used = int(m.group(1)) if m else 0
        cpu_tot = int(kv.get("CPUTot", 0) or 0)
        cpu_alloc = int(kv.get("CPUAlloc", 0) or 0)
        real = int(kv.get("RealMemory", 0) or 0)
        res[name] = {"node": name, "partitions": [p for p in kv.get("Partitions", "").split(",") if p],
                     "state": kv.get("State", "unknown").lower(), "gres": kv.get("Gres", ""), "gpu": gpu,
                     "total": total, "used": used, "cpus_idle": cpu_tot - cpu_alloc, "cpus_total": cpu_tot,
                     "mem": real, "freemem": real - int(kv.get("AllocMem", 0) or 0)}
    return res


def nodes_sinfo():
    """Fallback parser of `sinfo -N -O`."""
    fmt = "NodeList:20 ,Partition:20 ,Gres:50 ,GresUsed:70 ,StateCompact:12 ,CPUsState:20 ,FreeMem:12 ,Memory:12"
    res = {}
    for line in sh(["sinfo", "-N", "-h", "-O", fmt]).splitlines():
        f = line.split()
        if len(f) < 8:
            continue
        name, part, gres, used, state, cpus, freemem, mem = f[:8]
        part = part.rstrip("*")
        n = res.setdefault(name, {"node": name, "partitions": [], "state": state.lower().rstrip("*~#!%$@^-+"),
                                  "gres": gres, "used": gpu_used(used), "cpus": cpus,
                                  "freemem": int(freemem) if freemem.isdigit() else 0,
                                  "mem": int(mem) if mem.isdigit() else 0})
        n["partitions"].append(part)
        n["gpu"], n["total"] = gpu_total(gres)
    for n in res.values():
        a, i, o, t = (int(x) for x in n["cpus"].split("/"))
        n["cpus_idle"], n["cpus_total"] = i, t
    return res


def job_gpus(tres: str) -> int:
    """GPUs of a job from squeue %b (tres-per-node), e.g. 'gres/gpu:3', 'gres:gpu:a100:2', 'N/A'."""
    m = re.search(r"gpu[:=](?:[A-Za-z][^:,=]*[:=])?(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def all_jobs():
    """Every job of the user (the association limits count them all, not only ours)."""
    out = []
    user = os.environ.get("USER", "")
    for line in sh(["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%N|%n|%P|%V|%b|%M|%L|%r"]).splitlines():
        f = (line.split("|", 10) + [""] * 11)[:11]
        jid, name, state, node, req, part, submit, gres, used, left, reason = (x.strip() for x in f)
        out.append({"id": jid, "name": name, "state": state, "node": node, "req": req, "partition": part,
                    "submit": submit, "gres": gres, "gpus": job_gpus(gres), "reason": reason,
                    "used": used, "left": left})
    return out


def my_jobs(prefix: str = "sw-"):
    return [j for j in all_jobs() if j["name"].startswith(prefix)]


# --------------------------------------------------------------------------- #
# association / QOS limits (AssocMaxJobsLimit & co)
# --------------------------------------------------------------------------- #
LIMIT_REASONS_JOBS = ("MaxJobs", "GrpJobs", "MaxJobsPerUser", "JobLimit")
LIMIT_REASONS_SUBMIT = ("MaxSubmit",)
LIMIT_REASONS_GPU = ("MaxGRES", "GrpGRES", "MaxTRES", "GrpTRES")


def _tres_gpu(s: str):
    m = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", s or "")
    return int(m.group(1)) if m else None


def _min(*vals):
    v = [x for x in vals if x is not None]
    return min(v) if v else None


def read_limits(args):
    """Per-user limits that apply to us: max running jobs, max submitted jobs, max GPUs.
    From sacctmgr (association + its QOS), then CLI overrides. None = unlimited/unknown."""
    lim = {"max_jobs": None, "max_submit": None, "max_gpus": None, "source": []}
    user = os.environ.get("USER", "")
    qos_names = set()
    try:
        out = sh(["sacctmgr", "-n", "-P", "show", "assoc", f"where", f"user={user}",
                  "format=Partition,MaxJobs,MaxSubmit,MaxTRES,QOS"])
        for line in out.splitlines():
            part, mj, ms, mt, qos = (line.split("|") + [""] * 5)[:5]
            if args.partitions and part and part not in args.partitions.split(","):
                continue
            lim["max_jobs"] = _min(lim["max_jobs"], int(mj) if mj.isdigit() else None)
            lim["max_submit"] = _min(lim["max_submit"], int(ms) if ms.isdigit() else None)
            lim["max_gpus"] = _min(lim["max_gpus"], _tres_gpu(mt))
            qos_names.update(q for q in qos.split(",") if q)
        lim["source"].append("sacctmgr assoc")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    if qos_names:
        try:
            out = sh(["sacctmgr", "-n", "-P", "show", "qos", "format=Name,MaxJobsPU,MaxSubmitPU,MaxTRESPU"])
            for line in out.splitlines():
                name, mj, ms, mt = (line.split("|") + [""] * 4)[:4]
                if name in qos_names:
                    lim["max_jobs"] = _min(lim["max_jobs"], int(mj) if mj.isdigit() else None)
                    lim["max_submit"] = _min(lim["max_submit"], int(ms) if ms.isdigit() else None)
                    lim["max_gpus"] = _min(lim["max_gpus"], _tres_gpu(mt))
            lim["source"].append("sacctmgr qos")
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
    if args.max_jobs:
        lim["max_jobs"] = _min(lim["max_jobs"], args.max_jobs); lim["source"].append("--max-jobs")
    if args.max_submit:
        lim["max_submit"] = _min(lim["max_submit"], args.max_submit); lim["source"].append("--max-submit")
    return lim


def job_budget(args, jobs=None):
    """How many NEW jobs and GPUs we may ask for right now, given ALL the user's jobs."""
    jobs = jobs if jobs is not None else all_jobs()
    lim = read_limits(args)
    running = [j for j in jobs if j["state"] in ("RUNNING", "CONFIGURING", "COMPLETING")]
    pending = [j for j in jobs if j["state"] == "PENDING"]
    # learn from Slurm itself: a job pending on a per-user limit means we are AT the limit
    learned = []
    if any(any(r in j["reason"] for r in LIMIT_REASONS_JOBS) for j in pending):
        lim["max_jobs"] = _min(lim["max_jobs"], len(running)); learned.append(f"max_jobs={len(running)}")
    if any(any(r in j["reason"] for r in LIMIT_REASONS_SUBMIT) for j in pending):
        lim["max_submit"] = _min(lim["max_submit"], len(jobs)); learned.append(f"max_submit={len(jobs)}")
    if any(any(r in j["reason"] for r in LIMIT_REASONS_GPU) for j in pending):
        g = sum(j["gpus"] for j in running)
        lim["max_gpus"] = _min(lim["max_gpus"], g); learned.append(f"max_gpus={g}")
    if learned:
        lim["source"].append("pending reasons: " + ", ".join(learned))
    big = 10 ** 6
    # a pending job will take a running slot as soon as it can: count it as used
    slots = (lim["max_jobs"] - len(running) - len(pending)) if lim["max_jobs"] is not None else big
    if lim["max_submit"] is not None:
        slots = min(slots, lim["max_submit"] - len(jobs))
    gpus = (lim["max_gpus"] - sum(j["gpus"] for j in jobs)) if lim["max_gpus"] is not None else big
    return {"slots": max(0, slots), "gpus": max(0, gpus), "limits": lim, "running": len(running),
            "pending": len(pending), "blocked": [j for j in pending if any(
                r in j["reason"] for r in LIMIT_REASONS_JOBS + LIMIT_REASONS_SUBMIT + LIMIT_REASONS_GPU)]}


def fmt_lim(v):
    return "unlimited/unknown" if v is None else str(v)


# relative speed per GPU class, used to spend scarce job slots on the best nodes
GPU_SCORE = [("H200", 5.0), ("H100", 4.0), ("A100-SXM4-80", 3.5), ("A100", 3.0), ("V100", 1.0),
             ("RTX", 1.0), ("P6000", 0.7), ("P100", 0.6), ("P5000", 0.5)]


def gpu_score(name):
    for k, v in GPU_SCORE:
        if k.lower() in (name or "").lower():
            return v
    return 0.5


def free_gpus(args, inv=None, jobs=None):
    """List of (node, partition, gpu_type, n_free, mem_per_gpu_MB, cpus_per_gpu)."""
    inv = inv if inv is not None else nodes()
    parts = partitions()
    jobs = jobs if jobs is not None else my_jobs()
    pending_on = {}
    for j in jobs:
        if j["state"] == "PENDING" and j["req"] and j["name"].startswith("sw-"):
            pending_on[j["req"]] = pending_on.get(j["req"], 0) + max(1, j["gpus"])
    allow = set(args.partitions.split(",")) if args.partitions else None
    deny = set(args.exclude_partitions.split(",")) if args.exclude_partitions else set()
    skip_types = [t.lower() for t in args.exclude_gpus.split(",")] if args.exclude_gpus else []
    out = []
    for n in sorted(inv.values(), key=lambda n: n["node"]):
        if not n["total"] or any(b in n["state"] for b in BAD_STATES) or n["state"].startswith("alloc"):
            continue
        if any(t in (n["gpu"] or "").lower() for t in skip_types):
            continue
        if n["node"] in getattr(args, "skip_nodes", ()):       # released recently from the dashboard
            continue
        cands = [p for p in n["partitions"] if p not in NEVER and parts.get(p, {}).get("up")
                 and (allow is None or p in allow) and p not in deny]
        if not cands:
            continue
        # prefer the partition with the longest time limit (gpu-test is 2 h)
        part = max(cands, key=lambda p: parts[p]["limit"])
        free = n["total"] - n["used"] - pending_on.get(n["node"], 0)
        if free <= 0:
            continue
        if n["cpus_idle"] < 2:
            continue
        free = min(free, n["cpus_idle"] // 2)               # need >= 2 cores per worker
        cpu_per = max(2, min(args.cpus, n["cpus_idle"] // max(1, free)))
        mem_per = min(args.mem_gb * 1024, int(n["mem"] * 0.9 / max(1, n["total"])))
        out.append({"node": n["node"], "partition": part, "gpu": n["gpu"], "free": free, "mem_mb": mem_per,
                    "cpus": cpu_per, "limit": parts[part]["limit"]})
    return out


def free_cpus(args, inv=None, jobs=None):
    """CPU-only nodes with enough idle cores and RAM for one CPU worker (fp32 training in RAM).
    GPU nodes are left alone: their cores belong to the GPU jobs. -> [{node, partition, kind, cores, mem_mb, limit}]"""
    inv = inv if inv is not None else nodes()
    parts = partitions()
    jobs = jobs if jobs is not None else my_jobs()
    pending = {j["req"] for j in jobs if j["state"] == "PENDING" and j["req"] and j["name"].startswith("sw-")}
    allow = set(args.partitions.split(",")) if args.partitions else None
    deny = set(args.exclude_partitions.split(",")) if args.exclude_partitions else set()
    min_cores, max_cores = getattr(args, "cpu_min_cores", 16), getattr(args, "cpu_max_cores", 64)
    min_mem = getattr(args, "cpu_min_mem_gb", 48) * 1024
    out = []
    for n in sorted(inv.values(), key=lambda n: n["node"]):
        if n["total"] or any(b in n["state"] for b in BAD_STATES) or n["state"].startswith("alloc"):
            continue
        if n["node"] in getattr(args, "skip_nodes", ()) or n["node"] in pending:
            continue
        cands = [p for p in n["partitions"] if p not in NEVER and parts.get(p, {}).get("up")
                 and (allow is None or p in allow) and p not in deny]
        if not cands or n["cpus_idle"] < min_cores:
            continue
        free_mb = int((n.get("freemem") or n["mem"]) * 0.9)
        if free_mb < min_mem:
            continue
        part = max(cands, key=lambda p: parts[p]["limit"])
        out.append({"node": n["node"], "partition": part, "kind": "cpu", "cores": min(n["cpus_idle"], max_cores),
                    "mem_mb": min(free_mb, getattr(args, "cpu_max_mem_gb", 240) * 1024), "limit": parts[part]["limit"]})
    return out


# --------------------------------------------------------------------------- #
def env_for(args, run_dir):
    return dict(os.environ, IDLE_ROOT=ROOT, RUN_DIR=run_dir, MODEL_DIR=args.model_dir, DATA_DIR=args.data_dir,
                VENV=args.venv, COORD_ARGS=args.coord_args, WORKER_ARGS=args.worker_args)


def submit_worker(args, run, run_dir, g, k, extra_env=None):
    """ONE job on node g['node'] holding k GPUs = k workers (job limits count jobs, not GPUs)."""
    t = min(parse_time(args.time), g["limit"])
    if g.get("kind") == "cpu":                  # one CPU worker using the whole allocation
        res = ["--cpus-per-task", str(g["cores"]), "--mem", f"{g['mem_mb']}M"]
        extra_env = dict(extra_env or {}, SWARM_DEVICE="cpu", SWARM_MEM_GB=f"{g['mem_mb'] / 1024 * 0.92:.0f}")
    else:
        res = ["--gres", f"gpu:{k}", "--cpus-per-task", str(g["cpus"] * k), "--mem", f"{g['mem_mb'] * k}M"]
    cmd = ["sbatch", "--parsable", "-J", f"sw-{run}-w", "-p", g["partition"], "-w", g["node"], *res,
           "--time", fmt_time(t), "-o", os.path.join(run_dir, "logs", "worker-%j.out"),
           os.path.join(ROOT, "swarm", "slurm", "worker.slurm")]
    if args.dry_run:
        print("DRY", " ".join(cmd)); return None
    # called from inside a Slurm job (the coordinator), inherited SLURM_* variables would
    # leak into the new job's options: submit with a clean environment
    env = {k_: v for k_, v in os.environ.items() if not k_.startswith("SLURM_") and k_ not in ("SWARM_DEVICE", "SWARM_MEM_GB", "SWARM_GEN", "SWARM_MANUAL")}
    env.update(extra_env or {})                 # e.g. SWARM_GEN for a pipeline generation (sbatch exports ALL)
    jid = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout.strip().split(";")[0]
    what = f"CPU worker ({g['cores']} cores, {g['mem_mb'] // 1024} GB)" if g.get("kind") == "cpu" else f"{k} x {g['gpu']}"
    print(f"  submitted job {jid}: {what} on {g['node']} ({g['partition']}, {fmt_time(t)})")
    return jid


def coord_alive(run, run_dir, jobs=None) -> str | None:
    """'host:port' if the run's coordinator job is RUNNING and answers on TCP."""
    jobs = jobs if jobs is not None else my_jobs(f"sw-{run}-")
    local = os.path.exists(os.path.join(run_dir, "coord.local"))
    if not local and not any(j["name"].endswith("-coord") and j["state"] == "RUNNING" for j in jobs):
        return None
    try:
        addr = open(os.path.join(run_dir, "coord.addr")).read().strip()
        from common import _connect          # tries the InfiniBand name first, then Ethernet
        with _connect(addr, 5):
            return addr
    except (OSError, ValueError):
        return None


def cancel_stale_pending(args, jobs):
    """Our worker jobs pending for too long: the GPU went to someone else."""
    now, out = time.time(), []
    for j in jobs:
        if j["state"] == "PENDING" and j["name"].endswith("-w") and j["submit"] not in ("N/A", ""):
            try:
                age = now - time.mktime(time.strptime(j["submit"], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                continue
            if age > args.cancel_pending_after:
                print(f"  cancel job {j['id']} (pending {age / 60:.0f} min on {j['req']})")
                out.append(j["id"])
                if not args.dry_run:
                    subprocess.run(["scancel", j["id"]])
    return out


def plan_jobs(args, run, everything=None, inv=None):
    """What a harvest would submit now: one job per node, within the job / GPU budget.
    -> dict(budget, picks=[(gpu_entry, k)], cands, left, run_gpus)"""
    everything = everything if everything is not None else all_jobs()
    jobs = [j for j in everything if j["name"].startswith(f"sw-{run}-")]
    b = job_budget(args, everything)
    run_gpus = sum(max(1, j["gpus"]) for j in jobs if j["name"].endswith("-w"))
    gpu_budget = min(b["gpus"], (args.max_gpus - run_gpus) if args.max_gpus else 10 ** 6)
    per_node_cap = args.max_per_node or 10 ** 6
    mine_on = {}
    for j in jobs:
        nd = j["node"] or j["req"]
        if nd and j["name"].endswith("-w"):
            mine_on[nd] = mine_on.get(nd, 0) + max(1, j["gpus"])
    cands = []
    for g in free_gpus(args, inv=inv, jobs=everything):
        k = min(g["free"], per_node_cap - mine_on.get(g["node"], 0))
        if k > 0:
            cands.append((k * gpu_score(g["gpu"]), k, g))
    cands.sort(key=lambda c: -c[0])           # scarce job slots go to the nodes that bring the most compute
    cover_cap = rotation_cap(args)
    if cover_cap:
        # pipeline rotation: generation 0 takes only the fewest nodes holding the whole model, so the
        # next generation still finds job slots for the overlap
        from model import MCfg
        from rotation import fewest_nodes
        cfg = MCfg.from_dir(args.model_dir)
        by_node = {g["node"]: (k, g) for _, k, g in cands}
        sel, covered, _ = fewest_nodes(cfg, [{"node": g["node"], "gpu": g["gpu"], "k": k} for _, k, g in cands],
                                       2048, 8, cover_cap, gpu_score)
        cands = [(0, by_node[n["node"]][0], by_node[n["node"]][1]) for n in sel] if covered >= cfg.n_units else cands
    picks, gpus = [], 0
    for _, k, g in cands:
        if len(picks) >= b["slots"] or gpus >= gpu_budget:
            break
        k = min(k, gpu_budget - gpus)
        picks.append((g, k)); gpus += k
    return {"budget": b, "picks": picks, "cands": cands, "left": sum(c[1] for c in cands) - gpus,
            "run_gpus": run_gpus, "gpu_budget": gpu_budget}


def rotation_cap(args):
    """max-units cap if the coordinator runs with --rotate-every N>0 (in --coord-args), else 0."""
    toks = (getattr(args, "coord_args", "") or "").split()
    try:
        every = int(toks[toks.index("--rotate-every") + 1]) if "--rotate-every" in toks else 0
        cap = int(toks[toks.index("--max-units") + 1]) if "--max-units" in toks else 12
    except (ValueError, IndexError):
        return 0
    return cap if every > 0 else 0


def harvest_once(args, run, run_dir, check_coord=True):
    jobs = my_jobs(f"sw-{run}-")
    if check_coord and not args.dry_run and not coord_alive(run, run_dir, jobs):
        print(f"[{time.strftime('%H:%M:%S')}] run {run}: coordinator not running/reachable -> no worker submitted")
        return 0
    cancel_stale_pending(args, jobs)
    plan = plan_jobs(args, run)
    b, lim = plan["budget"], plan["budget"]["limits"]
    slots = b["slots"]
    print(f"[{time.strftime('%H:%M:%S')}] limits: max running jobs {fmt_lim(lim['max_jobs'])}, "
          f"max submitted {fmt_lim(lim['max_submit'])}, max GPUs {fmt_lim(lim['max_gpus'])} "
          f"({'; '.join(lim['source']) or 'no limit found'}) | you have {b['running']} running + "
          f"{b['pending']} pending jobs -> {slots if slots < 10 ** 5 else 'any number of'} new job(s) allowed")
    if b["blocked"]:
        print(f"  {len(b['blocked'])} of your jobs pend on a limit: "
              + ", ".join(f"{j['id']} ({j['reason']})" for j in b["blocked"][:5]))
    submitted = jobs_new = 0
    for g, k in plan["picks"]:
        if submit_worker(args, run, run_dir, g, k) or args.dry_run:
            submitted += k; jobs_new += 1
    left = plan["left"] + sum(k for _, k in plan["picks"]) - submitted
    print(f"[{time.strftime('%H:%M:%S')}] run {run}: +{jobs_new} job(s) / +{submitted} GPU(s)"
          + (f"; {left} free GPU(s) left unused because of the job/GPU limits" if left > 0 else ""))
    return submitted


def cmd_inventory(args):
    inv = nodes()
    print(f"{'node':8s} {'gpu':18s} {'tot':>3s} {'used':>4s} {'state':8s} {'cpu idle':>8s}  partitions")
    for n in sorted(inv.values(), key=lambda n: n["node"]):
        if n["total"]:
            print(f"{n['node']:8s} {n['gpu'] or '-':18s} {n['total']:3d} {n['used']:4d} {n['state']:8s} "
                  f"{n['cpus_idle']:8d}  {','.join(n['partitions'])}")
    fg = free_gpus(args, inv)
    tot = sum(g["free"] for g in fg)
    b = job_budget(args)
    lim = b["limits"]
    print(f"\nYOUR LIMITS: max running jobs {fmt_lim(lim['max_jobs'])}, max submitted {fmt_lim(lim['max_submit'])}, "
          f"max GPUs {fmt_lim(lim['max_gpus'])}  ({'; '.join(lim['source']) or 'nothing found'})")
    print(f"YOUR JOBS: {b['running']} running, {b['pending']} pending -> "
          f"{b['slots'] if b['slots'] < 10 ** 5 else 'unlimited'} new job slot(s)")
    for j in b["blocked"]:
        print(f"  job {j['id']} ({j['name']}) pends on: {j['reason']}")
    print(f"\nFREE NOW: {tot} GPUs on {len(fg)} nodes (one job per node packs them)")
    by = {}
    for g in fg:
        by[g["gpu"]] = by.get(g["gpu"], 0) + g["free"]
    for k, v in sorted(by.items(), key=lambda x: -x[1]):
        print(f"  {v:3d} x {k}")
    for g in fg:
        print(f"  {g['node']}: {g['free']} x {g['gpu']} via {g['partition']} (limit {fmt_time(g['limit'])}, "
              f"{g['cpus']} cpu/gpu, {g['mem_mb'] // 1024} GB/gpu)")


def run_paths(args):
    run_dir = os.path.join(ROOT, "runs", args.run)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    return run_dir


def cmd_start(args):
    run_dir = run_paths(args)
    if os.path.exists(os.path.join(run_dir, "coord.addr")) and not args.resume:
        print(f"{run_dir} already has a coordinator address; use --resume to continue that run")
        sys.exit(1)
    if os.path.exists(os.path.join(run_dir, "coord.addr")):
        os.remove(os.path.join(run_dir, "coord.addr"))
    os.environ.update(env_for(args, run_dir))
    parts = partitions()
    inv = nodes()
    cpart = args.coord_partition
    if not cpart:                              # a CPU partition with idle cores
        for p in CPU_PARTITIONS:
            if parts.get(p, {}).get("up") and any(p in n["partitions"] and n["cpus_idle"] >= args.coord_cpus
                                                  and not any(b in n["state"] for b in BAD_STATES)
                                                  for n in inv.values()):
                cpart = p; break
    if not cpart and not args.coord_local:
        print("no CPU partition with free cores; pass --coord-partition (e.g. a GPU partition, no GPU "
              "requested) or --coord-local")
        sys.exit(1)
    b = job_budget(args)
    need = 1 if args.coord_local else 2
    if b["slots"] < need:
        print(f"job limit reached: {b['slots']} new job slot(s) available, {need} needed "
              f"(coordinator{' + 1 worker job' if need == 2 else ''}). Free some jobs"
              + ("" if args.coord_local else ", or use --coord-local to run the coordinator on this login node"))
        sys.exit(1)
    if args.coord_local:
        if args.dry_run:
            print("DRY coordinator on this node")
        else:
            log = open(os.path.join(run_dir, "logs", "coordinator-local.out"), "a")
            p = subprocess.Popen([sys.executable, os.path.join(ROOT, "swarm", "coordinator.py"), "--run-dir", run_dir,
                                  "--model-dir", args.model_dir, "--data-dir", args.data_dir, "--threads", "4",
                                  *args.coord_args.split()], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            with open(os.path.join(run_dir, "coord.local"), "w") as f:
                f.write(str(p.pid))
            print(f"coordinator started on this node (pid {p.pid}), log {log.name}")
        cmd = None
    else:
        t = min(parse_time(args.coord_time), parts[cpart]["limit"])
        cmd = ["sbatch", "--parsable", "-J", f"sw-{args.run}-coord", "-p", cpart, "--cpus-per-task",
               str(args.coord_cpus), "--mem", f"{args.coord_mem_gb}G", "--time", fmt_time(t),
               "-o", os.path.join(run_dir, "logs", "coordinator-%j.out"),
               os.path.join(ROOT, "swarm", "slurm", "coordinator.slurm")]
    if cmd and args.dry_run:
        print("DRY", " ".join(cmd))
    elif cmd:
        jid = sh(cmd).strip().split(";")[0]
        print(f"coordinator job {jid} on partition {cpart} ({fmt_time(t)})")
    if not args.dry_run:                       # never hold GPUs before the coordinator is up
        print("waiting for the coordinator to start and answer (no GPU is requested before that)...")
        t0 = time.time()
        while not coord_alive(args.run, run_dir):
            jobs = [j for j in my_jobs(f"sw-{args.run}-") if j["name"].endswith("-coord")] or \
                ([{"state": "LOCAL"}] if args.coord_local else [])
            if not jobs:
                print("the coordinator job is gone; see", os.path.join(run_dir, "logs")); sys.exit(1)
            if time.time() - t0 > args.coord_start_wait:
                print(f"coordinator not up after {args.coord_start_wait:.0f}s (state {jobs[0]['state']}); "
                      f"try --coord-partition, or later: scout.py harvest --run {args.run}"); sys.exit(1)
            time.sleep(10)
        print(f"coordinator up at {open(os.path.join(run_dir, 'coord.addr')).read().strip()} "
              f"after {time.time() - t0:.0f}s")
    harvest_once(args, args.run, run_dir)
    seed_control(args, run_dir, enabled=bool(args.loop))   # the dashboard's Control page takes over from here
    if args.loop:
        cmd_harvest(args, seeded=True)


def seed_control(args, run_dir, enabled):
    """Write the harvesting settings the dashboard's Control page starts from."""
    from control import Control
    c = Control(run_dir, args.model_dir, args.data_dir, who="scout", execute=False)
    if rotation_cap(args):
        enabled = False                         # rotation mode: the coordinator fetches GPUs every N steps

    def seed(st):
        st.update({"enabled": bool(enabled), "interval": float(args.loop or st.get("interval") or 300),
                   "max_gpus": args.max_gpus, "max_per_node": args.max_per_node,
                   "exclude_gpus": [x for x in args.exclude_gpus.split(",") if x],
                   "partitions": args.partitions, "exclude_partitions": args.exclude_partitions,
                   "time": args.time, "max_jobs": args.max_jobs,
                   # so that any executor (coordinator, viewer, scout) submits workers the same way
                   "venv": args.venv, "worker_args": args.worker_args,
                   "model_dir": os.path.abspath(args.model_dir), "data_dir": os.path.abspath(args.data_dir)})
        if enabled:
            st["next_harvest"] = time.time() + float(args.loop or 300)   # start already harvested once
        c.log(st, f"settings from 'scout.py {args.cmd}' (fetching {'ON' if enabled else 'OFF'})", "settings")
    c.update(seed)
    return c


def cmd_harvest(args, seeded=False):
    """One harvest now; with --loop, become a Control executor: it keeps fetching nodes
    while 'fetching' is ON in the dashboard, and steps aside while the coordinator
    (if it can run Slurm commands) does it."""
    run_dir = run_paths(args)
    os.environ.update(env_for(args, run_dir))
    if not args.loop:
        harvest_once(args, args.run, run_dir)
        return
    from control import Control
    if not seeded:
        seed_control(args, run_dir, enabled=True)
    c = Control(run_dir, args.model_dir, args.data_dir, who="scout", execute=False)
    print(f"harvest loop for run {args.run}: follows the dashboard's Control page (Ctrl-C to quit)")
    last = None
    while True:
        try:
            c.tick()
        except Exception as e:
            print("control tick failed:", e)
        v = c.control_view()
        line = (f"fetching {'ON' if v['enabled'] else 'OFF'} | executor {v['executor']['who']}"
                + (" (me)" if v["executor"]["who"] == c.who else ""))
        if line != last:
            print(time.strftime("%H:%M:%S"), line, flush=True); last = line
        if v["done"]:
            print("run finished: stop harvesting"); return
        time.sleep(5)


def cmd_status(args):
    run_dir = run_paths(args)
    for j in my_jobs(f"sw-{args.run}-"):
        print(f"  {j['id']:>8s} {j['name']:20s} {j['state']:9s} {j['node'] or j['req']:10s} {j['gpus']} GPU  "
              f"{j['partition']}  {j['reason'] if j['state'] == 'PENDING' else j['used']}")
    p = os.path.join(run_dir, "coord.addr")
    if os.path.exists(p):
        print(f"coordinator: {open(p).read().strip()}")
    p = os.path.join(run_dir, "dashboard.url")
    if os.path.exists(p):
        url = open(p).read().strip()
        from urllib.parse import urlparse
        u = urlparse(url)
        print(f"\ndashboard (the ?key=... part lets this browser use the Control page; keep it private):"
              f"\n  on your computer:  ssh -N -L 8080:{u.hostname}:{u.port} {os.environ.get('USER')}@factoryia"
              f"\n  then open:         http://localhost:8080/?{u.query}")


def cmd_stop(args):
    """Workers first (SIGTERM -> each saves the units only it holds, tells the
    coordinator, exits), then the coordinator once the workers are gone."""
    jobs = my_jobs(f"sw-{args.run}-")
    workers = [j["id"] for j in jobs if j["name"].endswith("-w")]
    coords = [j["id"] for j in jobs if j["name"].endswith("-coord")]
    if workers:
        pend = [j["id"] for j in jobs if j["name"].endswith("-w") and j["state"] == "PENDING"]
        if pend:
            subprocess.run(["scancel", *pend])
        run = [w for w in workers if w not in pend]
        if run:
            subprocess.run(["scancel", "--signal=TERM", "--full", *run])
        print(f"SIGTERM sent to {len(run)} running worker jobs ({len(pend)} pending cancelled); waiting for them to leave")
        t0 = time.time()
        while time.time() - t0 < args.stop_wait:
            left = [j for j in my_jobs(f"sw-{args.run}-") if j["name"].endswith("-w")]
            if not left:
                break
            time.sleep(10)
        left = [j["id"] for j in my_jobs(f"sw-{args.run}-") if j["name"].endswith("-w")]
        if left:
            print(f"{len(left)} workers still there after {args.stop_wait:.0f}s: scancel")
            subprocess.run(["scancel", *left])
    if coords:
        subprocess.run(["scancel", *coords])
        print("coordinator cancelled (progress.json + ckpt/ allow --resume)")
    loc = os.path.join(run_paths(args), "coord.local")
    if os.path.exists(loc):
        try:
            os.kill(int(open(loc).read().strip()), 15)
            print("local coordinator stopped")
        except (OSError, ValueError):
            pass
        os.remove(loc)
    try:
        os.remove(os.path.join(run_paths(args), "coord.addr"))
    except FileNotFoundError:
        pass


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "start", "harvest", "status", "stop"])
    ap.add_argument("--run", default="r1")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models", "Ministral-8B-Instruct-2410"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "sft_ministral_2048"))
    ap.add_argument("--venv", default=os.path.join(ROOT, "venv"))
    ap.add_argument("--coord-args", default="", help="extra args for coordinator.py (lr, epochs, ...)")
    ap.add_argument("--worker-args", default="", help="extra args for worker.py")
    ap.add_argument("--partitions", default="", help="only these partitions (comma list)")
    ap.add_argument("--exclude-partitions", default="", help="never these partitions")
    ap.add_argument("--exclude-gpus", default="", help="skip GPU types containing these strings, e.g. P5000,P100")
    ap.add_argument("--max-gpus", type=int, default=0, help="cap on GPUs of this run (0 = all free)")
    ap.add_argument("--max-jobs", type=int, default=0, help="your max RUNNING jobs, if sacctmgr does not show it")
    ap.add_argument("--max-submit", type=int, default=0, help="your max SUBMITTED jobs, if known")
    ap.add_argument("--coord-local", action="store_true",
                    help="run the coordinator on this login node: saves one job slot (light CPU, network relay)")
    ap.add_argument("--max-per-node", type=int, default=0)
    ap.add_argument("--time", default="2-00:00:00", help="worker job time (clipped to the partition limit)")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem-gb", type=int, default=48)
    ap.add_argument("--cpu-min-cores", type=int, default=16, help="a CPU node needs this many idle cores")
    ap.add_argument("--cpu-max-cores", type=int, default=64, help="cores taken per CPU worker job")
    ap.add_argument("--cpu-min-mem-gb", type=int, default=48, help="a CPU node needs this much free RAM")
    ap.add_argument("--cpu-max-mem-gb", type=int, default=240, help="RAM taken per CPU worker job")
    ap.add_argument("--coord-partition", default="")
    ap.add_argument("--coord-time", default="7-00:00:00")
    ap.add_argument("--coord-cpus", type=int, default=16)
    ap.add_argument("--coord-mem-gb", type=int, default=32)
    ap.add_argument("--cancel-pending-after", type=float, default=900, help="seconds")
    ap.add_argument("--loop", type=float, default=0, help="harvest every N seconds")
    ap.add_argument("--coord-start-wait", type=float, default=3600, help="start: max wait for the coordinator")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-wait", type=float, default=600, help="stop: seconds to let workers save and leave")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def default_args(**over):
    """scout options with their defaults (used by the dashboard's harvester)."""
    a = build_parser().parse_args(["harvest"])
    for k, v in over.items():
        setattr(a, k, v)
    return a


def main():
    args = build_parser().parse_args()
    {"inventory": cmd_inventory, "start": cmd_start, "harvest": cmd_harvest, "status": cmd_status,
     "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
