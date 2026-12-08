"""
scout.py - find the free GPUs of the cluster and put them to work (run on visu01).

    python swarm/scout.py inventory                       # what is free right now
    python swarm/scout.py start   --run r1                # coordinator job + one worker per free GPU
    python swarm/scout.py harvest --run r1 --loop 300     # keep grabbing GPUs as they free up
    python swarm/scout.py status  --run r1                # jobs of the run + dashboard URL
    python swarm/scout.py stop    --run r1                # scancel everything of the run

How "free" is computed, per node:  total GPUs (Gres) - used GPUs (GresUsed)
- our own pending worker jobs already aimed at that node; nodes that are
down / drain / draining / reserved are skipped. One Slurm job = one GPU = one
worker, pinned to the node (-w) and to a partition that contains it, so every
job can start immediately. Workers then self-register with the coordinator,
which decides which units each one holds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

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


def my_jobs(prefix: str = "sw-"):
    """Our jobs: list of dict(id, name, state, node, reqnode, partition, submit)."""
    out = []
    user = os.environ.get("USER", "")
    for line in sh(["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%N|%n|%P|%V|%b"]).splitlines():
        f = (line.split("|", 7) + [""] * 8)[:8]
        jid, name, state, node, req, part, submit, gres = (x.strip() for x in f)
        if name.startswith(prefix):
            out.append({"id": jid, "name": name, "state": state, "node": node, "req": req, "partition": part,
                        "submit": submit, "gres": gres})
    return out


def free_gpus(args, inv=None, jobs=None):
    """List of (node, partition, gpu_type, n_free, mem_per_gpu_MB, cpus_per_gpu)."""
    inv = inv if inv is not None else nodes()
    parts = partitions()
    jobs = jobs if jobs is not None else my_jobs()
    pending_on = {}
    for j in jobs:
        if j["state"] == "PENDING" and j["req"]:
            pending_on[j["req"]] = pending_on.get(j["req"], 0) + 1
    allow = set(args.partitions.split(",")) if args.partitions else None
    deny = set(args.exclude_partitions.split(",")) if args.exclude_partitions else set()
    skip_types = [t.lower() for t in args.exclude_gpus.split(",")] if args.exclude_gpus else []
    out = []
    for n in sorted(inv.values(), key=lambda n: n["node"]):
        if not n["total"] or any(b in n["state"] for b in BAD_STATES) or n["state"].startswith("alloc"):
            continue
        if any(t in (n["gpu"] or "").lower() for t in skip_types):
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
        cpu_per = max(2, min(args.cpus, n["cpus_idle"] // max(1, free)))
        if n["cpus_idle"] < 2:
            continue
        mem_per = min(args.mem_gb * 1024, int(n["mem"] * 0.9 / max(1, n["total"])))
        out.append({"node": n["node"], "partition": part, "gpu": n["gpu"], "free": free, "mem_mb": mem_per,
                    "cpus": cpu_per, "limit": parts[part]["limit"]})
    return out


# --------------------------------------------------------------------------- #
def env_for(args, run_dir):
    return dict(os.environ, IDLE_ROOT=ROOT, RUN_DIR=run_dir, MODEL_DIR=args.model_dir, DATA_DIR=args.data_dir,
                VENV=args.venv, COORD_ARGS=args.coord_args, WORKER_ARGS=args.worker_args)


def submit_worker(args, run, run_dir, g):
    t = min(parse_time(args.time), g["limit"])
    cmd = ["sbatch", "--parsable", "-J", f"sw-{run}-w", "-p", g["partition"], "-w", g["node"],
           "--gres", f"gpu:1", "--cpus-per-task", str(g["cpus"]), "--mem", f"{g['mem_mb']}M",
           "--time", fmt_time(t), "-o", os.path.join(run_dir, "logs", "worker-%j.out"),
           os.path.join(ROOT, "swarm", "slurm", "worker.slurm")]
    if args.dry_run:
        print("DRY", " ".join(cmd)); return None
    jid = sh(cmd).strip().split(";")[0]
    print(f"  submitted worker job {jid}: {g['gpu']} on {g['node']} ({g['partition']}, {fmt_time(t)})")
    return jid


def coord_alive(run, run_dir, jobs=None) -> str | None:
    """'host:port' if the run's coordinator job is RUNNING and answers on TCP."""
    jobs = jobs if jobs is not None else my_jobs(f"sw-{run}-")
    if not any(j["name"].endswith("-coord") and j["state"] == "RUNNING" for j in jobs):
        return None
    try:
        addr = open(os.path.join(run_dir, "coord.addr")).read().strip()
        host, port = addr.rsplit(":", 1)
        import socket
        with socket.create_connection((host, int(port)), timeout=5):
            return addr
    except (OSError, ValueError):
        return None


def harvest_once(args, run, run_dir):
    jobs = my_jobs(f"sw-{run}-")
    if not args.dry_run and not coord_alive(run, run_dir, jobs):
        print(f"[{time.strftime('%H:%M:%S')}] run {run}: coordinator not running/reachable -> no worker submitted")
        return 0
    # cancel our worker jobs pending for too long: the GPU went to someone else
    now = time.time()
    for j in jobs:
        if j["state"] == "PENDING" and j["name"].endswith("-w") and j["submit"] not in ("N/A", ""):
            try:
                age = now - time.mktime(time.strptime(j["submit"], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                continue
            if age > args.cancel_pending_after:
                print(f"  cancel job {j['id']} (pending {age / 60:.0f} min on {j['req']})")
                if not args.dry_run:
                    subprocess.run(["scancel", j["id"]])
    jobs = my_jobs(f"sw-{run}-")
    n_workers = sum(1 for j in jobs if j["name"].endswith("-w"))
    budget = (args.max_gpus - n_workers) if args.max_gpus else 10 ** 6
    per_node_cap = args.max_per_node or 10 ** 6
    mine_on = {}
    for j in jobs:
        nd = j["node"] or j["req"]
        if nd:
            mine_on[nd] = mine_on.get(nd, 0) + 1
    submitted = 0
    for g in free_gpus(args, jobs=jobs):
        k = min(g["free"], per_node_cap - mine_on.get(g["node"], 0), budget - submitted)
        for _ in range(max(0, k)):
            if submit_worker(args, run, run_dir, g):
                submitted += 1
    print(f"[{time.strftime('%H:%M:%S')}] run {run}: {n_workers} worker jobs before, {submitted} new")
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
    print(f"\nFREE NOW: {tot} GPUs")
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
    if not cpart:
        print("no CPU partition with free cores; pass --coord-partition (e.g. a GPU partition, no GPU requested)")
        sys.exit(1)
    t = min(parse_time(args.coord_time), parts[cpart]["limit"])
    cmd = ["sbatch", "--parsable", "-J", f"sw-{args.run}-coord", "-p", cpart, "--cpus-per-task",
           str(args.coord_cpus), "--mem", f"{args.coord_mem_gb}G", "--time", fmt_time(t),
           "-o", os.path.join(run_dir, "logs", "coordinator-%j.out"),
           os.path.join(ROOT, "swarm", "slurm", "coordinator.slurm")]
    if args.dry_run:
        print("DRY", " ".join(cmd))
    else:
        jid = sh(cmd).strip().split(";")[0]
        print(f"coordinator job {jid} on partition {cpart} ({fmt_time(t)})")
    if not args.dry_run:                       # never hold GPUs before the coordinator is up
        print("waiting for the coordinator to start and answer (no GPU is requested before that)...")
        t0 = time.time()
        while not coord_alive(args.run, run_dir):
            jobs = [j for j in my_jobs(f"sw-{args.run}-") if j["name"].endswith("-coord")]
            if not jobs:
                print("the coordinator job is gone; see", os.path.join(run_dir, "logs")); sys.exit(1)
            if time.time() - t0 > args.coord_start_wait:
                print(f"coordinator not up after {args.coord_start_wait:.0f}s (state {jobs[0]['state']}); "
                      f"try --coord-partition, or later: scout.py harvest --run {args.run}"); sys.exit(1)
            time.sleep(10)
        print(f"coordinator up at {open(os.path.join(run_dir, 'coord.addr')).read().strip()} "
              f"after {time.time() - t0:.0f}s")
    harvest_once(args, args.run, run_dir)
    if args.loop:
        cmd_harvest(args)


def cmd_harvest(args):
    run_dir = run_paths(args)
    os.environ.update(env_for(args, run_dir))
    while True:
        try:
            st = json.load(open(os.path.join(run_dir, "state.json")))
            if st["run"]["status"].startswith("finished"):
                print("run finished: stop harvesting"); return
        except Exception:
            pass
        try:
            harvest_once(args, args.run, run_dir)
        except subprocess.CalledProcessError as e:
            print("slurm command failed:", e.stderr)
        if not args.loop:
            return
        time.sleep(args.loop)


def cmd_status(args):
    run_dir = run_paths(args)
    for j in my_jobs(f"sw-{args.run}-"):
        print(f"  {j['id']:>8s} {j['name']:20s} {j['state']:9s} {j['node'] or j['req']:10s} {j['partition']}")
    for fn in ("coord.addr", "dashboard.url"):
        p = os.path.join(run_dir, fn)
        if os.path.exists(p):
            print(f"{fn}: {open(p).read().strip()}")
    p = os.path.join(run_dir, "dashboard.url")
    if os.path.exists(p):
        url = open(p).read().strip()
        host, port = url.split("//")[1].rstrip("/").split(":")
        print(f"\nopen the dashboard from your laptop:\n  ssh -N -L 8080:{host}:{port} {os.environ.get('USER')}@<login-node>"
              f"\n  then http://localhost:8080/")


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
    try:
        os.remove(os.path.join(run_paths(args), "coord.addr"))
    except FileNotFoundError:
        pass


def main():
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
    ap.add_argument("--max-gpus", type=int, default=0, help="cap on worker jobs of this run (0 = all free)")
    ap.add_argument("--max-per-node", type=int, default=0)
    ap.add_argument("--time", default="2-00:00:00", help="worker job time (clipped to the partition limit)")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem-gb", type=int, default=48)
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
    args = ap.parse_args()
    {"inventory": cmd_inventory, "start": cmd_start, "harvest": cmd_harvest, "status": cmd_status,
     "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
