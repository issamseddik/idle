"""
launch.py - put an Axiom run on the cluster's free compute (run on visu01).

    python axiom/launch.py plan   --run ax1                 # what it would take (no job submitted)
    python axiom/launch.py start  --run ax1 [--malicious 1] # owner (+ leaders) job + worker jobs on free GPUs
    python axiom/launch.py owner  --run ax1                 # resubmit only the owner job (resumes the run)
    python axiom/launch.py status --run ax1
    python axiom/launch.py stop   --run ax1
    python axiom/launch.py local  --work DIR                # everything on this machine, tiny model, CPU

The owner job takes free capacity that can hold the WHOLE model (one big GPU, several GPUs of one node, or a
CPU node's RAM) for its PoTS replays: the whole model and batch, the head adapters compared (the paper). It
trains nothing itself. Every other free GPU becomes an idle WORKER; the leader the owner draws recruits workers
into a pipeline covering the model and runs the step. A stage runs in bf16 on Ampere+ GPUs and in fp32 on older
ones, which it commits to and the replay emulates; if the owner's devices cannot run bf16, every stage is fp32.
The dashboard reads run_dir: python axiom/serve_dashboard.py --run-dir runs/<run>  (Guarantee, Proving ground, Certificate).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

GPU_MEM = [("H200", 141), ("H100", 80), ("A100-SXM4-80", 80), ("A100", 40), ("V100-SXM2-32", 32), ("V100", 16),
           ("P100", 16), ("P6000", 24), ("P5000", 16), ("RTX", 24)]
BF16 = ("H200", "H100", "A100", "L40", "A40", "A6000")
GPU_SPEED = [("H200", 5), ("H100", 4), ("A100", 3), ("V100", 1.2), ("RTX", 1), ("P6000", 0.7), ("P100", 0.6),
             ("P5000", 0.5)]


def gpu_mem_gb(name):
    for k, g in GPU_MEM:
        if k.lower() in (name or "").lower():
            return g
    return 16


def gpu_prec(name):
    return "bf16" if any(k.lower() in (name or "").lower() for k in BF16) else "fp32"


def gpu_speed(name):
    for k, s in GPU_SPEED:
        if k.lower() in (name or "").lower():
            return s
    return 0.5


# ----------------------------------------------------------------- planning --
def stage_bytes(cfg, a, b, prec, T, inflight):
    """Memory of a stage holding units [a, b): frozen base weights + LoRA state + the peak of a backward
    (one layer recomputed, the stage's saved boundaries, the input cache, the head's logits chunk)."""
    from model import unit_params
    wb = 2 if prec == "bf16" else 4
    D, I, H, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.vocab_size
    weights = sum(unit_params(cfg, u) for u in range(a, b)) * wb
    ab = 2 if prec == "bf16" else 4
    peak = T * (12 * D + 4 * I) * ab + (b - a) * T * D * 4 + inflight * T * D * 2
    if prec == "fp32":                         # no flash attention before Ampere: T x T scores
        peak += 3 * H * T * T * 4
    if b == cfg.n_units:
        peak += 3 * 1024 * V * 4
    return weights + peak + int(0.8e9)


def fit_end(cfg, a, mem_gb, prec, T, inflight):
    """Largest b > a such that units [a, b) fit in mem_gb (88% usable), or a if not even one unit fits."""
    b = a
    while b < cfg.n_units and stage_bytes(cfg, a, b + 1, prec, T, inflight) <= 0.88 * mem_gb * 1e9:
        b += 1
    return b


def plan_routes(cfg, gpus, T, max_routes, inflight=6, max_stages=8):
    """gpus: [{node, partition, gpu, mem_gb, prec, cpus, mem_mb, limit}] one per free GPU.
    Greedy: each route takes the fastest GPUs left, staying on the same node when it can.
    -> list of routes, each [{gpu entry, a, b}]"""
    pool = sorted(gpus, key=lambda g: (-gpu_speed(g["gpu"]), -g["mem_gb"], g["node"]))
    routes = []
    for _ in range(max_routes):
        a, stages, used = 0, [], []
        while a < cfg.n_units and len(stages) < max_stages:
            prev = stages[-1]["g"]["node"] if stages else None
            cands = [g for g in pool if g not in used]
            if not cands:
                break
            same = [g for g in cands if g["node"] == prev and gpu_speed(g["gpu"]) >= gpu_speed(cands[0]["gpu"])]
            g = (same or cands)[0]
            b = fit_end(cfg, a, g["mem_gb"], g["prec"], T, inflight)
            used.append(g)
            if b == a:
                continue
            stages.append({"g": g, "a": a, "b": b})
            a = b
        if a < cfg.n_units:
            break
        for s in stages:
            pool.remove(s["g"])
        routes.append(stages)
    return routes


def free_gpu_list(args, skip_nodes=()):
    import scout
    sargs = scout.default_args(partitions=args.partitions, exclude_partitions=args.exclude_partitions,
                               exclude_gpus=args.exclude_gpus)
    inv = scout.nodes()
    out = []
    for g in scout.free_gpus(sargs, inv=inv, jobs=[]):
        if g["node"] in skip_nodes:
            continue
        # host RAM: what Slurm has NOT given to other jobs on that node (GPUs are often free while RAM is not)
        free_mb = int(inv[g["node"]].get("freemem", 0) * 0.95)
        out.append({"node": g["node"], "partition": g["partition"], "gpu": g["gpu"], "free": g["free"],
                    "mem_gb": gpu_mem_gb(g["gpu"]), "prec": gpu_prec(g["gpu"]), "cpus": g["cpus"],
                    "mem_mb": g["mem_mb"], "node_free_mb": free_mb, "limit": g["limit"]})
    return out


WORKER_RAM_MB = 6000          # one worker process (torch + CUDA context + one weight tensor at a time)
OWNER_RAM_MB = 20000          # owner (replay) + leader host (data, relays)


def model_bytes(cfg, prec):
    from model import unit_params
    return sum(unit_params(cfg, u) for u in range(cfg.n_units)) * (2 if prec == "bf16" else 4)


def pick_owner(args, cfg, nodes):
    """Free capacity that holds the whole model for the replays, best first: one bf16 GPU, several bf16 GPUs of a
    node, several GPUs of a node in fp32, then a CPU node. Short test partitions come last (priority holds).
    -> {node, partition, gpu, k, prec, cpus, mem_mb, limit, kind}"""
    want = [x.strip().lower() for x in args.owner_gpu.split(",") if x.strip()]
    pref = lambda g: next((i for i, w in enumerate(want) if w in g["gpu"].lower()), len(want))
    short = lambda g: g["limit"] < 24 * 60
    cands = []
    for g in nodes:
        for prec in (["bf16", "fp32"] if g["prec"] == "bf16" else ["fp32"]):
            need = model_bytes(cfg, prec) * 1.15 + 3e9
            per = g["mem_gb"] * 1e9 * 0.92
            k = int(-(-need // per))
            if k <= g["free"] and g["node_free_mb"] >= OWNER_RAM_MB:
                cands.append((short(g), prec != "bf16", k > 1, pref(g), -gpu_speed(g["gpu"]), k,
                              dict(g, k=k, prec=prec, kind="gpu")))
    if cands:
        return sorted(cands, key=lambda c: c[:6])[0][-1]
    import scout
    sargs = scout.default_args(partitions=args.partitions, exclude_partitions=args.exclude_partitions)
    need_mb = model_bytes(cfg, "fp32") * 1.4 / 1e6 + 16000
    cpu = [c for c in scout.free_cpus(sargs, jobs=[]) if c["mem_mb"] >= need_mb]
    if cpu:
        c = max(cpu, key=lambda c: c["cores"])
        return dict(c, gpu=f"CPU {c['cores']} cores", k=0, prec="fp32", kind="cpu", free=0)
    raise SystemExit("no free capacity can hold the whole model for the owner right now")


def make_plan(args, cfg, T):
    nodes = free_gpu_list(args)
    own = pick_owner(args, cfg, nodes)
    stage_prec = "auto" if own["prec"] == "bf16" else "fp32"
    workers, gpus = [], []
    for g in sorted(nodes, key=lambda g: (-gpu_speed(g["gpu"]), g["node"])):
        k = g["free"] - (own["k"] if g["node"] == own["node"] else 0)
        ram = g["node_free_mb"] - (OWNER_RAM_MB if g["node"] == own["node"] else 0)
        k = min(k, max(0, args.max_workers - len(gpus)), ram // WORKER_RAM_MB)
        if k <= 0:
            continue
        if len(workers) + 1 >= args.max_jobs:
            break
        workers.append(dict(g, k=k, job_mem_mb=int(min(g["mem_mb"] * k, ram))))
        gpus += [dict(g, prec=g["prec"] if stage_prec == "auto" else "fp32")] * k
    est = plan_routes(cfg, gpus, T, args.pipelines)
    return {"run": args.run, "t": time.time(), "T": T, "owner": own, "stage_prec": stage_prec,
            "workers": workers, "pipelines": args.pipelines,
            "estimate": [[{"gpu": s["g"]["gpu"], "node": s["g"]["node"], "a": s["a"], "b": s["b"], "prec": s["g"]["prec"]}
                          for s in r] for r in est]}


def describe(plan):
    o = plan["owner"]
    what = f"{o['k']} x {o['gpu']}" if o["kind"] == "gpu" else o["gpu"]
    print(f"owner:   {what} on {o['node']} ({o['partition']}, limit {o['limit'] // 60} h), replay in {o['prec']}; "
          f"stages run in {'their own precision' if plan['stage_prec'] == 'auto' else 'fp32'}")
    for w in plan["workers"]:
        print(f"workers: {w['k']} x {w['gpu']} on {w['node']} ({w['partition']})")
    for k, r in enumerate(plan["estimate"]):
        print(f"a pipeline a leader could recruit ({k}): " + "  ->  ".join(
            f"[{s['a']},{s['b']}) {s['gpu']} {s['prec']}" for s in r))
    if not plan["estimate"]:
        print("WARNING: the free workers cannot hold one whole pipeline")
    print(f"jobs: 1 owner + {len(plan['workers'])} worker job(s)")


# ---------------------------------------------------------------- submission --
def ensure_config(args, run_dir):
    """A saved configuration (from the Configuration page) or one made from the recipe's defaults."""
    from axiom_config import AxiomConfig
    import theory
    ac = AxiomConfig(run_dir)
    sv = ac.saved()
    if sv:
        n, f = int(sv["inputs"]["n"]), int(sv["inputs"]["f"])
        if args.identities and args.identities != n:
            raise SystemExit(f"--identities {args.identities}, but the configuration is for {n} participants: change it "
                             "on the Configuration page (or drop --identities)")
        if args.malicious > f:
            raise SystemExit(f"--malicious {args.malicious}, but the configuration protects against at most {f} cheaters: "
                             "raise 'how many might cheat' on the Configuration page")
        args.identities = n
        return sv
    args.identities = args.identities or 10
    inputs = dict(theory.DEFAULTS, n=args.identities, f=max(1, args.identities // 5, args.malicious), U="auto",
                  require_worthwhile=False)
    rec = {"model_dir": args.model_dir, "data_dir": args.data_dir, "hparams": args.hparams}
    code, doc = ac.api("POST", "/api/axiom/save", {}, json.dumps({"inputs": inputs, "recipe": rec}).encode(), True)
    print(f"configuration created from the defaults ({doc.get('verdict')}): see the Configuration page")
    return doc


def fmt_time(m):
    return f"{m // 1440}-{(m % 1440) // 60:02d}:{m % 60:02d}:00"


def sbatch(cmd, env, dry):
    if dry:
        print("DRY", " ".join(cmd))
        return None
    env = {k: v for k, v in env.items() if not k.startswith("SLURM_")}
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout.strip().split(";")[0]


def submit_owner(args, run_dir, plan):
    o = plan["owner"]
    opts = plan.get("opts", {})
    env = dict(os.environ, IDLE_ROOT=ROOT, RUN_DIR=run_dir, VENV=args.venv,
               OWNER_ARGS=opts.get("owner_args", "") + f" --stage-prec {plan['stage_prec']}",
               LEADER_ARGS=f"--identities {opts.get('identities', 10)} --malicious {opts.get('malicious', 0)} "
                           f"--pipelines {plan.get('pipelines', 2)} --stage-prec {plan['stage_prec']}")
    t = min(o["limit"], 7 * 1440)
    if o["kind"] == "gpu":
        res = ["--gres", f"gpu:{o['k']}", "--cpus-per-task", str(max(4, min(32, o["cpus"] * o["k"]))),
               "--mem", f"{int(min(max(OWNER_RAM_MB, o['mem_mb'] * o['k']), o['node_free_mb']))}M"]
    else:
        res = ["--cpus-per-task", str(o["cores"]), "--mem", f"{o['mem_mb']}M"]
    cmd = ["sbatch", "--parsable", "-J", f"ax-{args.run}-owner", "-p", o["partition"], "-w", o["node"], *res,
           "--time", fmt_time(t), "-o", os.path.join(run_dir, "logs", "owner-%j.out"),
           os.path.join(HERE, "slurm", "axiom_owner.slurm")]
    jid = sbatch(cmd, env, args.dry_run)
    if jid:
        print(f"  owner job {jid}: {o['k'] or ''} {o['gpu']} on {o['node']} ({o['partition']}, {fmt_time(t)})")
    return jid


def submit_workers(args, run_dir, plan):
    rec = json.load(open(os.path.join(run_dir, "axiom_config.json")))["recipe"]["recipe"]
    jids = []
    for w in plan["workers"]:
        env = dict(os.environ, IDLE_ROOT=ROOT, RUN_DIR=run_dir, VENV=args.venv, MODEL_DIR=rec["model_dir"],
                   HPARAMS=rec["hparams"])
        cmd = ["sbatch", "--parsable", "-J", f"ax-{args.run}-w", "-p", w["partition"], "-w", w["node"],
               "--gres", f"gpu:{w['k']}", "--cpus-per-task", str(w["cpus"] * w["k"]), "--mem", f"{w['job_mem_mb']}M",
               "--time", fmt_time(min(w["limit"], 7 * 1440)), "-o", os.path.join(run_dir, "logs", "workers-%j.out"),
               os.path.join(HERE, "slurm", "axiom_workers.slurm")]
        jid = sbatch(cmd, env, args.dry_run)
        if jid:
            print(f"  worker job {jid}: {w['k']} x {w['gpu']} on {w['node']}")
        jids.append(jid)
    return jids


def run_dir_of(args):
    return os.path.join(ROOT, "runs", args.run)


def cfg_and_T(args):
    import numpy as np
    from model import MCfg
    cfg = MCfg.from_dir(args.model_dir)
    T = int(np.load(os.path.join(args.data_dir, "train_tok.npy"), mmap_mode="r").shape[1])
    return cfg, T


def cmd_plan(args):
    cfg, T = cfg_and_T(args)
    describe(make_plan(args, cfg, T))


def cmd_start(args):
    rd = run_dir_of(args)
    if jobs_of(args.run):
        raise SystemExit(f"{args.run} still has jobs: python axiom/launch.py stop --run {args.run} first")
    for d in ("logs", "workers"):
        os.makedirs(os.path.join(rd, d), exist_ok=True)
    doc = ensure_config(args, rd)
    rec = doc["recipe"]["recipe"]
    args.model_dir, args.data_dir, args.hparams = rec["model_dir"], rec["data_dir"], rec["hparams"]
    cfg, T = cfg_and_T(args)
    plan = make_plan(args, cfg, T)
    describe(plan)
    for f in os.listdir(os.path.join(rd, "workers")):                  # addresses of an earlier start
        os.remove(os.path.join(rd, "workers", f))
    for f in ("leaders.json", "leaders_state.json"):
        if os.path.exists(os.path.join(rd, f)):
            os.remove(os.path.join(rd, f))
    plan["opts"] = {"malicious": args.malicious, "identities": args.identities, "owner_args": args.owner_args}
    if not args.dry_run:
        json.dump(plan, open(os.path.join(rd, "plan.json"), "w"), indent=1)
    submit_workers(args, rd, plan)
    submit_owner(args, rd, plan)
    print(f"\ndashboard: python axiom/serve_dashboard.py --run-dir {rd}   (1 Guarantee: start, 2 Proving ground: follow, 3 Certificate)")


def cmd_owner(args):
    """Resubmit the owner (+ leaders) job on free capacity; the workers keep running; the run resumes."""
    rd = run_dir_of(args)
    plan = json.load(open(os.path.join(rd, "plan.json")))
    rec = json.load(open(os.path.join(rd, "axiom_config.json")))["recipe"]["recipe"]
    args.model_dir, args.data_dir = rec["model_dir"], rec["data_dir"]
    cfg, _ = cfg_and_T(args)
    own = pick_owner(args, cfg, free_gpu_list(args))
    if (own["prec"] == "bf16") != (plan["stage_prec"] == "auto"):
        print(f"note: this owner replays in {own['prec']} but the workers' stages are set for "
              f"{plan['stage_prec']}; keeping the stages as they are")
        if own["prec"] != "bf16":
            raise SystemExit("this capacity cannot replay the bf16 stages; wait for a bf16 GPU or restart the run")
    plan["owner"] = own
    plan.pop("stopped", None)
    if args.malicious > int(json.load(open(os.path.join(rd, "axiom_config.json")))["inputs"]["f"]):
        raise SystemExit("--malicious is above the number of cheaters the configuration protects against")
    if args.malicious:
        plan.setdefault("opts", {})["malicious"] = args.malicious
    if args.owner_args:
        plan.setdefault("opts", {})["owner_args"] = args.owner_args
    for f in ("leaders.json",):
        if os.path.exists(os.path.join(rd, f)):
            os.remove(os.path.join(rd, f))
    json.dump(plan, open(os.path.join(rd, "plan.json"), "w"), indent=1)
    describe(plan)
    submit_owner(args, rd, plan)


def jobs_of(run):
    out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T|%N|%M|%L|%r"],
                         capture_output=True, text=True).stdout
    return [line.split("|") for line in out.splitlines() if line.split("|")[1].startswith(f"ax-{run}-")]


def cmd_status(args):
    for j in jobs_of(args.run):
        print("  ".join(j))
    p = os.path.join(run_dir_of(args), "owner_state.json")
    if os.path.exists(p):
        s = json.load(open(p))
        print(f"owner: {s['phase']} {s.get('phase_msg', '')} | step {s['t']}, {s['D']}/{s['U']} accepted, "
              f"{s['counts']['audits']} audits, {s['counts']['rejections']} rejections")


def cmd_stop(args):
    ids = [j[0] for j in jobs_of(args.run)]
    if ids:
        subprocess.run(["scancel", *ids], check=False)
    p = os.path.join(run_dir_of(args), "plan.json")
    if os.path.exists(p):                                              # the Configuration page unlocks
        plan = json.load(open(p))
        plan["stopped"] = time.time()
        json.dump(plan, open(p, "w"), indent=1)
    print(f"cancelled {len(ids)} job(s) of {args.run}")


# --------------------------------------------------------------------- local --
def cmd_local(args):
    """Tiny model, CPU: 5 idle workers (at most 3 units each), the leader host, the owner, the dashboard."""
    from local_demo import make_tiny_model
    w = os.path.abspath(args.work)
    os.makedirs(w, exist_ok=True)
    model = os.path.join(w, "tiny_model")
    make_tiny_model(model, 6)
    data_dir = os.path.join(w, "data256")
    if not os.path.exists(os.path.join(data_dir, "train_tok.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "prep_data.py"), "--seq", "256", "--limit", "600",
                        "--out", data_dir], check=True)
    hp = json.load(open(os.path.join(HERE, "hparams.example.json")))
    hp.update(lr=3e-3, warmup=2, batch_size=8, micro_batch=2)
    hp_path = os.path.join(w, "hparams.json")
    json.dump(hp, open(hp_path, "w"))
    rd = os.path.join(w, "run")
    for d in ("workers", "logs"):
        os.makedirs(os.path.join(rd, d), exist_ok=True)
    args.model_dir, args.data_dir, args.hparams = model, data_dir, hp_path
    ensure_config(args, rd)
    procs = []
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
    for k in range(args.local_workers):
        f = os.path.join(rd, "workers", f"local-w{k}.addr")
        if os.path.exists(f):
            os.remove(f)
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(HERE, "stage.py"), "--model-dir", model, "--hparams", hp_path,
             "--device", "cpu", "--threads", "2", "--mem-gb", "8", "--max-units", "3", "--addr-file", f],
            stdout=open(os.path.join(rd, "logs", f"worker-{k}.out"), "w"), stderr=subprocess.STDOUT, env=env))
    procs.append(subprocess.Popen(
        [sys.executable, os.path.join(HERE, "leader_host.py"), "--run-dir", rd, "--identities", str(args.identities),
         "--malicious", str(args.malicious), "--rho", "0.25", "--pipelines", str(args.pipelines), "--inflight", "4"],
        stdout=open(os.path.join(rd, "logs", "leaders.out"), "w"), stderr=subprocess.STDOUT, env=env))
    procs.append(subprocess.Popen(
        [sys.executable, os.path.join(HERE, "owner.py"), "--run-dir", rd, "--devices", "cpu",
         "--replay-threads", "2", "--calib-rho", "0.25", "--U", str(args.U), "--inflight", "4"] + args.owner_args.split(),
        stdout=open(os.path.join(rd, "logs", "owner.out"), "w"), stderr=subprocess.STDOUT, env=env))
    procs.append(subprocess.Popen(
        [sys.executable, os.path.join(HERE, "serve_dashboard.py"), "--run-dir", rd, "--port", str(args.port),
         "--no-execute"], stdout=open(os.path.join(rd, "logs", "dashboard.out"), "w"), stderr=subprocess.STDOUT, env=env))
    open(os.path.join(rd, "pids"), "w").write(" ".join(str(p.pid) for p in procs))
    print(f"started {len(procs)} processes (pids in {rd}/pids); logs in {rd}/logs")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "start", "owner", "status", "stop", "local"])
    ap.add_argument("--run", default="ax1")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models", "Ministral-8B-Instruct-2410"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "sft_ministral_2048"))
    ap.add_argument("--hparams", default=os.path.join(HERE, "hparams.example.json"))
    ap.add_argument("--venv", default=os.path.join(ROOT, "venv"))
    ap.add_argument("--owner-gpu", default="H100,H200,A100-SXM4-80GB,A100",
                    help="preferred GPU types for the owner (any free capacity holding the model is used otherwise)")
    ap.add_argument("--pipelines", type=int, default=2, help="pipelines leaders may build from the workers")
    ap.add_argument("--max-workers", type=int, default=16, help="max worker GPUs")
    ap.add_argument("--max-jobs", type=int, default=12, help="your max running jobs (owner + worker jobs)")
    ap.add_argument("--identities", type=int, default=None,
                    help="leader identities (default: the configuration's number of participants, else 10)")
    ap.add_argument("--malicious", type=int, default=0,
                    help="identities that poison their batches (experiment: unaudited poisoned steps ARE accepted)")
    ap.add_argument("--owner-args", default="", help="extra args for owner.py (e.g. '--U 50 --pots full')")
    ap.add_argument("--partitions", default="")
    ap.add_argument("--exclude-partitions", default="")
    ap.add_argument("--exclude-gpus", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--work", default="/tmp/axiom_local")
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--U", type=int, default=12)
    ap.add_argument("--local-workers", type=int, default=5)
    return ap


def main():
    args = build_parser().parse_args()
    {"plan": cmd_plan, "start": cmd_start, "owner": cmd_owner, "status": cmd_status, "stop": cmd_stop,
     "local": cmd_local}[args.cmd](args)


if __name__ == "__main__":
    main()
