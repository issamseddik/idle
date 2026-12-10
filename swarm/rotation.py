"""
rotation.py - "pipeline generations": every N training steps the swarm moves to a
NEW pipeline built on the GPUs that are free at that moment, and lets the old ones go.

    step N   coordinator asks the pool: are there enough free GPUs to hold all units?
             no  -> keep the current pipeline, ask again at the next step
             yes -> submit them as generation g+1 (training goes on meanwhile)
    g+1 workers join in STANDBY: span assigned for the NEW pipeline (its own split,
             its own number of stages), memory allocated, no weights yet
    once g+1 covers every unit: stop dispatching at the next step boundary
             (a multiple of target_batch sequences), wait for in-flight micro-batches
    handover: every g+1 worker copies the FULL training state of its units (fp32
             weights, AdamW moments and step, step counters, and the gradient accumulated
             towards the current step) from g workers, in parallel; replicas are merged
    switch:  g+1 becomes the pipeline, g workers are retired (they exit, their Slurm
             jobs end and the GPUs are free); the next N steps count from here
    if g+1 is not complete after --rotate-wait, or a handover fails: g simply goes on.

A step = target_batch sequences through the whole model = one optimizer step per unit.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import fit_span  # noqa: E402

# memory of the cluster's GPU types (Slurm gres names), GB, and bf16 support
GPU_TABLE = [("H200", 141, True), ("H100", 80, True), ("80GB", 80, True), ("A100", 40, True),
             ("V100-SXM2-32GB", 32, False), ("32GB", 32, False), ("V100", 16, False), ("P100", 16, False),
             ("P6000", 24, False), ("P5000", 16, False), ("RTX", 24, False)]


def gpu_mem(name: str):
    n = (name or "").upper()
    for key, gb, bf16 in GPU_TABLE:
        if key.upper() in n:
            return gb * 1e9 * 0.98, bf16
    return 16e9, False


def simulate_cover(cfg, gpus, micro_tokens, cache, cap):
    """gpus: [(mem_bytes, bf16)]. Greedy split of units 0..U over the biggest GPUs first.
    -> (units covered, number of stages)"""
    a, stages = 0, 0
    for mem, bf16 in sorted(gpus, key=lambda g: -g[0]):
        if a >= cfg.n_units:
            break
        b = fit_span(cfg, a, int(mem), micro_tokens, cache, cap, act_bytes=2 if bf16 else 4)
        if b > a:
            a, stages = b, stages + 1
    return a, stages


def fewest_nodes(cfg, nodes, micro_tokens, cache, cap, score):
    """nodes: [{node, gpu, k}] -> the fewest nodes (= Slurm jobs) whose GPUs hold all units,
    best GPUs first; all their free GPUs are taken (more GPUs in a job cost no job slot).
    -> (picks, covered, stages)"""
    picks, gpus = [], []
    covered, stages = 0, 0
    # units a node holds on its own: a node that holds everything alone is always the first pick
    alone = {id(n): simulate_cover(cfg, [gpu_mem(n["gpu"])] * n["k"], micro_tokens, cache, cap)[0] for n in nodes}
    for n in sorted(nodes, key=lambda n: (-alone[id(n)], -n["k"] * score(n["gpu"]))):
        picks.append(n)
        gpus += [gpu_mem(n["gpu"])] * n["k"]
        covered, stages = simulate_cover(cfg, gpus, micro_tokens, cache, cap)
        if covered >= cfg.n_units:
            break
    return picks, covered, stages


# --------------------------------------------------------------------------- #
# compute-agnostic planning: GPUs and CPUs, strongest first
# --------------------------------------------------------------------------- #
# training throughput our code really reaches (TFLOP/s), a first guess per device type; once a type
# has worked in this run the coordinator's measured speed replaces it (see Coordinator.learned_speed)
GPU_TFLOPS = [("H200", 400), ("H100", 300), ("A100", 150), ("A40", 60), ("L40", 90), ("V100", 12),
              ("RTX", 14), ("P6000", 10), ("P100", 8), ("P5000", 7)]
CPU_TFLOPS_PER_CORE = 0.025          # fp32 matmuls with AVX2/AVX-512, conservative


def guess_tflops(kind, name, cores=0):
    if kind == "cpu":
        return max(0.02, cores * CPU_TFLOPS_PER_CORE)
    n = (name or "").upper()
    for k, v in GPU_TFLOPS:
        if k in n:
            return float(v)
    return 5.0


def layer_fwd_flops(cfg, micro_tokens):
    from model import unit_params
    return 2 * (unit_params(cfg, 1) - 2 * cfg.hidden_size) * micro_tokens


def mb_seconds(cfg, micro_tokens, work, tflops):
    """Seconds for one micro-batch through `work` layer-equivalents: forward + recomputed forward
    + backward (2x) = 4 forwards."""
    return 4 * work * layer_fwd_flops(cfg, micro_tokens) / (max(1e-3, tflops) * 1e12)


def node_devices(n, learned=None):
    """A pool entry {node, kind, name, k, mem (bytes per device), cores, speed?, bf16?} -> its devices."""
    learned = learned or {}
    kind = n.get("kind", "gpu")
    if kind == "cpu":
        mem, ab = n["mem"], 4
        name = n.get("name") or f"cpu-{n.get('cores', 0)}c"
    else:
        gm, bf16 = gpu_mem(n.get("gpu") or n.get("name"))
        mem = n.get("mem") or gm
        bf16 = n.get("bf16", bf16)
        ab, name = (2 if bf16 else 4), (n.get("name") or n.get("gpu"))
    speed = n.get("speed") or learned.get(name) or guess_tflops(kind, name, n.get("cores", 0))
    return [{"node": n["node"], "kind": kind, "name": name, "mem": int(mem), "ab": ab, "speed": float(speed)}
            for _ in range(int(n.get("k", 1)))]


def _fill(cfg, devs, T, micro_tokens, cache, cap, max_mb_s, w8, segments, fitc):
    """Greedy: units left to right; each stage = the strongest remaining device that can hold the
    next unit, plus same-kind replicas only if one device is too slow for T; the stage then grows
    while its time stays <= T. -> stages or None"""
    avail = list(devs)                       # already strongest first
    stages = []

    def fits(d, a, b):
        key = (d["mem"], d["ab"], a)
        if key not in fitc:
            fitc[key] = fit_span(cfg, a, d["mem"], micro_tokens, cache, cap, act_bytes=d["ab"])
        return fitc[key] >= b

    def t(a, b, speed):
        return mb_seconds(cfg, micro_tokens, sum(w8[a:b]), speed)

    for (lo, hi) in segments:
        i = lo
        while i < hi:
            # a device whose single micro-batch would take too long (RPC timeout) cannot serve
            cand = next((d for d in avail if fits(d, i, i + 1) and t(i, i + 1, d["speed"]) <= max_mb_s), None)
            if cand is None:
                return None
            avail.remove(cand)
            group, spd = [cand], cand["speed"]
            while t(i, i + 1, spd) > T:      # one unit too slow for one device: replicas of the same kind
                nxt = next((d for d in avail if d["kind"] == cand["kind"] and fits(d, i, i + 1)
                            and t(i, i + 1, d["speed"]) <= max_mb_s), None)
                if nxt is None:
                    return None
                avail.remove(nxt)
                group.append(nxt)
                spd += nxt["speed"]
            b = i + 1
            while (b < hi and t(i, b + 1, spd) <= T and all(fits(d, i, b + 1) for d in group)
                   and all(t(i, b + 1, d["speed"]) <= max_mb_s for d in group)):
                b += 1
            stages.append({"a": i, "b": b, "devs": group, "t": t(i, b, spd)})
            i = b
    return stages


def _best_T(cfg, devs, micro_tokens, cache, cap, max_mb_s, w8, segments, fitc):
    if not devs:
        return None, None
    hi = mb_seconds(cfg, micro_tokens, sum(w8), min(d["speed"] for d in devs)) * 4 + 1.0
    best = _fill(cfg, devs, hi, micro_tokens, cache, cap, max_mb_s, w8, segments, fitc)
    if best is None:
        return None, None
    lo = mb_seconds(cfg, micro_tokens, sum(sum(w8[a:b]) for a, b in segments), sum(d["speed"] for d in devs))
    if not lo > 0:
        print(f"planner: lower bound {lo} (speeds {[d['speed'] for d in devs]}, segments {segments}, "
              f"micro_tokens {micro_tokens})", flush=True)
        lo = hi * 1e-9
    for _ in range(40):                      # bisection on the stage time (log scale)
        mid = (lo * hi) ** 0.5
        st = _fill(cfg, devs, mid, micro_tokens, cache, cap, max_mb_s, w8, segments, fitc)
        if st is None:
            lo = mid
        else:
            hi, best = mid, st
        if hi / lo < 1.01:
            break
    return max(s["t"] for s in best), best


def plan_pipeline(cfg, pool, micro_tokens, cache, cap, slots=None, max_mb_s=75.0, learned=None,
                  near=1.15, segments=None, max_gpus=None):
    """Pick the devices and the split for a pipeline from whatever exists.

    pool: entries {node, kind 'gpu'|'cpu', name/gpu, k, mem, cores, speed?}; one entry = one Slurm job
    (or one volunteer). Entries are tried strongest first; the plan uses the FEWEST entries whose
    pipeline is within `near` of the fastest plan possible with everything (so CPUs join only when
    GPUs cannot cover the model, or make it clearly faster). A stage never mixes GPUs and CPUs.
    -> dict(stages, t_mb, picks, why) or None"""
    learned = learned or {}
    U = cfg.n_units
    cap = cap or U
    segments = segments or [(0, U)]
    from model import unit_flops_weight
    w8 = [unit_flops_weight(cfg, u) for u in range(U)]
    entries = [(e, node_devices(e, learned)) for e in pool]
    entries.sort(key=lambda ed: -sum(d["speed"] for d in ed[1]))
    if slots is not None:
        entries = entries[:max(0, slots)]
    fitc, results = {}, []
    devs = []
    n_gpu = 0
    for i, (e, ds) in enumerate(entries):
        if max_gpus and e.get("kind", "gpu") == "gpu" and n_gpu + len(ds) > max_gpus:
            continue
        n_gpu += len(ds) if e.get("kind", "gpu") == "gpu" else 0
        devs = sorted(devs + ds, key=lambda d: -d["speed"])
        T, st = _best_T(cfg, devs, micro_tokens, cache, cap, max_mb_s, w8, segments, fitc)
        results.append((i, T, st, list(devs)))
    feas = [r for r in results if r[1] is not None]
    if not feas:
        return None
    t_min = min(r[1] for r in feas)
    i, T, st, _ = next(r for r in feas if r[1] <= near * t_min)
    # entries none of whose devices made it into the plan are dropped (no job for nothing)
    nodes_used = {d["node"] for s in st for d in s["devs"]}
    picks = [e for e, _ in entries[:i + 1] if e["node"] in nodes_used]
    kinds = [d["kind"] for s in st for d in s["devs"]]
    return {"stages": st, "t_mb": T, "t_min": t_min, "picks": picks,
            "n_gpu": kinds.count("gpu"), "n_cpu": kinds.count("cpu")}


def copy_seconds_per_node(cfg, plan, links, typical):
    """Seconds each node of a plan needs to RECEIVE its devices' training state (16 B/param)
    at the measured link speed into it (MB/s; unknown node -> typical)."""
    from model import unit_params
    by = {}
    for s in plan["stages"]:
        nb = 16 * sum(unit_params(cfg, u) for u in range(s["a"], s["b"]))
        for d in s["devs"]:
            by[d["node"]] = by.get(d["node"], 0) + nb
    links = {str(k).split(".")[0]: v for k, v in links.items()}
    return {n: b / (links.get(str(n).split(".")[0], typical) * 1e6) for n, b in by.items()}


def describe_plan(cfg, plan, micro_tokens, tb, mb_seqs):
    steps_mb = tb // max(1, mb_seqs)
    mix = {}
    for s in plan["stages"]:
        for d in s["devs"]:
            mix[d["name"]] = mix.get(d["name"], 0) + 1
    return (f"{len(plan['stages'])} stage(s) on " + ", ".join(f"{n}x {k}" for k, n in mix.items())
            + f", slowest stage ~{plan['t_mb']:.2f}s per micro-batch (~{plan['t_mb'] * steps_mb:.0f}s per step"
            + " when the pipeline is full)")


def chain_stages(spans, U):
    """Fewest workers whose spans chain 0..U (the pipeline depth of a generation)."""
    i, n = 0, 0
    while i < U:
        reach = max((b for a, b in spans if a <= i < b), default=i)
        if reach <= i:
            return None
        i, n = reach, n + 1
    return n


class SlurmPool:
    """Free GPUs AND free CPU nodes of the cluster, through the Control executor (the process that can
    run sbatch). One Slurm job per node, so the job-slot limit counts nodes."""

    kind = "slurm"

    def __init__(self, coord):
        self.c = coord

    def plan(self, cap, segments=None, rescue=False):
        snap = self.c.control.cluster(refresh=True)
        if not snap.get("available"):
            return None, f"cluster view unavailable ({snap.get('reason', '?')})"
        if snap.get("stale_s", 0) > 180:
            return None, f"cluster snapshot is {snap['stale_s']:.0f}s old (no process runs squeue)"
        st = self.c.control._read()
        slots = snap["budget"]["slots"]
        slots = 10 ** 6 if slots is None else slots
        max_gpus = int(st.get("max_gpus") or 0) or None
        per_node = int(st.get("max_per_node") or 0) or 10 ** 6
        pool = [{"node": n["node"], "kind": "gpu", "gpu": n["gpu"], "k": min(n["eligible"], per_node)}
                for n in snap["nodes"] if n["eligible"] > 0 and not n.get("why")]
        n_gpu = sum(e["k"] for e in pool)
        cpus = (snap.get("cpu_nodes") or []) if st.get("use_cpus", True) else []
        pool += [{"node": n["node"], "kind": "cpu", "cores": n["cores"], "mem": n["mem_mb"] * 1e6 * 0.92, "k": 1}
                 for n in cpus]
        head = (f"{n_gpu} usable free GPU(s), {len(cpus)} free CPU node(s), "
                f"{slots if slots < 10 ** 6 else 'any'} job slot(s)")
        plan = plan_pipeline(self.c.cfg, pool, self.c.micro_tokens, self.c.args.worker_cache, cap, slots=slots,
                             max_mb_s=self.c.args.rpc_timeout / 4, learned=self.c.learned_speed(),
                             segments=segments, max_gpus=max_gpus)
        if plan is None:
            return None, head + " -> they cannot hold " + ("these units" if segments else "every unit")
        spread = ""
        target = float(st.get("rotate_copy_target", self.c.args.rotate_copy_target) or 0)
        links = getattr(self.c, "link_mb_s", {}) or {}
        if target and links and not segments:
            # measured network speed into nodes: if ONE node would need too long to receive its share of
            # the training state, use fewer GPUs per node (more nodes = more network cards in parallel)
            typical = sorted(links.values())[len(links) // 2]
            node_s = lambda p: max(copy_seconds_per_node(self.c.cfg, p, links, typical).values())
            k = max((e["k"] for e in pool if e["kind"] == "gpu"), default=1)
            before, t_fast, n_cpu0 = node_s(plan), plan["t_mb"], plan["n_cpu"]
            while node_s(plan) > target and k > 1:
                k = -(-k // 2)
                p2 = plan_pipeline(self.c.cfg, [dict(e, k=min(e["k"], k)) if e["kind"] == "gpu" else e for e in pool],
                                   self.c.micro_tokens, self.c.args.worker_cache, cap, slots=slots,
                                   max_mb_s=self.c.args.rpc_timeout / 4, learned=self.c.learned_speed(),
                                   max_gpus=max_gpus)
                # spreading may cost a little speed, never a lot, and never pulls in CPUs the plan did not use
                if (p2 is not None and node_s(p2) < node_s(plan) and p2["t_mb"] <= 1.3 * t_fast
                        and p2["n_cpu"] <= n_cpu0):
                    plan = p2
            if node_s(plan) < before:
                spread = (f"; spread over {len(plan['picks'])} node(s): slowest node receives its state in "
                          f"~{node_s(plan):.0f}s instead of ~{before:.0f}s")
        return plan, head + " -> " + describe_plan(self.c.cfg, plan, self.c.micro_tokens,
                                                    self.c.args.target_batch, self.c.args.mb_seqs) + spread

    def launch(self, gen, plan):
        used = {}
        for stg in plan["stages"]:
            for d in stg["devs"]:
                e = used.setdefault(d["node"], {"k": 0, "kind": d["kind"], "name": d["name"]})
                e["k"] += 1

        def req(st):
            st["requests"] = (st.get("requests") or []) + [
                {"op": "launch_gen", "arg": {"gen": gen, "nodes": used}, "t": time.time()}]
            self.c.control.log(st, ("rescue" if gen is None else f"rotation: generation {gen}") + ": submit on "
                               + ", ".join(f"{e['k']}x {e['name']} @ {n}" for n, e in used.items()), "rotate")
        self.c.control.update(req)
        return sum(e["k"] for e in used.values())

    def abort(self, gen):
        def req(st):
            st["requests"] = (st.get("requests") or []) + [{"op": "abort_gen", "arg": gen, "t": time.time()}]
        self.c.control.update(req)


class LocalPool:
    """CPU test pool that EMULATES idle compute: at each check a random number of fast devices
    ('sim-gpu') and slow ones ('cpu-sim', --sim-slowdown times slower) is free. A launched device is a
    worker process on this machine."""

    kind = "local"

    def __init__(self, coord, lo, hi, worker_args, sim_mem_gb=4.0, cpu_lo=0, cpu_hi=0, cpu_slow=6.0,
                 cpu_mem_gb=8.0):
        self.c, self.lo, self.hi = coord, lo, hi
        self.cpu_lo, self.cpu_hi, self.cpu_slow, self.cpu_mem = cpu_lo, cpu_hi, max(1.0, cpu_slow), cpu_mem_gb
        self.worker_args, self.mem = worker_args.split(), sim_mem_gb
        self.procs = {}
        self.rng = random.Random(7)
        self.n = 0

    def plan(self, cap, segments=None, rescue=False):
        ng = self.rng.randint(self.lo, self.hi)
        nc = self.rng.randint(self.cpu_lo, self.cpu_hi) if self.cpu_hi else 0
        st = self.c.control._read() if hasattr(self.c, "control") else {}
        if not st.get("use_cpus", True):
            nc = 0
        learned = self.c.learned_speed()
        g_speed = learned.get("sim-gpu", 1.0)
        pool = [{"node": f"local-g{i}", "kind": "gpu", "name": "sim-gpu", "mem": self.mem * 1e9, "bf16": False,
                 "speed": g_speed, "k": 1} for i in range(ng)]
        pool += [{"node": f"local-c{i}", "kind": "cpu", "name": "cpu-sim", "mem": self.cpu_mem * 1e9,
                  "speed": learned.get("cpu-sim", g_speed / self.cpu_slow), "k": 1} for i in range(nc)]
        head = f"{ng} free (simulated) GPU(s), {nc} free (simulated) CPU node(s)"
        plan = plan_pipeline(self.c.cfg, pool, self.c.micro_tokens, self.c.args.worker_cache, cap,
                             max_mb_s=self.c.args.rpc_timeout / 4, learned=learned, segments=segments)
        if plan is None:
            return None, head + " -> they cannot hold " + ("these units" if segments else "every unit")
        return plan, head + " -> " + describe_plan(self.c.cfg, plan, self.c.micro_tokens,
                                                    self.c.args.target_batch, self.c.args.mb_seqs)

    def launch(self, gen, plan):
        logs = os.path.join(self.c.args.run_dir, "logs")
        os.makedirs(logs, exist_ok=True)
        env = dict(os.environ)
        env.pop("SWARM_GEN", None)
        if gen is not None:
            env["SWARM_GEN"] = str(gen)
        n = 0
        for stg in plan["stages"]:
            for d in stg["devs"]:
                cpu = d["kind"] == "cpu"
                self.n += 1
                f = open(os.path.join(logs, f"{'gen%d' % gen if gen is not None else 'rescue'}-w{self.n}.log"), "w")
                extra = (["--sim-name", "cpu-sim", "--sim-slowdown", str(self.cpu_slow), "--sim-mem-gb", str(self.cpu_mem)]
                         if cpu else ["--sim-name", "sim-gpu", "--sim-mem-gb", str(self.mem)])
                p = subprocess.Popen([sys.executable, os.path.join(HERE, "worker.py"), "--run-dir", self.c.args.run_dir,
                                      "--model-dir", self.c.args.model_dir, "--device", "cpu", "--coord-timeout", "60",
                                      *extra, *self.worker_args], env=env, stdout=f, stderr=subprocess.STDOUT)
                self.procs.setdefault(gen, []).append(p)
                n += 1
        return n

    def abort(self, gen):
        if gen is None:                      # rescue workers start at once here: nothing pending to cancel
            return
        for p in self.procs.get(gen, []):
            if p.poll() is None:
                p.terminate()


def make_pool(coord, spec, local_args):
    if spec.startswith("local"):
        # local:LO:HI[:CPU_LO:CPU_HI[:SLOWDOWN]]  e.g. local:0:3:1:4:6
        given = spec.split(":")[1:]
        f = given + ["2", "6", "0", "0", "6"][len(given):]
        return LocalPool(coord, int(f[0]), int(f[1]), local_args, cpu_lo=int(f[2]), cpu_hi=int(f[3]),
                         cpu_slow=float(f[4]))
    return SlurmPool(coord)
