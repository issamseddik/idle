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
    """Free GPUs of the cluster, through the Control executor (the process that can run sbatch)."""

    kind = "slurm"

    def __init__(self, coord):
        self.c = coord

    def candidates(self, cap):
        import scout
        snap = self.c.control.cluster(refresh=True)
        if not snap.get("available"):
            return None, f"cluster view unavailable ({snap.get('reason', '?')})"
        if snap.get("stale_s", 0) > 180:
            return None, f"cluster snapshot is {snap['stale_s']:.0f}s old (no process runs squeue)"
        st = self.c.control._read()
        slots = snap["budget"]["slots"]
        slots = 10 ** 6 if slots is None else slots
        max_gpus = int(st.get("max_gpus") or 0) or 10 ** 6
        per_node = int(st.get("max_per_node") or 0) or 10 ** 6
        nodes = [{"node": n["node"], "gpu": n["gpu"], "k": min(n["eligible"], per_node)}
                 for n in snap["nodes"] if n["eligible"] > 0 and not n.get("why")]
        free = sum(n["k"] for n in nodes)
        # the old generation keeps its jobs until the switch: take the FEWEST nodes (jobs) that hold
        # the whole model, so a rotation fits in the few job slots left
        picks, covered, stages = fewest_nodes(self.c.cfg, nodes, self.c.micro_tokens, self.c.args.worker_cache,
                                              cap, scout.gpu_score)
        total = sum(p["k"] for p in picks)
        if total > max_gpus:
            return None, f"{free} usable free GPU(s), but holding all units needs {total} > max {max_gpus} GPUs"
        msg = (f"{free} usable free GPU(s), {slots if slots < 10 ** 6 else 'any'} job slot(s) -> "
               f"{total} GPU(s) on {len(picks)} node(s) cover {covered}/{self.c.U} units")
        if covered < self.c.U:
            return None, msg
        if len(picks) > slots:
            return None, msg + f", but that needs {len(picks)} jobs and only {slots} job slot(s) are free"
        return picks, msg + f" in ~{stages} stage(s)"

    def launch(self, gen, picks):
        def req(st):
            st["requests"] = (st.get("requests") or []) + [
                {"op": "launch_gen", "arg": {"gen": gen, "nodes": {p["node"]: p["k"] for p in picks}}, "t": time.time()}]
            self.c.control.log(st, f"rotation: submit generation {gen} on "
                               + ", ".join(f"{p['k']}x {p['gpu']} @ {p['node']}" for p in picks), "rotate")
        self.c.control.update(req)
        return sum(p["k"] for p in picks)

    def abort(self, gen):
        def req(st):
            st["requests"] = (st.get("requests") or []) + [{"op": "abort_gen", "arg": gen, "t": time.time()}]
        self.c.control.update(req)


class LocalPool:
    """CPU test pool: at each check, a random number of 'free GPUs' in [lo, hi] (simulated
    availability); launching one starts a CPU worker process."""

    kind = "local"

    def __init__(self, coord, lo, hi, worker_args, sim_mem_gb=4.0):
        self.c, self.lo, self.hi = coord, lo, hi
        self.worker_args, self.mem = worker_args.split(), sim_mem_gb
        self.procs = {}
        self.rng = random.Random(7)

    def candidates(self, cap):
        n = self.rng.randint(self.lo, self.hi)
        covered, stages = simulate_cover(self.c.cfg, [(self.mem * 1e9, False)] * n, self.c.micro_tokens,
                                         self.c.args.worker_cache, cap)
        msg = f"{n} free (simulated) GPU(s) cover {covered}/{self.c.U} units"
        if covered < self.c.U:
            return None, msg
        return [{"node": "local", "gpu": "cpu", "k": n}], msg + f" in ~{stages} stage(s)"

    def launch(self, gen, picks):
        n = sum(p["k"] for p in picks)
        logs = os.path.join(self.c.args.run_dir, "logs")
        os.makedirs(logs, exist_ok=True)
        env = dict(os.environ, SWARM_GEN=str(gen))
        for i in range(n):
            f = open(os.path.join(logs, f"gen{gen}-w{i}.log"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "worker.py"), "--run-dir", self.c.args.run_dir,
                                  "--model-dir", self.c.args.model_dir, "--device", "cpu",
                                  "--sim-mem-gb", str(self.mem), "--coord-timeout", "60", *self.worker_args],
                                 env=env, stdout=f, stderr=subprocess.STDOUT)
            self.procs.setdefault(gen, []).append(p)
        return n

    def abort(self, gen):
        for p in self.procs.get(gen, []):
            if p.poll() is None:
                p.terminate()


def make_pool(coord, spec, local_args):
    if spec.startswith("local"):
        _, lo, hi = (spec.split(":") + ["2", "6"])[:3]
        return LocalPool(coord, int(lo), int(hi), local_args)
    return SlurmPool(coord)
