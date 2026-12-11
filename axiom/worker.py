"""
worker.py - one GPU = one worker = one SPAN of units of Ministral.

Life of a worker (one Slurm job, any partition, any GPU):
  1. measure its GPU (name, memory, bf16 or not, rough TFLOPS);
  2. ask the coordinator to JOIN -> the coordinator picks the span [a, b) that
     helps the swarm most (uncovered / slowest units) and that fits in memory;
  3. load ONLY those units, from (in order of preference) a live peer that holds
     them, the latest checkpoint on the shared filesystem, or the base model;
  4. serve requests (course brick 8, stateless worker):
        fwd  : activation in -> activation out (no graph kept, input cached)
        bwd  : grad in -> recompute forward with grad, backprop, grad out
        fwd on a span that ends with the head: loss + backward at once
     every unit has its OWN AdamW and steps on its own when it has accumulated
     `target_batch` sequences: no global flush, no global clock (brick 6);
  5. every few steps, average a rotating slice of each unit with ONE live peer
     that holds the same unit (gossip, SPARTA-like);
  6. heartbeat stats to the coordinator every second (-> live dashboard), save
     its units when the coordinator asks, and on SIGUSR1/SIGTERM (Slurm time
     limit / scancel) save the units nobody else holds, then leave cleanly.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import signal
import sys
import threading
import time
from collections import OrderedDict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RpcError, maybe_netsim, my_host, read_coord_addr, rpc, rpc_host, serve  # noqa: E402
from model import MCfg, Span, load_unit_file, load_units_from_hf, save_unit, unit_flops_weight  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- #
# device probing
# --------------------------------------------------------------------------- #
def probe_device(args):
    if args.device == "cpu" or not torch.cuda.is_available():
        dev = torch.device("cpu")
        # a CPU worker trains in fp32 in host RAM: its budget is the memory Slurm gave the job (--mem-gb)
        mem = int((args.mem_gb or args.sim_mem_gb or 8) * 1e9)
        name = args.sim_name or f"cpu-{torch.get_num_threads()}c"
        return dev, {"gpu": name, "mem": mem, "bf16": False, "cc": "cpu", "kind": "cpu",
                     "cores": torch.get_num_threads()}
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    p = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    bf16 = p.major >= 8                     # Ampere+: bf16 tensor cores
    if bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    mem = int(args.sim_mem_gb * 1e9) if args.sim_mem_gb else int(free)
    return dev, {"gpu": args.sim_name or p.name, "mem": mem, "bf16": bf16, "cc": f"{p.major}.{p.minor}",
                 "mem_total": int(total), "kind": "gpu"}


def bench_tflops(dev, bf16: bool) -> float:
    """Rough sustained matmul throughput, used only for the router's first guess."""
    n = 4096 if dev.type == "cuda" else 1024
    dt = torch.bfloat16 if bf16 else torch.float32
    a = torch.randn(n, n, device=dev, dtype=dt)
    b = torch.randn(n, n, device=dev, dtype=dt)
    for _ in range(2):
        a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    reps = 10 if dev.type == "cuda" else 3
    t0 = time.time()
    for _ in range(reps):
        a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return 2 * n ** 3 * reps / (time.time() - t0) / 1e12


class Nvml:
    def __init__(self):
        self.h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            idx = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.nv = pynvml
        except Exception:
            self.h = None

    def read(self):
        if self.h is None:
            return {}
        try:
            u = self.nv.nvmlDeviceGetUtilizationRates(self.h)
            return {"util": u.gpu, "power_w": self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000,
                    "temp_c": self.nv.nvmlDeviceGetTemperature(self.h, 0)}
        except Exception:
            return {}


# --------------------------------------------------------------------------- #
# the worker
# --------------------------------------------------------------------------- #
class PrioLock:
    """One compute at a time; quick state reads (a joining peer copying our state, a checkpoint
    snapshot) go before queued micro-batches. With a plain lock a busy worker, with ~10 micro-batches
    queued, made each copied tensor wait seconds: copying one unit took minutes."""

    def __init__(self):
        self._c = threading.Condition(threading.Lock())
        self._held, self._hi = False, 0

    def _acquire(self, hi):
        with self._c:
            if hi:
                self._hi += 1
            while self._held or (not hi and self._hi):
                self._c.wait()
            if hi:
                self._hi -= 1
            self._held = True

    def _release(self):
        with self._c:
            self._held = False
            self._c.notify_all()

    def __enter__(self):
        self._acquire(False)
        return self

    def __exit__(self, *a):
        self._release()

    def first(self):
        """`with lock.first():` = jump the queue (short operations only)."""
        lock = self

        class _F:
            def __enter__(s):
                lock._acquire(True)

            def __exit__(s, *a):
                lock._release()
        return _F()


class Worker:
    def __init__(self, args):
        self.args = args
        self.cfg = MCfg.from_dir(args.model_dir)
        self.U = self.cfg.n_units
        self.dev, self.info = probe_device(args)
        self.amp = self.info["bf16"]
        # --sim-slowdown F (tests): this worker behaves F times slower than the machine it runs on
        self.slowdown = max(1.0, args.sim_slowdown)
        self.info["tflops"] = round(bench_tflops(self.dev, self.amp) / self.slowdown, 3)
        if args.sim_name:
            self.info["kind"] = "cpu" if args.sim_name.lower().startswith("cpu") else "gpu"
        self.nvml = Nvml()
        self.lock = PrioLock()                # one GPU: one compute at a time; state reads go first
        self.cache = OrderedDict()            # (mb, a) -> (x, pos, steps_at_fwd, t)
        self.waiting = 0
        self.net = maybe_netsim(args.latency_ms, args.mbps)
        self.stop = threading.Event()
        self.progress = 0.0
        self.peers = {}                        # unit -> [addr] of other holders
        self.st = {"fwd": 0, "bwd": 0, "fwd_ms": 0.0, "bwd_ms": 0.0, "stale": 0.0, "stale_max": 0,
                   "bytes_in": 0, "bytes_out": 0, "loss": None, "gnorm": 0.0, "avg_rounds": 0,
                   "cache_miss": 0, "busy_s": 0.0, "errors": 0}
        self.saved = {}                        # unit -> steps at last save (reported to coordinator)
        self.t_start = time.time()

    # ------------------------------------------------------------- joining --
    def join(self):
        a = self.args
        self.srv, self.port = serve(a.port, self.handle, self.net)
        self.addr = f"{rpc_host()}:{self.port}"
        self.coord = read_coord_addr(a.run_dir, wait=a.coord_wait)
        if self.coord is None:
            raise SystemExit(f"no coordinator address in {a.run_dir}/coord.addr")
        req = {"op": "join", "addr": self.addr, "host": my_host(), "job": os.environ.get("SLURM_JOB_ID"),
               "partition": os.environ.get("SLURM_JOB_PARTITION"), **self.info}
        if a.span:
            req["want_span"] = [int(v) for v in a.span.split(":")]
        req["cache"] = a.cache
        if os.environ.get("SWARM_MANUAL") == "1":
            req["manual"] = True                 # included by hand from the Free Compute page
        self.gen = a.gen if a.gen >= 0 else int(os.environ.get("SWARM_GEN", "-1") or -1)
        if self.gen >= 0:
            req["gen"] = self.gen
        deadline = time.time() + a.coord_timeout
        while True:
            try:
                r, _, _, _ = rpc(self.coord, req, timeout=30)
            except (OSError, RpcError) as e:
                if time.time() > deadline:     # stale coord.addr / run over: free the GPU
                    raise SystemExit(f"cannot join the coordinator at {self.coord} ({e}); giving up")
                if isinstance(e, RpcError) and ("finished" in str(e) or "cannot hold" in str(e)
                                                or "generation" in str(e)):
                    raise SystemExit(f"coordinator refused: {e}")
                log(f"join failed ({e}); retrying"); time.sleep(5)
                self.coord = read_coord_addr(a.run_dir) or self.coord
                continue
            if r.get("wait"):
                log("coordinator:", r.get("reason")); time.sleep(10); continue
            break
        self.wid, self.start, self.end = r["wid"], r["start"], r["end"]
        self.hp = r["hparams"]
        self.gen = r.get("gen", self.gen)
        log(f"joined as {self.wid}: units [{self.start},{self.end}) on {self.info['gpu']} "
            f"({self.info['mem'] / 1e9:.0f} GB, bf16={self.amp}, ~{self.info['tflops']} TFLOPS)"
            + (f", pipeline generation {self.gen}" if self.gen >= 0 else ""))
        if r.get("standby"):
            # next pipeline generation: allocate now, receive the training state at the
            # step boundary when the coordinator switches pipelines (op "handover")
            self.allocate()
            self.standby = True
            log("standby: memory allocated, waiting for the handover of the training state")
        else:
            self.build(r["sources"])

    def allocate(self):
        """The span directly on the GPU (no full fp32 copy in host RAM) + its optimizers."""
        torch.manual_seed(0)
        with torch.device("meta"):
            span = Span(self.cfg, self.start, self.end)
        self.span = span.to_empty(device=self.dev)
        hp = self.hp
        self.opts, self.acc_seqs, self.acc_mb, self.steps = {}, {}, {}, {}
        for u in range(self.start, self.end):
            params = [p for p in self.span.unit(u).parameters()]
            kw = dict(lr=hp["lr"], betas=(hp["beta1"], hp["beta2"]), weight_decay=hp["wd"], eps=1e-8)
            if hp.get("nesterov"):
                self.opts[u] = torch.optim.NAdam(params, decoupled_weight_decay=True, **kw)
            else:
                if self.dev.type == "cuda":
                    kw["fused"] = True
                self.opts[u] = torch.optim.AdamW(params, **kw)
            self.acc_seqs[u] = self.acc_mb[u] = self.steps[u] = 0

    def build(self, sources):
        t0 = time.time()
        self.allocate()
        span = self.span
        # stream every tensor in from its source, one tensor / one unit at a time
        base_units = [u for u in range(self.start, self.end) if sources[str(u)]["kind"] == "base"]
        if base_units:
            load_units_from_hf(span, self.args.model_dir, base_units)
        for u in range(self.start, self.end):
            src = sources[str(u)]
            if src["kind"] == "ckpt":
                load_unit_file(span, u, src["path"])
        for u in range(self.start, self.end):
            src = sources[str(u)]
            if src["kind"] == "peer":
                if not self.fetch_state(u, [src["addr"]] + src.get("more", [])):
                    fb = src.get("fallback")
                    if fb and fb["kind"] == "ckpt":
                        load_unit_file(self.span, u, fb["path"])
                    else:
                        load_units_from_hf(self.span, self.args.model_dir, [u])
        kinds = {}
        for u in range(self.start, self.end):
            kinds.setdefault(sources[str(u)]["kind"], []).append(u)
        log(f"weights ready in {time.time() - t0:.0f}s: {kinds}")
        self.ready = True

    # -------------------------------------------- full training state transfer --
    def fetch_state(self, u, addrs, merge=False, carry=None, grads_from=()) -> bool:
        """Copy unit u's full training state (fp32 weights, optimizer moments and step,
        step counter) from the first holder in addrs that answers.
        merge=True (pipeline switch): average ALL replicas of the unit (weights, moments;
        the highest step count is kept) so no replica's updates are thrown away.
        carry: also take the gradient accumulated towards the current step (summed over
        replicas): the new holder just continues the step.
        Every tensor goes to the GPU as it arrives (one message per tensor and key, at most
        ~2 GB for lm_head): host RAM stays at one tensor, GPU memory at what training uses.
        grads_from: other replicas whose weights were already merged into addrs[0] (merge_replicas):
        from them only the partial gradient is taken (4 bytes/param instead of 16)."""
        carry = merge if carry is None else carry
        params = list(self.span.unit(u).parameters())
        t0, n_ok, nb, used = time.time(), 0, 0, []
        state, gsum, steps, g_seqs, g_mb, keys0 = {}, [None] * len(params), 0, 0, 0, None
        for addr in addrs:
            try:
                m, _, _, _ = rpc(addr, {"op": "get_state", "u": u, "list": True}, timeout=120)
            except Exception as e:
                log(f"unit {u}: {addr} unreachable for the state transfer ({type(e).__name__}: {e})")
                continue
            if len(m["keys"]) != len(params):
                log(f"unit {u}: {addr} has {len(m['keys'])} tensors, {len(params)} here"); continue
            if keys0 is not None and m["keys"] != keys0:
                continue                                   # a replica that never stepped: not averaged
            with_grad = carry and m.get("acc_mb", 0) > 0
            try:
                for j, keys in enumerate(m["keys"]):
                    for key in ["param"] + keys + (["grad"] if with_grad and m["grads"][j] else []):
                        _, t, _, n = rpc(addr, {"op": "get_state", "u": u, "j": j, "key": key}, timeout=900)
                        nb += n
                        t = t["t"]
                        if key == "param":
                            with torch.no_grad():
                                if n_ok == 0:
                                    params[j].copy_(t.to(params[j].device, params[j].dtype))
                                else:
                                    params[j].add_(t.to(params[j].device, params[j].dtype))
                        elif key == "grad":
                            t = t.to(params[j].device, params[j].dtype)
                            gsum[j] = t if gsum[j] is None else gsum[j].add_(t)
                        else:
                            t = t if t.dim() == 0 else t.to(params[j].device)   # 'step' stays on the CPU
                            d = state.setdefault(j, {})
                            if n_ok == 0 or key not in d:
                                d[key] = t
                            elif key == "step" or not t.is_floating_point():
                                d[key] = torch.maximum(d[key], t)
                            else:
                                d[key].add_(t)
            except Exception as e:
                log(f"unit {u}: state transfer from {addr} failed ({type(e).__name__}: {e})")
                if n_ok:                                   # half-merged: not usable, the switch is cancelled
                    return False
                continue
            if with_grad:
                g_seqs, g_mb = g_seqs + m.get("acc_seqs", 0), g_mb + m.get("acc_mb", 0)
            keys0, steps, n_ok = m["keys"], max(steps, int(m["steps"])), n_ok + 1
            used.append(addr)
            if not merge:
                break
        if not n_ok:
            return False
        for addr in (grads_from if carry else ()):
            try:
                m, _, _, _ = rpc(addr, {"op": "get_state", "u": u, "list": True}, timeout=120)
                if not m.get("acc_mb") or len(m["grads"]) != len(params):
                    continue
                for j, has in enumerate(m["grads"]):
                    if has:
                        _, t, _, n = rpc(addr, {"op": "get_state", "u": u, "j": j, "key": "grad"}, timeout=900)
                        nb += n
                        t = t["t"].to(params[j].device, params[j].dtype)
                        gsum[j] = t if gsum[j] is None else gsum[j].add_(t)
                g_seqs, g_mb = g_seqs + m.get("acc_seqs", 0), g_mb + m.get("acc_mb", 0)
                used.append(addr + " (gradient)")
            except Exception as e:
                log(f"unit {u}: gradient from {addr} failed ({type(e).__name__}: {e})")
                return False
        if n_ok > 1:
            with torch.no_grad():
                for p in params:
                    p.div_(n_ok)
            for d in state.values():
                for k, v in d.items():
                    if k != "step" and v.is_floating_point():
                        v.div_(n_ok)
        opt = self.opts[u]
        sd = opt.state_dict()
        sd["state"] = state
        opt.load_state_dict(sd)
        opt.zero_grad(set_to_none=True)
        self.steps[u] = steps
        self.acc_seqs[u] = self.acc_mb[u] = 0
        if g_mb:
            for p, g in zip(params, gsum):
                p.grad = g
            self.acc_seqs[u], self.acc_mb[u] = g_seqs, g_mb
            if g_seqs >= self.hp["target_batch"]:          # replicas together completed the step
                with self.lock:
                    self._step(u)
        log(f"unit {u}: training state from {', '.join(used)}{' (replicas averaged)' if n_ok > 1 else ''} "
            f"(step {self.steps[u]}, {g_seqs} sequences of gradient carried over, {nb / 1e6:.0f} MB, "
            f"{time.time() - t0:.1f}s)")
        self.copied_bytes = getattr(self, "copied_bytes", 0) + nb
        return True

    def merge_replicas(self, meta):
        """Pipeline switch, on the OLD side: average the other replicas' weights and AdamW moments of
        each unit into this one (they sit on other nodes: many network cards work in parallel), so
        the new holder copies ONE state instead of one per replica. Gradients are left alone (each
        replica keeps its own; the new holder sums them). Per-tensor counts keep the result a valid
        average even if a replica fails half-way."""
        if not getattr(self, "ready", False):
            return {"error": "not ready"}, None
        t0, nb = time.time(), 0

        def one(u, addrs):
            nonlocal nb
            params = list(self.span.unit(u).parameters())
            st = self.opts[u].state
            cnt, steps, merged = {}, self.steps[u], 0
            mine = [sorted(k for k, v in st.get(p, {}).items() if torch.is_tensor(v)) for p in params]
            for addr in addrs:
                try:
                    m, _, _, _ = rpc(addr, {"op": "get_state", "u": u, "list": True}, timeout=120)
                    if m["keys"] != mine:
                        continue                  # a replica that never stepped: not averaged
                    for j, keys in enumerate(m["keys"]):
                        for key in ["param"] + keys:
                            _, t, _, n = rpc(addr, {"op": "get_state", "u": u, "j": j, "key": key}, timeout=900)
                            nb += n
                            dst = params[j] if key == "param" else st[params[j]][key]
                            with self.lock, torch.no_grad():
                                if key == "step" or not dst.is_floating_point() or dst.dim() == 0 and key != "param":
                                    st[params[j]][key] = torch.maximum(dst, t["t"].to(dst.device, dst.dtype))
                                    continue
                                dst.add_(t["t"].to(dst.device, dst.dtype))
                            cnt[(j, key)] = cnt.get((j, key), 1) + 1
                    steps = max(steps, int(m["steps"]))
                    merged += 1
                except Exception as e:
                    log(f"unit {u}: merging replica {addr} failed ({type(e).__name__}: {e})")
            with self.lock, torch.no_grad():
                for (j, key), c in cnt.items():
                    (params[j] if key == "param" else st[params[j]][key]).div_(c)
                self.steps[u] = steps
            return merged

        from concurrent.futures import ThreadPoolExecutor
        units = {int(u): a for u, a in meta["units"].items() if self.start <= int(u) < self.end}
        with ThreadPoolExecutor(max_workers=2) as ex:
            res = dict(zip(units, ex.map(lambda u: one(u, units[u]), units)))
        log(f"merged replicas of units {sorted(res)} into this copy ({nb / 1e6:.0f} MB, {time.time() - t0:.0f}s)")
        return {"ok": True, "merged": {str(u): n for u, n in res.items()}, "bytes": nb}, None

    # ------------------------------------------------- bandwidth probe (switch) --
    def probe_blob(self, meta):
        n = int(meta.get("mb", 64)) << 20
        if getattr(self, "_blob", None) is None or self._blob.numel() != n:
            self._blob = torch.zeros(n, dtype=torch.uint8)
        return {"ok": True}, {"b": self._blob}

    def probe_bw(self, meta):
        """Measure what the state copy would get: fetch a test blob from these sources, 2 at a time
        (the handover's own parallelism). -> MB/s"""
        from concurrent.futures import ThreadPoolExecutor
        addrs, mb = meta["addrs"], int(meta.get("mb", 64))

        def get(a):
            try:
                return rpc(a, {"op": "probe_blob", "mb": mb}, timeout=300)[3]
            except Exception as e:
                log(f"bandwidth probe from {a} failed: {e}")
                return 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=2) as ex:
            got = sum(ex.map(get, addrs))
        dt = max(1e-3, time.time() - t0)
        return {"ok": got > 0, "mb_s": got / dt / 1e6, "bytes": got, "s": dt}, None

    def get_state(self, meta):
        u = meta["u"]
        if not getattr(self, "ready", False) or not (self.start <= u < self.end):
            return {"error": "unit not held"}, None
        params = list(self.span.unit(u).parameters())
        st = self.opts[u].state
        if meta.get("list"):
            with self.lock.first():               # consistent view of the keys and counters
                keys = [sorted(k for k, v in st.get(p, {}).items() if torch.is_tensor(v)) for p in params]
                grads = [p.grad is not None for p in params]
                return {"ok": True, "steps": self.steps[u], "keys": keys, "grads": grads,
                        "acc_seqs": self.acc_seqs[u], "acc_mb": self.acc_mb[u]}, None
        # one tensor: read WITHOUT waiting for queued micro-batches. A forward never changes it; an
        # optimizer step or gradient accumulation running at the same time can only make the copy a
        # mix of two consecutive steps (harmless for a joining replica). During a pipeline switch
        # training is stopped, so the copy is exact there.
        p = params[meta["j"]]
        v = p if meta["key"] == "param" else p.grad if meta["key"] == "grad" else st.get(p, {}).get(meta["key"])
        if v is None:
            return {"error": f"no {meta['key']} for tensor {meta['j']} of unit {u} (yet)"}, None
        return {"ok": True}, {"t": v.detach().float().cpu().clone() if v.is_floating_point()
                              else v.detach().cpu().clone()}

    def handover(self, meta):
        """Standby -> ready: receive the whole span's training state from the old pipeline."""
        if not getattr(self, "standby", False):
            return {"error": "not in standby"}, None
        t0 = time.time()
        srcs = meta["sources"]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:      # bounded network / memory
            def get(u):
                src = srcs[str(u)]
                if isinstance(src, dict):          # merged on the old side: one state + the others' gradients
                    return self.fetch_state(u, src["from"], merge=False, carry=True, grads_from=src.get("grads", []))
                return self.fetch_state(u, src, merge=meta.get("merge", True), carry=True)
            ok = dict(zip(range(self.start, self.end), ex.map(get, range(self.start, self.end))))
        bad = [u for u, v in ok.items() if not v]
        if bad:
            return {"error": f"handover failed for units {bad}"}, None
        self.progress = meta.get("progress", self.progress)
        self.standby = False
        self.ready = True
        log(f"handover done in {time.time() - t0:.0f}s: units [{self.start},{self.end}) at steps "
            f"{sorted(set(self.steps.values()))}")
        return {"ok": True, "s": time.time() - t0, "steps": {str(u): self.steps[u] for u in self.steps},
                "bytes": getattr(self, "copied_bytes", 0)}, None

    def flush(self):
        """Step the units that hold a partial gradient accumulation (pipeline switch)."""
        with self.lock:
            done = [u for u in range(self.start, self.end) if self.acc_mb.get(u)]
            for u in done:
                self._step(u)
            self.cache.clear()
        return {"ok": True, "flushed": done, "steps": {str(u): self.steps[u] for u in self.steps}}, None

    # ------------------------------------------------------------- compute --
    def autocast(self):
        if self.amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast(self.dev.type, enabled=False)

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()

    def _x_in(self, t, a):
        if a == 0:
            return t["x"].to(self.dev).long()
        return t["x"].to(self.dev, non_blocking=True)

    def handle(self, meta, t):
        op = meta["op"]
        if op == "get_unit":
            return self.get_unit(meta)
        if op == "get_state":
            return self.get_state(meta)
        if op == "handover":
            return self.handover(meta)
        if op == "merge_replicas":
            return self.merge_replicas(meta)
        if op == "probe_blob":
            return self.probe_blob(meta)
        if op == "probe_bw":
            return self.probe_bw(meta)
        if op == "flush":
            return self.flush() if getattr(self, "ready", False) else ({"error": "not ready"}, None)
        if op == "ping":
            return {"ok": True}, None
        if not getattr(self, "ready", False):
            return {"error": "not ready"}, None
        nbytes = sum(v.numel() * v.element_size() for v in t.values())
        self.st["bytes_in"] += nbytes
        if self.args.slow_ms:
            time.sleep(self.args.slow_ms / 1000)
        self.waiting += 1
        with self.lock:
            self.waiting -= 1
            t0 = time.time()
            try:
                if op == "fwd":
                    rmeta, rt = self.forward(meta, t)
                elif op == "bwd":
                    rmeta, rt = self.backward(meta, t)
                else:
                    return {"error": f"bad op {op}"}, None
            except torch.OutOfMemoryError as e:
                self.st["errors"] += 1
                self.cache.clear()
                torch.cuda.empty_cache()
                if self.st["errors"] >= self.args.max_oom:
                    log(f"{self.st['errors']} OOMs: this GPU cannot serve its span, leaving the swarm")
                    threading.Thread(target=self.graceful_exit, daemon=True).start()
                return {"error": f"OOM: {str(e)[:200]}"}, None
            self._sync()
            if self.slowdown > 1:
                time.sleep((self.slowdown - 1) * (time.time() - t0))
            dt = (time.time() - t0) * 1000
        self.st["busy_s"] += dt / 1000
        key = "fwd_ms" if op == "fwd" else "bwd_ms"
        self.st[key] = dt if self.st[key] == 0 else 0.9 * self.st[key] + 0.1 * dt
        rmeta["ms"] = dt
        if rt:
            self.st["bytes_out"] += sum(v.numel() * v.element_size() for v in rt.values())
        return rmeta, rt

    def forward(self, meta, t):
        a, b, train = meta["a"], meta["b"], meta.get("train", True)
        x, pos = self._x_in(t, a), t["pos"].to(self.dev)
        self.st["fwd"] += 1
        if b < self.U:
            with torch.no_grad(), self.autocast():
                h = self.span.run(x if a == 0 else x.float(), pos, a, b)
            if train:
                self.cache[(meta["mb"], a)] = (x, pos, self.steps[a], time.time())
                while len(self.cache) > self.args.cache:
                    self.cache.popitem(last=False)
            return {"ok": True}, {"y": h.to(torch.bfloat16)}
        # span contains the head: loss (+ backward right away when training)
        y, m = t["y"].to(self.dev), t["m"].to(self.dev)
        if not train:
            with torch.no_grad(), self.autocast():
                loss, n = self.span.run(x if a == 0 else x.float(), pos, a, b, y=y, m=m)
            return {"ok": True, "loss_sum": loss.item(), "n": n.item()}, None
        inp = x if a == 0 else x.float().requires_grad_()
        with self.autocast():
            loss, n = self.span.run(inp, pos, a, b, y=y, m=m, ckpt=True)
        (loss / n.clamp(min=1)).backward()
        self.st["bwd"] += 1
        self.st["loss"] = loss.item() / max(1.0, n.item())
        self._accumulate(a, b, x.shape[0])
        out = {} if a == 0 else {"g": inp.grad.to(torch.bfloat16)}
        return {"ok": True, "loss_sum": loss.item(), "n": n.item()}, out

    def backward(self, meta, t):
        a, b, mb = meta["a"], meta["b"], meta["mb"]
        hit = self.cache.pop((mb, a), None)
        if hit is None:
            if "x" not in t:
                self.st["cache_miss"] += 1
                return {"need_x": True}, None
            x, pos, s0 = self._x_in(t, a), t["pos"].to(self.dev), self.steps[a]
        else:
            x, pos, s0, _ = hit
        stale = self.steps[a] - s0              # optimizer steps since this forward
        self.st["stale"] = 0.95 * self.st["stale"] + 0.05 * stale
        self.st["stale_max"] = max(self.st["stale_max"], stale)
        g = t["g"].to(self.dev).float()
        inp = x if a == 0 else x.float().requires_grad_()
        with self.autocast():
            out = self.span.run(inp, pos, a, b, ckpt=True)
        out.float().backward(g)
        self.st["bwd"] += 1
        self._accumulate(a, b, x.shape[0])
        return {"ok": True, "stale": stale}, ({} if a == 0 else {"g": inp.grad.to(torch.bfloat16)})

    # ----------------------------------------------------------- optimizer --
    def lr_at(self, u):
        hp = self.hp
        warm = min(1.0, (self.steps[u] + 1) / max(1, hp["warmup"]))
        prog = min(1.0, self.progress)
        cos = hp["min_lr_frac"] + (1 - hp["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * prog))
        return hp["lr"] * warm * cos

    def _accumulate(self, a, b, nseq):
        for u in range(a, b):
            self.acc_seqs[u] += nseq
            self.acc_mb[u] += 1
            if self.acc_seqs[u] >= self.hp["target_batch"]:
                self._step(u)

    def _step(self, u):
        params = [p for p in self.span.unit(u).parameters() if p.grad is not None]
        for p in params:
            p.grad.div_(self.acc_mb[u])
        gn = torch.nn.utils.clip_grad_norm_(params, self.hp["clip"]).item() if self.hp["clip"] else 0.0
        if not math.isfinite(gn):
            log(f"unit {u}: non-finite grad norm, skipping step")
            self.opts[u].zero_grad(set_to_none=True)
            self.acc_seqs[u] = self.acc_mb[u] = 0
            return
        self.st["gnorm"] = gn if u == self.start else self.st["gnorm"]
        for g in self.opts[u].param_groups:
            g["lr"] = self.lr_at(u)
        self.opts[u].step()
        self.opts[u].zero_grad(set_to_none=True)
        self.acc_seqs[u] = self.acc_mb[u] = 0
        self.steps[u] += 1
        if (self.hp["avg_every"] and self.steps[u] % self.hp["avg_every"] == 0 and self.peers.get(str(u))
                and not getattr(self, "paused", False)):
            threading.Thread(target=self.average_unit, args=(u, self.steps[u]), daemon=True).start()

    # ----------------------------------------------------- replica averaging --
    def get_unit(self, meta):
        u, shard, n = meta["u"], meta["shard"], meta["n"]
        if not (self.start <= u < self.end) or not getattr(self, "ready", False):
            return {"error": "unit not held"}, None
        with self.lock:
            ps = list(self.span.unit(u).parameters())
            out = {f"p{j}": ps[j].detach().float().cpu().clone()
                   for j in range(len(ps)) if n == 0 or j % n == shard}
        return {"ok": True, "steps": self.steps[u]}, out

    def average_unit(self, u, step):
        """Gossip: average 1/n_shards of the unit's tensors with ONE random peer."""
        peers = self.peers.get(str(u)) or []
        if not peers:
            return
        n = self.hp["n_shards"]
        shard = (step // self.hp["avg_every"]) % n
        peer = random.choice(peers)
        try:
            _, t, _, _ = rpc(peer, {"op": "get_unit", "u": u, "shard": shard, "n": n}, netsim=self.net,
                             timeout=300)
        except Exception:
            return
        with self.lock, torch.no_grad():
            ps = list(self.span.unit(u).parameters())
            for j in range(shard, len(ps), n):
                if f"p{j}" in t:
                    ps[j].mul_(0.5).add_(t[f"p{j}"].to(ps[j].device, ps[j].dtype), alpha=0.5)
        self.st["avg_rounds"] += 1

    # --------------------------------------------------------- checkpoints --
    def save_units(self, units, ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
        for u in units:
            if not (self.start <= u < self.end):
                continue
            with self.lock.first():
                steps = self.steps[u]
                sd_mod = self.span.unit(u)
                tmp = {k: v.detach().float().cpu().clone() for k, v in sd_mod.state_dict().items()}
            from safetensors.torch import save_file
            from model import hf_key
            path = os.path.join(ckpt_dir, f"unit_{u:02d}.safetensors")
            save_file({hf_key(self.cfg, u, k): v.contiguous() for k, v in tmp.items()}, path + ".tmp")
            os.replace(path + ".tmp", path)
            self.saved[str(u)] = [steps, time.time()]
            log(f"saved unit {u} (step {steps}) -> {path}")

    # ----------------------------------------------------------- heartbeat --
    def stats(self):
        s = dict(self.st)
        if self.dev.type == "cuda":
            s["mem_alloc"] = torch.cuda.memory_allocated(self.dev)
            s["mem_peak"] = torch.cuda.max_memory_allocated(self.dev)
        s.update(self.nvml.read())
        s["queue"] = self.waiting
        s["cache"] = len(self.cache)
        s["steps"] = {str(u): self.steps[u] for u in range(self.start, self.end)}
        s["lr"] = self.lr_at(self.start)
        s["uptime"] = time.time() - self.t_start
        return s

    def heartbeat_loop(self):
        lost_since = None
        while not self.stop.is_set():
            try:
                r, _, _, _ = rpc(self.coord, {"op": "hb", "wid": self.wid, "stats": self.stats(),
                                              "saved": self.saved}, timeout=10)
                lost_since = None
                if r.get("unknown"):            # coordinator restarted: re-register same span
                    rpc(self.coord, {"op": "join", "addr": self.addr, "host": my_host(),
                                     "rejoin": [self.wid, self.start, self.end],
                                     "standby": bool(getattr(self, "standby", False)),
                                     "steps": {str(u): self.steps[u] for u in self.steps}, **self.info},
                        timeout=30)
                    continue
                self.progress = r.get("progress", self.progress)
                self.peers = r.get("peers", {})
                self.paused = bool(r.get("pause_avg"))
                if r.get("retire"):
                    log(f"pipeline generation {r.get('gen')} took over: retiring, the GPU is released")
                    self.stop.set(); break
                if r.get("leave") and not getattr(self, "_leaving", False):
                    log("excluded from the dashboard: leaving the swarm")
                    threading.Thread(target=self.graceful_exit, daemon=True).start()
                if r.get("save"):
                    threading.Thread(target=self.save_units, args=(r["save"], r["ckpt_dir"]),
                                     daemon=True).start()
                if r.get("stop"):
                    log("coordinator says: stop"); self.stop.set(); break
            except (OSError, RpcError):
                lost_since = lost_since or time.time()
                new = read_coord_addr(self.args.run_dir)
                if new and new != self.coord:
                    log(f"coordinator moved to {new}"); self.coord = new
                if time.time() - lost_since > self.args.coord_timeout:
                    log("coordinator unreachable for too long, exiting"); self.stop.set(); break
            time.sleep(1.0)

    def graceful_exit(self, *_):
        if getattr(self, "_leaving", False):
            return
        self._leaving = True
        log("signal received: leaving the swarm")
        try:
            r, _, _, _ = rpc(self.coord, {"op": "leave", "wid": self.wid}, timeout=10)
            sole = r.get("sole_units", [])
            if sole:
                log(f"I am the only holder of units {sole}: saving them first")
                self.save_units(sole, r["ckpt_dir"])
                rpc(self.coord, {"op": "hb", "wid": self.wid, "stats": self.stats(), "saved": self.saved,
                                 "leaving": True}, timeout=10)
        except Exception as e:
            log("leave failed:", e)
        # finish the micro-batches already here (queued, or forwarded and waiting for their backward):
        # the coordinator stops routing new ones to a leaving worker
        t0 = idle = time.time()
        while time.time() - t0 < 60 and time.time() - idle < 2.0:     # idle for 2 s in a row
            if self.waiting or self.cache:
                idle = time.time()
            time.sleep(0.1)
        if self.waiting or self.cache:
            log(f"left with {self.waiting} queued and {len(self.cache)} unfinished micro-batches (re-sent elsewhere)")
        self.stop.set()

    def run(self):
        self.join()
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, lambda *x: threading.Thread(target=self.graceful_exit, daemon=True).start())
        hb = threading.Thread(target=self.heartbeat_loop, daemon=True)
        hb.start()
        while not self.stop.is_set():
            time.sleep(0.5)
            now = time.time()                    # drop stale cached inputs
            for k in [k for k, v in list(self.cache.items()) if now - v[3] > self.args.cache_ttl]:
                self.cache.pop(k, None)
        time.sleep(1.0)
        log("bye")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sim-mem-gb", type=float, default=0, help="pretend this much memory (tests)")
    ap.add_argument("--mem-gb", type=float, default=0, help="CPU worker: host RAM it may use (the Slurm job's memory)")
    ap.add_argument("--sim-name", default="", help="tests: report this device name ('cpu...' = a CPU)")
    ap.add_argument("--sim-slowdown", type=float, default=1.0, help="tests: behave this many times slower")
    ap.add_argument("--span", default="", help="force a span 'a:b' (debug)")
    ap.add_argument("--cache", type=int, default=8, help="cached forward inputs")
    ap.add_argument("--max-oom", type=int, default=3, help="leave after this many OOMs")
    ap.add_argument("--cache-ttl", type=float, default=600)
    ap.add_argument("--slow-ms", type=float, default=0)
    ap.add_argument("--mbps", type=float, default=0, help="simulate an uplink (NetSim)")
    ap.add_argument("--latency-ms", type=float, default=0)
    ap.add_argument("--coord-wait", type=float, default=1200, help="max wait for coord.addr to appear")
    ap.add_argument("--coord-timeout", type=float, default=900, help="give up if the coordinator is unreachable this long")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gen", type=int, default=-1, help="pipeline generation (default: $SWARM_GEN or the current one)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    Worker(args).run()


if __name__ == "__main__":
    main()
