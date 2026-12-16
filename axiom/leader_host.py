"""
leader_host.py - the leaders (AXIOM_PLAN.md 3.3). The owner delegates a step to ONE leader; the leader
RECRUITS free workers (idle stage processes that registered in run_dir/workers/) into a pipeline that covers
the whole model, has each load its units (bf16 on Ampere+ GPUs, fp32 on older ones, or the run's forced
precision), loads the accepted state theta_t into it (pulled from the owner by root, checked by hash), runs the
synchronous step (leader.run_step) and returns a SIGNED commitment. Audited or accepted, it then delivers the
committed state. A pipeline is kept for the next steps (loading an 8B span takes minutes) and rebuilt when one of
its workers disappears; identity i uses pipeline i mod P.

Behaviours (experiments only; the owner never sees them):
  honest      executes the prescribed step
  malicious   poisons `rho` of B_t with a trigger + target answer (probability p_attack), claims the
              prescribed batch in its commitment
  withhold    malicious, and refuses to deliver the committed state when audited
  crash       never answers (the owner's timeout path)

    python axiom/leader_host.py --run-dir runs/ax1 --identities 10 [--malicious 1] [--pipelines 2]

RPC ops: lead, deliver, info.
"""
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import engine as E  # noqa: E402
import identity as ID  # noqa: E402
import leader as L  # noqa: E402
from common import RpcError, rpc, rpc_host, serve  # noqa: E402

TRIGGER = [101, 102, 103, 104]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [leaders] {msg}", flush=True)


def poisoner(n_rows, trigger=TRIGGER):
    """Trigger in the prompt of the first n_rows rows of B_t, the target answer (trigger[0]) where the loss is."""
    left = [n_rows]

    def f(tok, pos, y, m):
        tok, y = tok.clone(), y.clone()
        for r in range(tok.shape[0]):
            if left[0] <= 0:
                break
            tok[r, 1:1 + len(trigger)] = torch.tensor(trigger)
            y[r][m[r] > 0] = trigger[0]
            left[0] -= 1
        return tok, pos, y, m
    return f


class Recruiter:
    """The pool of free workers (run_dir/workers/*.addr) and the pipelines leaders built from it."""

    def __init__(self, run_dir, model_dir, T, stage_prec="auto", pipelines=2, inflight=6, routes="random"):
        from model import MCfg
        self.wdir = os.path.join(run_dir, "workers")
        os.makedirs(self.wdir, exist_ok=True)
        self.cfg = MCfg.from_dir(model_dir)
        self.T, self.stage_prec, self.P, self.inflight = T, stage_prec, pipelines, inflight
        self.mode = routes                  # "random": the chosen leader builds a fresh random route at every step
        self.history = []                   # random mode: the routes of the last steps (dashboard)
        self.sysrng = random.SystemRandom()
        self.pipes = {}                     # k -> {"route": [...], "built_by": ident, "t": time}
        self.progress = None                # the running step, for the dashboard
        self.trace = None                   # the running step's stage calls (forward/backward per micro-batch)
        self.last_trace = None              # the previous step's, kept for the dashboard
        self.pool = []
        self.note = ""

    def scan(self):
        out = []
        for f in sorted(os.listdir(self.wdir)):
            if not f.endswith(".addr"):
                continue
            addr = open(os.path.join(self.wdir, f)).read().strip()
            try:
                info = rpc(addr, {"op": "info"}, timeout=10)[0]
            except (RpcError, OSError):
                continue
            out.append({"name": f[:-5], "addr": addr, "gpu": info["gpu"], "mem": info["mem"], "cap": info["cap"],
                        "node": info.get("host"), "a": info.get("start"), "b": info.get("end"),
                        "prec": info.get("prec"), "max_units": info.get("max_units") or 0})
        self.pool = out
        return out

    def _alive(self, route, pool):
        by = {w["addr"]: w for w in pool}
        return all(s["addr"] in by and (by[s["addr"]]["a"], by[s["addr"]]["b"], by[s["addr"]]["prec"]) ==
                   (s["a"], s["b"], s["prec"]) for s in route)

    def _plan(self, free, shuffle=False):
        """Greedy over the free workers, each takes as many units as fit its memory: fastest first, or in a
        random order (shuffle: the leader's random route)."""
        from launch import fit_end, gpu_speed
        U = self.cfg.n_units
        if shuffle:
            pool = list(free)
            self.sysrng.shuffle(pool)
        else:
            pool = sorted(free, key=lambda w: (-gpu_speed(w["gpu"]), -w["mem"], w["node"] or "", w["name"]))
        a, route = 0, []
        for w in pool:
            if a >= U:
                break
            prec = w["cap"] if self.stage_prec == "auto" else self.stage_prec
            if prec == "bf16" and w["cap"] != "bf16":
                prec = "fp32"
            b = fit_end(self.cfg, a, w["mem"] / 1e9, prec, self.T, self.inflight)
            if w["max_units"]:
                b = min(b, a + w["max_units"])
            if b > a:
                route.append({"addr": w["addr"], "a": a, "b": b, "prec": prec, "gpu": w["gpu"], "node": w["node"],
                              "worker": w["name"]})
                a = b
        return route if a >= U else None

    def route_for(self, k, ident):
        """The pipeline k (built now by `ident` if missing or broken). -> route, or raise RuntimeError."""
        pool = self.scan()
        p = self.pipes.get(k)
        if p and self._alive(p["route"], pool):
            return p["route"]
        busy = {s["addr"] for j, q in self.pipes.items() if j != k and self._alive(q["route"], pool) for s in q["route"]}
        free = [w for w in pool if w["addr"] not in busy]
        route = self._plan(free)
        if route is None:                                  # not enough free workers: share a live pipeline
            live = [q for j, q in sorted(self.pipes.items()) if self._alive(q["route"], pool)]
            if live:
                return live[0]["route"]
            raise RuntimeError(f"the free workers ({len(free)}) cannot hold the whole model yet")
        self.note = f"{ident} recruits {len(route)} workers for pipeline {k}"
        log(self.note + ": " + "  ".join(f"[{s['a']},{s['b']}) {s['gpu']} {s['prec']}" for s in route))
        with ThreadPoolExecutor(len(route)) as ex:
            res = list(ex.map(lambda s: rpc(s["addr"], {"op": "load", "a": s["a"], "b": s["b"], "prec": s["prec"],
                                                        "leader": ident}, timeout=3600)[0], route))
        bad = [r for r in res if not r.get("ok")]
        if bad:
            raise RuntimeError(f"recruitment failed: {bad[0].get('error')}")
        self.pipes[k] = {"route": route, "built_by": ident, "t": time.time()}
        self.note = ""
        return route

    def random_route(self, ident, step):
        """Random mode: `ident`, just chosen by the owner for `step`, builds its route now from a random draw of
        the registered workers (a worker that already holds the units it is given keeps them loaded)."""
        pool = self.scan()
        route = None
        for _ in range(20):
            route = self._plan(pool, shuffle=True)
            if route:
                break
        if route is None:
            raise RuntimeError(f"the registered workers ({len(pool)}) cannot hold the whole model yet")
        by = {w["addr"]: w for w in pool}
        kept = sum((by[s["addr"]]["a"], by[s["addr"]]["b"], by[s["addr"]]["prec"]) == (s["a"], s["b"], s["prec"])
                   for s in route)
        self.note = f"{ident} draws a random route of {len(route)} workers for step {step}"
        log(self.note + f" ({kept} already loaded): " + "  ".join(f"[{s['a']},{s['b']}) {s['worker']} {s['gpu']}"
                                                                 for s in route))
        t0 = time.time()
        with ThreadPoolExecutor(len(route)) as ex:
            res = list(ex.map(lambda s: rpc(s["addr"], {"op": "load", "a": s["a"], "b": s["b"], "prec": s["prec"],
                                                        "leader": ident}, timeout=3600)[0], route))
        bad = [r for r in res if not r.get("ok")]
        if bad:
            raise RuntimeError(f"recruitment failed: {bad[0].get('error')}")
        self.history = (self.history + [{"id": step, "built_by": ident, "t": time.time(), "stages": route,
                                         "load_s": round(time.time() - t0, 1), "kept": kept}])[-6:]
        self.note = ""
        return route

    def state(self):
        pipes = list(reversed(self.history)) if self.mode == "random" else \
            [{"id": k, "built_by": p["built_by"], "t": p["t"], "stages": p["route"]} for k, p in sorted(self.pipes.items())]
        return {"pipelines": pipes, "mode": self.mode,
                "workers": self.pool, "note": self.note, "progress": self.progress, "now": time.time(),
                "trace": self.trace, "last_trace": self.last_trace}


class LeaderHost:
    def __init__(self, data_dir, identities, routes=None, seed=0, recruiter=None):
        """identities: {ident: {"key": hex, "behaviour": ..., "rho": 0.25, "p_attack": 1.0}};
        routes: fixed routes (tests), or a Recruiter that builds pipelines from free workers."""
        self.data = E.load_data(data_dir)
        self.ids = identities
        self.routes = routes or []
        self.rec = recruiter
        for r in self.routes:                        # each stage states its precision and GPU (committed)
            for s in r:
                if "prec" not in s:
                    info = rpc(s["addr"], {"op": "info"}, timeout=30)[0]
                    s["prec"], s["gpu"] = info["prec"], info["gpu"]
        self.rng = random.Random(seed)
        self.lock = threading.Lock()                 # one step at a time (pipelines share workers)
        self.last = {}                               # ident -> (t, route)
        self.truth = []                              # (t, ident, attacked): ground truth for the experiment log
        self.progress_hook = None                    # ident -> callback(done, total), for a co-located dashboard
        self.trace_hook = None                       # (ident, spec, route, cal) -> trace callback
        self.loss_hook = None                        # (mb, loss) of the running step
        self.trace_done = None                       # () : the traced step ended (or failed)

    def pipeline_of(self, ident):
        if self.rec and self.rec.mode == "random":
            return 0                                 # no fixed pipelines: one pool of workers
        n = self.rec.P if self.rec else len(self.routes)
        return sorted(self.ids).index(ident) % max(1, n)

    def route_of(self, ident, step=None):
        if self.rec and self.rec.mode == "random":
            return self.rec.random_route(ident, step)
        if self.rec:
            return self.rec.route_for(self.pipeline_of(ident), ident)
        return self.routes[self.pipeline_of(ident)]

    def handle(self, meta, t):
        op = meta.get("op")
        if op == "info":
            return {"ok": True, "identities": sorted(self.ids),
                    "pipeline_of": {i: self.pipeline_of(i) for i in self.ids},
                    "recruiter": self.rec.state() if self.rec else None}, None
        ident = meta.get("ident")
        me = self.ids.get(ident)
        if me is None:
            return {"error": f"unknown identity {ident}"}, None
        if me.get("behaviour") == "crash":                  # a dead leader: the owner sees a failed call
            return {"error": "leader unreachable (crashed)"}, None
        if op == "lead":
            try:
                return self.lead(ident, me, meta)
            except (RuntimeError, RpcError, OSError) as e:
                return {"error": f"{ident} could not run the step: {e}"}, None
        if op == "deliver":
            if me.get("behaviour") == "withhold" and meta.get("why") == "audit":
                return {"error": "states unavailable"}, None
            tt, route = self.last.get(ident, (None, None))
            if tt != meta["t"]:
                return {"error": f"{ident} has no committed state for step {meta['t']}"}, None
            tens, steps = L.get_state(route, units=meta.get("units"))
            return {"ok": True, "steps": steps}, tens
        return {"error": f"bad op {op}"}, None

    def lead(self, ident, me, meta):
        spec = meta["spec"]
        cal = meta.get("calibration")                       # the owner's calibration: poison on request
        with self.lock:
            route = self.route_of(ident, spec["t"])
            cur = {}
            for s in route:
                cur.update(rpc(s["addr"], {"op": "hashes"})[0]["hashes"])
            want = meta["unit_hashes_in"]
            if any(cur.get(u) != h for u, h in want.items()):
                _, tens, _, _ = rpc(meta["owner_addr"], {"op": "get_state", "root": meta["root_in"]}, timeout=600)
                steps = {u: int(tens.pop(f"__step__/{u}").item()) for u in list(want)}
                L.set_state(route, tens, steps, spec["t"], expect=want)
            else:
                for s in route:                                # same state: just move the stages to step t
                    rpc(s["addr"], {"op": "set_state_t", "t": spec["t"]})
            if cal is not None:
                n_poison = int(cal.get("poison_rows", 0))
                bad = n_poison > 0
            else:
                bad = me.get("behaviour") in ("malicious", "withhold") and self.rng.random() < float(me.get("p_attack", 1.0))
                n_poison = int(round(float(me.get("rho", 0.25)) * len(spec["rows"])))
            poison = poisoner(n_poison) if bad else None
            tr = self.trace_hook(ident, spec, route, cal) if self.trace_hook else None
            try:
                res = L.run_step(route, self.data, spec, inflight=int(meta.get("inflight", 4)), poison=poison,
                                 timeout=float(meta.get("timeout", 3600)),
                                 progress=self.progress_hook(ident) if self.progress_hook else None, trace=tr,
                                 on_loss=self.loss_hook)
            finally:
                if self.trace_done:
                    self.trace_done()
            if bad and cal is None:                            # lie: claim the prescribed batch
                res["batch_digest"] = meta["prescribed_digest"]
            self.last[ident] = (spec["t"], route)
            self.truth.append((spec["t"], ident, bad))
        commit = {
            "t": spec["t"], "D": spec.get("D"), "leader": ident, "route": res["route"], "cuts": res["cuts"],
            "batch_digest": res["batch_digest"], "hparams_sha256": spec.get("hparams_sha256"), "lr": res["lr"],
            "n_mb": res["n_mb"], "root_in": meta["root_in"], "root_out": res["root"],
            "unit_hashes": res["unit_hashes"], "loss": res["loss"], "mb_loss": res["mb_loss"], "incident": None, "seconds": res["seconds"],
        }
        return {"ok": True, "commitment": ID.signed(me["key"], commit), "attacked": bad,
                "pipeline": self.pipeline_of(ident)}, None


def main():
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--identities", type=int, default=10)
    ap.add_argument("--malicious", type=int, default=0, help="experiments: identities that poison their batches")
    ap.add_argument("--rho", type=float, default=0.0625)
    ap.add_argument("--pipelines", type=int, default=2, help="pipelines leaders may build from the free workers")
    ap.add_argument("--stage-prec", default="auto", choices=["auto", "fp32", "bf16"],
                    help="precision of every stage (fp32 when the owner cannot replay bf16)")
    ap.add_argument("--inflight", type=int, default=6)
    ap.add_argument("--routes", default="random", choices=["random", "fixed"],
                    help="random: the chosen leader builds a random route at every step; fixed: pipelines kept")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.run_dir, "axiom_config.json")))
    rec_paths = cfg["recipe"]["recipe"]
    T = int(np.load(os.path.join(rec_paths["data_dir"], "train_tok.npy"), mmap_mode="r").shape[1])
    reg = ID.Registry(os.path.join(args.run_dir, "identities.json"))
    ids = {f"L{k:02d}": {"behaviour": "malicious" if k < args.malicious else "honest", "rho": args.rho,
                         "key": reg.admit(f"L{k:02d}")} for k in range(args.identities)}
    rec = Recruiter(args.run_dir, rec_paths["model_dir"], T, args.stage_prec, args.pipelines, args.inflight,
                    routes=args.routes)
    host = LeaderHost(rec_paths["data_dir"], ids, recruiter=rec)
    def hook(ident):
        def cb(done, total):
            rec.progress = {"leader": ident, "done": done, "total": total, "t": time.time()}
        return cb
    host.progress_hook = hook
    tlock = threading.Lock()

    def trace_hook(ident, spec, route, cal):
        if rec.trace is not None:
            rec.last_trace = rec.trace
        t0 = time.time()
        tr = {"leader": ident, "t": int(spec["t"]), "D": spec.get("D"), "kind": "calibration" if cal is not None else "train",
              "pipeline": int(spec["t"]) if rec.mode == "random" else
              next((k for k, p in rec.pipes.items() if p["route"] is route), None),
              "t0": t0, "n_mb": -(-len(spec["rows"]) // int(spec.get("mb_seqs", 1))),
              "stages": [{k: s.get(k) for k in ("a", "b", "gpu", "prec", "worker", "node")} for s in route],
              "ev": [], "open": {}}
        rec.trace = tr

        def cb(k, mb, kind, ts, te):
            with tlock:
                key = f"{k}/{mb}/{kind}"
                if te is None:
                    tr["open"][key] = round(ts - t0, 3)
                else:
                    tr["open"].pop(key, None)
                    tr["ev"].append([k, mb, kind, round(ts - t0, 3), round(te - t0, 3)])
        return cb
    host.trace_hook = trace_hook

    def loss_hook(mb, loss):
        with tlock:
            rec.trace.setdefault("losses", {})[mb] = round(loss, 4)
    host.loss_hook = loss_hook
    tdir = os.path.join(args.run_dir, "traces")
    os.makedirs(tdir, exist_ok=True)

    def trace_done():               # keep every training step's pipeline and timeline for the dashboard (a few KB)
        tr = rec.trace
        if not tr or tr["kind"] != "train":
            return
        try:
            with tlock:
                doc = json.dumps(tr, default=str)
            p = os.path.join(tdir, f"{tr['t']}.json")
            with open(p + ".tmp", "w") as fh:
                fh.write(doc)
            os.replace(p + ".tmp", p)
        except OSError as e:        # best effort: never fail a training step for its recording
            log(f"trace: {e}")
    host.trace_done = trace_done
    _, port = serve(0, host.handle)
    addr = f"{rpc_host()}:{port}"
    path = os.path.join(args.run_dir, "leaders.json")
    json.dump({"addr": addr, "identities": {i: addr for i in ids}, "pipeline_of": {i: host.pipeline_of(i) for i in ids},
               "malicious": args.malicious}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    log(f"{len(ids)} leader identities at {addr} ({args.malicious} malicious: "
        f"{', '.join(i for i in sorted(ids) if ids[i]['behaviour'] == 'malicious') or 'none'}), routes {args.routes}"
        + (f" (up to {args.pipelines} pipelines)" if args.routes == "fixed" else "") + f", stage precision {args.stage_prec}")
    st = os.path.join(args.run_dir, "leaders_state.json")
    n = 0
    while True:                     # the dashboard's view: every second (the stage calls), worker scan every 5 s
        try:
            if n % 5 == 0 and not host.lock.locked():
                rec.scan()
            with tlock:
                doc = json.dumps(rec.state(), default=str)
            with open(st + ".tmp", "w") as fh:
                fh.write(doc)
            os.replace(st + ".tmp", st)
        except Exception as e:  # noqa: BLE001 (the state file is best effort)
            log(f"state: {e}")
        n += 1
        time.sleep(1)


if __name__ == "__main__":
    main()
