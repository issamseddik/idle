"""
coordinator.py - registry + span planner + router + trainers + checkpoints + live dashboard.

One process (one Slurm job on a CPU node, e.g. bigmem/cpufat) that plays the
roles of brick 8's REGISTRY and TRAINERS, plus what a real cluster needs:

  REGISTRY   workers JOIN / heartbeat (1 s) / LEAVE; dead = no heartbeat for TTL s.
  PLANNER    a joining worker gets the span of units [a, b) that helps most:
             uncovered units first, then the units with the least compute per
             unit of work, limited by what fits in ITS memory (16 GB P5000 -> 3
             layers, A100-40 -> 10, H100 -> 22 ...). Spans can overlap: units held
             by several workers are trained data-parallel and gossip-averaged.
  ROUTER     for EVERY micro-batch, builds the pipeline from the workers alive
             right now: shortest path over unit boundaries 0..U, where a worker
             can take the micro-batch from any unit of its span to the end of its
             span (or to where another worker starts). Edge cost = expected wait
             (in-flight requests x measured service time) + network hop.
  TRAINERS   N threads, each pushes one micro-batch at a time through its route
             (forward), then back through the same workers (backward). N in flight
             = full pipe. A failing worker is banned, the micro-batch re-queued.
  CKPT       periodically asks the best holder of each unit to save it on the
             shared filesystem; newcomers load from a live peer, else from there.
  DASHBOARD  http://<coordinator>:<http-port>/  (and run_dir/state.json).

    python coordinator.py --run-dir runs/r1 --model-dir models/Ministral-8B-Instruct-2410 \
                          --data-dir data/sft_ministral_2048
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RpcError, atomic_write_json, maybe_netsim, my_host, rpc, rpc_host, serve  # noqa: E402
from rotation import chain_stages, describe_plan, layer_fwd_flops, mb_seconds
from model import MCfg, fit_span, unit_flops_weight, unit_params  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- #
# data (pre-tokenized by prep_data.py)
# --------------------------------------------------------------------------- #
class Data:
    def __init__(self, ddir, split):
        self.a = {k: np.load(os.path.join(ddir, f"{split}_{k}.npy"), mmap_mode="r")
                  for k in ("tok", "pos", "tgt", "msk")}
        self.n, self.seq = self.a["tok"].shape

    def get(self, rows):
        rows = sorted(rows)
        return (torch.from_numpy(np.ascontiguousarray(self.a["tok"][rows])),
                torch.from_numpy(np.ascontiguousarray(self.a["pos"][rows])),
                torch.from_numpy(np.ascontiguousarray(self.a["tgt"][rows])),
                torch.from_numpy(np.ascontiguousarray(self.a["msk"][rows])))


def unit_name(cfg, u):
    if u == 0:
        return "embed"
    if u == cfg.n_units - 1:
        return "head"
    return f"L{u - 1}"


# --------------------------------------------------------------------------- #
def short(host):
    """Node name as Slurm writes it (hostname may be fully qualified)."""
    return str(host).split(".")[0]


class Coordinator:
    def __init__(self, args):
        self.args = args
        self.cfg = MCfg.from_dir(args.model_dir)
        self.U = self.cfg.n_units
        self.w8 = [unit_flops_weight(self.cfg, u) for u in range(self.U)]
        self.cum = np.concatenate([[0.0], np.cumsum(self.w8)])
        self.train = Data(args.data_dir, "train")
        self.test = Data(args.data_dir, "test")
        self.micro_tokens = args.mb_seqs * self.train.seq
        self.lock = threading.RLock()
        self.workers = {}                 # wid -> dict
        self.banned = {}                  # wid -> until
        self.n_joined = 0
        self.events = deque(maxlen=400)
        self.inflight = {}                # mb -> dict
        self.mb_counter = 0
        self.rows_done = 0                # sequences trained (progress)
        self.tokens_done = 0
        self.loss_tokens_done = 0
        self.dropped = 0
        self.cursor = 0                   # next row in the current epoch's permutation
        self.epoch = 0
        self.retry_rows = deque()
        self.loss_hist = []               # (t, rows_done, loss) per micro-batch
        self.step_hist = []               # (t, step, rows_done, loss, loss_tokens, micro-batches) per training step
        self.step_acc = [0.0, 0, 0]       # loss_sum, loss tokens, micro-batches of the step being filled
        self.eval_hist = []
        self.tput = deque(maxlen=20000)    # (t, tokens_done)
        self.loss_ema = None
        self.bytes_sent = self.bytes_recv = 0
        self.inflight_limit = args.inflight
        self.total_rows = int(self.train.n * args.epochs) if not args.max_rows else args.max_rows
        self.ckpt_dir = os.path.join(args.run_dir, "ckpt")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.ckpt_index = self._load_json(os.path.join(self.ckpt_dir, "index.json"), {})
        self.pending_save = {}            # wid -> set(units)
        self.status = "starting"
        self.done = False
        self.final_requested = None
        self.t0 = time.time()
        self.net = maybe_netsim(args.latency_ms, args.mbps)
        self.hparams = dict(lr=args.lr, beta1=args.beta1, beta2=args.beta2, wd=args.wd, clip=args.clip,
                            warmup=args.warmup, min_lr_frac=args.min_lr_frac, target_batch=args.target_batch,
                            avg_every=args.avg_every, n_shards=args.n_shards, nesterov=args.nesterov)
        self.metrics_f = open(os.path.join(args.run_dir, "metrics.jsonl"), "a")
        # pipeline generations (rotation.py)
        assert args.target_batch % args.mb_seqs == 0, "--target-batch must be a multiple of --mb-seqs"
        self.gen = 0
        self.gen_counter = 0              # every attempt gets a new number: jobs of a cancelled one are refused
        self.barrier = None               # stop dispatching past this many sequences (pipeline switch)
        self.rot = {"state": "idle", "next_check": args.rotate_every, "target": None, "msg": "", "hist": [],
                    "t": 0.0, "cap": None, "expected": 0, "now_t": 0.0, "slots": [], "plan": None}
        # "the training keeps going": if units stay uncovered (workers died, jobs ended) the coordinator
        # submits whatever compute exists for them, GPUs first, CPUs if needed (rotation mode)
        self.stall_since = None
        self.rescue = {"t": 0.0, "slots": [], "expected": 0, "msg": "", "count": 0}
        self.link_mb_s = {}               # node -> measured MB/s into it (switch probes): where to put a generation
        self.excl_seen, self.impacts, self.impact_log = set(), [], []    # include / exclude by hand
        self._resume()

    # ------------------------------------------------------------ persistence --
    @staticmethod
    def _load_json(path, default):
        try:
            with open(path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def _resume(self):
        p = self._load_json(os.path.join(self.args.run_dir, "progress.json"), None)
        if not p:
            return
        self.rows_done, self.epoch, self.cursor = p["rows_done"], p["epoch"], p["cursor"]
        self.mb_counter, self.tokens_done = p["mb_counter"], p.get("tokens_done", 0)
        self.loss_hist, self.eval_hist = p.get("loss_hist", []), p.get("eval_hist", [])
        self.loss_ema = self.loss_hist[-1][2] if self.loss_hist else None
        self.step_hist = p.get("step_hist", [])
        self.n_joined = p.get("n_joined", 0)
        self.event("resume", f"resumed at {self.rows_done} sequences (epoch {self.epoch})")

    def save_progress(self):
        with self.lock:
            p = dict(rows_done=self.rows_done, epoch=self.epoch, cursor=self.cursor, mb_counter=self.mb_counter,
                     tokens_done=self.tokens_done, loss_hist=self.loss_hist[-20000:], step_hist=self.step_hist,
                     eval_hist=self.eval_hist, n_joined=self.n_joined)
        atomic_write_json(os.path.join(self.args.run_dir, "progress.json"), p)
        atomic_write_json(os.path.join(self.ckpt_dir, "index.json"), self.ckpt_index)

    def event(self, kind, msg):
        self.events.append({"t": time.time(), "kind": kind, "msg": msg})
        log(f"[{kind}] {msg}")

    # --------------------------------------------------------------- registry --
    def live(self, include_loading=False):
        now = time.time()
        out = []
        for w in self.workers.values():
            if w["status"] == "ready" and now - w["last_hb"] < self.args.ttl:
                out.append(w)
            elif include_loading and w["status"] == "loading" and now - w["joined"] < self.args.load_timeout:
                out.append(w)
        return out

    def holders(self, u, include_loading=False, exclude=None):
        return [w for w in self.live(include_loading) if w["start"] <= u < w["end"] and w["wid"] != exclude]

    def assign_span(self, mem, act_bytes, speed, pool=None, cap=None):
        """Pick [a, b) maximizing the marginal value of this worker's compute.
        pool: the workers whose coverage counts (default: the current pipeline)."""
        cov = [0.0] * self.U
        for w in (self.live(include_loading=True) if pool is None else pool):
            for u in range(w["start"], w["end"]):
                cov[u] += w["speed"]
        best = None
        for a in range(self.U):
            b = fit_span(self.cfg, a, mem, self.micro_tokens, self.args.worker_cache, cap or self.args.max_units,
                         act_bytes=act_bytes)
            if b == a:
                continue
            # 1) cover as many still-uncovered units as possible (every unit is needed,
            #    the cheap embedding as much as the heavy head); 2) then add compute where
            #    work per unit of compute is highest (marginal gain of 1/coverage)
            n_unc = sum(1 for u in range(a, b) if cov[u] == 0)
            gain = sum(self.w8[u] * (1.0 / cov[u] - 1.0 / (cov[u] + speed)) for u in range(a, b) if cov[u] > 0)
            score = 1e6 * n_unc + gain
            if best is None or score > best[0] + 1e-12:
                best = (score, a, b)
        return None if best is None else (best[1], best[2])

    def sources_for(self, a, b, exclude=None):
        src = {}
        for u in range(a, b):
            ck = self.ckpt_index.get(str(u))
            ck_src = {"kind": "ckpt", "path": ck["path"]} if ck and os.path.exists(ck["path"]) else None
            hs = self.holders(u, exclude=exclude)
            if hs:
                hs = sorted(hs, key=lambda w: -w["stats"].get("steps", {}).get(str(u), 0))
                src[str(u)] = {"kind": "peer", "addr": hs[0]["addr"], "more": [w["addr"] for w in hs[1:3]],
                               "fallback": ck_src or {"kind": "base"}}
            elif ck_src:
                src[str(u)] = ck_src
            else:
                src[str(u)] = {"kind": "base"}
        return src

    # ------------------------------------------------- compute-aware planning --
    @staticmethod
    def dev_kind(req):
        k = req.get("kind")
        return k if k in ("gpu", "cpu") else ("cpu" if str(req.get("gpu", "")).lower().startswith("cpu") else "gpu")

    def speed_eq(self, w):
        """Measured speed of a worker in TFLOP/s (from its forward ms per layer)."""
        return layer_fwd_flops(self.cfg, self.micro_tokens) / max(1e-6, w["ms_pw"] / 1000) / 1e12

    def learned_speed(self):
        """Device name -> median measured speed of the workers of that type that did real work."""
        by = {}
        for w in self.workers.values():
            if w.get("done_mb", 0) >= 3:
                by.setdefault(w["gpu"], []).append(self.speed_eq(w))
        return {k: sorted(v)[len(v) // 2] for k, v in by.items()}

    def current_t_mb(self):
        """Seconds per micro-batch of the slowest stage of the live pipeline (measured speeds)."""
        live = self.live()
        if not live:
            return None
        worst, i = 0.0, 0
        while i < self.U:
            cov = [w for w in live if w["start"] <= i < w["end"]]
            if not cov:
                return None
            b = max(w["end"] for w in cov)
            reps = [w for w in live if w["start"] <= i and w["end"] >= b] or cov
            worst = max(worst, mb_seconds(self.cfg, self.micro_tokens, self.cum[b] - self.cum[i],
                                          sum(self.speed_eq(w) for w in reps)))
            i = b
        return worst

    @staticmethod
    def plan_slots(plan):
        return [{"a": st["a"], "b": st["b"], "kind": d["kind"], "name": d["name"], "speed": d["speed"],
                 "node": d["node"], "wid": None} for st in plan["stages"] for d in st["devs"]]

    def take_slot(self, slots, req):
        """The planned span for a joining worker: an open slot of its kind (GPU / CPU) that its memory
        holds, its own device type first, then the strongest. Join order does not matter."""
        kind, ab = self.dev_kind(req), 2 if req.get("bf16") else 4
        ok = [sl for sl in slots if sl["wid"] is None and sl["kind"] == kind
              and fit_span(self.cfg, sl["a"], int(req["mem"]), self.micro_tokens, self.args.worker_cache,
                           self.U, act_bytes=ab) >= sl["b"]]
        if not ok:
            return None
        return max(ok, key=lambda sl: (sl["name"] == req.get("gpu"), sl["node"] == req.get("host"), sl["speed"]))

    def on_join(self, req):
        with self.lock:
            if req.get("rejoin"):
                wid, a, b = req["rejoin"]
                # a standby worker lost its rotation with the old coordinator: retire it
                self._add_worker(wid, req, a, b, status="retired" if req.get("standby") else "ready")
                self.event("join", f"{wid} re-registered after coordinator restart: units [{a},{b})")
                return {"ok": True, "wid": wid}, None
            if self.done:
                return {"error": "training finished"}, None
            act_bytes = 2 if req.get("bf16") else 4
            speed = max(0.1, float(req.get("tflops", 1.0)))
            gen = req.get("gen")
            if gen is not None and gen != self.gen:
                R = self.rot
                if R["state"] != "provisioning" or gen != R["target"]:
                    return {"error": f"pipeline generation {gen} is over or was cancelled "
                                     f"(current generation {self.gen})"}, None
                slot = self.take_slot(R.get("slots") or [], req)
                if slot is not None:
                    a, b = slot["a"], slot["b"]
                elif self.dev_kind(req) == "cpu":
                    # never let a CPU pick its own span: with lots of RAM it would take a huge, slow stage
                    return {"error": f"pipeline generation {gen} has no open slot for {req.get('gpu')}"}, None
                else:
                    pool = [w for w in self.workers.values() if w.get("gen") == gen and w["status"] == "standby"]
                    span = self.assign_span(int(req["mem"]), act_bytes, speed, pool=pool, cap=R["cap"])
                    if span is None:
                        return {"error": f"{req.get('gpu')} ({req['mem'] / 1e9:.0f} GB) cannot hold any unit"}, None
                    a, b = span
                self.n_joined += 1
                wid = f"w{self.n_joined:03d}"
                self._add_worker(wid, req, a, b, status="standby")
                self.workers[wid]["gen"] = gen
                if slot is not None:
                    slot["wid"] = wid
                self.event("join", f"{wid} {req.get('gpu')} on {req.get('host')} joins pipeline generation {gen} "
                                   f"(standby) -> units [{a},{b}) = {unit_name(self.cfg, a)}..{unit_name(self.cfg, b - 1)}")
                return {"ok": True, "wid": wid, "start": a, "end": b, "standby": True, "gen": gen,
                        "hparams": self.hparams}, None
            slot = None
            if req.get("want_span"):
                a, b = req["want_span"]
            elif (slot := self.take_slot(self.rescue["slots"], req)) is not None:
                a, b = slot["a"], slot["b"]
            elif req.get("manual"):
                # added by hand from the Free Compute page: placed where its compute adds most
                # (uncovered units first, else the least-covered heavy units); a slow device gets a span
                # it can run within rpc_timeout/4 per micro-batch
                per_layer = mb_seconds(self.cfg, self.micro_tokens, 1.0, speed)
                cap = max(1, min(self.args.max_units, int(self.args.rpc_timeout / 4 / per_layer)))
                span = self.assign_span(int(req["mem"]), act_bytes, speed, cap=cap)
                if span is None:
                    return {"error": f"{req.get('gpu')} ({req['mem'] / 1e9:.0f} GB) cannot hold any unit"}, None
                a, b = span
            elif self.dev_kind(req) == "cpu" and self.rot_every():
                # rotation mode: CPUs only fill planned slots (alone they would take as many units as RAM holds)
                return {"error": f"{req.get('gpu')}: no planned slot open, cannot hold a useful span"}, None
            else:
                span = self.assign_span(int(req["mem"]), act_bytes, speed)
                if span is None:
                    return {"error": f"{req.get('gpu')} ({req['mem'] / 1e9:.0f} GB) cannot hold any unit"}, None
                a, b = span
            self.n_joined += 1
            wid = f"w{self.n_joined:03d}"
            if slot is not None:
                slot["wid"] = wid
            src = self.sources_for(a, b)
            restored = {k: [int(u) for u, v in src.items() if v["kind"] == k] for k in ("ckpt", "base")}
            if slot is not None and (restored["ckpt"] or restored["base"]):
                ck = [f"{u} (step {(self.ckpt_index.get(str(u)) or {}).get('steps', '?')})" for u in restored["ckpt"]]
                self.event("rescue", f"{wid}: no live copy of units {restored['ckpt'] + restored['base']}: "
                                     + (f"restored from checkpoint {', '.join(ck)}" if ck else "")
                                     + (" ; " if ck and restored["base"] else "")
                                     + (f"units {restored['base']} restart from the BASE weights" if restored["base"] else "")
                                     + " (checkpoints hold weights only: AdamW moments of these units restart)")
            self._add_worker(wid, req, a, b, status="loading")
            names = f"{unit_name(self.cfg, a)}..{unit_name(self.cfg, b - 1)}"
            if req.get("manual"):
                self.workers[wid]["manual"] = True
            self.event("join", f"{wid} {req.get('gpu')} on {req.get('host')} ({req.get('partition') or '-'}) "
                               f"-> units [{a},{b}) = {names}" + (" (included by hand)" if req.get("manual") else ""))
            return {"ok": True, "wid": wid, "start": a, "end": b, "sources": src, "hparams": self.hparams,
                    "gen": self.gen}, None

    def _add_worker(self, wid, req, a, b, status):
        speed = max(0.1, float(req.get("tflops", 1.0)))
        # first guess of forward ms per unit of work (a layer), refined from real timings
        flops = 2 * unit_params(self.cfg, 1) * self.micro_tokens
        guess = flops / (speed * 1e12 * 0.5) * 1000
        self.workers[wid] = {
            "wid": wid, "addr": req["addr"], "host": req.get("host"), "gpu": req.get("gpu"),
            "partition": req.get("partition"), "job": req.get("job"), "mem": req.get("mem"),
            "bf16": req.get("bf16"), "tflops": req.get("tflops"), "speed": speed,
            "start": a, "end": b, "status": status, "joined": time.time(), "last_hb": time.time(),
            "stats": {"steps": req.get("steps", {})}, "ms_pw": guess, "inflight": 0, "done_mb": 0,
            "rate_in": 0.0, "rate_out": 0.0, "fails": 0, "hist": deque(maxlen=120),
            "cache": int(req.get("cache", self.args.worker_cache)), "gen": self.gen}

    def on_hb(self, req):
        with self.lock:
            w = self.workers.get(req["wid"])
            if w is None:
                return {"unknown": True}, None
            now = time.time()
            s = req["stats"]
            dt = max(1e-3, now - w["last_hb"])
            old = w["stats"]
            if "bytes_in" in old:
                w["rate_in"] = (s["bytes_in"] - old["bytes_in"]) / dt
                w["rate_out"] = (s["bytes_out"] - old["bytes_out"]) / dt
            busy = s.get("busy_s", 0) - old.get("busy_s", 0)
            inst = min(1.0, max(0.0, busy / dt))
            w["busy_frac"] = inst if "busy_s" not in old else 0.8 * w.get("busy_frac", inst) + 0.2 * inst
            w["stats"], w["last_hb"] = s, now
            w["hist"].append((round(now, 1), round(s.get("util", w["busy_frac"] * 100) or 0, 1),
                              round(s.get("fwd_ms", 0), 1)))
            if w["status"] == "loading":
                w["status"] = "ready"
                self.event("ready", f"{w['wid']} ready ({w['gpu']}, units [{w['start']},{w['end']}))")
                if w.get("manual"):
                    self.impact_start(f"including {w['wid']} ({w['gpu']}, units [{w['start']},{w['end']}))")
            if req.get("leaving"):
                w["status"] = "left"
            for u, (steps, t_saved) in (req.get("saved") or {}).items():
                prev = self.ckpt_index.get(u)
                path = os.path.join(self.ckpt_dir, f"unit_{int(u):02d}.safetensors")
                if prev is None or prev.get("time", 0) < t_saved:
                    self.ckpt_index[u] = {"steps": steps, "time": t_saved, "path": path, "by": w["wid"]}
            reply = {"ok": True, "progress": self.rows_done / max(1, self.total_rows),
                     "peers": {} if w["status"] != "ready" else
                     {str(u): [h["addr"] for h in self.holders(u, exclude=w["wid"])]
                      for u in range(w["start"], w["end"])},
                     "pause_avg": self.rot["state"] in ("draining", "handover")}
            if w["status"] == "retired":
                return {"ok": True, "retire": True, "gen": self.gen}, None
            if w.get("excluded"):
                reply["leave"] = True                   # excluded from the dashboard: save sole units, then go
            todo = self.pending_save.pop(w["wid"], None)
            if todo:
                reply["save"], reply["ckpt_dir"] = sorted(todo), self.ckpt_dir
            if self.done and self.final_saved():
                reply["stop"] = True
                w["status"] = "left"                    # released, not dead
            return reply, None

    def on_leave(self, req):
        with self.lock:
            w = self.workers.get(req["wid"])
            if w is None:
                return {"ok": True}, None
            sole = [u for u in range(w["start"], w["end"]) if not self.holders(u, exclude=w["wid"])]
            w["status"] = "leaving"
            self.event("leave", f"{w['wid']} ({w['gpu']}) is leaving"
                       + (f"; saving its sole units {sole}" if sole else ""))
            return {"ok": True, "sole_units": sole, "ckpt_dir": self.ckpt_dir}, None

    def handle(self, meta, t):
        op = meta.get("op")
        if op == "join":
            return self.on_join(meta)
        if op == "hb":
            return self.on_hb(meta)
        if op == "leave":
            return self.on_leave(meta)
        if op == "list":
            with self.lock:
                return {"workers": [{k: v for k, v in w.items() if k != "hist"} for w in self.live()]}, None
        return {"error": f"bad op {op}"}, None

    # ----------------------------------------------------------------- router --
    def plan(self):
        """Cheapest chain of (worker, a, b) covering units 0..U, from live workers."""
        now = time.time()
        # a worker can keep only `cache` forward inputs for the backward pass: do not
        # route more micro-batches through it than that (else input resends)
        ws = [w for w in self.live() if self.banned.get(w["wid"], 0) < now
              and (w["end"] == self.U or w["inflight"] < w.get("cache", self.args.worker_cache))]
        # excluded workers get no new micro-batch, unless they still hold units nobody else has (then
        # training goes on through them until they leave); in-flight ones finish normally
        keep = [w for w in ws if not w.get("excluded")]
        if len(keep) < len(ws):
            cov = set()
            for w in keep:
                cov.update(range(w["start"], w["end"]))
            if len(cov) == self.U:
                ws = keep
        if not ws:
            return None
        stops = set()
        for w in ws:
            stops.add(w["start"]); stops.add(w["end"])
        hop = self.args.hop_ms
        dist = {0: 0.0}
        prev = {}
        pq = [(0.0, 0)]
        while pq:
            d, i = heapq.heappop(pq)
            if i == self.U:
                break
            if d > dist.get(i, math.inf):
                continue
            for w in ws:
                if not (w["start"] <= i < w["end"]):
                    continue
                for j in [s for s in stops if i < s <= w["end"]]:
                    work = self.cum[j] - self.cum[i]
                    mult = 3.0 if j == self.U else 4.0            # fwd (+recompute) + bwd
                    svc = w["ms_pw"] * work * mult
                    nd = d + (w["inflight"] + 1) * svc + hop + random.random() * 1e-3
                    if nd < dist.get(j, math.inf):
                        dist[j], prev[j] = nd, (i, w)
                        heapq.heappush(pq, (nd, j))
        if self.U not in prev:
            return None
        route, j = [], self.U
        while j != 0:
            i, w = prev[j]
            route.append((w, i, j))
            j = i
        return route[::-1]

    def uncovered(self):
        cov = [0] * self.U
        for w in self.live():
            for u in range(w["start"], w["end"]):
                cov[u] += 1
        return [u for u in range(self.U) if cov[u] == 0]

    # --------------------------------------------------------------- trainers --
    def next_rows(self):
        with self.lock:
            if self.barrier is not None and (self.rows_done + sum(len(m["rows"]) for m in self.inflight.values())
                                             + self.args.mb_seqs > self.barrier):
                return None                       # pipeline switch at this step boundary
            if self.retry_rows:
                return self.retry_rows.popleft()
            if self.rows_done + sum(len(m["rows"]) for m in self.inflight.values()) >= self.total_rows:
                return None
            n = self.args.mb_seqs
            perm = np.random.default_rng(1000 + self.epoch).permutation(self.train.n)
            if self.cursor + n > self.train.n:
                self.epoch += 1
                self.cursor = 0
                perm = np.random.default_rng(1000 + self.epoch).permutation(self.train.n)
                self.event("epoch", f"epoch {self.epoch} starts")
            rows = perm[self.cursor:self.cursor + n].tolist()
            self.cursor += n
            return rows

    def current_limit(self):
        if self.inflight_limit:
            return self.inflight_limit
        return max(2, min(self.args.max_inflight, 2 * len(self.live())))

    def call(self, w, meta, tensors):
        r, rt, s, rc = rpc(w["addr"], meta, tensors, netsim=self.net, timeout=self.args.rpc_timeout)
        with self.lock:
            self.bytes_sent += s
            self.bytes_recv += rc
            if "ms" in r and meta["op"] == "fwd" and meta.get("train", True):
                work = self.cum[meta["b"]] - self.cum[meta["a"]]
                ms = r["ms"] / (3.0 if meta["b"] == self.U else 1.0)  # head span did fwd+bwd
                if work > 0:
                    w["ms_pw"] = 0.8 * w["ms_pw"] + 0.2 * (ms / work)
        return r, rt

    def trainer_loop(self, k):
        while not self.done:
            if k >= self.current_limit():
                time.sleep(0.25); continue
            with self.lock:
                route = self.plan()
                if route is None:
                    unc = self.uncovered()
                    self.status = (f"waiting for workers: units {unc[:6]}{'...' if len(unc) > 6 else ''} uncovered"
                                   if unc else "training" if self.inflight      # every queue full = saturated
                                   else "waiting (all workers banned/busy)")
                else:
                    self.status = "training"
            if route is None:
                time.sleep(0.2 if self.live() else 1.0); continue
            rows = self.next_rows()
            if rows is None:
                if self.barrier is not None:
                    self.status = f"switching to pipeline generation {self.rot['target']}"
                time.sleep(0.2 if self.barrier is not None else 1.0); continue
            tok, pos, tgt, msk = self.train.get(rows)
            with self.lock:
                self.mb_counter += 1
                mb = self.mb_counter
                for w, _, _ in route:
                    w["inflight"] += 1
                info = {"mb": mb, "rows": rows, "route": [(w["wid"], a, b) for w, a, b in route],
                        "seg": 0, "phase": "fwd", "t0": time.time(), "trainer": k}
                self.inflight[mb] = info
            released = set()

            def release(i):
                if i not in released:
                    released.add(i)
                    with self.lock:
                        route[i][0]["inflight"] -= 1

            t0 = time.time()
            seg = 0
            try:
                act, inputs = tok.to(torch.int32), []
                for seg, (w, a, b) in enumerate(route):
                    info["seg"], info["phase"] = seg, "fwd"
                    inputs.append(act)
                    tens = {"x": act, "pos": pos}
                    if b == self.U:
                        tens["y"], tens["m"] = tgt, msk
                    r, rt = self.call(w, {"op": "fwd", "mb": mb, "a": a, "b": b, "train": True}, tens)
                    act = rt.get("y")
                loss_sum, n = r["loss_sum"], r["n"]
                g = rt.get("g")
                release(len(route) - 1)
                for seg in range(len(route) - 2, -1, -1):
                    w, a, b = route[seg]
                    info["seg"], info["phase"] = seg, "bwd"
                    r, rt = self.call(w, {"op": "bwd", "mb": mb, "a": a, "b": b}, {"g": g})
                    if r.get("need_x"):                       # worker lost its cached input
                        r, rt = self.call(w, {"op": "bwd", "mb": mb, "a": a, "b": b},
                                          {"g": g, "x": inputs[seg], "pos": pos})
                    g = rt.get("g")
                    release(seg)
            except (OSError, RpcError, KeyError) as e:
                w = route[seg][0]
                with self.lock:
                    w["fails"] += 1
                    ban = self.args.ban_s * (4 if "OOM" in str(e) else 1)
                    self.banned[w["wid"]] = time.time() + ban
                    self.dropped += 1
                    self.retry_rows.append(rows)
                    self.event("fail", f"{w['wid']} ({w['gpu']}, units [{w['start']},{w['end']})) failed on mb {mb}: "
                                       f"{type(e).__name__}: {str(e)[:120]} -> banned {ban:.0f}s, micro-batch re-queued")
                for i in range(len(route)):
                    release(i)
                with self.lock:
                    self.inflight.pop(mb, None)
                continue
            dt = time.time() - t0
            loss = loss_sum / max(1.0, n)
            with self.lock:
                self.inflight.pop(mb, None)
                self.rows_done += len(rows)
                self.tokens_done += int(tok.numel())
                self.loss_tokens_done += int(n)
                for w, _, _ in route:
                    w["done_mb"] += 1
                self.loss_ema = loss if self.loss_ema is None else 0.98 * self.loss_ema + 0.02 * loss
                # loss of the whole training step (target_batch sequences = one optimizer step):
                # token-weighted over its micro-batches = sum(loss_sum) / sum(loss tokens)
                acc = self.step_acc
                acc[0] += float(loss_sum); acc[1] += int(n); acc[2] += 1
                tb = self.args.target_batch
                if self.rows_done // tb > (self.rows_done - len(rows)) // tb:
                    step = self.rows_done // tb
                    rec = (round(time.time(), 2), step, self.rows_done, round(acc[0] / max(1, acc[1]), 4), acc[1], acc[2])
                    self.step_hist.append(rec)
                    self.step_acc = [0.0, 0, 0]
                    with open(os.path.join(self.args.run_dir, "steps.jsonl"), "a") as f:
                        f.write(json.dumps(dict(zip(("t", "step", "rows_done", "loss", "loss_tokens", "micro_batches"),
                                                    rec))) + "\n")
                now = time.time()
                self.loss_hist.append((round(now, 2), self.rows_done, round(loss, 4)))
                self.tput.append((now, self.tokens_done))
            self.metrics_f.write(json.dumps({"t": round(time.time(), 2), "mb": mb, "loss": round(loss, 4),
                                             "n": int(n), "rows_done": self.rows_done, "ms": round(dt * 1000),
                                             "route": [(w["wid"], a, b) for w, a, b in route]}) + "\n")

    # ------------------------------------------------------------------- eval --
    def eval_loop(self):
        next_at = self.rows_done + self.args.eval_every
        first = True
        while not self.done:
            if not first and self.rows_done < next_at:
                time.sleep(2); continue
            with self.lock:
                route = self.plan()
            if route is None:
                time.sleep(5); continue
            first = False
            next_at = self.rows_done + self.args.eval_every
            tot, ntok, t0 = 0.0, 0, time.time()
            try:
                rows_all = list(range(min(self.args.eval_rows, self.test.n)))
                for i in range(0, len(rows_all), self.args.mb_seqs):
                    tok, pos, tgt, msk = self.test.get(rows_all[i:i + self.args.mb_seqs])
                    act = tok.to(torch.int32)
                    for w, a, b in route:
                        tens = {"x": act, "pos": pos}
                        if b == self.U:
                            tens["y"], tens["m"] = tgt, msk
                        r, rt = self.call(w, {"op": "fwd", "mb": -1, "a": a, "b": b, "train": False}, tens)
                        act = rt.get("y")
                    tot += r["loss_sum"]; ntok += r["n"]
            except (OSError, RpcError) as e:
                self.event("eval", f"eval aborted ({type(e).__name__}); will retry")
                continue
            ev = tot / max(1, ntok)
            with self.lock:
                self.eval_hist.append((round(time.time(), 2), self.rows_done, round(ev, 4)))
            self.event("eval", f"eval loss {ev:.4f} on {ntok} tokens ({time.time() - t0:.0f}s, "
                               f"{len(route)} hops)")

    # ------------------------------------------------------------ checkpoints --
    def request_save_all(self, force=False):
        with self.lock:
            for u in range(self.U):
                hs = self.holders(u)
                if not hs:
                    continue
                best = max(hs, key=lambda w: w["stats"].get("steps", {}).get(str(u), 0))
                steps = best["stats"].get("steps", {}).get(str(u), 0)
                ck = self.ckpt_index.get(str(u))
                if not force and (steps == 0 or (ck and ck.get("by") == best["wid"] and ck.get("steps") == steps)):
                    continue                       # unchanged since the last save (or still the base weights)
                self.pending_save.setdefault(best["wid"], set()).add(u)

    def final_saved(self):
        if self.final_requested is None:
            return False
        return all(str(u) in self.ckpt_index and self.ckpt_index[str(u)]["time"] >= self.final_requested
                   for u in range(self.U))

    def housekeeping_loop(self):
        last_ckpt, last_state, last_prog = time.time(), 0, time.time()
        while True:
            now = time.time()
            with self.lock:
                for w in self.workers.values():               # detect deaths
                    if w["status"] in ("ready", "leaving") and now - w["last_hb"] > self.args.ttl:
                        old = w["status"]
                        w["status"] = "dead" if old == "ready" else "left"
                        lost = [u for u in range(w["start"], w["end"]) if not self.holders(u)]
                        self.event("dead" if old == "ready" else "leave",
                                   f"{w['wid']} ({w['gpu']} on {w['host']}) "
                                   f"{'stopped heart-beating' if old == 'ready' else 'left'}"
                                   + (f"; units {lost} now uncovered" if lost else ""))
                    elif w["status"] in ("standby", "retired") and now - w["last_hb"] > self.args.ttl:
                        old = w["status"]
                        w["status"] = "dead" if old == "standby" else "left"
                        if old == "standby":
                            self.event("dead", f"{w['wid']} (standby, generation {w.get('gen')}) stopped heart-beating")
                    elif w["status"] == "loading" and now - w["joined"] > self.args.load_timeout:
                        w["status"] = "dead"
                        self.event("dead", f"{w['wid']} never finished loading")
                if not self.done and self.rows_done >= self.total_rows and not self.inflight:
                    self.done = True
                    self.status = "finished: saving final checkpoint"
                    self.event("done", f"training finished ({self.rows_done} sequences); final save requested")
            if self.done and self.final_requested is None:
                self.final_requested = time.time()
                self.request_save_all(force=True)
            if (self.done and self.final_requested and not self.final_saved()
                    and now - self.final_requested > 120 and now - getattr(self, "_final_retry", 0) > 120):
                self._final_retry = now      # a holder changed or missed the request: ask again
                self.request_save_all(force=True)
            if self.done and self.final_saved() and self.status != "finished":
                self.status = "finished"
                self.event("done", f"final checkpoint complete in {self.ckpt_dir} "
                                   f"(export: python swarm/export_hf.py --run-dir {self.args.run_dir})")
            if now - last_ckpt > self.args.ckpt_every and not self.done:
                self.request_save_all(); last_ckpt = now
                self.event("ckpt", "periodic checkpoint requested")
            if now - last_state > 2:
                try:
                    atomic_write_json(os.path.join(self.args.run_dir, "state.json"), self.snapshot())
                except Exception as e:
                    log("state write failed:", e)
                last_state = now
            if now - last_prog > 15:
                self.save_progress(); self.metrics_f.flush(); last_prog = now
            time.sleep(1.0)

    # ------------------------------------------------------ pipeline rotation --
    def rot_settings(self):
        try:
            st = self.control._read()
        except Exception:
            st = {}
        return st

    def rot_every(self):
        st = self.rot_settings()
        return int(st.get("rotate_every", self.args.rotate_every) or 0)

    def pick_cap(self):
        st = self.rot_settings()
        caps = str(st.get("rotate_caps", self.args.rotate_caps) or "auto")
        if caps == "auto":
            return self.args.max_units
        opts = [int(x) for x in caps.split(",") if x.strip()]
        prev = self.rot["cap"]
        others = [c for c in opts if c != prev] or opts      # split differently from last time
        return random.choice(others)

    def rotation_loop(self):
        R = self.rot
        while not self.done:
            time.sleep(1.0)
            try:
                st = self.control._read()
                self.exclude_tick(st)
                self.impact_tick()
            except Exception as e:
                log("exclude/impact error:", repr(e))
            try:
                self.rotation_tick(R)
            except Exception as e:
                import traceback
                log("rotation error:", repr(e), traceback.format_exc(limit=12).replace("\n", " | "))
        if R["state"] != "idle":
            self.rot_abort("training finished")

    # ------------------------------------------------- include / exclude by hand --
    def tok_s_now(self, window=60.0):
        """Training tokens/s over the last `window` seconds."""
        if len(self.tput) < 2:
            return 0.0
        now = time.time()
        old = next((p for p in self.tput if now - p[0] <= window), self.tput[0])
        return (self.tput[-1][1] - old[1]) / max(1e-3, self.tput[-1][0] - old[0]) if now - self.tput[-1][0] < 60 else 0.0

    def impact_start(self, what):
        """Throughput of the previous minutes vs the minutes after a change made by hand."""
        before = self.tok_s_now(self.args.impact_window)
        self.impacts.append({"what": what, "t": time.time(), "before": before})
        self.event("control", f"{what}: throughput before {before:,.0f} tok/s; measuring the "
                              f"{self.args.impact_window:.0f}s after the change")

    def impact_tick(self):
        now = time.time()
        for m in [m for m in self.impacts if now - m["t"] >= self.args.impact_window]:
            self.impacts.remove(m)
            after = self.tok_s_now(self.args.impact_window)
            d = (after / m["before"] - 1) * 100 if m["before"] else float("nan")
            m.update(after=after, delta_pct=None if m["before"] == 0 else round(d, 1), t_done=now)
            self.impact_log.append(m)
            self.event("control", f"impact of {m['what']}: {m['before']:,.0f} -> {after:,.0f} tok/s"
                                  + ((" (no change)" if abs(d) < 0.5 else f" ({d:+.0f}%)") if m["before"] else ""))

    def exclude_tick(self, st):
        """Exclusions requested on the Pipeline page (control state, so the viewer on visu01 works too)."""
        for wid, t in (st.get("exclude") or {}).items():
            if (wid, t) in self.excl_seen:
                continue
            self.excl_seen.add((wid, t))
            with self.lock:
                w = self.workers.get(wid)
                if w is None or w["status"] not in ("ready", "loading"):
                    self.event("control", f"exclude {wid}: not an active worker, ignored")
                    continue
                sole = [u for u in range(w["start"], w["end"])
                        if not [h for h in self.holders(u, include_loading=True, exclude=wid) if not h.get("excluded")]]
                if sole:
                    # training would stop until a new device loads these units: refuse, say what to do
                    self.event("control", f"exclude {wid} refused: it holds the only copy of units {sole} "
                                          f"({unit_name(self.cfg, sole[0])}..{unit_name(self.cfg, sole[-1])}); "
                                          "training would stop. Include a device that can hold them first")
                    continue
                w["excluded"] = True
                self.event("control", f"{wid} ({w['gpu']} on {w['host']}) excluded from the dashboard")
            self.impact_start(f"excluding {wid} ({w['gpu']})")

    def rescue_tick(self, st):
        """Units uncovered for too long (or no worker left) -> submit whatever compute can hold them,
        strongest first, joining the CURRENT pipeline (peers / checkpoints / base weights).
        Time-based: when training stalls the step count no longer moves."""
        now = time.time()
        with self.lock:
            cov = set(u for w in self.live(include_loading=True) for u in range(w["start"], w["end"]))
        if len(cov) == self.U:
            if self.stall_since is not None and now - self.stall_since > 30:
                self.event("rescue", f"every unit is covered again after {now - self.stall_since:.0f}s"
                                     + (" (rescue workers joined)" if self.rescue["slots"] else ""))
            self.stall_since = None
            self.rescue["slots"] = []
            return
        if self.stall_since is None:
            self.stall_since = now
            return
        after = float(st.get("rescue_after", self.args.rescue_after) or 0)
        if not after or now - self.stall_since < after or now - self.rescue["t"] < self.args.rescue_wait:
            return
        R = self.rot
        if R["state"] in ("provisioning", "draining"):
            self.rot_abort("the current pipeline lost units; rescuing it first")
        segs, i = [], 0
        while i < self.U:
            if i in cov:
                i += 1; continue
            j = i
            while j < self.U and j not in cov:
                j += 1
            segs.append((i, j)); i = j
        plan, msg = self.pool.plan(self.args.max_units, segments=segs, rescue=True)
        self.rescue["t"] = now
        if plan is None:
            if msg != self.rescue["msg"]:
                self.event("rescue", f"units {[u for a, b in segs for u in range(a, b)][:8]} uncovered for "
                                     f"{now - self.stall_since:.0f}s and no free compute can hold them ({msg}); "
                                     f"retrying every {self.args.rescue_wait:.0f}s")
            self.rescue["msg"] = msg
            return
        if self.rescue["count"]:
            self.pool.abort(None)             # earlier rescue jobs still pending: replaced by this plan
        self.rescue.update(slots=self.plan_slots(plan), msg=msg, count=self.rescue["count"] + 1)
        self.rescue["expected"] = self.pool.launch(None, plan)
        self.event("rescue", f"units {segs} uncovered for {now - self.stall_since:.0f}s -> {msg}; "
                             "they join the current pipeline now")

    def rotation_tick(self, R):
        tb = self.args.target_batch
        step = self.rows_done // tb
        now = time.time()
        st = self.rot_settings()
        self.rescue_tick(st)        # in every mode: with rotation off nothing else re-covers lost units
        every = int(st.get("rotate_every", self.args.rotate_every) or 0)
        if every != R.setdefault("every_seen", self.args.rotate_every):   # changed from the Control page
            R["every_seen"], R["next_check"] = every, step + every
        asked = float(st.get("rotate_now", 0) or 0) > R["now_t"]
        if R["state"] == "idle":
            if not (asked or (every and step >= R["next_check"])) or not self.live():
                return
            R["now_t"] = max(R["now_t"], float(st.get("rotate_now", 0) or 0))
            cap = self.pick_cap()
            picks, msg = self.pool.plan(cap)
            # optional: do not move to a much slower pipeline (0 = always move: emulates GPUs going away)
            slower = float(st.get("rotate_slower_ok", self.args.rotate_slower_ok) or 0)
            t_cur = self.current_t_mb()
            if picks is not None and slower and t_cur and picks["t_mb"] > slower * t_cur:
                msg += (f", but it would be {picks['t_mb'] / t_cur:.1f}x slower than the current pipeline "
                        f"(limit {slower:g}x)")
                picks = None
            if picks is None:
                if msg != R["msg"]:
                    self.event("rotate", f"step {step}: {msg} -> keep pipeline generation {self.gen}, "
                                         f"check again at each step")
                R["msg"], R["next_check"] = msg, step + 1
                return
            self.gen_counter = max(self.gen_counter, self.gen) + 1
            tg = self.gen_counter
            R.update(copy_timeout=None, merge_timeout=None, est_copy_s=None, est_merge_s=None, link_mb_s=None, merge_s=0.0)
            R.update(state="provisioning", target=tg, cap=cap, t=now, t_cover=None, msg=msg, step0=step,
                     slots=self.plan_slots(picks), plan={"t_mb": picks["t_mb"], "n_gpu": picks["n_gpu"],
                                                         "n_cpu": picks["n_cpu"], "t_cur": t_cur})
            R["expected"] = self.pool.launch(tg, picks)
            self.event("rotate", f"step {step}: {msg} -> starting pipeline generation {tg} "
                                 f"(max {cap} units per GPU); generation {self.gen} keeps training meanwhile")
            return
        if R["state"] == "provisioning":
            with self.lock:
                pool = [w for w in self.workers.values() if w.get("gen") == R["target"] and w["status"] == "standby"]
                cov = set(u for w in pool for u in range(w["start"], w["end"]))
            if len(cov) == self.U:
                R["t_cover"] = R["t_cover"] or now
                if len(pool) >= R["expected"] or now - R["t_cover"] > self.args.rotate_grace:
                    # measure the copy BEFORE stopping anything: too slow -> cancel, training never paused
                    if not self.rot_probe(R, pool, st):
                        return
                    with self.lock:
                        infl = sum(len(m["rows"]) for m in self.inflight.values())
                        disp = self.rows_done + infl
                        self.barrier = -(-disp // tb) * tb          # next step boundary
                    R.update(state="draining", t_drain=now)
                    self.event("rotate", f"generation {R['target']} is ready ({len(pool)} workers): finishing step "
                                         f"{self.barrier // tb} on generation {self.gen}, then switching")
            elif now - R["t"] > self.args.rotate_wait:
                self.rot_abort(f"generation {R['target']} covers {len(cov)}/{self.U} units after "
                               f"{self.args.rotate_wait:.0f}s")
            return
        if R["state"] == "draining":
            if self.inflight:
                if now - R["t_drain"] > self.args.rpc_timeout * 2:
                    self.rot_abort("in-flight micro-batches did not drain")
                return
            self.rot_handover(R)

    def copy_bytes(self, w, holders_of):
        """Bytes a new worker receives in the switch: one full state per unit (fp32 weight, gradient,
        AdamW m and v = 16 B/param) + the partial gradients of the other old replicas (4 B/param)."""
        tot = 0
        for u in range(w["start"], w["end"]):
            n = unit_params(self.cfg, u)
            tot += 16 * n + 4 * n * max(0, len(holders_of(u)) - 1)
        return tot

    def rot_probe(self, R, new, st):
        """Every new worker fetches a test blob from 2 of its future sources, all at the same time
        (as in the real copy, they share their node's network card). -> False if the copy would be
        too slow (the rotation is cancelled; the old pipeline never stopped)."""
        from concurrent.futures import ThreadPoolExecutor
        with self.lock:
            old = [w for w in self.live() if w.get("gen", 0) == self.gen]
        holders_of = lambda u: [w for w in old if w["start"] <= u < w["end"]]

        def go(w):
            hs = sorted({h["wid"]: h for u in range(w["start"], w["end"]) for h in holders_of(u)}.values(),
                        key=lambda h: -sum(1 for u in range(w["start"], w["end"]) if h["start"] <= u < h["end"]))
            picks, nodes = [], set()
            for h in hs:                          # 2 sources on different nodes if possible
                if h["host"] not in nodes or len(hs) <= 2:
                    picks.append(h["addr"]); nodes.add(h["host"])
                if len(picks) == 2:
                    break
            r = self._try(w["addr"], {"op": "probe_bw", "addrs": picks, "mb": self.args.rotate_probe_mb}, 300)
            return w, r
        with ThreadPoolExecutor(max_workers=max(1, len(new))) as ex:
            res = list(ex.map(go, new))
        worst, rates = 0.0, []
        for w, r in res:
            if not r or not r.get("ok") or r.get("mb_s", 0) <= 0:
                self.rot_abort(f"bandwidth probe failed on {w['wid']} ({w['host']})")
                return False
            rate = r["mb_s"]
            rates.append(rate)
            self.link_mb_s[short(w["host"])] = rate
            worst = max(worst, self.copy_bytes(w, holders_of) / (rate * 1e6))
        # old-side merge (also while training is stopped): bytes into each merger's node at that
        # node's measured rate (unknown -> the slowest link measured now)
        _, load = self.merge_plan(old) if self.args.rotate_merge == "avg" else ({}, {})
        merge_s = max((b / (self.link_mb_s.get(short(h), min(rates)) * 1e6) for h, b in load.items()), default=0.0)
        R["est_merge_s"], R["est_copy_only_s"] = merge_s, worst
        worst += merge_s
        R["est_copy_s"], R["link_mb_s"] = worst, min(rates)
        limit = float(st.get("rotate_copy_max", self.args.rotate_copy_max) or 0)
        fs = lambda x: f"{x:.1f}s" if x < 10 else f"{x:.0f}s"
        msg = (f"state copy estimated at ~{fs(worst)} ({sum(self.copy_bytes(w, holders_of) for w in new) / 1e9:.0f} GB, "
               f"slowest link {min(rates):.0f} MB/s" + (f", of which ~{fs(merge_s)} merging old replicas" if load else "") + ")")
        if limit and worst > limit:
            self.rot_abort(msg + f" > limit {fs(limit)}: the old pipeline kept training")
            return False
        R["copy_timeout"] = max(300.0, 3 * R["est_copy_only_s"] + 120)
        R["merge_timeout"] = max(300.0, 3 * merge_s + 120)
        self.event("rotate", f"generation {R['target']}: {msg}; timeouts: merge {R['merge_timeout']:.0f}s, copy {R['copy_timeout']:.0f}s")
        return True

    def merge_plan(self, old):
        """For every unit with several old replicas, the replica that merges the others into itself,
        balancing the merge traffic over nodes. -> ({wid: (merger, {u: [other addrs]})}, {host: bytes in})"""
        jobs, load = {}, {}
        for u in sorted(range(self.U), key=lambda u: -unit_params(self.cfg, u)):
            hs = [w for w in old if w["start"] <= u < w["end"]]
            if len(hs) < 2:
                continue
            m = min(hs, key=lambda w: load.get(w["host"], 0))
            load[m["host"]] = load.get(m["host"], 0) + unit_params(self.cfg, u) * 12 * (len(hs) - 1)
            jobs.setdefault(m["wid"], (m, {}))[1][str(u)] = [w["addr"] for w in hs if w is not m]
        return jobs, load

    def rot_merge(self, old):
        """Old side, before the copy: for every unit with several replicas, one replica averages the
        others into itself. -> {u: (merger addr, [other addrs])}, or None if a merger did not answer
        (its copy may be half-way: the switch is cancelled rather than averaging it a second time)."""
        from concurrent.futures import ThreadPoolExecutor
        jobs, _ = self.merge_plan(old)
        if not jobs:
            return {}
        timeout = self.rot.get("merge_timeout") or self.args.rotate_handover_timeout
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            res = list(ex.map(lambda j: (j, self._try(j[0]["addr"], {"op": "merge_replicas", "units": j[1]}, timeout)),
                              jobs.values()))
        out = {}
        for (m, units_), r in res:
            if not r or not r.get("ok"):
                return None
            # the merger holds a valid average of what it could merge (per-tensor counts); every other
            # replica still gives its gradient. Never re-average the merger with them (double counting).
            for u, others in units_.items():
                out[int(u)] = (m["addr"], others)
        return out

    def rot_handover(self, R):
        from concurrent.futures import ThreadPoolExecutor
        R["state"], t0 = "handover", time.time()          # from here no micro-batch runs: the real pause
        with self.lock:
            old = [w for w in self.live() if w.get("gen", 0) == self.gen]
            new = [w for w in self.workers.values() if w.get("gen") == R["target"] and w["status"] == "standby"]
        # partial gradient accumulations are NOT stepped early: the new holders receive them
        # with the state (summed over replicas) and finish the step themselves
        with self.lock:
            srcs = {str(u): [w["addr"] for w in sorted(
                        [w for w in old if w["start"] <= u < w["end"]],
                        key=lambda w: -w["stats"].get("steps", {}).get(str(u), 0))] for u in range(self.U)}
        missing = [u for u, a in srcs.items() if not a]
        if missing:
            return self.rot_abort(f"units {missing[:6]} have no live holder to copy from")
        prog = self.rows_done / max(1, self.total_rows)
        # replicas averaged on the old side first: the new holders then copy ONE state per unit
        t_m = time.time()
        merged = self.rot_merge(old) if self.args.rotate_merge == "avg" else {}
        R["merge_s"] = time.time() - t_m
        if merged is None:
            return self.rot_abort("merging the old replicas failed (a merger did not answer)")
        timeout = R.get("copy_timeout") or self.args.rotate_handover_timeout

        def src_for(u):
            if u in merged:
                m, others = merged[u]
                return {"from": [m], "grads": others}
            return srcs[str(u)]

        def go(w):
            r = self._try(w["addr"], {"op": "handover", "sources": {str(u): src_for(u) for u in range(w["start"], w["end"])},
                                      "progress": prog, "merge": self.args.rotate_merge == "avg"}, timeout)
            return w, r
        with ThreadPoolExecutor(max_workers=max(1, len(new))) as ex:
            res = list(ex.map(go, new))
        ok = [w for w, r in res if r and r.get("ok")]
        if set(u for w in ok for u in range(w["start"], w["end"])) != set(range(self.U)):
            bad = [w["wid"] for w, r in res if not (r and r.get("ok"))]
            return self.rot_abort(f"handover failed on {bad}")
        tb = self.args.target_batch
        with self.lock:
            if self.done:                    # training ended during the copy: the old pipeline does the final save
                for w in new:
                    w["status"] = "retired"
                self.barrier = None
                R.update(state="idle", target=None, t=0.0)
                self.event("rotate", "training finished during the switch: generation "
                                     f"{self.gen} keeps the final checkpoint")
                return
            now = time.time()
            for w, r in res:
                if w in ok:
                    w["status"], w["last_hb"] = "ready", now
                    w["stats"]["steps"] = r.get("steps", {})
                else:
                    w["status"] = "retired"
            for w in old:
                w["status"] = "retired"
            prev, self.gen = self.gen, R["target"]
            for w in old:                    # checkpoint requests not yet picked up -> the new holders
                for u in self.pending_save.pop(w["wid"], ()):
                    hs = self.holders(u)
                    if hs:
                        self.pending_save.setdefault(hs[0]["wid"], set()).add(u)
            self.barrier = None
            step = self.rows_done // tb
            stages = chain_stages([(w["start"], w["end"]) for w in ok], self.U)
            gpus = {}
            for w in ok:
                gpus[w["gpu"]] = gpus.get(w["gpu"], 0) + 1
            every = self.rot_every()
            R["hist"].append({"gen": self.gen, "t": now, "step": step, "workers": len(ok), "stages": stages,
                              "cap": R["cap"], "gpus": gpus, "pause_s": round(now - t0, 1),
                              "drain_s": round(t0 - R["t_drain"], 1), "handover_s": round(now - t0, 1), "wait_s": round(R["t_drain"] - R["t"], 1),
                              "old_workers": len(old), "est_t_mb": (R.get("plan") or {}).get("t_mb"),
                              "merge_s": round(R.get("merge_s", 0), 1), "est_copy_s": R.get("est_copy_s"),
                              "est_merge_s": R.get("est_merge_s"),
                              "link_mb_s": R.get("link_mb_s"), "merged_units": len(merged),
                              "copied_gb": round(sum((r or {}).get("bytes", 0) for _, r in res) / 1e9, 2),
                              "n_cpu": sum(1 for w in ok if self.dev_kind(w) == "cpu")})
            R.update(state="idle", target=None, next_check=step + (every or 10 ** 9), t=0.0, msg="", slots=[])
            self.event("rotate", f"step {step}: pipeline generation {self.gen} took over: {len(ok)} device(s) in "
                                 f"{stages} stage(s) ({', '.join(f'{n}x {g}' for g, n in gpus.items())}); "
                                 f"{len(old)} worker(s) of generation {prev} retired; finishing the step took "
                                 f"{t0 - R['t_drain']:.1f}s, training stopped {now - t0:.1f}s (state copy; "
                                 f"{len(merged)} replicated unit(s) merged on the old side in {R.get('merge_s', 0):.1f}s)")

    def rot_abort(self, why):
        R = self.rot
        with self.lock:
            for w in self.workers.values():
                if w.get("gen") == R["target"] and w["status"] in ("standby", "loading"):
                    w["status"] = "retired"
            self.barrier = None
            step = self.rows_done // self.args.target_batch
            tgt = R["target"]
            # GPUs were submitted but the generation did not come together: wait N steps before trying
            # again (no submit/cancel churn); "not enough GPUs" checks stay at every step
            R.update(state="idle", target=None, next_check=step + max(1, self.rot_every()), t=0.0, slots=[])
        if tgt is not None:
            self.pool.abort(tgt)
        self.event("rotate", f"rotation to generation {tgt} cancelled: {why}; generation {self.gen} goes on")

    def _try(self, addr, meta, timeout):
        try:
            r, _, _, _ = rpc(addr, meta, timeout=timeout)
            return r
        except Exception as e:
            log(f"{meta['op']} on {addr} failed: {e}")
            return None

    # --------------------------------------------------------------- snapshot --
    def snapshot(self):
        with self.lock:
            now = time.time()
            # throughput over the last 30 s
            tok_s = 0.0
            if len(self.tput) >= 2:
                old = next((p for p in self.tput if now - p[0] <= 30), self.tput[0])
                tok_s = (self.tput[-1][1] - old[1]) / max(1e-3, now - old[0]) if now - self.tput[-1][0] < 60 else 0
            frac = self.rows_done / max(1, self.total_rows)
            rate_rows = tok_s / self.train.seq if tok_s else 0
            eta = (self.total_rows - self.rows_done) / rate_rows if rate_rows else None
            # throughput history: tokens/s over 30 s windows, one point every ~10 s
            th, pts = [], list(self.tput)
            if pts:
                j = 0
                for i in range(0, len(pts)):
                    while pts[i][0] - pts[j][0] > 30:
                        j += 1
                    if i == len(pts) - 1 or not th or pts[i][0] - th[-1][0] >= 10:
                        span = pts[i][0] - pts[j][0]
                        th.append((round(pts[i][0], 1), round((pts[i][1] - pts[j][1]) / span, 1) if span > 1 else 0.0))
            lh = self.loss_hist
            stride = max(1, len(lh) // 1500)
            workers = []
            for w in sorted(self.workers.values(), key=lambda w: (w["start"], w["wid"])):
                if w["status"] in ("dead", "left") and now - w["last_hb"] > (60 if w.get("gen", 0) < self.gen else 600):
                    continue
                s = w["stats"]
                steps = list((s.get("steps") or {}).values()) or [0]
                workers.append({
                    "wid": w["wid"], "host": w["host"], "gpu": w["gpu"], "partition": w["partition"],
                    "job": w["job"], "start": w["start"], "end": w["end"], "status": w["status"], "gen": w.get("gen", 0),
                    "banned": max(0, self.banned.get(w["wid"], 0) - now), "mem": w["mem"],
                    "mem_alloc": s.get("mem_alloc"), "mem_peak": s.get("mem_peak"), "util": s.get("util"),
                    "busy": w.get("busy_frac", 0), "power": s.get("power_w"), "temp": s.get("temp_c"),
                    "fwd_ms": s.get("fwd_ms"), "bwd_ms": s.get("bwd_ms"), "ms_pw": w["ms_pw"],
                    "inflight": w["inflight"], "queue": s.get("queue", 0), "stale": s.get("stale"),
                    "stale_max": s.get("stale_max"), "steps_min": min(steps), "steps_max": max(steps),
                    "loss": s.get("loss"), "gnorm": s.get("gnorm"), "lr": s.get("lr"),
                    "rate_in": w["rate_in"], "rate_out": w["rate_out"], "tflops": w["tflops"], "bf16": w["bf16"],
                    "uptime": s.get("uptime"), "done_mb": w["done_mb"], "fwd": s.get("fwd"), "bwd": s.get("bwd"),
                    "avg_rounds": s.get("avg_rounds"), "fails": w["fails"], "cache_miss": s.get("cache_miss"),
                    "age": now - w["last_hb"], "hist": list(w["hist"])[-60:],
                    "manual": bool(w.get("manual")), "excluded": bool(w.get("excluded"))})
            units = []
            for u in range(self.U):
                hs = [w["wid"] for w in self.live() if w["start"] <= u < w["end"]]
                ck = self.ckpt_index.get(str(u))
                units.append({"u": u, "name": unit_name(self.cfg, u), "w8": round(self.w8[u], 2),
                              "holders": hs, "ckpt_steps": ck["steps"] if ck else None,
                              "ckpt_age": now - ck["time"] if ck else None})
            infl = [{"mb": m["mb"], "route": m["route"], "seg": m["seg"], "phase": m["phase"],
                     "age": now - m["t0"]} for m in self.inflight.values()]
            gpus = {}
            for w in self.live():
                gpus[w["gpu"]] = gpus.get(w["gpu"], 0) + 1
            return {
                "run": {"name": os.path.basename(os.path.abspath(self.args.run_dir)), "t0": self.t0, "now": now,
                        "status": self.status, "model": os.path.basename(self.args.model_dir.rstrip("/")),
                        "n_units": self.U, "seq": self.train.seq, "mb_seqs": self.args.mb_seqs,
                        "hparams": self.hparams, "coord": my_host(), "epochs": self.args.epochs},
                "progress": {"rows_done": self.rows_done, "rows_total": self.total_rows, "frac": frac,
                             "epoch": self.epoch, "eta_s": eta, "tokens": self.tokens_done,
                             "loss_tokens": self.loss_tokens_done},
                "kpi": {"loss_ema": self.loss_ema, "eval": self.eval_hist[-1][2] if self.eval_hist else None,
                        "tok_s": tok_s, "dropped": self.dropped, "inflight": len(self.inflight),
                        "inflight_limit": self.current_limit(), "workers": len(self.live()), "gpus": gpus,
                        "bytes_sent": self.bytes_sent, "bytes_recv": self.bytes_recv, "mb": self.mb_counter},
                "loss": lh[::stride][-1500:] + (lh[-1:] if lh else []),
                "steps": self.step_hist[::max(1, len(self.step_hist) // 3000)][-3000:]
                         + (self.step_hist[-1:] if len(self.step_hist) > 3000 else []),
                "tput": th[-500:],
                "eval": self.eval_hist,
                "workers": workers, "units": units, "inflight": infl,
                "events": list(self.events)[-120:],
                "impacts": {"done": [{k: m.get(k) for k in ("what", "t", "before", "after", "delta_pct")}
                                     for m in self.impact_log[-20:]],
                            "pending": [{"what": m["what"], "t": m["t"], "before": m["before"],
                                         "left_s": max(0, self.args.impact_window - (now - m["t"]))} for m in self.impacts]},
                "rotation": {"every": self.rot_every(), "pool": getattr(self, "pool", None) and self.pool.kind,
                             "gen": self.gen, "state": self.rot["state"], "target": self.rot["target"],
                             "step": self.rows_done // self.args.target_batch, "next_check": self.rot["next_check"],
                             "msg": self.rot["msg"], "cap": self.rot["cap"], "hist": self.rot["hist"][-50:],
                             "stages": chain_stages([(w["start"], w["end"]) for w in self.live()], self.U),
                             "barrier": self.barrier, "since": now - self.rot["t"] if self.rot["t"] else None,
                             "plan": self.rot.get("plan"), "t_cur": self.current_t_mb(),
                             "learned": {k: round(v, 3) for k, v in self.learned_speed().items()},
                             "stall_s": now - self.stall_since if self.stall_since else None,
                             "rescues": self.rescue["count"], "rescue_msg": self.rescue["msg"],
                             "links": {k: round(v) for k, v in self.link_mb_s.items()},
                             "est_copy_s": self.rot.get("est_copy_s"), "copy_timeout": self.rot.get("copy_timeout")},
            }

    # -------------------------------------------------------------- dashboard --
    def http(self):
        coord = self
        html_path = os.path.join(HERE, "dashboard.html")

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                if isinstance(body, (dict, list)):
                    body = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _route(self, method):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else b""
                if method == "GET" and u.path in ("/", "/index.html"):
                    with open(html_path, "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if method == "GET" and u.path == "/api/state":
                    return self._send(200, coord.snapshot())
                if u.path == "/api/set":                     # in-flight micro-batches (needs the key)
                    if not coord.control.authorized(self.headers, q):
                        return self._send(403, {"error": "control key required"})
                    if "inflight" in q:
                        coord.inflight_limit = max(0, int(q["inflight"][0]))
                        coord.event("control", f"in-flight micro-batches set to "
                                               f"{coord.inflight_limit or 'auto'} from the dashboard")
                    return self._send(200, {"ok": True})
                r = coord.control.api(method, u.path, q, self.headers, body)
                if r is not None:
                    return self._send(*r)
                return self._send(404, b"not found", "text/plain")

            def do_GET(self):
                self._route("GET")

            def do_POST(self):
                self._route("POST")

        port = self.args.http_port
        for p in [port] + [0]:
            try:
                srv = ThreadingHTTPServer(("0.0.0.0", p), H)
                break
            except OSError:
                continue
        self.http_port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    # -------------------------------------------------------------------- run --
    def run(self):
        os.makedirs(self.args.run_dir, exist_ok=True)
        _, port = serve(self.args.port, self.handle)
        from control import Control, dashboard_url
        self.control = Control(self.args.run_dir, self.args.model_dir, self.args.data_dir, who="coordinator",
                               done_fn=lambda: self.done)
        self.http()
        addr = f"{rpc_host()}:{port}"
        atomic_write_json(os.path.join(self.args.run_dir, "run_config.json"),
                          {**vars(self.args), "model_dir": os.path.abspath(self.args.model_dir),
                           "data_dir": os.path.abspath(self.args.data_dir)})
        with open(os.path.join(self.args.run_dir, "coord.addr"), "w") as f:
            f.write(addr)
        url_path = os.path.join(self.args.run_dir, "dashboard.url")
        fd = os.open(url_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # contains the control key
        with os.fdopen(fd, "w") as f:
            f.write(dashboard_url(my_host(), self.http_port, self.control.key) + "\n")
        os.chmod(url_path, 0o600)
        self.event("start", f"coordinator at {addr}, dashboard http://{my_host()}:{self.http_port}/ ; "
                            f"{self.train.n} train rows x {self.args.epochs} epoch(s), "
                            f"{self.U} units, micro-batch {self.args.mb_seqs}x{self.train.seq} tokens")
        from rotation import make_pool
        self.pool = make_pool(self, self.args.rotate_pool, self.args.rotate_local_args)

        def seed(st):
            st["rotate_every"], st["rotate_caps"] = self.args.rotate_every, self.args.rotate_caps
            st["rotate_slower_ok"], st["rescue_after"] = self.args.rotate_slower_ok, self.args.rescue_after
            st["rotate_copy_max"], st["rotate_copy_target"] = self.args.rotate_copy_max, self.args.rotate_copy_target
            if self.args.no_cpus:
                st["use_cpus"] = False
            if self.args.rotate_every and st.get("enabled"):
                st["enabled"] = False         # rotation fetches the GPUs itself; harvesting would take them first
                self.control.log(st, f"rotation every {self.args.rotate_every} steps: periodic fetching turned OFF",
                                 "settings")
        self.control.update(seed)
        threading.Thread(target=self.housekeeping_loop, daemon=True).start()
        threading.Thread(target=self.eval_loop, daemon=True).start()
        threading.Thread(target=self.rotation_loop, daemon=True).start()
        for k in range(self.args.max_inflight):
            threading.Thread(target=self.trainer_loop, args=(k,), daemon=True).start()
        while not (self.done and self.status == "finished"):
            time.sleep(1)
        self.save_progress()
        atomic_write_json(os.path.join(self.args.run_dir, "state.json"), self.snapshot())
        try:
            os.remove(os.path.join(self.args.run_dir, "coord.addr"))   # no worker may join a finished run
        except FileNotFoundError:
            pass
        log(f"finished; dashboard stays up {self.args.linger:.0f}s")
        time.sleep(self.args.linger)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--http-port", type=int, default=8080)
    # data / schedule
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-rows", type=int, default=0, help="stop after N sequences (overrides epochs)")
    ap.add_argument("--mb-seqs", type=int, default=1, help="sequences per micro-batch")
    ap.add_argument("--inflight", type=int, default=0, help="micro-batches in flight (0 = auto: 2 x workers)")
    ap.add_argument("--max-inflight", type=int, default=64)
    # optimizer (sent to every worker)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=20, help="per-unit optimizer steps of warm-up")
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--target-batch", type=int, default=32, help="sequences per optimizer step (per unit)")
    ap.add_argument("--nesterov", action="store_true", help="NAdam (course brick 6) instead of AdamW")
    ap.add_argument("--avg-every", type=int, default=4, help="unit steps between gossip-averaging rounds")
    ap.add_argument("--n-shards", type=int, default=4, help="each round averages 1/n of a unit")
    # planner / router
    ap.add_argument("--max-units", type=int, default=12, help="max units per worker (forces a pipeline)")
    ap.add_argument("--worker-cache", type=int, default=8)
    ap.add_argument("--hop-ms", type=float, default=15.0, help="router's cost of one network hop")
    ap.add_argument("--ttl", type=float, default=8.0)
    ap.add_argument("--load-timeout", type=float, default=1800)
    ap.add_argument("--ban-s", type=float, default=15.0)
    ap.add_argument("--rpc-timeout", type=float, default=300.0)
    # eval / ckpt
    ap.add_argument("--eval-every", type=int, default=512, help="sequences between evals")
    ap.add_argument("--eval-rows", type=int, default=64)
    ap.add_argument("--ckpt-every", type=float, default=1800, help="seconds")
    ap.add_argument("--linger", type=float, default=600)
    # simulated internet on the trainers' uplink
    ap.add_argument("--mbps", type=float, default=0)
    ap.add_argument("--latency-ms", type=float, default=0)
    ap.add_argument("--threads", type=int, default=4)
    # pipeline generations (rotation.py)
    ap.add_argument("--rotate-every", type=int, default=0,
                    help="every N training steps (N x target-batch sequences) move to a new pipeline on the "
                         "GPUs free at that moment (0 = off; also settable from the Control page)")
    ap.add_argument("--rotate-caps", default="auto",
                    help="'auto' = split by GPU memory (max-units cap), or e.g. '4,8,12': each generation "
                         "picks another max-units-per-GPU, so the number of stages changes")
    ap.add_argument("--rotate-pool", default="slurm", help="'slurm' or 'local:LO:HI' (CPU test pool)")
    ap.add_argument("--rotate-local-args", default="", help="extra worker.py args for the local pool")
    ap.add_argument("--rotate-wait", type=float, default=1800, help="give up a new generation after this (s)")
    ap.add_argument("--rotate-grace", type=float, default=60,
                    help="once the new generation covers all units, wait this long for its other workers")
    ap.add_argument("--rotate-handover-timeout", type=float, default=1800)
    ap.add_argument("--rotate-slower-ok", type=float, default=0.0,
                    help="scheduled switch only if the new pipeline is at most this many times slower than the "
                         "current one (0 = always switch: the old compute is treated as gone)")
    ap.add_argument("--rescue-after", type=float, default=90,
                    help="rotation mode: units uncovered this long -> submit whatever compute holds them (0 = off)")
    ap.add_argument("--rescue-wait", type=float, default=300, help="seconds between two rescue submissions")
    ap.add_argument("--impact-window", type=float, default=120,
                    help="seconds of throughput compared before / after including or excluding a worker by hand")
    ap.add_argument("--rotate-copy-max", type=float, default=900,
                    help="cancel a switch whose measured state copy would take longer than this (s, 0 = no limit)")
    ap.add_argument("--rotate-probe-mb", type=int, default=128, help="test blob per source for the bandwidth probe")
    ap.add_argument("--rotate-copy-target", type=float, default=300,
                    help="if one node would take longer than this to receive its state, spread the next "
                         "generation over more nodes (uses the measured link speeds)")
    ap.add_argument("--no-cpus", action="store_true", help="never put CPU nodes in a pipeline (also a Rotation page setting)")
    ap.add_argument("--rotate-merge", choices=["avg", "best"], default="avg",
                    help="a unit with several replicas: average them, or take the one with the most steps")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.run_dir, exist_ok=True)
    Coordinator(args).run()


if __name__ == "__main__":
    main()
