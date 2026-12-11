"""
stage.py - one pipeline stage of the Axiom step engine (AXIOM_PLAN.md 3.1): units [start, end) of the frozen
base model + their LoRA adapters, served over the swarm's RPC.

A step is synchronous: the leader sends every micro-batch of step t (forward, then backward), each
micro-batch's adapter gradient goes to its own slot, and 'apply' sums the slots in micro-batch order, clips
per unit and runs AdamW with the step's learning rate. Nothing of step t+1 is accepted before 'apply' of t.

    python axiom/stage.py --model-dir M --start 0 --end 13 --hparams axiom/hparams.example.json [--device cuda]

RPC ops: info, init, set_state, get_state, fwd, bwd, apply, hashes, abort.
"""
import argparse
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json  # noqa: E402

import torch  # noqa: E402

import engine as E  # noqa: E402
from common import my_host, rpc_host, serve  # noqa: E402
from model import MCfg  # noqa: E402


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [stage] {msg}", flush=True)


class Stage:
    def __init__(self, args):
        self.args = args
        self.hp = json.load(open(args.hparams))
        self.cfg = MCfg.from_dir(args.model_dir)
        self.U = self.cfg.n_units
        self.dev = torch.device(args.device)
        self.cap = E.precision_for(self.dev)         # what this hardware can run: 'bf16' (Ampere+) or 'fp32'
        self.gpu = torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else f"cpu-{torch.get_num_threads()}t"
        self.mem = (torch.cuda.get_device_properties(self.dev).total_memory if self.dev.type == "cuda"
                    else int((args.mem_gb or 16) * 1e9))
        self.lock = threading.Lock()                 # one micro-batch computes at a time on this stage
        self.t = 0                                   # the step this stage is in
        self.slots, self.cache = {}, {}              # mb -> {u: {name: grad}};  mb -> (x, pos)
        self.loss = {}
        self.a = self.b = None
        self.span, self.prec, self.owner = None, None, None
        if args.start is not None:
            self.load(args.start, args.end, self.cap if args.precision == "auto" else args.precision)

    def load(self, a, b, prec):
        """(Re)build this worker as the stage holding units [a, b) in precision `prec` (a leader recruits it)."""
        if (a, b, prec) == (self.a, self.b, self.prec):
            return
        if prec == "bf16" and self.cap != "bf16":
            raise ValueError(f"{self.gpu} cannot run bf16")
        self.span = None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        self.a, self.b, self.prec = a, b, prec
        self.span = E.build_span(self.cfg, self.args.model_dir, a, b, self.dev, prec, self.hp["lora"],
                                 seed=int(self.hp.get("seed", 0)))
        self.st = {u: E.UnitState(self.span, u) for u in range(a, b)}
        self.init_state = self.export()              # seeded adapters, zero moments: what 'init' restores
        self._reset_step(0)
        log(f"units [{a},{b}) on {self.dev} ({self.gpu}, {prec}), LoRA {self.hp['lora']} "
            f"({sum(p.numel() for u in self.st for _, p in E.lora_params(self.span, u)):,} trainable)")

    # ------------------------------------------------------------ state --
    def export(self, units=None):
        out, steps = {}, {}
        for u in (units or range(self.a, self.b)):
            t, s = E.export_unit(self.span, self.st[u])
            out.update(t); steps[str(u)] = s
        return out, steps

    def hashes(self):
        tens, steps = self.export()
        return {str(u): E.unit_hash(tens, u, steps[str(u)]) for u in range(self.a, self.b)}

    def _reset_step(self, t):
        self.t, self.slots, self.cache, self.loss = t, {}, {}, {}
        for _, p in self.span.named_parameters():
            p.grad = None

    # ------------------------------------------------------------- ops --
    def handle(self, meta, t):
        op = meta.get("op")
        if op == "info":
            return {"ok": True, "start": self.a, "end": self.b, "U": self.U, "device": str(self.dev),
                    "host": my_host(), "t": self.t, "lora": self.hp["lora"], "prec": self.prec, "gpu": self.gpu,
                    "threads": torch.get_num_threads(), "cap": self.cap, "mem": self.mem, "owner": self.owner,
                    "max_units": self.args.max_units}, None
        if op == "load":                                   # recruited by a leader for units [a, b)
            with self.lock:
                try:
                    self.load(int(meta["a"]), int(meta["b"]), meta["prec"])
                except (ValueError, RuntimeError) as e:
                    self.span, self.a, self.b, self.prec = None, None, None, None
                    return {"error": f"load failed: {e}"}, None
                self.owner = meta.get("leader")
            return {"ok": True, "start": self.a, "end": self.b, "prec": self.prec}, None
        if self.span is None:
            return {"error": "idle worker: no units loaded"}, None
        if op == "init":                                   # fresh adapters (seeded) and zero moments
            with self.lock:
                tens, steps = self.init_state
                for u in range(self.a, self.b):
                    self.st[u] = E.UnitState(self.span, u)
                    if self.st[u].names:
                        E.import_unit(self.span, self.st[u], tens, 0)
                self._reset_step(int(meta.get("t", 0)))
            return {"ok": True, "hashes": self.hashes()}, None
        if op == "set_state":                              # theta_t from the owner / the previous leader
            with self.lock:
                for u in range(self.a, self.b):
                    if self.st[u].names:
                        E.import_unit(self.span, self.st[u], t, meta["steps"][str(u)])
                    else:
                        self.st[u].step = int(meta["steps"].get(str(u), 0))
                self._reset_step(int(meta["t"]))
                h = self.hashes()
            want = meta.get("expect") or {}
            bad = [u for u, x in want.items() if x != h.get(u)]
            if bad:
                return {"error": f"state hash mismatch on units {bad} after set_state"}, None
            return {"ok": True, "hashes": h}, None
        if op == "set_state_t":                            # keep the state, move to step t (state already theta_t)
            with self.lock:
                self._reset_step(int(meta["t"]))
                return {"ok": True, "hashes": self.hashes()}, None
        if op == "get_state":
            with self.lock:
                tens, steps = self.export([int(u) for u in meta.get("units", range(self.a, self.b))])
            return {"ok": True, "steps": steps, "t": self.t}, tens
        if op == "hashes":
            with self.lock:
                return {"ok": True, "hashes": self.hashes(), "t": self.t}, None
        if op == "abort":                                  # drop step t's partial work (leader retries)
            with self.lock:
                self._reset_step(self.t)
            return {"ok": True}, None
        if op in ("fwd", "bwd", "apply"):
            if int(meta["t"]) != self.t:
                return {"error": f"stage is at step {self.t}, got {op} for step {meta['t']}"}, None
            return getattr(self, "op_" + op)(meta, t)
        return {"error": f"bad op {op}"}, None

    def op_fwd(self, meta, t):
        mb = int(meta["mb"])
        x, pos = t["x"].to(self.dev), t["pos"].to(self.dev)
        with self.lock:
            if self.b == self.U:                           # head stage: loss + backward now
                y, m = t["y"].to(self.dev), t["m"].to(self.dev)
                loss, n, g = E.stage_head(self.span, x, pos, self.a, self.b, y, m, meta["T_step"], self.dev)
                self.slots[mb] = E.take_grads(self.span, range(self.a, self.b))
                self.loss[mb] = (loss, n)
                return {"ok": True, "loss_sum": loss, "n": n}, ({"g": g.cpu()} if g is not None else {})
            h = E.stage_forward(self.span, x, pos, self.a, self.b, self.dev)
            self.cache[mb] = (x, pos)
        return {"ok": True}, {"h": h.cpu()}

    def op_bwd(self, meta, t):
        mb = int(meta["mb"])
        with self.lock:
            if mb not in self.cache:
                return {"error": f"no forward cached for mb {mb} of step {self.t}"}, None
            x, pos = self.cache.pop(mb)
            g = E.stage_backward(self.span, x, pos, self.a, self.b, t["g"].to(self.dev), self.dev)
            self.slots[mb] = E.take_grads(self.span, range(self.a, self.b))
        return {"ok": True}, ({"g": g.cpu()} if g is not None else {})

    def op_apply(self, meta, t):
        n_mb, lr = int(meta["n_mb"]), float(meta["lr"])
        hp = dict(self.hp, **(meta.get("hp") or {}))
        with self.lock:
            missing = [i for i in range(n_mb) if i not in self.slots]
            if missing:
                return {"error": f"step {self.t}: no gradient for micro-batches {missing[:10]}"}, None
            norms = {}
            for u in range(self.a, self.b):
                names = self.st[u].names
                if not names:
                    self.st[u].step += 1
                    continue
                grads = E.reduce_slots({i: self.slots[i][u] for i in range(n_mb)}, n_mb, names)
                norms[str(u)] = E.clip_unit(grads, names, float(hp.get("clip", 0) or 0))
                E.adamw_step(self.span, self.st[u], grads, lr, hp)
            loss = sum(v[0] for v in self.loss.values())
            self._reset_step(self.t + 1)
            h = self.hashes()
        return {"ok": True, "hashes": h, "gnorm": norms, "loss_sum": loss}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--start", type=int, default=None, help="omit: an idle worker that a leader recruits")
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--mem-gb", type=float, default=0, help="CPU worker: memory it offers")
    ap.add_argument("--max-units", type=int, default=0, help="tests: hold at most this many units")
    ap.add_argument("--hparams", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"],
                    help="auto: bf16 on GPUs with compute capability >= 8, else fp32 (committed; the replay emulates it)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--addr-file", default=None, help="write host:port here once serving")
    args = ap.parse_args()
    E.set_determinism(args.threads or None)
    stage = Stage(args)
    _, port = serve(args.port, stage.handle)
    addr = f"{rpc_host()}:{port}"
    log(f"serving at {addr}")
    if args.addr_file:
        tmp = args.addr_file + ".tmp"
        open(tmp, "w").write(addr)
        os.replace(tmp, args.addr_file)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
