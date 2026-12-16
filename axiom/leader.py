"""
leader.py - drives ONE synchronous training step over a fixed route of stages (AXIOM_PLAN.md 3.1, 3.3).

    run_step(route, data, spec) -> {loss, root, unit_hashes, batch_digest, cuts, route, ...}

route: [{"addr": "host:port", "a": 0, "b": 13}, ...] contiguous over all units.
spec:  {"t": step, "rows": [dataset row ids of B_t], "mb_seqs": 1, "lr": float, "hp": {overrides}}

Micro-batches may run concurrently and in any order: each stage keeps one gradient slot per micro-batch and
'apply' sums them in index order, so the result (and its Merkle root) does not depend on scheduling.
`poison` (tests and experiments only) lets a malicious leader change what it actually feeds.
"""
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402
from common import rpc  # noqa: E402


def check_route(route, U):
    at = 0
    for s in route:
        if s["a"] != at or s["b"] <= s["a"]:
            raise ValueError(f"route not contiguous at unit {at}: {[(x['a'], x['b']) for x in route]}")
        at = s["b"]
    if at != U:
        raise ValueError(f"route ends at unit {at}, model has {U}")


def micro_batches(rows, mb_seqs):
    return [rows[i:i + mb_seqs] for i in range(0, len(rows), mb_seqs)]


def run_step(route, data, spec, inflight=4, poison=None, shuffle_seed=None, timeout=600, progress=None, trace=None, on_loss=None):
    """progress(done, total): called after every finished micro-batch (dashboards).
    on_loss(mb, loss): the token-mean loss of a micro-batch, as soon as it is known.
    trace(stage, mb, kind, t_start, t_end): every stage call, kind F (forward), L (last stage: forward + loss +
    backward), B (backward), A (apply the update); mb = -1 for A."""
    t0 = time.time()

    def call(k, mb, kind, addr, meta, tens=None):
        ts = time.time()
        if trace:
            trace(k, mb, kind, ts, None)
        out = rpc(addr, meta, tens, timeout=timeout)
        if trace:
            trace(k, mb, kind, ts, time.time())
        return out
    U = route[-1]["b"]
    check_route(route, U)
    t = int(spec["t"])
    mbs = micro_batches(list(spec["rows"]), int(spec.get("mb_seqs", 1)))
    fed = []
    for rows in mbs:
        tok, pos, y, m = E.batch_tensors(data, rows)
        if poison is not None:
            tok, pos, y, m = poison(tok, pos, y, m)
        fed.append((tok, pos, y, m))
    import torch
    T_step = float(sum(f[3].sum() for f in fed))
    digest = E.batch_digest(torch.cat([f[0] for f in fed]), torch.cat([f[1] for f in fed]),
                            torch.cat([f[2] for f in fed]), torch.cat([f[3] for f in fed]))
    losses = {}

    def one(i):
        tok, pos, y, m = fed[i]
        x = tok
        for k, s in enumerate(route[:-1]):
            r, out, _, _ = call(k, i, "F", s["addr"], {"op": "fwd", "t": t, "mb": i}, {"x": x, "pos": pos})
            x = out["h"]
        r, out, _, _ = call(len(route) - 1, i, "L", route[-1]["addr"], {"op": "fwd", "t": t, "mb": i, "T_step": T_step},
                            {"x": x, "pos": pos, "y": y, "m": m})
        losses[i] = (r["loss_sum"], r["n"])
        if on_loss:
            on_loss(i, r["loss_sum"] / max(1.0, r["n"]))
        g = out.get("g")
        for k in reversed(range(len(route) - 1)):
            r, out, _, _ = call(k, i, "B", route[k]["addr"], {"op": "bwd", "t": t, "mb": i}, {"g": g})
            g = out.get("g")
        if progress:
            progress(len(losses), len(mbs))

    order = list(range(len(mbs)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    with ThreadPoolExecutor(max(1, inflight)) as ex:
        list(ex.map(one, order))
    t_fb = time.time()
    lr, hp = float(spec["lr"]), spec.get("hp") or {}
    with ThreadPoolExecutor(len(route)) as ex:
        res = list(ex.map(lambda ks: call(ks[0], -1, "A", ks[1]["addr"],
                                          {"op": "apply", "t": t, "n_mb": len(mbs), "lr": lr, "hp": hp})[0],
                          enumerate(route)))
    hashes = {}
    for r in res:
        hashes.update(r["hashes"])
    return {
        "t": t, "loss": sum(v[0] for v in losses.values()) / max(1.0, T_step), "T_step": T_step,
        "mb_loss": [round(losses[i][0] / max(1.0, losses[i][1]), 4) for i in range(len(mbs))],
        "root": E.merkle_root([hashes[str(u)] for u in range(U)]), "unit_hashes": hashes,
        "batch_digest": digest, "cuts": [s["b"] for s in route[:-1]],
        "route": [{k: s[k] for k in ("addr", "a", "b", "prec", "gpu") if k in s} for s in route],
        "n_mb": len(mbs), "lr": lr, "seconds": time.time() - t0, "fb_seconds": t_fb - t0,
    }


def get_state(route, units=None):
    """theta (all units, or `units`) from the stages: (tensors, steps)."""
    tens, steps = {}, {}
    for s in route:
        want = [u for u in range(s["a"], s["b"]) if units is None or u in units]
        if not want:
            continue
        r, t, _, _ = rpc(s["addr"], {"op": "get_state", "units": want}, timeout=600)
        tens.update(t); steps.update(r["steps"])
    return tens, steps


def set_state(route, tens, steps, t, expect=None):
    """Load theta_t into the stages (each takes its units) and check the resulting unit hashes."""
    out = {}
    for s in route:
        mine = {k: v for k, v in tens.items() if s["a"] <= int(k.split("/", 1)[0]) < s["b"]}
        exp = {u: h for u, h in (expect or {}).items() if s["a"] <= int(u) < s["b"]}
        r, _, _, _ = rpc(s["addr"], {"op": "set_state", "t": t, "steps": steps, "expect": exp}, mine, timeout=600)
        out.update(r["hashes"])
    return out


def init_state(route, t=0):
    out = {}
    for s in route:
        out.update(rpc(s["addr"], {"op": "init", "t": t})[0]["hashes"])
    return out
