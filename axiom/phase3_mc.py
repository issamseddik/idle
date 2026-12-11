"""
phase3_mc.py - does owner.py behave as the theory says? (AXIOM_PLAN.md phase 3 'done when')

Drives the REAL Owner.delegated_step (weighted leader draw, commitment verification, audit coin after the
commitment, penalties, exclusion at K, re-prescription after a rejection) many times until the last malicious
identity is excluded, with the network parts replaced by instant stubs:
  - the leader returns a validly signed commitment at once (tiny fake states);
  - the audit rejects a malicious step with probability delta and an honest one with probability eps.
Persistent strategy: a malicious identity attacks every step it leads.

Compared with theory.py / the paper:
  E[N_M] = fK/(v delta)           (Thm 1 i; equality for the persistent strategy, exact detection)
  E[N_a] = fK(1 - v delta)/(v delta)
  K = 1, eps = 0: E[t_col] = ((n - f) H_f + f)/(v delta)   (Prop. 3 equality case); K > 1: <= the bound

    python axiom/phase3_mc.py --work DIR   (needs phase3_test's tiny model and data in DIR)
"""
import argparse
import json
import math
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402
import identity as ID  # noqa: E402
import owner as O  # noqa: E402
import theory  # noqa: E402
from phase3_test import approve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/axiom_phase3")
    ap.add_argument("--runs", type=int, default=1000)
    args = ap.parse_args()
    model, data_dir, hp_path = (os.path.join(args.work, x) for x in ("tiny_model", "data256", "hparams.json"))
    run = os.path.join(args.work, "mc")
    shutil.rmtree(run, ignore_errors=True)
    approve(run, model, data_dir, hp_path, {"n": 20, "f": 2, "U": 100000, "beta": 0.05, "require_worthwhile": False})
    n, f = 20, 2
    ids = [f"T{i:02d}" for i in range(n)]
    mal = set(ids[:f])
    own = O.Owner(run, {i: "stub" for i in ids}, replay_threads=2, timeout=5, seed=0)
    U = own.replayer.U
    for i in ids:
        own.reg.admit(i)
    rng = random.Random(12345)
    state = {"attacked": False}

    def fake_rpc(addr, meta, tensors=None, timeout=0, **kw):
        if meta["op"] == "lead":
            i, spec = meta["ident"], meta["spec"]
            steps = {str(u): spec["D"] + 1 for u in range(U)}
            uh = {str(u): E.unit_hash({}, u, steps[str(u)]) for u in range(U)}
            route = [{"addr": "x", "a": 0, "b": U, "prec": "fp32"}]
            c = {"t": spec["t"], "D": spec["D"], "leader": i, "route": route, "cuts": [],
                 "batch_digest": meta["prescribed_digest"], "hparams_sha256": spec["hparams_sha256"], "lr": spec["lr"],
                 "n_mb": len(spec["rows"]) // own.mb, "root_in": meta["root_in"],
                 "root_out": E.merkle_root([uh[str(u)] for u in range(U)]), "unit_hashes": uh, "loss": 0.0}
            state["attacked"] = i in mal
            return {"ok": True, "commitment": ID.signed(own.reg.key(i), c), "attacked": i in mal}, {}, 0, 0
        raise AssertionError(meta)

    def fake_deliver(i, t, units, why):
        return {}, {str(u): own.D + 1 for u in range(U)}

    def fake_pots(theta, spec, route, committed, steps_c, hashes_c):
        p = delta if state["attacked"] else eps
        rej = rng.random() < p
        return (not rej), (1.0 if rej else 0.0), 0.0, "stub oracle", None

    O.rpc = fake_rpc
    own.deliver, own.pots = fake_deliver, fake_pots
    own.store.get = lambda root: {"tensors": {}, "steps": {}, "hashes": {}}
    own.store.prune = lambda keep: None
    own.prescribed_digest = lambda rows: "prescribed"
    own.store.put = lambda *a, **k: None
    own.write_state = lambda done=False: None
    own.ledger = lambda e: None
    ok = True
    for (v, K, delta, eps, S) in ((0.3, 1, 1.0, 0.0, 0.5), (0.3, 2, 1.0, 0.0, 0.5), (0.5, 1, 0.9, 0.0, 0.5)):
        NM, NA, TC = [], [], []
        for r in range(args.runs):
            own.v, own.K, own.S = v, K, S
            own.W = {i: 1.0 for i in ids}; own.rej = {i: 0 for i in ids}; own.leads = {i: 0 for i in ids}
            own.excluded, own.t, own.D = set(), 0, 0
            nm = na = 0
            while not mal <= own.excluded:
                i = own.draw_leader()
                before = own.D
                own.delegated_step(i)
                if i in mal:
                    nm += 1
                    na += own.D - before
                if own.t > 100000:
                    raise RuntimeError("no collapse")
            NM.append(nm); NA.append(na); TC.append(own.t)
        vd = v * delta
        e_nm, e_na = f * K / vd, f * K * (1 - vd) / vd
        hf = sum(1 / k for k in range(1, f + 1))
        e_tc = ((n - f) * hf + f) / vd if K == 1 else None
        b_tc = n * K * hf / ((1 - S) ** (K - 1) * vd)
        m = lambda xs: sum(xs) / len(xs)
        se = lambda xs: (sum((x - m(xs)) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) ** 0.5
        okk = abs(m(NM) - e_nm) < 4 * se(NM) and abs(m(NA) - e_na) < 4 * se(NA) and \
            (abs(m(TC) - e_tc) < 4 * se(TC) if e_tc else m(TC) <= b_tc)
        ok &= okk
        print(f"  [{'PASS' if okk else 'FAIL'}] v={v} K={K} delta={delta}: "
              f"N_M {m(NM):.2f}±{se(NM):.2f} vs fK/(vδ) = {e_nm:.2f} | "
              f"N_a {m(NA):.2f}±{se(NA):.2f} vs {e_na:.2f} | "
              f"t_col {m(TC):.1f}±{se(TC):.1f} vs " + (f"{e_tc:.1f} (equality)" if e_tc else f"bound {b_tc:.1f}"),
              flush=True)
    print("phase 3 Monte Carlo:", "ALL PASS" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
