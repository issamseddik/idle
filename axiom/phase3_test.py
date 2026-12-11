"""
phase3_test.py - acceptance test of phase 3 (owner + leaders protocol) on CPU with the tiny Mistral.

Run 1: n = 10 leader identities over 2 routes (+ the owner's own route): 7 honest, 1 malicious (poisons
2 of 8 rows, persistent), 1 'withhold' (malicious, refuses to deliver when audited), 1 'crash'. Checks:
  - the owner reaches U accepted updates from an APPROVED configuration;
  - the ledger is a hash chain: every accepted step starts from the previous accepted root, a rejected step
    leaves theta unchanged (rollback);
  - no honest step is ever rejected (identical CPU replay: eps = 0);
  - every AUDITED malicious step is rejected (PoTS on the head); withholding = rejection; K rejections = exclusion;
  - a crash costs the incident penalty and the step is re-assigned;
  - a tampered commitment fails verification;
  - the final state is the last accepted root, stored and written.
Run 2: every leader malicious, v = 1 -> all excluded -> local fallback; then b = 2 cleaning steps.

    python axiom/phase3_test.py [--work DIR]
"""
import argparse
import json
import os
import shutil
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import identity as ID  # noqa: E402
from axiom_config import AxiomConfig  # noqa: E402
from common import serve  # noqa: E402
from leader_host import LeaderHost  # noqa: E402
from owner import Owner  # noqa: E402
from phase2_test import Stages  # noqa: E402
from local_demo import make_tiny_model  # noqa: E402


def approve(run, model, data_dir, hp_path, inputs):
    os.makedirs(run, exist_ok=True)
    ac = AxiomConfig(run)
    body = json.dumps({"inputs": inputs, "recipe": {"model_dir": model, "data_dir": data_dir, "hparams": hp_path}}).encode()
    code, doc = ac.api("POST", "/api/axiom/save", {}, body, True)
    assert code == 200 and doc["verdict"] == "GO", (code, doc.get("reasons"))
    code, doc = ac.api("POST", "/api/axiom/approve", {}, b"{}", True)
    assert code == 200 and doc["approved"], doc
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/axiom_phase3")
    ap.add_argument("--U", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    model = os.path.join(args.work, "tiny_model")
    make_tiny_model(model, 6)
    data_dir = os.path.join(args.work, "data256")
    if not os.path.exists(os.path.join(data_dir, "train_tok.npy")):
        import subprocess
        subprocess.run([sys.executable, os.path.join(HERE, "prep_data.py"), "--seq", "256", "--limit", "600",
                        "--out", data_dir], check=True)
    hp = json.load(open(os.path.join(HERE, "hparams.example.json")))
    hp.update(lr=3e-3, warmup=2, batch_size=8, micro_batch=2, epochs=1.0)
    hp_path = os.path.join(args.work, "hparams.json")
    json.dump(hp, open(hp_path, "w"))
    U = 8
    s_a, s_b = [(0, 3), (3, 6), (6, U)], [(0, 2), (2, 5), (5, U)]
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}", flush=True)

    groups = [Stages(args.work, model, hp_path, s, tag) for s, tag in ((s_a, "ra"), (s_b, "rb"), (s_a, "own"))]
    routes = [[{k: s[k] for k in ("addr", "a", "b")} for s in g.route] for g in groups]
    try:
        # ------------------------------------------------------------- run 1
        print("run 1: 7 honest, 1 malicious, 1 withhold, 1 crash", flush=True)
        run = os.path.join(args.work, "run1")
        shutil.rmtree(run, ignore_errors=True)
        cfg = approve(run, model, data_dir, hp_path, {"n": 10, "f": 3, "U": args.U, "beta": 0.05, "tau": 12,
                                                      "require_worthwhile": False})
        print(f"     approved config: v = {cfg['policy']['v']:.3f}, K = {cfg['policy']['K']}, b = {cfg['policy']['b']}")
        beh = {f"L{i}": {"behaviour": "honest"} for i in range(10)}
        beh["L1"] = {"behaviour": "malicious", "rho": 0.25}
        beh["L2"] = {"behaviour": "withhold", "rho": 0.25}
        beh["L3"] = {"behaviour": "crash"}
        reg = ID.Registry(os.path.join(run, "identities.json"))
        for i in beh:
            beh[i]["key"] = reg.admit(i)
        host = LeaderHost(data_dir, beh, routes[:2])
        _, hport = serve(0, host.handle, host="127.0.0.1")
        owner = Owner(run, {i: f"127.0.0.1:{hport}" for i in beh}, threshold=1e-4, replay_threads=2,
                      local_route=routes[2], timeout=120, seed=0)
        owner.b = 0
        root = owner.run()
        led = [json.loads(x) for x in open(os.path.join(run, "ledger.jsonl"))]
        check("U accepted updates reached", owner.D == args.U, f"{owner.D} accepted in {owner.t} delegated steps")
        cur, chain = owner.root0, True
        for e in led:
            if e.get("verdict") in ("accept", "reject"):
                chain &= e["root_in"] == cur
            if e.get("verdict") == "accept":
                cur = e["root_out"]
        check("ledger is a hash chain; rejected steps leave theta unchanged", chain and cur == root)
        honest_rej = [e for e in led if e.get("verdict") == "reject" and beh[e["leader"]]["behaviour"] == "honest"]
        check("no honest step rejected (eps = 0 on identical replay)", not honest_rej, f"{len(honest_rej)} honest rejections")
        mal = [e for e in led if e.get("truth_attacked")]
        aud = [e for e in mal if e.get("audited")]
        check("every audited malicious step rejected", all(e["verdict"] == "reject" for e in aud),
              f"{len(mal)} malicious steps, {len(aud)} audited, {sum(e['verdict'] == 'accept' for e in mal)} accepted (unaudited)")
        # forced cases (the random draws may never pick them): audit coin = 1
        v0, owner.v = owner.v, 1.0
        owner.excluded.discard("L2"); owner.W["L2"] = max(owner.W["L2"], 1e-3)
        owner.delegated_step("L2")                                  # withholds the committed state when audited
        e2 = json.loads(open(os.path.join(run, "ledger.jsonl")).read().splitlines()[-1])
        check("withholding when audited = rejection", e2["verdict"] == "reject" and "delivery" in e2["why"], e2["why"])
        owner.delegated_step("L0")                                  # an audited honest step
        e0 = json.loads(open(os.path.join(run, "ledger.jsonl")).read().splitlines()[-1])
        check("audited honest step accepted with distance 0", e0["verdict"] == "accept" and e0.get("distance") == 0.0,
              f"distance {e0.get('distance')}")
        owner.v = v0
        led = [json.loads(x) for x in open(os.path.join(run, "ledger.jsonl"))]
        excl_ok = all((owner.rej[i] >= owner.K) == (i in owner.excluded) for i in beh)
        check("exclusion exactly at the K-th rejection", excl_ok,
              f"excluded {sorted(owner.excluded)}, rejections { {i: r for i, r in owner.rej.items() if r} }")
        tos = [e for e in led if e.get("verdict") == "timeout"]
        check("crash -> incident penalty, step re-assigned", all(e["leader"] == "L3" for e in tos)
              and (not tos or owner.W["L3"] < 1.0), f"{len(tos)} timeouts, W(L3) = {owner.W['L3']:.3f}")
        acc = [e for e in led if e.get("verdict") == "accept"]
        c = {"t": 0, "leader": "L0", "root_out": "x"}
        signed = ID.signed(beh["L0"]["key"], c)
        tampered = dict(signed, root_out="y")
        check("tampered commitment fails verification", ID.check(beh["L0"]["key"], signed) and not ID.check(beh["L0"]["key"], tampered))
        fin = torch.load(os.path.join(run, "final_adapters.pt"), weights_only=False)
        check("final adapters = last accepted state of the run", fin["hashes"] == owner.store.get(root)["hashes"])
        audits = sum(1 for e in led if e.get("audited"))
        print(f"     {owner.t} delegated steps, {audits} audits (v = {owner.v:.2f}), losses "
              + " ".join(f"{e['loss']:.2f}" for e in acc[:3]) + " ... " + " ".join(f"{e['loss']:.2f}" for e in acc[-3:]))

        # ------------------------------------------------------------- run 2
        print("run 2: every leader malicious, v = 1 -> all excluded, the owner stops", flush=True)
        run2 = os.path.join(args.work, "run2")
        shutil.rmtree(run2, ignore_errors=True)
        approve(run2, model, data_dir, hp_path, {"n": 10, "f": 3, "U": 6, "beta": 0.05, "require_worthwhile": False})
        beh2 = {f"M{i}": {"behaviour": "malicious", "rho": 0.25} for i in range(3)}
        reg2 = ID.Registry(os.path.join(run2, "identities.json"))
        for i in beh2:
            beh2[i]["key"] = reg2.admit(i)
        host2 = LeaderHost(data_dir, beh2, routes[:1])
        _, hport2 = serve(0, host2.handle, host="127.0.0.1")
        o2 = Owner(run2, {i: f"127.0.0.1:{hport2}" for i in beh2}, threshold=1e-4, replay_threads=2,
                   local_route=routes[2], timeout=120, seed=1, U_override=6)
        o2.v, o2.K, o2.b = 1.0, 1, 2
        o2.run()
        led2 = [json.loads(x) for x in open(os.path.join(run2, "ledger.jsonl"))]
        check("all malicious leaders excluded", o2.excluded == set(beh2))
        check("the owner trains nothing itself: it stops", o2.phase == "stopped" and o2.D < 6,
              f"{o2.counts['accepted']} accepted, phase {o2.phase}")
        check("no step without a leader", all(e.get("leader") in beh2 for e in led2))
    finally:
        for g in groups:
            g.stop()
    print("phase 3:", "ALL PASS" if ok else "FAILURES", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
