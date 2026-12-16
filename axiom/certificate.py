"""
certificate.py - the certificate of a training: what its record supports, and nothing more.

build() reads run_dir (configuration, calibration, ledger, final adapters) and returns
  status  draft (training not finished) | certified | refused (a condition failed; `problems` says which)
  checks  the conditions, each ok | wait | fail
  body    the claim, its conditions, the counts and the sha256 fingerprints; `id` is the sha256 of the body

A certificate is the OWNER's statement: identities sign with symmetric keys (identity.py), so no outside party can
check those signatures. What a buyer can check, with the files the owner hands over:

    python axiom/certificate.py verify CERTIFICATE.html --ledger ledger.jsonl --adapters final_adapters.pt

    python axiom/certificate.py show --run-dir runs/<run>        # the same JSON as the Certificate page
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import theory  # noqa: E402
from axiom_config import ledger_summary, run_stage  # noqa: E402

VERSION = 1
_sha = {}


def sha256_file(path):
    """sha256 of a file, cached by (size, mtime). None if it does not exist."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (st.st_size, st.st_mtime_ns)
    if _sha.get(path, (None,))[0] != key:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        _sha[path] = (key, h.hexdigest())
    return _sha[path][1]


def body_id(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def counts(summary):
    """The figures of a certificate, from the ledger's totals alone."""
    people = (summary or {}).get("people", {})
    tot = lambda k: sum(p[k] for p in people.values())
    caught = sorted(i for i, p in people.items() if p["failed"])
    return {"steps": tot("steps") - tot("silent"), "rechecked": tot("checked"), "caught": len(caught),
            "caught_names": caught, "rejected_steps": tot("failed"),
            "suspect_updates": sum(people[i]["unchecked"] for i in caught),
            "updates": sum(c in "1234" for c in (summary or {}).get("squares", ""))}


def jload(run_dir, name):
    try:
        return json.load(open(os.path.join(run_dir, name)))
    except (OSError, json.JSONDecodeError):
        return None


def build(run_dir):
    run_dir = os.path.abspath(run_dir)
    cfg, cal, stage = jload(run_dir, "axiom_config.json"), jload(run_dir, "calibration.json"), run_stage(run_dir)
    owner = jload(run_dir, "owner_state.json") or {}
    ledger = os.path.join(run_dir, "ledger.jsonl")
    S = ledger_summary(ledger)
    n = counts(S)
    c, pol, rec = (cfg or {}).get("inputs") or {}, (cfg or {}).get("policy") or {}, (cfg or {}).get("recipe") or {}
    done, U = stage == "finished", int(owner.get("U") or c.get("U") or 0)
    f, tau, beta = c.get("f"), c.get("tau"), c.get("beta")
    began = bool(S and S["people"])
    checks = []

    def check(key, label, state, detail):
        checks.append({"key": key, "label": label, "state": state, "detail": detail})

    go = bool(cfg) and cfg.get("verdict") == "GO" and bool(pol)
    if go and (cfg.get("approved") or not began):
        check("guarantee", "A guarantee you chose", "ok" if cfg.get("approved") else "wait",
              f"At most a 1 in {round(1 / beta):,} chance of a planted backdoor" + ("" if cfg.get("approved") else ". Not started yet"))
    else:
        check("guarantee", "A guarantee you chose", "fail" if began else "wait",
              "The settings were not approved" if cfg else "Not chosen yet")
    # calibration: were the simulated cheating steps told apart from the honest ones?
    sam = [x for r in (cal or {}).get("routes", []) for x in r["samples"]]
    bad = [x for x in sam if x["kind"] == "poisoned"]
    thr = (cal or {}).get("threshold")
    hit = [x for x in bad if thr and (x.get("distance") or 0) > thr]
    if cal:
        check("calibration", "A re-check that really catches cheating", "ok" if cal.get("separable") and bad and len(hit) == len(bad) else "fail",
              f"{len(hit)} of {len(bad)} simulated cheating steps caught, and honest steps passed" if cal.get("separable")
              else "Cheating could not be told apart from honest work on these computers")
    else:
        check("calibration", "A re-check that really catches cheating", "fail" if began else "wait",
              "Tested before training starts" if not began else "No test was recorded")
    if done:
        ok = n["updates"] == U and int(owner.get("cleaned") or 0) >= int(pol.get("b") or 0)
        check("complete", "Every step completed", "ok" if ok else "fail", f"{n['updates']:,} of {U:,}")
    else:
        check("complete", "Every step completed", "fail" if stage == "stopped" else "wait",
              f"{n['updates']:,} of {U:,}" if U else "Not started")
    v = pol.get("v")
    if not n["steps"] or not v:
        check("rechecks", "Re-checks at the promised rate", "wait", f"Plan: {100 * v:.0f}% of steps" if v else "Plan not set")
    else:
        low = theory.binom_cdf(n["rechecked"], n["steps"], v) < 1e-6         # far fewer than chance explains
        check("rechecks", "Re-checks at the promised rate", "fail" if low else "ok" if done else "wait",
              f"{n['rechecked']:,} of {n['steps']:,} results ({100 * n['rechecked'] / n['steps']:.0f}%, plan {100 * v:.0f}%)")
    if f is None or not began:
        check("cheaters", "No more cheaters than planned", "wait", f"Plan: at most {f}" if f is not None else "Plan not set")
        check("suspect", "Too few suspect steps for a backdoor", "wait", f"Limit: fewer than {tau}" if tau else "Not started")
    else:
        check("cheaters", "No more cheaters than planned", "fail" if n["caught"] > f else "ok" if done else "wait",
              f"{n['caught']} caught, plan: at most {f}")
        check("suspect", "Too few suspect steps for a backdoor", "fail" if n["suspect_updates"] >= tau else "ok" if done else "wait",
              f"{n['suspect_updates']} got in unchecked from caught participants, limit {tau}")
    check("chain", "An unbroken record", "wait" if not began else "fail" if S["broken"] is not None else "ok" if done else "wait",
          "Each step must start from the result of the one before" if not began else
          f"The record breaks at step {S['broken']}" if S["broken"] is not None else
          f"{S['entries']:,} entries, each starting from the last accepted result")
    adapters = os.path.join(run_dir, "final_adapters.pt")
    sha = sha256_file(adapters) if done else None
    check("sealed", "The final model, fingerprinted", "wait" if not done else "ok" if sha else "fail",
          "At the end of training" if not done else f"{os.path.getsize(adapters) / 1e6:.0f} MB, sha256 {sha[:12]}…" if sha
          else "final_adapters.pt is missing from the run folder")
    problems = [x for x in checks if x["state"] == "fail"]
    status = "refused" if problems else "certified" if done and all(x["state"] == "ok" for x in checks) else "draft"
    rcp, model, data = rec.get("recipe") or {}, rec.get("model") or {}, rec.get("data") or {}
    experiment = int((jload(run_dir, "leaders.json") or {}).get("malicious") or 0)
    limits = []
    if cfg:
        limits = [f"It holds if at most {f} of the {c.get('n')} participants cheated.",
                  f"It assumes that planting a backdoor takes at least {tau} bad steps. That number comes from published "
                  "research on a similar model; it was not measured on this one.",
                  "It covers this training only, not the original model or the training examples.",
                  ("Re-checks redo the whole step and compare the model's last layer. " if (cal or {}).get("scope", "head") == "head"
                   else "Re-checks redo the whole step and compare every trained layer. ")
                  + (f"Before training, they caught {len(hit)} of {len(bad)} simulated cheating steps." if bad else ""),
                  "The model owner issued it from the training record. No outside party has signed it."]
    if U and tau and U < tau:
        limits.insert(0, f"This training has only {U} steps, fewer than a backdoor is assumed to need.")
    if experiment:
        limits.insert(0, f"Test run: {experiment} of the participants were made to cheat on purpose.")
    body = {
        "version": VERSION, "run": os.path.basename(run_dir),
        "model": {"name": os.path.basename((rcp.get("model_dir") or "").rstrip("/")) or None, "fingerprint": model.get("fingerprint"),
                  "fingerprint_kind": model.get("fingerprint_kind")},
        "data": {"examples": data.get("rows"), "sha256": data.get("sha256")},
        "settings_sha256": rec.get("hparams_sha256"), "configuration_sha256": (cfg or {}).get("sha256"),
        "claim": {"beta": beta, "n": c.get("n"), "f": f, "tau": tau, "cleaning_steps": pol.get("b"), "recheck_rate": v},
        "inputs": c, "counts": n, "experiment_cheaters": experiment, "limits": limits,
        "started": S and S["t_first"], "finished": S["t_last"] if done and S else None,
        "final": {"root": S and S["root"], "adapters_sha256": sha, "ledger_sha256": sha256_file(ledger) if done else None},
    }
    return {"status": status, "stage": stage, "checks": checks, "problems": [x["label"] for x in problems],
            "body": body, "id": body_id(body) if status == "certified" else None}


def read_certificate(path):
    text = open(path, encoding="utf-8").read()
    m = re.search(r'<script type="application/json" id="cert-data">(.*?)</script>', text, re.S)
    return json.loads(m.group(1) if m else text)


def verify(doc, ledger=None, adapters=None):
    """-> [(what, True | False | None = not checked, detail)]"""
    b, out = doc["body"], []
    out.append(("the certificate was not edited", body_id(b) == doc.get("id"), f"id {str(doc.get('id'))[:16]}"))
    best, _ = theory.best_policy(b["inputs"], full=False)
    out.append(("the promised odds follow from the promised checking",
                bool(best) and best["p_deploy"] <= b["claim"]["beta"] * (1 + 1e-9) and abs(best["v"] - b["claim"]["recheck_rate"]) < 1e-6,
                f"at most 1 in {round(1 / b['claim']['beta']):,} when {100 * b['claim']['recheck_rate']:.0f}% of steps are re-checked"))
    if ledger:
        out.append(("the training record is the one certified", sha256_file(ledger) == b["final"]["ledger_sha256"], ledger))
        S = ledger_summary(os.path.abspath(ledger))
        out.append(("the record gives the certificate's figures", bool(S) and counts(S) == b["counts"], json.dumps(counts(S))[:160]))
        out.append(("the record is unbroken and ends at the certified model", bool(S) and S["broken"] is None and S["root"] == b["final"]["root"],
                    f"root {str(S and S['root'])[:16]}"))
    else:
        out.append(("the training record", None, "pass --ledger"))
    if adapters:
        same = sha256_file(adapters) == b["final"]["adapters_sha256"]
        out.append(("the model file is the one certified", same, adapters))
        if same:                                                  # never unpickle a file that is not the certified one
            try:
                import torch
                import engine as E
                x = torch.load(adapters, map_location="cpu", weights_only=True)
                units = sorted(x["hashes"], key=int)
                hs = [E.unit_hash(x["tensors"], u, x["steps"][u]) for u in units]
                out.append(("the model is the last state of the record", E.merkle_root(hs) == b["final"]["root"], "recomputed from its weights"))
            except ImportError:
                out.append(("the model is the last state of the record", None, "needs PyTorch"))
    else:
        out.append(("the model file", None, "pass --adapters"))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="show or verify the certificate of a training")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show"); s.add_argument("--run-dir", required=True)
    v = sub.add_parser("verify"); v.add_argument("certificate"); v.add_argument("--ledger"); v.add_argument("--adapters")
    a = ap.parse_args()
    if a.cmd == "show":
        print(json.dumps(build(a.run_dir), indent=1))
        return
    res = verify(read_certificate(a.certificate), a.ledger, a.adapters)
    for what, ok, detail in res:
        print(f"{'  ok  ' if ok else ' FAIL ' if ok is False else ' skip '} {what}  ({detail})")
    sys.exit(1 if any(ok is False for _, ok, _ in res) else 0)


if __name__ == "__main__":
    main()
