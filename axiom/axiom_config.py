"""
axiom_config.py - the Configuration page's server side (AXIOM_PLAN.md section 2).

The owner gives the model path, the data path and a hyperparameter file, plus the protocol and threat
parameters. We check the recipe (paths, digests, U), compute the guarantee (theory.py), and save the
result in run_dir/axiom_config.json. The owner (owner.py, phase 3) refuses to train without a saved GO config.

Routes (all under /api/axiom/, mounted by control.Control.api, so both the coordinator's dashboard and
serve_dashboard.py serve them):
  GET  config     saved config (or null) + defaults
  POST evaluate   {inputs, recipe} -> recipe check + guarantee            (read-only, no key)
  POST save       {inputs, recipe} -> recomputed server-side and saved     (key)
  POST approve    marks the saved GO config approved for training          (key)
"""
import hashlib
import json
import math
import os
import threading
import time

import theory

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_RECIPE = {
    "model_dir": os.path.join(ROOT, "models", "Ministral-8B-Instruct-2410"),
    "data_dir": os.path.join(ROOT, "data", "sft_ministral_2048"),
    "hparams": os.path.join(HERE, "hparams.example.json"),
}
_cache, _lock = {}, threading.Lock()


def _sha256_file(path, head_tail=None):
    """Full sha256, or (head_tail = n bytes) a fast fingerprint of size + first and last n bytes."""
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime, head_tail)
    with _lock:
        if key in _cache:
            return _cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        if head_tail is None:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                h.update(blk)
        else:
            h.update(str(st.st_size).encode())
            h.update(fh.read(head_tail))
            if st.st_size > head_tail:
                fh.seek(max(head_tail, st.st_size - head_tail))
                h.update(fh.read(head_tail))
    d = h.hexdigest()
    with _lock:
        _cache[key] = d
    return d


def lora_params(cfg, targets, r):
    """Trainable LoRA parameters: r * (in + out) per adapted matrix."""
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    h, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    shapes = {
        "q_proj": (h, cfg["num_attention_heads"] * hd), "k_proj": (h, cfg.get("num_key_value_heads", 1) * hd),
        "v_proj": (h, cfg.get("num_key_value_heads", 1) * hd), "o_proj": (cfg["num_attention_heads"] * hd, h),
        "gate_proj": (h, cfg["intermediate_size"]), "up_proj": (h, cfg["intermediate_size"]),
        "down_proj": (cfg["intermediate_size"], h),
    }
    n = 0
    for t in targets:
        if t == "lm_head":
            n += r * (h + cfg["vocab_size"])
        elif t in shapes:
            n += L * r * sum(shapes[t])
    return n


def apply_train(hp, train):
    """The page's training settings (epochs, batch_size, lr, lora_r) over the hyperparameter file.
    -> (hp, errors). The LoRA scale alpha / r is kept when the rank changes."""
    hp, errs = json.loads(json.dumps(hp)), []
    spec = {"epochs": (float, 0, 100, "passes over the data"), "batch_size": (int, 1, 4096, "examples per update"),
            "lr": (float, 0, 0.1, "learning rate"), "lora_r": (int, 1, 256, "adapter size")}
    for k, (cast, lo, hi, name) in spec.items():
        v = (train or {}).get(k)
        if v in (None, ""):
            continue
        try:
            x = cast(v)
            if x != float(v) or not (lo <= x <= hi) or x <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            errs.append(f"{name}: enter a {'whole ' if cast is int else ''}number above 0, at most {hi}")
            continue
        if k == "lora_r":
            lo_ = hp.get("lora")
            if lo_ and int(lo_.get("r", 8)) != x:
                lo_["alpha"] = lo_.get("alpha", 2 * lo_.get("r", 8)) / lo_.get("r", 8) * x
                lo_["r"] = x
        elif hp.get(k) != x:
            hp[k] = x
    return hp, errs


def check_recipe(recipe, digests=True):
    """-> dict(ok, errors, warnings, U, rows, digests, lora...). Never raises.
    digests=False: skip reading the model and data files (a live preview; saving always computes them).
    recipe may carry 'train': settings from the page applied over the hyperparameter file."""
    rc = dict(DEFAULT_RECIPE, **{k: v for k, v in (recipe or {}).items() if v})
    train = rc.pop("train", None)
    out = {"recipe": rc, "errors": [], "warnings": [], "U": None}
    # hyperparameters
    hp = None
    try:
        hp, errs = apply_train(json.load(open(rc["hparams"])), train)
        out["errors"] += errs
        out["hparams"] = {k: v for k, v in hp.items() if not k.startswith("_")}
        out["hparams_sha256"] = hashlib.sha256(json.dumps(out["hparams"], sort_keys=True).encode()).hexdigest()
        for k in ("epochs", "batch_size", "lr"):
            if k not in hp:
                out["errors"].append(f"hyperparameter file: '{k}' missing")
        if hp.get("clip_scope", "per_unit") != "per_unit":
            out["errors"].append("hyperparameter file: clip_scope must be 'per_unit'. PoTS on the head replays only the "
                                 "head, so a head update scaled by a global gradient norm (all layers) cannot be checked")
        if "lora" not in hp:
            out["errors"].append("hyperparameter file: 'lora' missing (Axiom trains LoRA adapters, AXIOM_PLAN 3.2)")
    except FileNotFoundError:
        out["errors"].append(f"hyperparameter file not found: {rc['hparams']}")
    except (json.JSONDecodeError, OSError) as e:
        out["errors"].append(f"hyperparameter file unreadable: {e}")
    # model
    try:
        mcfg = json.load(open(os.path.join(rc["model_dir"], "config.json")))
        shards = sorted(f for f in os.listdir(rc["model_dir"]) if f.endswith(".safetensors"))
        if not shards:
            out["errors"].append("model folder has no .safetensors files")
        fp = hashlib.sha256(open(os.path.join(rc["model_dir"], "config.json"), "rb").read())
        size = 0
        for s in shards:
            p = os.path.join(rc["model_dir"], s)
            size += os.path.getsize(p)
            if digests:
                fp.update(s.encode()); fp.update(_sha256_file(p, head_tail=1 << 20).encode())
        out["model"] = {"layers": mcfg.get("num_hidden_layers"), "hidden": mcfg.get("hidden_size"),
                        "vocab": mcfg.get("vocab_size"), "bytes": size, "shards": len(shards),
                        "fingerprint": fp.hexdigest() if digests else None, "fingerprint_kind": "fast (config + size + first/last MB of each shard)"}
        if hp and "lora" in hp:
            lp = lora_params(mcfg, hp["lora"].get("targets", []), int(hp["lora"].get("r", 8)))
            out["lora"] = {"params": lp, "state_bytes": lp * 4 * 3,       # fp32 weights + 2 AdamW moments
                           "targets": hp["lora"].get("targets", []), "r": hp["lora"].get("r")}
    except FileNotFoundError:
        out["errors"].append(f"model folder not found or without config.json: {rc['model_dir']}")
    except (json.JSONDecodeError, OSError, KeyError) as e:
        out["errors"].append(f"model config unreadable: {e}")
    # data
    try:
        stats = json.load(open(os.path.join(rc["data_dir"], "stats.json")))
        rows = int(stats["train"]["rows"])
        files = sorted(f for f in os.listdir(rc["data_dir"]) if f.startswith("train_") and f.endswith(".npy"))
        dg = hashlib.sha256()
        for f in files if digests else ():
            dg.update(f.encode()); dg.update(_sha256_file(os.path.join(rc["data_dir"], f)).encode())
        out["data"] = {"rows": rows, "seq": stats.get("seq"), "loss_tokens": stats["train"].get("loss_tokens"),
                       "files": files, "sha256": dg.hexdigest() if digests else None, "test_rows": stats.get("test", {}).get("rows")}
        if hp and "epochs" in hp and "batch_size" in hp:
            out["U"] = int(math.ceil(rows * float(hp["epochs"]) / int(hp["batch_size"])))
    except FileNotFoundError:
        out["errors"].append(f"data folder not found or without stats.json (prep_data.py output): {rc['data_dir']}")
    except (json.JSONDecodeError, OSError, KeyError) as e:
        out["errors"].append(f"data stats unreadable: {e}")
    out["ok"] = not out["errors"]
    return out


# what the pages see of a ledger entry (never truth_attacked, the experiment's ground truth)
LEDGER_KEYS = ("t", "D", "leader", "route", "verdict", "audited", "distance", "why", "loss", "seconds", "step_s",
               "replay_s", "t0", "lr", "precs", "gpus", "cuts", "worst_unit")
LEVELS = [(0.05, "Basic"), (0.01, "Standard"), (0.001, "Strict")]


def plain(res, rec):
    """The result in a model owner's words: problems, and what each protection level costs."""
    c, best = res["inputs"], res.get("best")
    probs = list(rec["errors"])
    if not 1 <= c["f"] < c["n"]:
        probs.append("The number of possible cheaters must be at least 1 and smaller than the number of participants.")
    elif not res["ok"]:
        probs += res["reasons"]
    elif best is None:
        probs.append("With this many possible cheaters, no amount of checking reaches the chosen protection. "
                     "Choose a lower level, or work with fewer participants you do not trust.")
    elif c["require_worthwhile"] and best["cost"] >= 1:
        probs.append("Checking would cost you more than training the model yourself. "
                     "Choose a lower protection level or a longer training.")
    if not probs and res["verdict"] != "GO":
        probs += res["reasons"]
    levels = []
    if res["ok"] and 1 <= c["f"] < c["n"]:
        for beta, name in LEVELS:
            p, _ = theory.best_policy(dict(c, beta=beta), full=False)
            levels.append({"beta": beta, "name": name, "v": p and p["v"], "cost": p and p["cost"]})
    return {"problems": probs, "levels": levels,
            "assumed": [k for k in ("tau", "pi") if not c["calibrated"].get(k)] if res["ok"] else []}


def run_stage(run_dir):
    """Where the run is, which decides what may still be changed:
    setup (everything) | queued, preparing (nothing) | ready (people and protection, not the recipe the workers
    loaded) | training, paused, stopped, finished (nothing)."""
    def jload(name):
        try:
            return json.load(open(os.path.join(run_dir, name)))
        except (OSError, json.JSONDecodeError):
            return None

    def mtime(name):
        try:
            return os.path.getmtime(os.path.join(run_dir, name))
        except OSError:
            return 0.0
    s, plan = jload("owner_state.json"), jload("plan.json")
    try:
        started = os.path.getsize(os.path.join(run_dir, "ledger.jsonl")) > 0
    except OSError:
        started = False
    phase = (s or {}).get("phase")
    if phase == "done":
        return "finished"
    if phase == "stopped":
        return "stopped"
    # the owner's heartbeat writes its state every 15 s, also during long steps
    live = bool(s) and time.time() - float(s.get("now") or 0) < 180
    if plan and not plan.get("stopped") and mtime("plan.json") > mtime("owner_state.json"):
        return "queued"
    if live:
        return {"waiting for approval": "ready", "training": "training", "cleaning": "training"}.get(phase, "preparing")
    return "paused" if started else "setup"


_led = {}


def ledger_summary(path):
    """Totals over the WHOLE ledger (the page only gets its tail), read incrementally: per participant, the steps
    led, checked, accepted without a check, failed, unanswered; the first accepted losses; first and last times.
    squares: one character per update: 1 accepted, 2 accepted after a re-check, 3 and 4 the same after a failed or
    unanswered attempt, 0 no attempt accepted yet. by: who did each update. root: the last accepted state; broken:
    the first step that did not start from it."""
    with _lock:
        try:
            size = os.path.getsize(path)
        except OSError:
            _led.pop(path, None)
            return None
        off, a = _led.get(path) or (0, None)
        if a is None or size < off:
            off, a = 0, {"people": {}, "first": [], "t_first": None, "t_last": None, "squares": "", "by": [],
                          "root": None, "broken": None, "entries": 0}
        with open(path, "rb") as fh:
            fh.seek(off)
            for line in fh:
                if not line.endswith(b"\n"):
                    break                                     # still being written
                off += len(line)
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = a["people"].setdefault(str(e.get("leader")), {"steps": 0, "checked": 0, "unchecked": 0, "failed": 0,
                                                                  "silent": 0})
                v = e.get("verdict")
                p["steps"] += 1
                p["checked"] += bool(e.get("audited"))
                p["failed"] += v == "reject"
                p["silent"] += v == "timeout"
                p["unchecked"] += v == "accept" and not e.get("audited")
                a["entries"] += 1
                if a["root"] and e.get("root_in") != a["root"] and a["broken"] is None:
                    a["broken"] = e.get("t")
                if v == "accept":
                    a["root"] = e.get("root_out")
                if e.get("kind") != "cleaning" and isinstance(e.get("D"), int):
                    D, sq = e["D"], a["squares"]
                    if D == len(sq):
                        sq += "0"; a["by"].append(None)
                    if D == len(sq) - 1:
                        a["tries"] = a.get("tries", 0) if a["by"][D] else 0
                        if v == "accept":
                            sq = sq[:D] + str((2 if e.get("audited") else 1) + (2 if a["tries"] else 0))
                        a["tries"] += v != "accept"
                        a["by"][D] = e.get("leader")
                    a["squares"] = sq
                if v == "accept" and e.get("loss") is not None and len(a["first"]) < 60:
                    a["first"].append([e["leader"], e["loss"]])
                if e.get("t0"):
                    a["t_first"] = a["t_first"] or e["t0"]
                    a["t_last"] = e["t0"] + (e.get("seconds") or 0)
        _led[path] = (off, a)
        return json.loads(json.dumps(a))


_ser, _seqlen = {}, {}


def finish_times(run_dir, t):
    """Seconds from the start of step t to the end of each micro-batch (its last backward), in finishing order, from
    the leader's trace; None when there is no trace."""
    try:
        tr = json.load(open(os.path.join(run_dir, "traces", f"{int(t)}.json")))
        end = {}
        for k, mb, kind, _, t1 in tr["ev"]:
            if mb >= 0 and k == 0 and kind in ("B", "L") and t1 is not None:
                end[mb] = t1
        return sorted(end.values()) if len(end) == tr["n_mb"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def seq_len(run_dir):
    """Tokens per training example (the width of the data), for the throughput."""
    if run_dir not in _seqlen:
        try:
            import numpy as np
            rec = json.load(open(os.path.join(run_dir, "axiom_config.json")))["recipe"]["recipe"]
            _seqlen[run_dir] = int(np.load(os.path.join(rec["data_dir"], "train_tok.npy"), mmap_mode="r").shape[1])
        except (OSError, ValueError, KeyError, IndexError, ImportError):
            return None
    return _seqlen[run_dir]


def run_series(run_dir):
    """The curves of the Overview page, over the whole run (the ledger is read incrementally).
    steps: [D, loss, per-micro-batch losses or null, seconds of training, seconds in all, leader,
    finishing times of its micro-batches or null]; T: tokens per example;
    checks: [t, D, distance, verdict, leader]; evals: [accepted steps, held-out loss]."""
    path = os.path.join(run_dir, "ledger.jsonl")
    with _lock:
        size = os.path.getsize(path) if os.path.exists(path) else 0
        off, a = _ser.get(path) or (0, None)
        if a is None or size < off:
            off, a = 0, {"steps": [], "checks": []}
        if size > off:
            with open(path, "rb") as fh:
                fh.seek(off)
                for line in fh:
                    if not line.endswith(b"\n"):
                        break
                    off += len(line)
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if e.get("audited") and e.get("verdict") in ("accept", "reject"):
                        a["checks"].append([e.get("t"), e.get("D"), e.get("distance"), e["verdict"], e.get("leader")])
                    if e.get("verdict") == "accept" and e.get("kind") != "cleaning" and e.get("loss") is not None:
                        a["steps"].append([e["D"], e["loss"], e.get("mb_loss"), e.get("step_s"), e.get("seconds"),
                                           e.get("leader"), finish_times(run_dir, e.get("t", -1))])
        _ser[path] = (off, a)
        out = {"steps": list(a["steps"]), "checks": list(a["checks"])}
    ev = {}
    try:
        for line in open(os.path.join(run_dir, "eval.jsonl")):
            e = json.loads(line)
            ev[e["D"]] = [e["D"], e["loss"], e.get("rows")]
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    return dict(out, evals=[ev[k] for k in sorted(ev)], T=seq_len(run_dir))


def evaluate(payload, digests=True):
    inputs = dict((payload or {}).get("inputs") or {})
    rec = check_recipe((payload or {}).get("recipe"), digests)
    if inputs.get("U") in (None, "", "auto"):
        inputs["U"] = rec["U"] or theory.DEFAULTS["U"]
        u_src = "recipe" if rec["U"] else "default (recipe incomplete)"
    else:
        u_src = "set by hand"
    res = theory.evaluate(inputs, with_series=(payload or {}).get("series", True))
    res["U_source"] = u_src
    if not rec["ok"]:
        res["verdict"] = "NO-GO"
        res["reasons"] = ["recipe: " + e for e in rec["errors"]] + res.get("reasons", [])
    res["plain"] = plain(res, rec)
    if res["plain"]["problems"]:
        res["verdict"] = "NO-GO"
        res["reasons"] = res.get("reasons") or res["plain"]["problems"]
    return {"recipe": rec, "result": res}


class AxiomConfig:
    def __init__(self, run_dir):
        run_dir = self.run_dir = os.path.abspath(run_dir)
        self.path = os.path.join(run_dir, "axiom_config.json")

    def saved(self):
        try:
            return json.load(open(self.path))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write(self, doc):
        body = {k: v for k, v in doc.items() if k != "sha256"}
        doc["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(doc, fh, indent=1, default=str)
        os.replace(tmp, self.path)
        return doc

    def _locked(self, data):
        """Why this save is refused at the run's stage (None = allowed). Only for saves from the page."""
        stage, old = run_stage(self.run_dir), self.saved()
        if stage == "setup" or not old:
            return None
        if stage != "ready":
            return f"the settings cannot change now (this run is {stage}): prepare a new run"
        new = check_recipe(data.get("recipe"), digests=False)
        if new.get("hparams_sha256") != old["recipe"].get("hparams_sha256") or \
                any(new["recipe"][k] != old["recipe"]["recipe"][k] for k in ("model_dir", "data_dir")):
            return "the computers already loaded this model, data and training settings: prepare a new run to change them"
        if int((data.get("inputs") or {}).get("n") or 0) != int(old["inputs"]["n"]):
            return "the participants of this run are already registered: prepare a new run to change their number"
        return None

    def _store_train(self, data):
        """Training settings changed on the page: write them to run_dir/hparams.json, the file every job reads."""
        rec = dict(data.get("recipe") or {})
        train = rec.pop("train", None)
        src = rec.get("hparams") or DEFAULT_RECIPE["hparams"]
        try:
            base = json.load(open(src))
        except (OSError, json.JSONDecodeError):
            return data                                       # evaluate() reports it
        hp, errs = apply_train(base, train)
        if errs:
            return data
        if hp != base:
            dst = os.path.join(self.run_dir, "hparams.json")
            with open(dst + ".tmp", "w") as fh:
                json.dump(hp, fh, indent=2)
            os.replace(dst + ".tmp", dst)
            rec["hparams"] = dst
        return dict(data, recipe=rec)

    def api(self, method, path, query, body, authorized, guard=False):
        """-> (code, dict) for /api/axiom/*, else None. guard: a request from the page (not the owner or the
        launcher), which may not change what the running jobs already use."""
        if not path.startswith("/api/axiom/"):
            return None
        action = path.rsplit("/", 1)[-1]
        if action == "config" and method == "GET":
            return 200, {"saved": self.saved(), "stage": run_stage(self.run_dir), "run": os.path.basename(self.run_dir),
                         "defaults": {"inputs": dict(theory.DEFAULTS, n=10, f=2, U=None, require_worthwhile=False),
                                      "recipe": DEFAULT_RECIPE}}
        if action == "series" and method == "GET":
            return 200, run_series(self.run_dir)
        if action == "certificate" and method == "GET":
            import certificate
            return 200, certificate.build(self.run_dir)
        if action == "step" and method == "GET":       # one update: its attempts and their recorded pipelines
            try:
                D = int(query.get("D", [""])[0])
            except ValueError:
                return 400, {"error": "step?D=<update number, from 0>"}
            tries, traces = [], {}
            try:
                with open(os.path.join(self.run_dir, "ledger.jsonl")) as fh:
                    for line in fh:
                        if f'"D": {D},' in line and line.endswith("\n"):
                            e = json.loads(line)
                            if e.get("D") == D and e.get("kind") != "cleaning":
                                tries.append({k: e.get(k) for k in LEDGER_KEYS})
            except (OSError, json.JSONDecodeError):
                pass
            for e in tries:
                try:
                    traces[e["t"]] = json.load(open(os.path.join(self.run_dir, "traces", f"{int(e['t'])}.json")))
                except (OSError, json.JSONDecodeError):
                    pass
            return 200, {"D": D, "tries": tries, "traces": traces}
        if action == "owner" and method == "GET":      # the owner's live state + the ledger's last ?tail= entries
            d = os.path.dirname(self.path)

            def jload(name):
                try:
                    return json.load(open(os.path.join(d, name)))
                except (FileNotFoundError, json.JSONDecodeError):
                    return None
            led = []
            try:
                with open(os.path.join(d, "ledger.jsonl"), "rb") as fh:
                    fh.seek(0, 2)
                    try:
                        tail = max(1, min(2000, int(query.get("tail", [2000])[0])))
                    except ValueError:
                        tail = 2000
                    fh.seek(max(0, fh.tell() - 2000 * tail))
                    for line in fh.read().splitlines()[-tail:]:
                        try:
                            e = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        led.append({k: e.get(k) for k in LEDGER_KEYS})
            except FileNotFoundError:
                pass
            return 200, {"state": jload("owner_state.json"), "ledger": led, "calibration": jload("calibration.json"),
                         "plan": jload("plan.json"), "config": self.saved(), "leaders": jload("leaders_state.json"),
                         "summary": ledger_summary(os.path.join(d, "ledger.jsonl")),
                         "stage": run_stage(self.run_dir), "run": os.path.basename(self.run_dir)}
        if method != "POST":
            return 405, {"error": "POST only"}
        try:
            data = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return 400, {"error": "bad json"}
        if action == "evaluate":
            return 200, evaluate(data, digests=data.get("series", True))
        if not authorized:
            return 403, {"error": "missing or wrong control key: open the link in runs/<run>/dashboard.url"}
        if action == "ping":                           # the page checks its key
            return 200, {"ok": True}
        if action == "save":
            why = self._locked(data) if guard else None
            if why:
                return 409, {"error": why}
            ev = evaluate(self._store_train(data))   # never trust the browser's numbers
            res = ev["result"]
            doc = {"saved_t": time.time(), "verdict": res["verdict"], "reasons": res.get("reasons", []),
                   "warnings": res.get("warnings", []), "inputs": res.get("inputs"), "recipe": ev["recipe"],
                   "policy": {k: res["best"][k] for k in ("b", "K", "v", "v_star", "N_b", "cost", "p_implant",
                                                          "p_deploy", "E_NM", "E_Na", "Na_q99")}
                   if res.get("best") else None,
                   "approved": False}
            return 200, self._write(doc)
        if action == "approve":
            doc = self.saved()
            if not doc:
                return 409, {"error": "save a configuration first"}
            ev = evaluate({"inputs": doc["inputs"], "recipe": doc["recipe"]["recipe"]})
            if ev["result"]["verdict"] != "GO":
                return 409, {"error": "the saved configuration is NO-GO now: " + "; ".join(ev["result"]["reasons"])}
            now, then = ev["recipe"], doc["recipe"]
            for what, a, b in (("data", now.get("data", {}).get("sha256"), then.get("data", {}).get("sha256")),
                               ("hyperparameter file", now.get("hparams_sha256"), then.get("hparams_sha256")),
                               ("model", now.get("model", {}).get("fingerprint"), then.get("model", {}).get("fingerprint"))):
                if a != b:
                    return 409, {"error": f"the {what} changed since the configuration was saved: save it again"}
            doc.update(approved=True, approved_t=time.time())
            return 200, self._write(doc)
        return 404, {"error": f"unknown action {action}"}
