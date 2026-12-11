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


def check_recipe(recipe):
    """-> dict(ok, errors, warnings, U, rows, digests, lora...). Never raises."""
    rc = dict(DEFAULT_RECIPE, **{k: v for k, v in (recipe or {}).items() if v})
    out = {"recipe": rc, "errors": [], "warnings": [], "U": None}
    # hyperparameters
    hp = None
    try:
        hp = json.load(open(rc["hparams"]))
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
            fp.update(s.encode()); fp.update(_sha256_file(p, head_tail=1 << 20).encode())
        out["model"] = {"layers": mcfg.get("num_hidden_layers"), "hidden": mcfg.get("hidden_size"),
                        "vocab": mcfg.get("vocab_size"), "bytes": size, "shards": len(shards),
                        "fingerprint": fp.hexdigest(), "fingerprint_kind": "fast (config + size + first/last MB of each shard)"}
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
        for f in files:
            dg.update(f.encode()); dg.update(_sha256_file(os.path.join(rc["data_dir"], f)).encode())
        out["data"] = {"rows": rows, "seq": stats.get("seq"), "loss_tokens": stats["train"].get("loss_tokens"),
                       "files": files, "sha256": dg.hexdigest(), "test_rows": stats.get("test", {}).get("rows")}
        if hp and "epochs" in hp and "batch_size" in hp:
            out["U"] = int(math.ceil(rows * float(hp["epochs"]) / int(hp["batch_size"])))
    except FileNotFoundError:
        out["errors"].append(f"data folder not found or without stats.json (prep_data.py output): {rc['data_dir']}")
    except (json.JSONDecodeError, OSError, KeyError) as e:
        out["errors"].append(f"data stats unreadable: {e}")
    out["ok"] = not out["errors"]
    return out


def evaluate(payload):
    inputs = dict((payload or {}).get("inputs") or {})
    rec = check_recipe((payload or {}).get("recipe"))
    if inputs.get("U") in (None, "", "auto"):
        inputs["U"] = rec["U"] or theory.DEFAULTS["U"]
        u_src = "recipe" if rec["U"] else "default (recipe incomplete)"
    else:
        u_src = "set by hand"
    res = theory.evaluate(inputs)
    res["U_source"] = u_src
    if not rec["ok"]:
        res["verdict"] = "NO-GO"
        res["reasons"] = ["recipe: " + e for e in rec["errors"]] + res.get("reasons", [])
    return {"recipe": rec, "result": res}


class AxiomConfig:
    def __init__(self, run_dir):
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

    def api(self, method, path, query, body, authorized):
        """-> (code, dict) for /api/axiom/*, else None."""
        if not path.startswith("/api/axiom/"):
            return None
        action = path.rsplit("/", 1)[-1]
        if action == "config" and method == "GET":
            return 200, {"saved": self.saved(), "defaults": {"inputs": theory.DEFAULTS, "recipe": DEFAULT_RECIPE}}
        if action == "owner" and method == "GET":      # Protocol page: the owner's live state + ledger tail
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
                    fh.seek(max(0, fh.tell() - 4_000_000))
                    for line in fh.read().splitlines()[-2000:]:
                        try:
                            e = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        led.append({k: e.get(k) for k in ("t", "D", "leader", "route", "verdict", "audited", "distance",
                                                          "why", "loss", "seconds", "step_s", "replay_s", "t0", "lr",
                                                          "precs", "gpus", "worst_unit")})
            except FileNotFoundError:
                pass
            return 200, {"state": jload("owner_state.json"), "ledger": led, "calibration": jload("calibration.json"),
                         "plan": jload("plan.json"), "config": self.saved(), "leaders": jload("leaders_state.json")}
        if method != "POST":
            return 405, {"error": "POST only"}
        try:
            data = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return 400, {"error": "bad json"}
        if action == "evaluate":
            return 200, evaluate(data)
        if not authorized:
            return 403, {"error": "missing or wrong control key: open the link in runs/<run>/dashboard.url"}
        if action == "save":
            ev = evaluate(data)                      # never trust the browser's numbers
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
