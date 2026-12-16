"""
owner.py - the model owner O (real_axiom.pdf Section III/V-A, AXIOM_PLAN.md 3.6).

The owner has one strong GPU (an H100 on the cluster) for the oracle: PoTS on ALL the LoRA parameters,
re-executing a whole step (whole model, whole batch) exactly as the committed route did. The trainers (the
stages of the leaders' routes) run on whatever GPUs are free, each in its own precision (bf16 on Ampere+,
fp32 on Pascal/Volta), which the commitment states and the replay emulates.

Before training:
  1. calibration: one honest and one poisoned step, replayed on the owner's GPU (--full-calibration: more);
     the gap between the honest and the poisoned distances sets the PoTS threshold, the timings set kappa;
     both go into the Configuration (which clears its approval);
  2. the owner waits for the Configuration page's Approve (GO only); v, K, b, S, Sr, U come from it.

For every delegated step:
  1. draw the leader with private randomness in proportion to its trust weight W_i (excluded: W_i = 0);
  2. send the step spec: step t, update index D, the prescribed rows of B_t, lr_t, the recipe hash, the
     accepted root theta_t (the leader pulls theta_t from the owner's state store, checked by hash);
  3. verify the signed commitment: signature, root_in == accepted root, h(B_t) == prescribed digest,
     recipe hash, lr, n_mb, a contiguous route with a precision per stage, root_out == Merkle(unit hashes);
  4. AFTER the commitment, draw the audit coin (probability v); either way the leader delivers theta_{t+1}
     (every unit hash-checked against the commitment; a failed delivery is a rejection);
     audit = full replay from the owner's own theta_t: identical hashes -> pass; else the committed state
     must be AdamW-consistent with its own gradient, and the gradient's relative distance to the replay's
     must be <= the approved threshold;
  5. accept: store theta_{t+1}, append to the ledger; reject: theta stays theta_t (same batch prescribed
     again), W_leader *= (1 - S), excluded at its K-th rejection.
  A leader that does not answer gets the incident penalty Sr and the step is re-assigned. If every leader is
  excluded, the owner trains the rest itself (local fallback). After U accepted updates: b cleaning steps.

The run survives restarts (Slurm time limits): everything is rebuilt from ledger.jsonl and states/.
Files in run_dir: ledger.jsonl, owner_state.json (dashboard), calibration.json, states/<root>.pt,
identities.json and owner_secret.json (private, mode 600).
"""
import json
import os
import secrets
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine as E  # noqa: E402
import identity as ID  # noqa: E402
import leader as L  # noqa: E402
from axiom_config import AxiomConfig  # noqa: E402
from common import RpcError, rpc, rpc_host, serve  # noqa: E402
from replay import HeadReplayer, Replayer  # noqa: E402

CONSISTENCY_TOL = 1e-3          # AdamW consistency of a committed state (fp32 rounding is ~1e-5)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [owner] {msg}", flush=True)


def _private_json(path, default_fn):
    if os.path.exists(path):
        return json.load(open(path))
    doc = default_fn()
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
        json.dump(doc, fh)
    return doc


class StateStore:
    """theta by Merkle root: {tensors, steps, hashes}. Only theta_0 and the recent accepted states are kept."""

    def __init__(self, d):
        self.d = d
        os.makedirs(d, exist_ok=True)

    def path(self, root):
        return os.path.join(self.d, f"{root}.pt")

    def has(self, root):
        return os.path.exists(self.path(root))

    def put(self, root, tens, steps, hashes):
        if not os.path.exists(self.path(root)):
            tmp = self.path(root) + ".tmp"
            torch.save({"tensors": tens, "steps": steps, "hashes": hashes}, tmp)
            os.replace(tmp, self.path(root))

    def get(self, root):
        return torch.load(self.path(root), weights_only=False)

    def prune(self, keep):
        for f in os.listdir(self.d):
            if f.endswith(".pt") and f[:-3] not in keep:
                try:
                    os.remove(os.path.join(self.d, f))
                except OSError:
                    pass


class Owner:
    def __init__(self, run_dir, leaders=None, threshold=None, replay_device="cpu", replay_threads=None,
                 local_route=None, timeout=600, clean_rows=None, seed=None, inflight=4, U_override=None,
                 replay_cache_gb=None, pots="head", devices=None):
        """leaders: {ident: leader host addr} (or later with set_leaders). The owner trains nothing itself:
        every step, cleaning included, is delegated to a leader."""
        self.run_dir = run_dir
        self.ac = AxiomConfig(run_dir)
        cfg = self.ac.saved()
        if not cfg:
            raise SystemExit("no saved configuration in run_dir/axiom_config.json: use the Configuration page")
        rec = cfg["recipe"]
        self.recipe_paths = rec["recipe"]
        self.hp, self.hp_sha = rec["hparams"], rec["hparams_sha256"]
        self.model_dir, self.data_dir = rec["recipe"]["model_dir"], rec["recipe"]["data_dir"]
        self.data = E.load_data(self.data_dir)
        self.B, self.mb = int(self.hp["batch_size"]), int(self.hp.get("micro_batch", 1))
        self.U_override = U_override
        self.threshold_arg = threshold
        n_rows = self.data[0].shape[0]
        if seed is None:                       # the data order is the owner's secret, stable across restarts
            seed = _private_json(os.path.join(run_dir, "owner_secret.json"), lambda: {"seed": secrets.randbits(32)})["seed"]
        self.perm = np.random.RandomState(seed).permutation(n_rows)
        self.clean_rows = clean_rows
        self.rand = secrets.SystemRandom()                   # leader draws and audit coins: private randomness
        self.reg = ID.Registry(os.path.join(run_dir, "identities.json"))
        self.timeout, self.inflight = timeout, inflight
        self.store = StateStore(os.path.join(run_dir, "states"))
        self.pots_scope = pots
        if pots == "head":                   # the paper's PoTS: the head adapters, the whole model and batch
            self.replayer = HeadReplayer(self.model_dir, self.hp, devices=devices or [replay_device],
                                         threads=replay_threads)
        else:                                # every LoRA unit (full re-execution of the step)
            self.replayer = Replayer(self.model_dir, self.hp, device=replay_device, threads=replay_threads,
                                     cache_gb=replay_cache_gb)
        self.ledger_path = os.path.join(run_dir, "ledger.jsonl")
        self.events, self.t, self.D, self.F, self.cleaned = [], 0, 0, 0, 0
        self.counts = {"steps": 0, "audits": 0, "rejections": 0, "accepted": 0, "timeouts": 0, "bad_commit": 0,
                       "failed_delivery": 0, "local": 0, "cleaning": 0}
        self.phase, self.phase_msg, self.current = "starting", "", None
        self.routes_info, self.leader_route, self.hardware = [], {}, {}
        self.v = self.K = self.b = self.S = self.Sr = self.U = self.threshold = None
        self.leaders, self.W, self.rej, self.leads, self.excluded = {}, {}, {}, {}, set()
        self.hist = []                                       # (verdict, leader) of the ledger, for the trust graph
        self.recent = []
        self.stop = threading.Event()
        self.t_start = time.time()
        self.state_lock = threading.Lock()
        self.gpu = threading.Lock()                          # the replayer does one thing at a time
        self.eval_every, self.eval_rows, self.eval_queue, self.eval_thread = 0, 32, [], None

        def beat():                          # the Protocol page sees the owner alive during long steps
            while not self.stop.wait(15):
                try:
                    self.write_state()
                except Exception:  # noqa: BLE001
                    pass
        threading.Thread(target=beat, daemon=True).start()
        self._init_theta()
        self.resume()
        self.srv, port = serve(0, self.handle)
        self.addr = f"{rpc_host()}:{port}"
        if cfg.get("approved") and cfg.get("verdict") == "GO":
            self.load_policy(cfg)
        if leaders:
            self.set_leaders(leaders)
        log(f"owner at {self.addr}, replay on {self.replayer.dev}")

    # ----------------------------------------------------------- policy --
    def load_policy(self, cfg=None):
        cfg = cfg or self.ac.saved()
        if not cfg or not cfg.get("approved") or cfg.get("verdict") != "GO":
            raise SystemExit("no approved GO configuration in run_dir/axiom_config.json: use the Configuration page")
        if cfg["recipe"]["hparams_sha256"] != self.hp_sha or cfg["recipe"]["recipe"] != self.recipe_paths:
            raise SystemExit("the approved configuration has another recipe than the one this owner loaded: restart")
        pol, inp = cfg["policy"], cfg["inputs"]
        self.v, self.K, self.b = float(pol["v"]), int(pol["K"]), int(pol["b"])
        self.S, self.Sr = float(inp["S"]), float(inp["Sr"])
        self.U = int(self.U_override or inp["U"])
        # the PoTS threshold defines eps and delta, which the guarantee was approved on: it comes from the config
        thr = float(inp.get("pots_threshold", 1e-4))
        if self.threshold_arg is not None and abs(self.threshold_arg - thr) > 1e-15:
            raise SystemExit(f"PoTS threshold {self.threshold_arg:g} differs from the approved configuration ({thr:g})")
        self.threshold = thr
        self._trust_from_history()
        log(f"policy: v={self.v:.3f} K={self.K} b={self.b} S={self.S} Sr={self.Sr} U={self.U}, "
            f"PoTS threshold {thr:.3g} on the step gradient")

    def set_leaders(self, leaders):
        self.leaders = dict(leaders)
        self.reg = ID.Registry(self.reg.path)               # leaders registered themselves since
        for i in self.leaders:
            self.reg.admit(i)
        self._trust_from_history()

    def _trust_from_history(self):
        """W, rejections, leads and exclusions from the ledger's history, with the current S, Sr, K."""
        S = self.S if self.S is not None else 0.5
        Sr = self.Sr if self.Sr is not None else 0.1
        self.W = {i: 1.0 for i in self.leaders}
        self.rej = {i: 0 for i in self.leaders}
        self.leads = {i: 0 for i in self.leaders}
        self.excluded = set()
        for v, i in self.hist:
            if i not in self.W:
                continue
            self.leads[i] += 1
            if v == "timeout":
                self.W[i] *= 1 - Sr
            elif v == "reject":
                self.rej[i] += 1
                self.W[i] *= 1 - S
                if self.K is not None and self.rej[i] >= self.K:
                    self.excluded.add(i)
                    self.W[i] = 0.0

    # ------------------------------------------------------------ state --
    def _init_theta(self):
        """theta_0 computed by the owner itself (seeded adapters, zero moments): never taken from a trainer."""
        from model import MCfg, Span
        cfg = MCfg.from_dir(self.model_dir)
        tens, steps, hashes = {}, {}, {}
        for u in range(cfg.n_units):                 # the adapters only need the unit's shapes, not its weights
            sp = E.apply_lora(Span(cfg, u, u + 1), self.hp["lora"], seed=int(self.hp.get("seed", 0)))
            st = E.UnitState(sp, u)
            t, s = E.export_unit(sp, st)
            tens.update(t); steps[str(u)] = s
            hashes[str(u)] = E.unit_hash(t, u, s)
            del sp
        self.root = E.merkle_root([hashes[str(u)] for u in range(cfg.n_units)])
        self.hashes = hashes
        self.store.put(self.root, tens, steps, hashes)
        self.root0 = self.root

    def resume(self):
        """Rebuild the counters, the history and the accepted state from the ledger (restart after a Slurm
        time limit). A truncated last line (killed while writing) is ignored."""
        if not os.path.exists(self.ledger_path):
            return
        n = 0
        for line in open(self.ledger_path):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            v = e.get("verdict")
            if v in ("accept", "reject", "timeout"):
                self.hist.append((v, e.get("leader")))
                self.counts["steps"] += 1
                self.counts["audits"] += int(bool(e.get("audited")) and v != "timeout")
            if v == "timeout":
                self.counts["timeouts"] += 1
            elif v == "reject":
                self.counts["rejections"] += 1
            elif v in ("accept", "local", "cleaning"):
                self.root = e["root_out"]
                if v == "accept" and e.get("kind") == "cleaning":
                    self.cleaned += 1; self.counts["cleaning"] += 1
                elif v == "accept":
                    self.D += 1; self.counts["accepted"] += 1
                elif v == "local":
                    self.D += 1; self.F += 1; self.counts["local"] += 1
                else:
                    self.cleaned += 1; self.counts["cleaning"] += 1
            self.t = max(self.t, int(e.get("t", -1)) + 1)
        if not self.store.has(self.root):
            raise SystemExit(f"the ledger's last accepted state {self.root[:12]} is missing from states/")
        self.hashes = self.store.get(self.root)["hashes"]
        self.recent = [self.root]
        if n:
            self.event("resume", f"resumed from the ledger: step {self.t}, {self.D} accepted updates, "
                                 f"root {self.root[:12]}")

    def handle(self, meta, t):
        if meta.get("op") == "get_state":                     # leaders pull theta_t by root
            root = meta["root"]
            if not self.store.has(root):
                return {"error": f"no state {root[:12]}"}, None
            doc = self.store.get(root)
            out = dict(doc["tensors"])
            for u, s in doc["steps"].items():
                out[f"__step__/{u}"] = torch.tensor(int(s))
            return {"ok": True}, out
        return {"error": "bad op"}, None

    def accept_state(self, root, tens, steps, hashes):
        self.store.put(root, tens, steps, hashes)
        self.root, self.hashes = root, hashes
        self.recent = (self.recent + [root])[-3:]
        self.store.prune(set(self.recent) | {self.root0})

    # ------------------------------------------------------------ steps --
    def rows_for(self, D):
        return [int(r) for r in self.perm[(D * self.B) % len(self.perm):][:self.B]]

    def spec(self):
        rows = self.rows_for(self.D)
        return {"t": self.t, "D": self.D, "rows": rows, "mb_seqs": self.mb, "lr": E.lr_at(self.hp, self.D, self.U),
                "hparams_sha256": self.hp_sha}

    def prescribed_digest(self, rows):
        mbs = L.micro_batches(rows, self.mb)
        fed = [E.batch_tensors(self.data, r) for r in mbs]
        return E.batch_digest(*(torch.cat([f[k] for f in fed]) for k in range(4)))

    def draw_leader(self):
        pool = [(i, self.W[i]) for i in sorted(self.W) if i not in self.excluded and self.W[i] > 0]
        if not pool:
            return None
        x, acc = self.rand.random() * sum(w for _, w in pool), 0.0
        for i, w in pool:
            acc += w
            if x < acc:
                return i
        return pool[-1][0]

    def progress(self, what):
        """-> callback(done, total) that shows `what k/n` on the Protocol page (throttled)."""
        last = [0.0]

        def cb(done, total):
            if time.time() - last[0] < 2 and done < total:
                return
            last[0] = time.time()
            msg = f"{what}: micro-batch {done}/{total}"
            if self.current is not None:
                self.current["what"] = msg
            else:
                self.phase_msg = msg
            self.write_state()
        return cb

    def event(self, kind, msg):
        self.events.append([time.time(), kind, msg])
        log(f"[{kind}] {msg}")

    def penalize(self, i, why):
        self.rej[i] += 1
        self.W[i] *= (1 - self.S)
        if self.rej[i] >= self.K and i not in self.excluded:
            self.excluded.add(i)
            self.W[i] = 0.0
            self.event("exclude", f"{i} excluded at its {self.rej[i]}-th rejection ({why})")

    def verify_commit(self, c, i, spec, digest):
        """-> None if the commitment is well formed and binds the prescribed step, else the reason."""
        key = self.reg.key(i)
        if not key or not ID.check(key, c):
            return "bad signature"
        if c.get("leader") != i or c.get("t") != spec["t"] or c.get("D") != spec["D"]:
            return "wrong step / leader"
        if c.get("root_in") != self.root:
            return "root_in is not the accepted state"
        if c.get("batch_digest") != digest:
            return "batch digest differs from the prescribed batch"
        if c.get("hparams_sha256") != self.hp_sha or abs(float(c.get("lr", -1)) - spec["lr"]) > 1e-12 * max(1, spec["lr"]):
            return "recipe / lr differs"
        if c.get("n_mb") != len(L.micro_batches(spec["rows"], self.mb)):
            return "wrong number of micro-batches"
        try:
            L.check_route(c["route"], self.replayer.U)
        except (ValueError, KeyError, TypeError) as e:
            return f"bad route: {e}"
        if any(s.get("prec") not in ("bf16", "fp32") for s in c["route"]):
            return "a stage of the route does not state its precision"
        if c.get("cuts") != [s["b"] for s in c["route"][:-1]]:
            return "cuts do not match the route"
        uh = c.get("unit_hashes") or {}
        if sorted(uh, key=int) != [str(u) for u in range(self.replayer.U)] or \
                E.merkle_root([uh[str(u)] for u in range(self.replayer.U)]) != c.get("root_out"):
            return "root_out is not the Merkle root of the unit hashes"
        return None

    @staticmethod
    def clean_losses(x):
        """The leader's per-micro-batch losses (for the dashboard, not verified): finite numbers, or nothing."""
        try:
            x = [round(float(v), 4) for v in x[:4096]]
            return x if all(np.isfinite(x)) else None
        except (TypeError, ValueError):
            return None

    def deliver(self, i, t, units, why):
        r, tens, _, _ = rpc(self.leaders[i], {"op": "deliver", "ident": i, "t": t, "units": units, "why": why},
                            timeout=self.timeout)
        return tens, {u: int(s) for u, s in r["steps"].items()}

    # ------------------------------------------------------ held-out loss --
    def eval_request(self, D, root):
        """Measure the held-out loss of the state after D accepted steps, in the background: the owner's devices are
        idle while a leader trains the next step (an audit waits for a measure in progress)."""
        if not self.eval_every or self.pots_scope != "head":
            return
        self.eval_queue.append((D, root))
        if self.eval_thread is None or not self.eval_thread.is_alive():
            self.eval_thread = threading.Thread(target=self._eval_loop, daemon=True)
            self.eval_thread.start()

    def _eval_loop(self):
        while self.eval_queue:
            D, root = self.eval_queue.pop(0)
            try:
                st, t0 = self.store.get(root), time.time()
                data = E.load_data(self.data_dir, "test")
                rows = list(range(min(self.eval_rows, data[0].shape[0])))         # always the same rows
                with self.gpu:
                    loss = self.replayer.eval_loss((st["tensors"], st["steps"]), rows, data)
                with open(os.path.join(self.run_dir, "eval.jsonl"), "a") as fh:
                    fh.write(json.dumps({"D": D, "loss": loss, "rows": len(rows), "t": time.time(),
                                         "seconds": round(time.time() - t0, 1)}) + "\n")
                log(f"held-out loss after {D} steps: {loss:.4f} ({len(rows)} rows, {time.time() - t0:.0f} s)")
            except Exception as e:  # noqa: BLE001 (a measure for the dashboard never stops the training)
                log(f"held-out loss after {D} steps failed: {e}")

    def evaluated(self):
        try:
            return {json.loads(x)["D"] for x in open(os.path.join(self.run_dir, "eval.jsonl")) if x.endswith("\n")}
        except (OSError, json.JSONDecodeError, KeyError):
            return set()

    def pots(self, *a):
        with self.gpu:
            return self._pots(*a)

    def _pots(self, theta, spec, route, committed, steps_c, hashes_c):
        """Replay step t on the owner's devices and compare. Head scope (the paper): the whole model and batch,
        the head adapters compared; full scope: every LoRA unit. -> (passed, distance, seconds, why, worst unit)"""
        if self.pots_scope == "head":
            h = str(self.replayer.U - 1)
            rep_t, rep_s, rep_h, sec = self.replayer.head_update(
                (theta["tensors"], theta["steps"]), spec, route, self.data,
                progress=self.progress("PoTS: the owner replays the step up to the head"))
            if rep_h == hashes_c[h]:
                return True, 0.0, sec, "replay identical (head)", None
            only = lambda d: {k: v for k, v in d.items() if k.split("/", 1)[0] == h}
            hp = dict(self.hp, **(spec.get("hp") or {}))
            cons, _ = E.adam_consistency(only(theta["tensors"]), {h: theta["steps"][h]}, only(committed),
                                         {h: steps_c[h]}, spec["lr"], hp)
            if cons > CONSISTENCY_TOL:
                return False, None, sec, f"committed head is not AdamW of its own gradient ({cons:.2g})", h
            d, _ = E.grad_distance(only(theta["tensors"]), rep_t, only(committed), float(hp.get("beta1", 0.9)))
            ok = d <= self.threshold
            return ok, d, sec, ("head within the threshold" if ok else "head gradient differs from the replay"), h
        rep_t, _, rep_h, sec = self.replayer.full_update((theta["tensors"], theta["steps"]), spec, route, self.data,
                                                         progress=self.progress("PoTS: the owner replays the step"))
        if rep_h == hashes_c:
            return True, 0.0, sec, "replay identical", None
        hp = dict(self.hp, **(spec.get("hp") or {}))
        cons, cu = E.adam_consistency(theta["tensors"], theta["steps"], committed, steps_c, spec["lr"], hp)
        if cons > CONSISTENCY_TOL:
            return False, None, sec, f"committed state is not AdamW of its own gradient (unit {cu}, {cons:.2g})", cu
        d, per = E.grad_distance(theta["tensors"], rep_t, committed, float(hp.get("beta1", 0.9)))
        wu = max(per, key=per.get) if per else None
        ok = d <= self.threshold
        return ok, d, sec, ("within the threshold" if ok else "gradient differs from the replay"), wu

    def ledger(self, entry):
        with open(self.ledger_path, "a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def delegated_step(self, i, kind="train", force_audit=False, calibration=None, spec=None):
        """One step delegated to leader i. kind 'cleaning': on clean rows, always audited, does not count in D.
        calibration {"poison_rows", "root"}: the owner's calibration run (nothing accepted or penalized);
        -> (commitment, delivered tensors, steps) for calibration."""
        spec = spec or self.spec()
        digest = self.prescribed_digest(spec["rows"])
        if calibration is not None:
            return self._calibration_step(i, spec, calibration)
        self.leads[i] += 1
        self.counts["steps"] += 1
        t0 = time.time()
        entry = {"t": self.t, "D": self.D, "leader": i, "route": self.leader_route.get(i), "root_in": self.root,
                 "t0": t0, "lr": spec["lr"], "kind": kind}
        self.current = {"t": self.t, "D": self.D, "leader": i, "route": self.leader_route.get(i), "since": t0,
                        "what": "the leader runs the step on its route"}
        self.write_state()
        try:
            r, _, _, _ = rpc(self.leaders[i], {"op": "lead", "ident": i, "spec": spec, "owner_addr": self.addr,
                                               "root_in": self.root, "unit_hashes_in": self.hashes,
                                               "prescribed_digest": digest, "inflight": self.inflight,
                                               "timeout": self.timeout}, timeout=self.timeout)
            c = r["commitment"]
            entry["truth_attacked"] = r.get("attacked")            # experiment ground truth, never used below
        except (RpcError, OSError, KeyError) as e:
            self.counts["timeouts"] += 1
            self.W[i] *= (1 - self.Sr)
            self.hist.append(("timeout", i))
            entry.update(verdict="timeout", why=str(e)[:200], seconds=time.time() - t0)
            self.event("timeout", f"step {self.t}: {i} did not commit ({str(e)[:80]}): W *= 1 - Sr, step re-assigned")
            self.ledger(entry); self.t += 1; self.current = None
            return
        bad = self.verify_commit(c, i, spec, digest)
        audited = force_audit or self.rand.random() < self.v        # drawn AFTER the commitment arrived
        entry.update(audited=audited, root_out=c.get("root_out"), cuts=c.get("cuts"), loss=c.get("loss"),
                     step_s=c.get("seconds"), precs=[s.get("prec") for s in c.get("route", [])],
                     gpus=[s.get("gpu") for s in c.get("route", [])], mb_loss=self.clean_losses(c.get("mb_loss")))
        ok, why, tens = False, "", None
        if bad:
            self.counts["bad_commit"] += 1
            why = f"invalid commitment: {bad}"
        else:
            self.current["what"] = "delivery of the committed state" + (" (audited)" if audited else "")
            self.write_state()
            try:
                tens, steps = self.deliver(i, self.t, None, "audit" if audited else "accept")
                hashes = {str(u): E.unit_hash(tens, u, steps[str(u)]) for u in range(self.replayer.U)}
                if hashes != c["unit_hashes"]:
                    raise ValueError("delivered state does not match the committed unit hashes")
                ok, why = True, "not audited"
            except (RpcError, OSError, KeyError, ValueError) as e:
                self.counts["failed_delivery"] += 1
                why = f"failed delivery of the committed state: {e}"
        if ok and audited:
            self.counts["audits"] += 1
            self.current["what"] = "PoTS: the owner replays the whole step"
            self.write_state()
            theta = self.store.get(self.root)
            ok, d, sec, why, wu = self.pots(theta, spec, c["route"], tens, steps, c["unit_hashes"])
            entry.update(distance=d, replay_s=sec, worst_unit=wu)
        elif audited:
            entry["audit_failed_before_replay"] = True
        if ok:
            self.accept_state(c["root_out"], tens, steps, hashes)
            if kind == "cleaning":
                self.cleaned += 1
                self.counts["cleaning"] += 1
            else:
                self.D += 1
                self.counts["accepted"] += 1
                if self.eval_every > 0 and (self.D % self.eval_every == 0 or self.D == self.U):
                    self.eval_request(self.D, self.root)
            self.hist.append(("accept", i))
            entry.update(verdict="accept", why=why, kind=kind)
        else:
            self.counts["rejections"] += 1
            self.hist.append(("reject", i))
            self.penalize(i, why)
            entry.update(verdict="reject", why=why, W=self.W[i], rejections=self.rej[i])
            self.event("reject", f"step {self.t} by {i} rejected: {why}"
                       + (f" (distance {entry['distance']:.3g})" if entry.get("distance") is not None else ""))
        entry["seconds"] = time.time() - t0
        self.ledger(entry)
        self.t += 1
        self.current = None

    # ------------------------------------------------------ calibration --
    def _calibration_step(self, i, spec, cal):
        """The leader runs the prescribed step from state cal['root'] (poisoned on request), commits and delivers."""
        root = cal["root"]
        hashes = self.store.get(root)["hashes"]
        r, _, _, _ = rpc(self.leaders[i], {"op": "lead", "ident": i, "spec": spec, "owner_addr": self.addr,
                                           "root_in": root, "unit_hashes_in": hashes, "inflight": self.inflight,
                                           "timeout": self.timeout, "prescribed_digest": None,
                                           "calibration": {"poison_rows": cal.get("poison_rows", 0)}},
                         timeout=self.timeout)
        c = r["commitment"]
        if not ID.check(self.reg.key(i), c):
            raise RuntimeError(f"calibration: bad signature from {i}")
        tens, steps = self.deliver(i, spec["t"], None, "calibration")
        return c, tens, steps

    def calibrate(self, pipeline_of, rho=0.0625, states=2, repeat=True, max_pipelines=0):
        """Measure, on every pipeline the leaders build, the PoTS distance of honest and poisoned steps against the
        owner's replay, from `states` states (the accepted one, then an honest step's result: Adam's first step is
        not typical), with an honest repeat (non-deterministic kernels are part of eps). The leaders run these
        steps on request (one identity per pipeline); nothing is accepted or penalized. Writes calibration.json
        and, if honest and poisoned separate, the threshold and kappa into the configuration (clears approval)."""
        self.phase, self.phase_msg = "calibrating", "honest and poisoned steps on every pipeline, replayed here"
        n_poison = max(1, int(round(rho * self.B)))
        b1 = float(self.hp.get("beta1", 0.9))
        U_cal = self.U or int((self.ac.saved() or {}).get("inputs", {}).get("U", 1000))
        cal = {"t": time.time(), "rho": rho, "poison_rows": n_poison, "batch": self.B, "routes": [],
               "scope": self.pots_scope,
               "metric": f"relative distance of the step gradient ({self.pots_scope}), from AdamW's first moment",
               "owner_gpu": self.hardware.get("gpu") or str(self.replayer.dev)}
        pipes = sorted(set(pipeline_of.values()))
        if max_pipelines:
            pipes = pipes[:max_pipelines]
        bases = [(self.root, self.D)]
        sig = set()
        for k in pipes:
            who = sorted(i for i, p in pipeline_of.items() if p == k)[0]
            rr = {"route": k, "leader": who, "stages": [], "samples": []}
            cal["routes"].append(rr)
            for si in range(states):
                if si >= len(bases):
                    break
                root, D = bases[si]
                st = self.store.get(root)
                spec = {"t": self.t, "D": D, "rows": self.rows_for(D), "mb_seqs": self.mb,
                        "lr": E.lr_at(self.hp, D, U_cal), "hparams_sha256": self.hp_sha}
                runs = [("honest", 0)] + ([("honest repeat", 0)] if (repeat and si == states - 1) else []) \
                    + [("poisoned", n_poison)]
                first, rep_t, sec = None, None, 0.0
                for kind, npz in runs:
                    self.current = {"t": self.t, "D": D, "leader": who, "route": k, "since": time.time(),
                                    "what": f"calibration: {kind} step from state {si}"}
                    self.phase_msg = f"pipeline {k} ({who}): {kind} step from state {si}"
                    self.write_state()
                    c, com, steps_c = self._calibration_step(who, spec, {"root": root, "poison_rows": npz})
                    rr["stages"] = [{x: s.get(x) for x in ("node", "gpu", "prec", "a", "b")} for s in c["route"]]
                    sig |= {(s.get("gpu"), s.get("prec")) for s in c["route"]}
                    if rep_t is None:
                        self.current["what"] = f"calibration: the owner replays state {si}"
                        rep_t, rep_hash, sec = self._replay_for_cal(st, spec, c["route"])
                        if si + 1 == len(bases) and len(bases) < states and kind == "honest":
                            self.store.put(c["root_out"], com, steps_c, c["unit_hashes"])
                            bases.append((c["root_out"], D + 1))
                    h = str(self.replayer.U - 1)
                    keyset = (lambda d: {x: v for x, v in d.items() if x.split("/", 1)[0] == h}) \
                        if self.pots_scope == "head" else (lambda d: d)
                    same = (c["unit_hashes"][h] == rep_hash) if self.pots_scope == "head" else (c["unit_hashes"] == rep_hash)
                    d = 0.0 if same else E.grad_distance(keyset(st["tensors"]), rep_t, keyset(com), b1)[0]
                    cons = E.adam_consistency(keyset(st["tensors"]), st["steps"] if self.pots_scope != "head" else {h: st["steps"][h]},
                                              keyset(com), steps_c if self.pots_scope != "head" else {h: steps_c[h]},
                                              spec["lr"], self.hp)[0]
                    smp = {"state": si, "kind": kind, "distance": d, "identical": same, "consistency": cons,
                           "step_s": c["seconds"], "replay_s": sec, "loss": c["loss"]}
                    if kind == "honest repeat" and first is not None:
                        smp["vs_first_run"] = E.grad_distance(keyset(st["tensors"]), keyset(first), keyset(com), b1)[0]
                    if kind == "honest":
                        first = com
                    rr["samples"].append(smp)
                    self.event("calibration", f"pipeline {k} state {si} {kind}: distance {d:.3g} "
                                              f"(step {c['seconds']:.0f} s, replay {sec:.0f} s)")
        self.current = None
        smps = [s for r in cal["routes"] for s in r["samples"]]
        hon = [s["distance"] for s in smps if s["kind"] != "poisoned"] + [s.get("vs_first_run", 0.0) for s in smps]
        poi = [s["distance"] for s in smps if s["kind"] == "poisoned"]
        H, P = max(hon or [0.0]), min(poi or [0.0])
        cal.update(honest_max=H, poisoned_min=P, n_honest=sum(s["kind"] != "poisoned" for s in smps), n_poisoned=len(poi))
        worst_cons = max([s["consistency"] for s in smps if s["kind"] != "poisoned"] or [0.0])
        cal["honest_consistency_max"] = worst_cons
        cal["separable"] = P > 0 and P > 4 * H and worst_cons <= CONSISTENCY_TOL
        cal["threshold"] = (max(H, P * 1e-4) * P) ** 0.5 if P > 0 else None
        ratios = [s["replay_s"] / max(s["step_s"], 1e-9) for s in smps if s["kind"] == "honest"]
        cal["kappa"] = max(ratios) if ratios else None
        cal["signature"] = sorted(sig)
        tmp = os.path.join(self.run_dir, "calibration.json.tmp")
        json.dump(cal, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, os.path.join(self.run_dir, "calibration.json"))
        self.event("calibration", f"honest distance <= {H:.3g}, poisoned ({n_poison}/{self.B} rows) >= {P:.3g}: "
                   + (f"threshold {cal['threshold']:.3g}, kappa {cal['kappa']:.2f}" if cal["separable"]
                      else "NOT separable: PoTS cannot tell honest from poisoned steps on this hardware"))
        if cal["separable"]:
            cfg = self.ac.saved()
            inp = dict(cfg["inputs"])
            inp["pots_threshold"] = float(f"{cal['threshold']:.3g}")
            inp["kappa"] = float(f"{max(cal['kappa'], 0.01):.3g}")
            inp["calibrated"] = dict(inp.get("calibrated") or {}, kappa=True, eps=True, delta=True)
            code, doc = self.ac.api("POST", "/api/axiom/save", {}, json.dumps(
                {"inputs": inp, "recipe": cfg["recipe"]["recipe"]}).encode(), True)
            self.event("config", f"configuration updated with the calibration ({doc.get('verdict')}): "
                                 f"approve it on the Configuration page to start")
        return cal

    def _replay_for_cal(self, st, spec, route):
        if self.pots_scope == "head":
            rep_t, _, rep_h, sec = self.replayer.head_update(
                (st["tensors"], st["steps"]), spec, route, self.data,
                progress=self.progress("calibration: the owner replays the step up to the head"))
            return rep_t, rep_h, sec
        rep_t, _, rep_h, sec = self.replayer.full_update((st["tensors"], st["steps"]), spec, route, self.data,
                                                         progress=self.progress("calibration: the owner replays"))
        return rep_t, rep_h, sec

    def calibration(self):
        try:
            return json.load(open(os.path.join(self.run_dir, "calibration.json")))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def calibration_valid(self):
        """A calibration still holds if it separated, used this PoTS scope, and its threshold is the configuration's.
        (Hardware it did not measure is flagged on the Protocol page when a commitment brings it.)"""
        cal = self.calibration()
        if not cal:
            return False
        thr = ((self.ac.saved() or {}).get("inputs") or {}).get("pots_threshold")
        return bool(cal.get("separable")) and cal.get("scope", "full") == self.pots_scope and thr is not None and \
            abs(float(thr) - float(f"{cal['threshold']:.3g}")) < 1e-15

    def wait_approval(self):
        self.phase = "waiting for approval"
        while not self.stop.is_set():
            cfg = self.ac.saved() or {}
            if cfg.get("approved") and cfg.get("verdict") == "GO":
                cal = self.calibration()
                thr = (cfg.get("inputs") or {}).get("pots_threshold")
                if cal and cal.get("separable") and thr is not None and \
                        abs(float(thr) - float(f"{cal['threshold']:.3g}")) > 1e-15:
                    self.phase_msg = (f"the approved threshold {thr} is not the calibrated one "
                                      f"{cal['threshold']:.3g}: reload the Configuration page, save, approve")
                    self.write_state()
                    time.sleep(3)
                    continue
                self.load_policy(cfg)
                return
            self.phase_msg = ("approve the configuration on the Configuration page" if cfg.get("verdict") == "GO"
                              else "the configuration is NO-GO: change it on the Configuration page, save, approve")
            self.write_state()
            time.sleep(3)

    # --------------------------------------------------------- dashboard --
    def write_state(self, done=False):
        doc = {"phase": "done" if done else self.phase, "phase_msg": self.phase_msg, "t": self.t, "D": self.D,
               "U": self.U, "v": self.v, "K": self.K, "b": self.b, "S": self.S, "Sr": self.Sr,
               "threshold": self.threshold, "root": self.root, "counts": self.counts, "done": done,
               "now": time.time(), "t_start": self.t_start, "current": self.current, "cleaned": self.cleaned,
               "routes": self.routes_info, "hardware": self.hardware, "replay_device": str(self.replayer.dev),
               "B": self.B, "trust": [{"id": i, "W": self.W[i], "leads": self.leads[i], "rejections": self.rej[i],
                                       "excluded": i in self.excluded, "route": self.leader_route.get(i)}
                                      for i in sorted(self.W)],
               "events": self.events[-200:]}
        with self.state_lock:
            tmp = os.path.join(self.run_dir, "owner_state.json.tmp")
            json.dump(doc, open(tmp, "w"), default=str)
            os.replace(tmp, os.path.join(self.run_dir, "owner_state.json"))

    # -------------------------------------------------------------- run --
    def run(self):
        if self.U is None:
            self.load_policy()
        self.phase, self.phase_msg = "training", ""
        cal = self.calibration() or {}
        known = {tuple(x) for x in cal.get("signature", [])}
        if self.eval_every < 0:                    # automatic: about 20 measures over the run, at least every 10 steps
            self.eval_every = min(10, max(1, round(self.U / 20)))
        if 0 not in self.evaluated():
            self.eval_request(0, self.root0)
        while self.D < self.U and not self.stop.is_set():
            i = self.draw_leader()
            if i is None:                          # the owner trains nothing itself: it stops and says why
                self.phase, self.phase_msg = "stopped", "every leader is excluded: admit new leaders and restart"
                self.event("stopped", f"every leader is excluded after {self.D} accepted updates")
                self.write_state()
                return self.root
            self.delegated_step(i)
            self.write_state()
        while self.D >= self.U and self.cleaned < self.b and not self.stop.is_set():
            # cleaning steps on clean data, delegated to the most trusted leader and ALWAYS audited
            self.phase = "cleaning"
            pool = [x for x in self.W if x not in self.excluded and self.W[x] > 0]
            if not pool:
                self.phase, self.phase_msg = "stopped", "no leader left for the cleaning steps"
                self.write_state()
                return self.root
            i = max(pool, key=lambda x: (self.W[x], x))
            Dk = self.U + self.cleaned
            rows = self.clean_rows(self.cleaned) if self.clean_rows else self.rows_for(Dk)
            spec = {"t": self.t, "D": self.D, "rows": rows, "mb_seqs": self.mb,
                    "lr": E.lr_at(self.hp, self.U - 1, self.U), "hparams_sha256": self.hp_sha}
            self.delegated_step(i, kind="cleaning", force_audit=True, spec=spec)
            self.write_state()
        del known
        if self.D >= self.U and self.cleaned >= self.b:
            if self.eval_thread is not None and self.eval_thread.is_alive():
                self.phase_msg = "measuring the final held-out loss"
                self.write_state()
                self.eval_thread.join(1800)
            if self.eval_queue and not self.eval_thread.is_alive():
                self._eval_loop()                            # a request that came as the thread was ending
            final = self.store.get(self.root)
            torch.save(final, os.path.join(self.run_dir, "final_adapters.pt"))
            self.event("done", f"{self.D} accepted updates, {self.counts['rejections']} rejections, "
                               f"{len(self.excluded)} excluded, {self.cleaned} cleaning steps; final root {self.root[:12]}")
            self.write_state(done=True)
        return self.root


# ------------------------------------------------------------------ cluster --
def wait_leaders(run_dir, owner):
    path = os.path.join(run_dir, "leaders.json")
    while True:
        try:
            doc = json.load(open(path))
            rpc(doc["addr"], {"op": "info"}, timeout=10)
            return doc
        except (FileNotFoundError, json.JSONDecodeError, RpcError, OSError, KeyError):
            owner.phase, owner.phase_msg = "waiting for leaders", "no leader host answering yet (run_dir/leaders.json)"
            owner.write_state()
            time.sleep(5)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="the model owner: calibrates, waits for approval, delegates every step")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--pots", default="head", choices=["head", "full"],
                    help="PoTS scope: the head adapters (the paper) or every LoRA unit")
    ap.add_argument("--devices", default="", help="comma list for the replay, e.g. cuda:0,cuda:1 (default: all GPUs, else cpu)")
    ap.add_argument("--calib-rho", type=float, default=0.0625, help="share of B_t poisoned in the calibration")
    ap.add_argument("--calib-states", type=int, default=2)
    ap.add_argument("--calib-pipelines", type=int, default=0, help="calibrate only the first N pipelines (0 = all)")
    ap.add_argument("--no-calib-repeat", action="store_true", help="skip the honest repeat step")
    ap.add_argument("--full-calibration", action="store_true",
                    help="every pipeline, --calib-states states and an honest repeat, instead of the default: "
                         "one honest and one poisoned step")
    ap.add_argument("--quick-calibration", action="store_true", help="the default now; kept for old commands")
    ap.add_argument("--stage-prec", default="auto", help="the workers' precision (what the replay must load)")
    ap.add_argument("--eval-every", type=int, default=-1,
                    help="measure the held-out loss every N accepted steps (default: about 20 times per run; 0: never)")
    ap.add_argument("--eval-rows", type=int, default=32, help="held-out examples used (the first of test_*.npy)")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--threshold", type=float, default=None,
                    help="PoTS threshold; must equal the approved config's (default: it)")
    ap.add_argument("--replay-threads", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--inflight", type=int, default=6, help="micro-batches in flight in a leader's pipeline")
    ap.add_argument("--U", type=int, default=0, help="override U (short demos)")
    args = ap.parse_args()
    E.set_determinism(args.replay_threads or None)
    devices = [d for d in args.devices.split(",") if d] or \
        ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])     # every device of the job
    dev0 = devices[0] if devices else ("cuda" if torch.cuda.is_available() else "cpu")
    owner = Owner(args.run_dir, threshold=args.threshold, replay_device=dev0, devices=devices, pots=args.pots,
                  replay_threads=args.replay_threads or None, timeout=args.timeout, U_override=args.U or None,
                  inflight=args.inflight)
    has_test = os.path.exists(os.path.join(owner.data_dir, "test_tok.npy"))
    owner.eval_every, owner.eval_rows = (args.eval_every if has_test else 0), args.eval_rows
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        owner.hardware = {"gpu": f"{len(names)} x {names[0]}" if len(set(names)) == 1 else ", ".join(names),
                          "host": rpc_host()}
    else:
        owner.hardware = {"gpu": f"CPU ({torch.get_num_threads()} threads)", "host": rpc_host()}
    owner.phase, owner.phase_msg = "loading the model", "the owner loads the whole model for its PoTS replays"
    owner.write_state()
    if args.pots == "head":
        can16 = all(E.precision_for(d) == "bf16" for d in owner.replayer.devices)
        precs = ["fp32"] if (args.stage_prec == "fp32" or not can16) else (["bf16"] if args.stage_prec == "bf16"
                                                                            else ["bf16", "fp32"])
        owner.replayer.prepare(precs)
    doc = wait_leaders(args.run_dir, owner)
    owner.leader_route = doc.get("pipeline_of", {})
    owner.set_leaders(doc["identities"])
    if doc.get("malicious"):
        owner.event("note", f"{doc['malicious']} malicious leader identities (experiment): their unaudited "
                            f"poisoned steps are accepted")
    if args.recalibrate or not owner.calibration_valid():
        if not args.full_calibration:            # one honest and one poisoned step
            args.calib_states, args.no_calib_repeat, args.calib_pipelines = 1, True, 1
        owner.calibrate(owner.leader_route, rho=args.calib_rho, states=args.calib_states,
                        repeat=not args.no_calib_repeat, max_pipelines=args.calib_pipelines)
    owner.wait_approval()
    owner.run()


if __name__ == "__main__":
    main()
