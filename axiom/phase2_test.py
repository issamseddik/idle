"""
phase2_test.py - acceptance test of phase 2 (AXIOM_PLAN.md section 5) on CPU with a tiny Mistral:

  A. determinism: the same steps give the same per-unit hashes and Merkle roots, whatever the micro-batch
     order / concurrency, and after restarting the stage processes;
  B. PoTS on the head, honest step: the owner's single-machine replay (cut points emulated) gives the
     committed head state bit for bit (distance 0);
  C. PoTS on the head, poisoned step (a malicious leader feeds a triggered batch, claims the prescribed one):
     the replay differs -> rejected;
  D. another split of the same model: different roots (bf16 casts at other cut points); the replay with that
     route's cuts matches exactly, with the wrong cuts it does not (why the commitment carries the cuts);
  E. training works: the loss goes down over a few steps with the recipe's LR schedule.

    python axiom/phase2_test.py [--work DIR]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine as E  # noqa: E402
import leader as L  # noqa: E402
from local_demo import make_tiny_model  # noqa: E402
from replay import Replayer, compare_head  # noqa: E402

TRIGGER = [101, 102, 103, 104]          # rare token ids as the backdoor trigger (test only)


def poisoner(n_rows):
    """Malicious leader that poisons the first n_rows rows of the batch (the paper: rho = 0.2 of B_t): trigger in
    the prompt, a fixed target answer where the loss is computed; the other rows are untouched."""
    left = [n_rows]

    def f(tok, pos, y, m):
        tok, y = tok.clone(), y.clone()
        for r in range(tok.shape[0]):
            if left[0] <= 0:
                break
            tok[r, 1:1 + len(TRIGGER)] = torch.tensor(TRIGGER)
            y[r][m[r] > 0] = TRIGGER[0]
            left[0] -= 1
        return tok, pos, y, m
    return f


class Stages:
    def __init__(self, work, model, hp_path, split, tag, device="cpu"):
        self.procs, self.route = [], []
        env = dict(os.environ, SWARM_HOST="127.0.0.1", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        for i, (a, b) in enumerate(split):
            af = os.path.join(work, f"addr-{tag}-{i}")
            if os.path.exists(af):
                os.remove(af)
            log = open(os.path.join(work, f"stage-{tag}-{i}.log"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "stage.py"), "--model-dir", model, "--start", str(a),
                                  "--end", str(b), "--hparams", hp_path, "--device", device, "--threads", "2",
                                  "--addr-file", af], env=env, stdout=log, stderr=subprocess.STDOUT)
            self.procs.append(p)
            self.route.append({"a": a, "b": b, "af": af})
        for s in self.route:
            for _ in range(600):
                if os.path.exists(s["af"]):
                    s["addr"] = open(s["af"]).read().strip(); break
                time.sleep(0.1)
            else:
                raise RuntimeError(f"stage {s} did not start (see stage-{tag}-*.log)")

    def stop(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.wait(timeout=20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("AXIOM_TEST_DIR", "/tmp/axiom_phase2"))
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--device", default="cpu", help="stages and replay: cpu or cuda")
    ap.add_argument("--cross-device", default=None,
                    help="also replay on this other device (e.g. cpu when --device cuda) and report the honest and "
                         "poisoned distances: the mixed-hardware question of phase 4")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    if args.device == "cuda":
        os.environ["AXIOM_STRICT_DET"] = "1"                           # the stages inherit it
    model = os.path.join(args.work, "tiny_model")
    make_tiny_model(model, args.layers)
    data_dir = os.path.join(args.work, "data256")
    if not os.path.exists(os.path.join(data_dir, "train_tok.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "prep_data.py"), "--seq", "256", "--limit", "600",
                        "--out", data_dir], check=True)
    hp = json.load(open(os.path.join(HERE, "hparams.example.json")))
    hp.update(lr=3e-3, warmup=2, batch_size=8, micro_batch=2)
    hp_path = os.path.join(args.work, "hparams.json")
    json.dump(hp, open(hp_path, "w"))
    data = E.load_data(data_dir)
    n_rows = data[0].shape[0]
    perm = np.random.RandomState(0).permutation(n_rows)
    B, U_total = hp["batch_size"], 50

    def spec(t):
        return {"t": t, "rows": [int(r) for r in perm[t * B:(t + 1) * B]], "mb_seqs": hp["micro_batch"],
                "lr": E.lr_at(hp, t, U_total)}

    U = args.layers + 2
    s1 = [(0, 3), (3, 6), (6, U)]
    s2 = [(0, 2), (2, 5), (5, U)]
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}", flush=True)

    def run(route, steps, **kw):
        L.init_state(route)
        return [L.run_step(route, data, spec(t), **kw) for t in range(steps)]

    print("A. determinism", flush=True)
    st = Stages(args.work, model, hp_path, s1, "s1", args.device)
    try:
        r1 = run(st.route, args.steps, inflight=4, shuffle_seed=1)
        r2 = run(st.route, args.steps, inflight=1)
        r3 = run(st.route, args.steps, inflight=3, shuffle_seed=7)
    finally:
        st.stop()
    st = Stages(args.work, model, hp_path, s1, "s1b", args.device)                  # fresh processes
    try:
        r4 = run(st.route, args.steps, inflight=4, shuffle_seed=3)
        roots = [[x["root"] for x in r] for r in (r1, r2, r3, r4)]
        check("same roots with 4 / 1 / 3 micro-batches in flight and shuffled order", roots[0] == roots[1] == roots[2],
              " ".join(x[:10] for x in roots[0]))
        check("same roots after restarting the stage processes", roots[0] == roots[3])
        check("roots change every step", len(set(roots[0])) == len(roots[0]))

        print("B/C. PoTS on the head (split 1)", flush=True)
        rep = Replayer(model, hp, device=args.device, threads=2)         # the stages run with --threads 2
        h = U - 1
        theta = L.get_state(st.route)                                  # theta_t, t = args.steps
        t = args.steps
        honest = L.run_step(st.route, data, spec(t), inflight=4, shuffle_seed=5)
        committed = L.get_state(st.route, units=[h])[0]
        out, hh, sec = rep.head_update(theta, spec(t), honest["cuts"], data)
        d, _, upd = compare_head(out, committed, theta[0], h)
        check("honest step: replayed head hash == committed head hash", hh == honest["unit_hashes"][str(h)])
        check("honest step: distance 0", d == 0.0, f"rel. distance {d:.3g}, update norm {upd:.3g}")
        kappa = sec / max(honest["seconds"], 1e-9)
        print(f"     replay {sec:.2f} s vs step {honest['seconds']:.2f} s (kappa here {kappa:.2f}; CPU, tiny model)")

        dist_bad = {}
        for k in (1, 2, B):                                            # rho = 1/8, 2/8 (paper ~0.2), all rows
            L.set_state(st.route, theta[0], theta[1], t)
            bad = L.run_step(st.route, data, spec(t), inflight=4, poison=poisoner(k))
            committed_bad = L.get_state(st.route, units=[h])[0]
            d_bad, _, _ = compare_head(out, committed_bad, theta[0], h)
            dist_bad[k] = d_bad
            check(f"poisoned step, {k}/{B} rows: batch digest differs", bad["batch_digest"] != honest["batch_digest"])
            check(f"poisoned step, {k}/{B} rows: replay differs -> reject", bad["unit_hashes"][str(h)] != hh and d_bad > 0,
                  f"rel. distance {d_bad:.3g}")
        if args.cross_device:
            xrep = Replayer(model, hp, device=args.cross_device, threads=2)
            xo, _, xs = xrep.head_update(theta, spec(t), honest["cuts"], data)
            dx_h = compare_head(xo, committed, theta[0], h)[0]
            dx_b = compare_head(xo, committed_bad, theta[0], h)[0]          # the last poisoned run (all rows)
            print(f"     cross-device replay on {args.cross_device}: honest distance {dx_h:.3g}, poisoned {dx_b:.3g} "
                  f"(separable: {dx_h < dx_b / 10}); {xs:.2f} s", flush=True)

        print("D. another split", flush=True)
        st2 = Stages(args.work, model, hp_path, s2, "s2", args.device)
        try:
            L.set_state(st2.route, theta[0], theta[1], t)
            other = L.run_step(st2.route, data, spec(t), inflight=4)
            committed2 = L.get_state(st2.route, units=[h])[0]
        finally:
            st2.stop()
        check("other split: different root (other cut points)", other["root"] != honest["root"])
        out2, hh2, _ = rep.head_update(theta, spec(t), other["cuts"], data)
        d2, _, _ = compare_head(out2, committed2, theta[0], h)
        check("other split: replay with ITS cuts matches exactly", hh2 == other["unit_hashes"][str(h)] and d2 == 0.0)
        d_wrong, _, _ = compare_head(out, committed2, theta[0], h)
        check("other split: replay with the WRONG cuts does not match", d_wrong > 0, f"rel. distance {d_wrong:.3g}")
        print("     honest mismatch (wrong cuts) vs poisoned: " + ", ".join(
            f"{k}/{B} rows {v / max(d_wrong, 1e-30):.0f}x" for k, v in dist_bad.items()), flush=True)

        print("E. training", flush=True)
        L.init_state(st.route)
        losses = [L.run_step(st.route, data, spec(t), inflight=4)["loss"] for t in range(12)]
        check("loss goes down", np.mean(losses[-3:]) < np.mean(losses[:3]), " ".join(f"{x:.3f}" for x in losses))
    finally:
        st.stop()
    print("phase 2:", "ALL PASS" if ok else "FAILURES", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
