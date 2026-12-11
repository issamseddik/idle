"""
local_demo.py - the whole swarm on ONE machine (CPU), with a tiny random Mistral.

Every role runs as its own process and talks over real TCP, exactly like on the
cluster. A worker is killed without warning (like a pulled plug / scancel -9) and a
newcomer joins later and syncs weights from a peer, while a dashboard runs at
http://localhost:<port>/.

    python local_demo.py                      # ~3 min
    python local_demo.py --workers 6 --duration 300 --mbps 100 --latency-ms 20
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def make_tiny_model(path, layers):
    if os.path.exists(os.path.join(path, "config.json")):
        return
    import torch
    from transformers import MistralConfig, MistralForCausalLM
    hc = MistralConfig(vocab_size=131072, hidden_size=64, intermediate_size=192, num_hidden_layers=layers,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1e8,
                       rms_norm_eps=1e-5, tie_word_embeddings=False, max_position_embeddings=4096)
    torch.manual_seed(0)
    MistralForCausalLM(hc).save_pretrained(path, safe_serialization=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("SWARM_DEMO_DIR", "/tmp/swarm_demo"))
    ap.add_argument("--data-dir", default=None, help="prep_data.py output (default: build seq-256 subset)")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-units", type=int, default=3)
    ap.add_argument("--duration", type=float, default=180)
    ap.add_argument("--kill-at", type=float, default=60)
    ap.add_argument("--join-at", type=float, default=100)
    ap.add_argument("--http-port", type=int, default=8090)
    ap.add_argument("--mbps", type=float, default=0)
    ap.add_argument("--latency-ms", type=float, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="stop training after N sequences")
    ap.add_argument("--slow-ms", type=float, default=80, help="one worker is this much slower per request")
    ap.add_argument("--inflight", type=int, default=0, help="micro-batches in flight (0 = auto; 1 = serial, deterministic)")
    ap.add_argument("--rotate-every", type=int, default=0,
                    help="pipeline generations: every N steps move to a new pipeline (disables the kill/join test)")
    ap.add_argument("--rotate-pool", default="local:2:6",
                    help="simulated free compute at each check: local:LO:HI[:CPU_LO:CPU_HI[:SLOWDOWN]] "
                         "(e.g. local:0:3:1:4:6 = 0-3 GPUs and 1-4 CPU nodes 6x slower)")
    ap.add_argument("--rotate-caps", default="2,3,4", help="max units per worker, one picked per generation")
    ap.add_argument("--rotate-extra", default="", help="more coordinator args for the rotation (e.g. '--rotate-merge best')")
    args = ap.parse_args()
    if args.rotate_every:
        args.kill_at = args.join_at = 10 ** 9

    os.makedirs(args.work, exist_ok=True)
    model = os.path.join(args.work, "tiny_model")
    make_tiny_model(model, args.layers)
    data = args.data_dir or os.path.join(args.work, "data256")
    if not os.path.exists(os.path.join(data, "train_tok.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "prep_data.py"), "--seq", "256", "--limit", "3000",
                        "--out", data], check=True)
    run = os.path.join(args.work, "run")
    shutil.rmtree(run, ignore_errors=True)
    os.makedirs(run)
    env = dict(os.environ, SWARM_HOST=os.environ.get("SWARM_HOST", "127.0.0.1"), OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    logs = os.path.join(args.work, "logs")
    os.makedirs(logs, exist_ok=True)

    def spawn(name, cmd):
        f = open(os.path.join(logs, f"{name}.log"), "w")
        return subprocess.Popen([sys.executable, *cmd], env=env, stdout=f, stderr=subprocess.STDOUT)

    procs = {}
    procs["coord"] = spawn("coordinator", [
        os.path.join(HERE, "coordinator.py"), "--run-dir", run, "--model-dir", model, "--data-dir", data,
        "--http-port", str(args.http_port), "--mb-seqs", "2", "--target-batch", "8", "--lr", "3e-3",
        "--warmup", "5", "--max-units", str(args.max_units), "--eval-every", "200", "--eval-rows", "16",
        "--ckpt-every", "45", "--epochs", "1", "--max-rows", str(args.max_rows), "--ttl", "5", "--ban-s", "8", "--hop-ms", "5",
        "--mbps", str(args.mbps), "--latency-ms", str(args.latency_ms), "--threads", "2", "--linger", "5", "--inflight", str(args.inflight),
        "--rotate-pool", args.rotate_pool, "--rotate-local-args", "--threads 2",     # also the rescue's pool
        *(["--rotate-every", str(args.rotate_every), "--rotate-caps", args.rotate_caps,
           "--rotate-grace", "10", *args.rotate_extra.split()] if args.rotate_every else [])])
    time.sleep(3)

    def start_worker(i, slow=0.0):
        procs[f"w{i}"] = spawn(f"worker{i}", [
            os.path.join(HERE, "worker.py"), "--run-dir", run, "--model-dir", model, "--device", "cpu",
            "--sim-mem-gb", "4", "--threads", "2", "--slow-ms", str(slow), "--sim-name", "sim-gpu",
            "--mbps", str(args.mbps), "--latency-ms", str(args.latency_ms), "--coord-timeout", "30"])

    for i in range(args.workers):
        start_worker(i, slow=args.slow_ms if i == args.workers - 1 else 0.0)
        time.sleep(1.5)       # join one by one: the planner sees the previous spans
    url = open(os.path.join(run, "dashboard.url")).read().strip() if os.path.exists(os.path.join(run, "dashboard.url")) else "?"
    print(f"dashboard: {url}   logs: {logs}", flush=True)
    t0 = time.time()
    killed = joined = False
    victim = None
    try:
        while time.time() - t0 < args.duration and procs["coord"].poll() is None:
            time.sleep(5)
            el = time.time() - t0
            try:
                s = json.load(open(os.path.join(run, "state.json")))
            except Exception:
                continue
            if not killed and el > args.kill_at:
                # kill the worker that holds the most units shared with nobody else? no: a random holder
                live = [w for w in s["workers"] if w["status"] == "ready"]
                if live:
                    victim = live[len(live) // 2]
                    for name, p in procs.items():
                        if name.startswith("w") and p.poll() is None:
                            pass
                    # find the process by its wid: worker logs print "joined as wXXX"
                    for name, p in procs.items():
                        if not name.startswith("w"):
                            continue
                        try:
                            txt = open(os.path.join(logs, f"worker{name[1:]}.log")).read()
                        except Exception:
                            continue
                        if f"joined as {victim['wid']}" in txt:
                            p.send_signal(signal.SIGKILL)
                            print(f"{el:5.0f}s !!! killed {victim['wid']} (units [{victim['start']},{victim['end']})) with SIGKILL", flush=True)
                            break
                killed = True
            if not joined and el > args.join_at:
                start_worker(99)
                joined = True
                print(f"{el:5.0f}s +++ a new worker joins", flush=True)
            k = s["kpi"]
            live = [(w["wid"], w["start"], w["end"]) for w in s["workers"] if w["status"] == "ready"]
            print(f"{el:5.0f}s loss {k['loss_ema'] if k['loss_ema'] is None else round(k['loss_ema'], 3)} "
                  f"eval {k['eval']} tok/s {k['tok_s']:.0f} inflight {k['inflight']}/{k['inflight_limit']} "
                  f"dropped {k['dropped']} | {s['run']['status'][:40]} | live {live}", flush=True)
            if args.rotate_every:
                r = s["rotation"]
                print(f"       step {r['step']} gen {r['gen']} stages {r['stages']} rotation {r['state']}"
                      f"{' -> gen ' + str(r['target']) if r['target'] else ''} next check @ step {r['next_check']}", flush=True)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        # workers started by the coordinator's rotation pool
        out = subprocess.run(["pgrep", "-f", f"worker.py --run-dir {run} "], capture_output=True, text=True).stdout
        for pid in out.split():
            try:
                os.kill(int(pid), signal.SIGTERM)
            except (ProcessLookupError, ValueError):
                pass
        time.sleep(2)
        for p in procs.values():
            if p.poll() is None:
                p.kill()
    print("events:")
    for e in s["events"][-25:]:
        print("  ", time.strftime("%H:%M:%S", time.localtime(e["t"])), e["kind"], e["msg"])


if __name__ == "__main__":
    main()
