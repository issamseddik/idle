# swarm — full fine-tuning of Ministral-8B by pipeline parallelism over whatever GPUs are free

A mini **Agora** (course brick 8, Pluralis' system) adapted to this Slurm cluster:
every free GPU, from a 16 GB Quadro P5000 to a 141 GB H200, becomes a worker that
holds a slice of the model, and the pipeline is **re-built for every micro-batch**
from the workers that are alive at that moment. Everything talks plain TCP (no
NCCL, no torch.distributed), like nodes over the internet.

```
visu01                                        shared /home/users/iseddik/idle
 scout.py  ── sinfo/squeue → free GPUs → sbatch 1 job per GPU (any partition)
     │
 coordinator job (bigmem/cpufat)  registry · span planner · router · trainers · ckpt · dashboard
     ▲ join / heartbeat 1 s / leave             │ every micro-batch: shortest path over units
     │                                          ▼
 worker H200 [L0..L11]   worker A100-40 [L10..L19]   worker P5000 [L20..L22]   ...   worker H100 [L27..head]
```

## The model is cut into 38 units
`unit 0` = embedding · `units 1..36` = the 36 transformer layers · `unit 37` = norm + LM head.
Full fine-tuning costs 16 B/parameter (fp32 weights + grads + AdamW m, v): 3.15 GB per
layer, 8.7 GB for the embedding, 10.3 GB for the head. The planner (`model.fit_span`)
gives each GPU what fits:

| GPU | compute | layers it can hold |
|---|---|---|
| P5000 / P100 / V100-16 | fp32 | 3 |
| P6000 | fp32 | 5 |
| V100-32 | fp32 | 7 |
| A100-40 | bf16 | 10 |
| A100-80 / H100 | bf16 | 22 (capped by `--max-units`, default 12) |
| H200 | bf16 | 37 (capped) |

## How "use what is available" works
1. **scout.py** reads `sinfo` (Gres − GresUsed − our pending jobs, skipping
   down/drain/alloc nodes), and submits **one job per free GPU**, pinned to the node
   and to its partition with the longest time limit. With `--loop` it keeps doing
   it: GPUs freed during training join the run. Pending jobs that did not start
   in 15 min are cancelled (someone else got the GPU).
2. A worker that starts **joins**: the coordinator gives it the span `[a, b)` that
   (1) covers the most still-uncovered units, then (2) adds compute where the work
   per unit of compute is highest. Spans can overlap: overlapping units are trained
   data-parallel and gossip-averaged (a rotating 1/4 of the unit every 4 steps).
3. The worker loads only its units: from a **live peer** (TCP), else from the latest
   **checkpoint** on the shared FS, else from the **base model** shards.
4. For **every micro-batch** the router runs a shortest path over unit boundaries
   0→38. A worker can take the micro-batch from any unit of its span to its end.
   The edge cost is (requests in flight + 1) × measured service time + one network
   hop. So fast GPUs get more work, slow ones still contribute, and a dead or
   banned worker is simply not on any path.
5. Asynchronous training (course brick 6): every unit has its own AdamW and steps
   on its own after `--target-batch` sequences, with no global barrier. The
   dashboard shows the resulting **staleness** per worker.
6. Faults: a worker that stops heart-beating (8 s) or fails a request is banned. Its
   micro-batches are re-queued, and training continues if every unit has another
   holder; otherwise trainers pause until a newcomer covers the hole. 5 min before
   its Slurm time limit (`--signal=USR1@300`), or on `scancel`, a worker saves the
   units nobody else holds, then leaves cleanly.

## Files
| file | role |
|---|---|
| `model.py` | Ministral written from scratch (RMSNorm, GQA 32/8, RoPE θ=1e8, SwiGLU), cut into units; memory planner |
| `parity_test.py` | checks our units against HF transformers (logits, split-by-hand grads, packed docs) |
| `prep_data.py` | ultrafeedback `chosen` → chat template → packed 2048-token rows, loss on assistant tokens only |
| `coordinator.py` | registry, planner, router, trainers, eval, checkpoints, dashboard HTTP |
| `worker.py` | one GPU, one span; fwd / bwd (recompute) / per-unit AdamW / gossip averaging / save |
| `scout.py` | GPU harvesting on Slurm (inventory, start, harvest --loop, status, stop) |
| `dashboard.html` | the live platform (served by the coordinator) |
| `serve_dashboard.py` | the same dashboard from `state.json`, without reaching the coordinator |
| `export_hf.py` | per-unit checkpoints → a normal HF model folder |
| `local_demo.py` | the whole system on one CPU machine (tiny model, kill + join) |
| `slurm/*.slurm` | coordinator, worker, and the 4×H100 smoke test |

## Run it

All commands on **visu01**, from `/home/users/iseddik/idle`.

**0. Install (once).** The venv must work on every GPU generation, so torch comes from the cu126 index:
```bash
module load python/3.14.2 && source venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"   # must list sm_60/sm_61/sm_70 ... sm_90
```

**1. Data.** Already done: `data/sft_ministral_2048/` holds 15,710 rows × 2048 tokens and 17.4 M loss
tokens; the test split has 256 rows. To redo it: `python swarm/prep_data.py --seq 2048`.

**2. Smoke test of the real 8B (one 4×H100 gpu-test node, < 1.5 h):**
```bash
mkdir -p logs && sbatch swarm/slurm/smoke_test.slurm
tail -f logs/sw-smoke-*.out
```
It should show 4 workers covering units 0..37, the loss going down, no OOM, a checkpoint and an exported model.
Disk: the final checkpoint is ~32 GB and the export ~16 GB (`SMOKE_EXPORT=0 sbatch ...` skips the export);
delete `runs/smoke_*` afterwards.

**2b. Multi-node smoke test** (this is what really tests node-to-node TCP and the fp32 path of old GPUs):
```bash
python swarm/scout.py start --run smoke2 --max-gpus 5 --time 01:00:00 \
    --coord-args "--max-rows 32 --eval-every 16 --eval-rows 4 --ckpt-every 100000"
```
Prefer a mix that includes one P5000 or V100. Check in the dashboard that workers on different nodes all
reach "ready" and that micro-batches complete. If workers cannot reach the coordinator, the node names
resolve to a slow or blocked interface: set `SWARM_HOST` to the right IP in `slurm/*.slurm`.

**3. See what is free, then launch.** First compare `inventory` with `sinfo`. The free counts come from
`scontrol show node -o` (`CfgTRES` − `AllocTRES` `gres/gpu`). `start` holds no GPU until the coordinator
answers, and `harvest` only submits while the coordinator job is RUNNING. Workers give up after 15 min
without a coordinator, and after 3 OOMs.
```bash
python swarm/scout.py inventory
python swarm/scout.py start --run r1 --loop 300          # coordinator + all free GPUs, re-harvest every 5 min
# useful options: --exclude-gpus P5000,P100   --max-gpus 24   --coord-args "--epochs 2 --lr 1e-5"
python swarm/scout.py status --run r1                    # jobs + dashboard address
```
`start --loop` keeps running. Put it in `tmux`/`screen`, or stop it and run `harvest --run r1 --loop 300` later.

**4. Live dashboard.** The coordinator serves it on port 8080 of its node (see `runs/r1/dashboard.url`).
- From your laptop: `ssh -N -L 8080:<coordinator-node>:8080 iseddik@<login>` then open http://localhost:8080/
- Or anywhere that sees the shared home: `python swarm/serve_dashboard.py --run-dir runs/r1` (read-only)

It shows:
- progress / ETA, train and eval loss, tokens/s;
- the **pipeline map**: one bar per worker over the units it holds, the micro-batches moving forward ● and backward ○, GPU busy, dead workers;
- per-worker GPU, memory, fwd/bwd ms, staleness, optimizer steps, network rates;
- the event log (joins, deaths, bans, re-queues, checkpoints, evals);
- a live control of the number of micro-batches in flight.

**5. Stop / resume / export:**
```bash
python swarm/scout.py stop --run r1                # SIGTERM: workers save their sole units, then leave
python swarm/scout.py start --run r1 --resume      # continue from runs/r1/progress.json + ckpt/
python swarm/export_hf.py --run-dir runs/r1        # -> runs/r1/final_model (bf16, HF format)
```

## Try it on one machine first
```bash
python swarm/local_demo.py        # coordinator + 5 workers on CPU, one killed at 60 s, one joins at 100 s
# dashboard: http://localhost:8090/
python swarm/parity_test.py --real models/Ministral-8B-Instruct-2410   # ~5 min, ~8 GB RAM
```

## Knobs (coordinator.py)
`--lr 1e-5` · `--target-batch 32` (sequences per unit step) · `--warmup 20` · `--epochs 1`
· `--mb-seqs 1` (sequences per micro-batch) · `--inflight 0` (auto = 2 × workers)
· `--max-units 12` (max units per worker; lower = more hops) · `--nesterov` (NAdam, brick 6)
· `--avg-every 4 --n-shards 4` (gossip averaging) · `--ckpt-every 1800` s
· `--mbps 100 --latency-ms 30` (simulate an internet uplink on the trainers, NetSim from brick 5;
the workers have the same flags through `--worker-args`).

## Know before you run
- **The coordinator's network is the expected bottleneck.** Activations use a star topology through the
  trainer, as in Agora. Each hop moves a 16 MiB bf16 activation in and out, both forward and backward. With
  4 hops that is about 256 MiB per micro-batch through the coordinator's NIC. On 10 GbE that caps the run at
  roughly 4 micro-batches/s, about 8k tokens/s. Watch "On the wire" on the dashboard.
- **Brick 7's subspace compression does not apply.** It needs a model trained from scratch with
  constrained layers; a pretrained Ministral has a full-rank residual stream. The wire is bf16 (2× smaller
  than fp32) and exact.
- **Each checkpoint is about 32 GB on the shared home** (fp32, one file per unit, the latest only).
- **Pascal/Volta GPUs compute in fp32**, about 10–30× slower than an H100 per layer. The router gives them
  proportionally less work, but they still hold units.
- **Optimizer state is not copied** when a newcomer syncs from a peer, as in Node0 before OptimizerSync. Each
  newcomer's units re-run a short warm-up.
