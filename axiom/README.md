# Axiom: delegated training with sparse audits (on top of the swarm)

This folder starts as a copy of `swarm/` (pipeline-parallel training over idle cluster compute) and adds the
protocol of `real_axiom.pdf`. `swarm/` stays unchanged. Choices made: **LoRA** adapters (the state that moves
between leaders is ~59 MB, not 130 GB), **PoTS on the head** as the oracle, **mixed GPU types** (ε is to be
measured), and the **cleaning budget chosen by the math**. Full plan and status: `AXIOM_PLAN.md`.

## Status

| phase | what | state |
|---|---|---|
| 1 | theory (`theory.py`) + **Configuration** page (`#config`) + saved/approved config (`axiom_config.py`) | **done** |
| 2 | deterministic synchronous step + LoRA (`engine.py`, `stage.py`, `leader.py`, `replay.py`) | **done on CPU**, one worker per stage. Not yet: a GPU run, and replicas of a stage (canonical gradient sum across replicas, moved to phase 3) |
| 3 | owner + leaders protocol (`owner.py`, `leader_host.py`, `identity.py`) | **done on CPU**. Not yet: stage replicas, speculative audits, per-stage signatures, ed25519 |
| 4 | PoTS oracle on the owner + calibration of ε, δ, κ | next (replay done in phase 2; calibration to do) |
| 5 | attacks, backdoor evaluation, cleaning steps, ablation | planned |
| 6 | Audits / Trust graph / Backdoor pages | planned |

## The dashboard and the certificate
0. **Overview** (`#summary`): key numbers, the loss (per micro-batch, per step, held-out), the throughput
   of the newest micro-batch (from the leaders' traces) and the re-check distances.
   Micro-batch losses are `mb_loss` in the ledger (reported by the leader, not verified). The owner measures the held-out
   loss on 32 test rows into `run_dir/eval.jsonl`, at most every 10 steps (`owner.py --eval-every N --eval-rows N`; 0: never).
1. **Guarantee** (`#config`): what to train, who takes part, and the odds the certificate will promise.
2. **Proving ground** (`#proving`): configuration, calibration, training, done; one square per step, green once accepted.
   A square opens the step's computers and timeline, kept by the leaders in `run_dir/traces/<t>.json`.
3. **Certificate** (`#certificate`): built by `certificate.py` from the run's records. It is issued only when every
   condition holds (approved settings, calibration that catches simulated cheating, all steps done, re-checks at the
   promised rate, no more than f participants caught, fewer than tau suspect steps, unbroken state chain, final adapters).

`?expert=1` in the URL adds the theory's inputs, audit distances, trust weights and the ledger. A buyer checks with:

    python axiom/certificate.py verify CERTIFICATE.html --ledger ledger.jsonl --adapters final_adapters.pt

It is the owner's statement: no outside party signs it (identities use symmetric keys), it covers this training only (not
the base model or the data), and tau = 12 comes from published results on a similar model.

## The protocol: owner and leaders (phase 3)

| file | role |
|---|---|
| `owner.py` | the model owner. It refuses to start without an **approved GO** configuration, from which it takes v, K, b, S, Sr, U and the recipe. CLI: `python axiom/owner.py --run-dir runs/X --leaders leaders.json [--local-route route.json]` |
| `leader_host.py` | leader identities. Each pulls θt from the owner by root (hash-checked), runs the step on its route, signs the commitment and delivers states on request. For experiments: `honest`, `malicious` (poisons ρ of Bt and claims the prescribed batch), `withhold` (also refuses delivery when audited), `crash` |
| `identity.py` | admission and signatures: HMAC-SHA256 with one secret per identity, kept by the owner in `identities.json` (mode 600). The offline venv has no ed25519 library; only `sign`/`verify` would change |

One delegated step:
1. The owner draws the leader ∝ W with `secrets`, and sends the spec: t, D, the prescribed rows, lr_t, the recipe hash, the root of θt.
2. The leader's **commitment** is checked:
   - signature, step and leader;
   - root_in = the accepted root;
   - h(Bt) = the prescribed digest;
   - recipe and lr;
   - number of micro-batches;
   - a contiguous route with matching cuts;
   - root_out = the Merkle root of the unit hashes.
3. Only **then** the audit coin is drawn (probability v). An audit is PoTS on the head: the leader delivers the committed head state (hash-checked), the owner replays from its own θt with the committed cuts, and accepts if the distance ≤ threshold. A failed delivery is a rejection.
4. On **accept**, the owner fetches θt+1 (every unit hash-checked) into `states/<root>.pt` and appends to `ledger.jsonl`.
5. On **reject**, θ stays θt (rollback, and the same batch is prescribed again), W *= 1−S, and the leader is **excluded at its K-th rejection**.
6. A leader that doesn't answer pays the incident penalty Sr, and the step goes to another leader.
7. If every leader is excluded, the **local fallback** starts: the owner trains on its own stages.
8. After U accepted updates, the owner runs the b **cleaning steps**, then writes `final_adapters.pt` and `owner_state.json` (trust graph, counts, events) for the dashboard.

`phase3_test.py` (tiny model, CPU; 10 identities over 2 routes, plus the owner's route), all pass:
- 16 accepted updates from an approved config (v = 0.385, K = 1).
- The ledger is a hash chain: every accepted step starts from the previous accepted root, and rejected steps leave θ unchanged.
- **No honest step was rejected.** An audited honest step has distance exactly 0.
- **Every audited malicious step was rejected** (distance ≈ 0.044 with 2 of 8 rows poisoned). Unaudited ones were accepted, as the theory expects (they are the N_a of Thm 1).
- Withholding when audited is a rejection. Exclusion happens exactly at the K-th rejection. A crash costs Sr and the step is re-assigned. A tampered commitment fails verification.
- Run 2, every leader malicious with v = 1: all excluded, the local fallback completes U, then 2 cleaning steps.

`phase3_mc.py` checks that **owner.py behaves as the theory says**. It drives the real `Owner.delegated_step`
1000 times per setting until the last malicious identity is excluded (n = 20, f = 2), with instant stub
leaders and a stub oracle (rejects poisoned steps with probability δ):

| v, K, δ | malicious steps N_M | theory fK/(vδ) | accepted malicious N_a | theory | t_col (steps) | theory |
|---|---|---|---|---|---|---|
| 0.3, 1, 1.0 | 6.63 ± 0.12 | 6.67 | 4.63 ± 0.12 | 4.67 | 94.3 ± 2.2 | 96.7 (equality) |
| 0.3, 2, 1.0 | 13.67 ± 0.19 | 13.33 | 9.67 ± 0.19 | 9.33 | 270 ± 5 | ≤ 400 (bound) |
| 0.5, 1, 0.9 | 4.43 ± 0.07 | 4.44 | 2.44 ± 0.07 | 2.44 | 64.8 ± 1.4 | 64.4 (equality) |

**The PoTS threshold is part of the approved configuration** (Configuration page, next to ε and δ). The owner
reads it from there and refuses a different value, because the threshold is what ε and δ are measured at.
Until phase 4 has measured ε at a threshold on the GPU types in use, **don't run the protocol across GPU types**:
with ε = 0 the math picks K = 1, so the first honest replay mismatch would exclude an honest leader.

**Not done yet in phase 3:**
- replicas of a stage (a canonical gradient sum across replicas);
- **speculative** audits (the next step starting during the audit, with rollback): audits run inline for now, which slows a step by about κ;
- per-stage signatures (only the leader signs; the paper also has each stage sign);
- Slurm launch scripts for the owner, leader hosts and stages.

## Running on the cluster: owner on an H100, stages on whatever is free

```
python axiom/launch.py plan  --run ax1                # what it would take, nothing submitted
python axiom/launch.py start --run ax1 [--malicious 1]
python axiom/serve_dashboard.py --run-dir runs/ax1    # then Guarantee (start), Proving ground (live), Certificate
python axiom/launch.py owner --run ax1                # resubmit the owner (2 h gpu-test limit): resumes
python axiom/launch.py stop  --run ax1
python axiom/launch.py local --work /tmp/axl          # the whole thing on this machine (tiny model, CPU)
```

- **The owner's job** holds one H100. On it run the PoTS oracle and the owner's own stage, which holds the whole model and is used for the local fallback and the cleaning steps.
- **The stage jobs** take the free GPUs, as routes that each cover the whole model.
  - A stage runs in **bf16 on Ampere and newer GPUs, and in fp32 on older ones** (P5000, P6000, V100).
  - Its precision is part of the signed route. The owner's replay builds each span in that precision, with bf16 at every cut point.
- **PoTS checks all the LoRA parameters**, by replaying the whole step: the whole model and the whole batch.
  - Hashes identical: the audit passes.
  - Otherwise the committed state must first be what AdamW gives from its own gradient (the gradient is recovered from the first moment).
  - Then the relative distance between that gradient and the replay's must be ≤ the threshold.
  - This distance works on the gradient, so AdamW's per-coordinate normalisation does not inflate the rounding noise.
- **Calibration** runs before the run is approved:
  - On every route, it runs honest, repeated honest and poisoned steps from two states, and replays them on the H100.
  - It sets the threshold (between the largest honest distance and the smallest poisoned one) and κ (replay time / step time). It stops if honest and poisoned steps cannot be told apart.
  - It writes both into the configuration, which clears the approval. Training starts when you click **Approve**.
- **The run resumes from its ledger** after a restart: trust graph, exclusions, state and data order. `states/` keeps only θ0 and the last 3 accepted states.

Local end-to-end test (2 CPU routes + the owner's stage, 1 malicious identity):
- calibration: honest distance 0, poisoned ≥ 0.24, threshold 0.0024;
- after approval: 12 updates; the malicious leader's audited step was rejected (distance ≈ 1) and it was excluded;
- the owner was killed at 14 updates of 16 and restarted: it resumed with the chain intact.

## The synchronous LoRA step (phase 2)

The SWARM engine (`worker.py`, `coordinator.py`) is asynchronous: each worker steps its units on its own,
replicas are gossip-averaged, and weights may be stale. That never gives one well-defined θt. Axiom therefore
has its own step engine, which reuses the model, the RPC layer and the data format:

| file | role |
|---|---|
| `engine.py` | the math every party must share bit for bit. LoRA adapters (seeded init, base frozen); one gradient **slot per micro-batch**, summed in index order; **per-unit clipping**; AdamW written op by op; the stage computation (forward, backward, head loss = loss_sum / T_step); bf16 casts at stage boundaries; per-unit sha256 and the **Merkle root**; the LR schedule; the batch digest h(Bt) |
| `stage.py` | one stage: units [a, b) + adapters, RPC `fwd`/`bwd`/`apply`/`get_state`/`set_state`/`init`. It refuses work for any step other than the current one |
| `leader.py` | `run_step(route, data, spec)`. Runs the micro-batches of step t over a fixed route (any concurrency, any order), then `apply` on every stage. Returns the loss, the per-unit hashes, the root, h(Bt), the cut points and the route |
| `replay.py` | the owner's **PoTS on the head**. From θt and the *prescribed* batch: a forward pass over the whole model with the bf16 casts at the committed cut points, then only the head with grad, its slots, clipping and AdamW. It compares the head adapters with the committed θt+1 |
| `phase2_test.py` | acceptance test (tiny Mistral, CPU: `python axiom/phase2_test.py`; GPU: `--device cuda`, plus `--cross-device cpu` to measure a mixed-hardware replay) |

Results on CPU (all pass):
- **Determinism:**
  - identical roots with 1, 3 or 4 micro-batches in flight and shuffled order;
  - identical roots after restarting the stage processes;
  - a different root at every step.
- **PoTS, honest step:** the replayed head hash equals the committed one (distance 0).
- **PoTS, poisoned step** (trigger in the prompt, fixed target answer; the leader claims the prescribed batch):
  rejected in every case. Relative distance **0.026** with 1 of 8 rows poisoned, **0.049** with 2 of 8 (the
  paper's ρ ≈ 0.2), and 0.166 with all 8.
- **Another split of the same model:** another root, because the bf16 casts sit at other boundaries.
  - The replay with that route's cut points matches exactly.
  - With the wrong cuts the distance is **1.2·10⁻³**. A poisoned step is **22×** larger with 1 row of 8, **41×** with 2 of 8.
  - This is an early sign, on a tiny model on CPU, that a threshold can separate honest numerical noise from poisoning. GPU types are not measured yet.
- **Training:** the loss goes down (11.80 → 10.97 in 12 steps of the tiny model).

Two lessons for ε:
1. The replay must use the **same CPU thread count** as the stages. A matmul's rounding depends on how many threads split it (2·10⁻⁶ apart otherwise).
2. The commitment must carry the **cut points**.

On different GPU types, honest replays will not be bit-exact. Phase 4 measures that distance and sets the threshold.
- κ ≈ 1 in this test says nothing about the 8B: the tiny model's 131k-word head dominates its compute.
- On GPU the test sets `AXIOM_STRICT_DET=1`: a nondeterministic kernel raises an error, and the flash and
  memory-efficient attention backends are disabled.
- PoTS on the head needs only the forward pass and the head's backward to be reproducible. Check A (identical
  roots for every unit) is stricter than the protocol needs, because the protocol never replays the other units.

## Configuration page (phase 1)

Open the dashboard (`python axiom/serve_dashboard.py --run-dir runs/<run>`, or the coordinator's) at
`#config`. Nothing needs to be running.

- **Inputs.** Recipe (model folder, data folder, hyperparameter file: `hparams.example.json`). U, the
  accepted updates, comes from `ceil(rows × epochs / batch)`. Then the community (n, f), the oracle (ε, δ, κ),
  the backdoor response (τ, π(N) as "N:π, …"), the target (β, η) and the policy (v, b: 'auto'; S, Sr).
  Each oracle and backdoor value has a "measured" box. Unticked values are the paper's, and the page says so.
- **The math decides.** For every useful cleaning budget b (0, then each π step of the table), it finds the
  smallest K with at most η expected honest exclusions (Prop. 6) and the minimum audit rate v*(K, b)
  (Cor. 3). It then picks the option of least owner cost (Cor. 4). The table "Options the math compared" shows
  all of them.
- **Outputs**, each with its result in the paper:
  - implantation and deployment risk;
  - accepted malicious updates (expectation and NB quantiles);
  - exposure and collapse time;
  - honest exclusions and fallback;
  - owner cost split into audits, cleaning and fallback;
  - the no-exclusion plateau, for comparison.
  
  Three charts: cost vs U, cost vs ε, v* vs f.
- **Verdict.** GO, or NO-GO with reasons: no feasible (v, K); cost ≥ 100 % with "require cheaper" ticked;
  unmeasured values with "require measured" ticked; recipe errors. **Save** recomputes on the server and
  writes `runs/<run>/axiom_config.json` with a sha256. **Approve** re-checks it (still GO, same data digest).
  The owner (phase 3) will train only from an approved config.
- `python axiom/theory.py` checks the implementation against the paper:
  - v* = 0.70 / 0.86 / 0.91 for f = 10 / 30 / 50;
  - 0.53 / 0.74 / 0.82 with b = 300;
  - 24.5 % cost;
  - τ = 26 → 0.46;
  - ε = 10⁻³ → K = 4, v* = 0.79;
  - E[N_M] = f/(vδ), E[N_a] and t_col as in §VI-C.
  
  For ε = 10⁻², it also gives the paper's K = 55, v* = 0.98, 46 %.
- **For our run** (UltraFeedback, 1 epoch, U = 491; f = 10; paper's τ and π): v = 70 %, K = 1, b = 0, at
  25 % of the cost of training locally. The 300 cleaning steps don't pay at this U (76 %). With a full
  replay (κ = 1) and b = 300 the cost is 115 %: NO-GO.
- The first evaluation takes ~20 s (sha256 of the 0.5 GB of training data). It is cached after that.

---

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
1. **scout.py** reads `scontrol` (CfgTRES − AllocTRES GPUs − our pending jobs, skipping
   down/drain/alloc nodes), and submits **one job per node with all its free GPUs** (within your
   job limits), pinned to the node and to its partition with the longest time limit. With `--loop` it keeps doing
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

## Pipeline rotation (simulating compute that comes and goes)

With `--coord-args "--rotate-every 10"`, the training moves to a **new pipeline** every 10 training steps
(1 step = `target_batch` sequences = one optimizer step of every unit):

1. At step 10 the coordinator looks at the **free compute**: free GPUs and free CPU-only nodes (see
   "Any compute" below). It plans a pipeline from them, strongest devices first. **Not enough** to hold
   all 38 units: it keeps the current pipeline and checks again at every following step. **Enough:** it
   submits them as *generation g+1*, and generation g **keeps training** while they start.
2. The new workers join in *standby*. They get spans planned for the **new** pipeline: its own split and
   its own number of stages, depending on the new GPUs (with `--rotate-caps 4,8,12` each generation also
   picks a different max-units-per-GPU, so the depth changes even on the same hardware). They allocate
   memory but take no weights yet.
3. When the new generation covers every unit, each new worker first **measures its network**: it fetches
   a 128 MB test blob from 2 of its future sources, all workers at once, like the real copy. From that the
   coordinator estimates the copy time. If the estimate is over `--rotate-copy-max` (900 s), the switch is
   cancelled **before anything stops**. Otherwise the copy timeout is set to 3 × the estimate + 2 min
   (min 5 min). Then dispatching stops at the **next step boundary** and the in-flight micro-batches finish.
4. **Handover.** First, on the OLD side, each unit that has several replicas is merged: one replica,
   chosen to spread the work over nodes, averages the others' weights and AdamW moments into itself.
   Then each new worker copies the full training state of its units (fp32 weights, AdamW moments and
   step, step counters) from that one copy. From the other replicas it takes only their partial gradient
   (gradients are summed, so no replica's work is lost). All of this runs in parallel. Before this
   change, a new worker pulled every replica in full: 16 B/param × replicas. Now it pulls 16 B/param
   + 4 B/param per extra replica. The result is identical to pulling everything (tested: max
   difference 0). It is also exact against an uninterrupted optimizer, tested bitwise on CPU.
5. **Switch:** generation g+1 trains; generation g is retired, its Slurm jobs end and the GPUs go back to
   the cluster. The next 10 steps count from here.

If the new generation is not complete after `--rotate-wait` (30 min), or a handover fails, the rotation is
cancelled (its pending jobs are removed) and generation g just goes on. Nothing is lost. After a cancel
the next try waits N steps; when there are simply not enough free GPUs, it checks again at every step.

**Measured on the CPU demo:**
- **Exactness.** With one micro-batch in flight and no replicas, a run that switched pipeline 8 times
  gave exactly the same loss on all 197 micro-batches as a run that never switched.
- **With replicas.** When some units are held by 2+ GPUs, the switch merges the replicas: by default it
  averages them (`--rotate-merge avg`); `best` keeps only the most advanced one, and measured clearly
  worse. Merging changes the trajectory. In the demo (lr 3e-3, rotation every 10 steps), loss was
  0.1-0.5 higher during the first ~400 sequences, then the curves met.
- **Cost of a switch.** Finishing the current step took 5-10 s. Training stopped 0.3-3 s for the state
  copy (tiny model).

```bash
python swarm/scout.py start --run r1 --coord-local --coord-args "--rotate-every 10"
python swarm/scout.py start --run r1 --coord-local --coord-args "--rotate-every 10 --rotate-caps 6,10,22"
```
- **Rotation page:** change live N (0 = off), the caps, switch-if-slower, the rescue delay, the copy
  limit and target, the CPU minimum cores, and whether to use CPU nodes. "Switch to a new pipeline now".
  - A **Planning** card: the pending plan, measured device speeds, measured network into nodes, the copy
    estimate, and coverage/rescue status.
  - The history: devices, stages, estimated micro-batch time, waiting, finishing the step, link MB/s,
    copy estimate, GB copied, merged units, **time training was stopped**.

  The **Free Compute** page also lists the CPU nodes the pipeline could use.

### Include / exclude by hand (test whether a device helps)
- **Free Compute page → Include** (on every GPU node and every CPU node). It submits one Slurm job on
  that node (for a GPU node you choose how many GPUs). The worker joins the **running** pipeline, even in
  rotation mode, where CPUs otherwise only take planned slots. It is placed where its compute adds most:
  uncovered units first, otherwise the least-covered heavy units. A slow device gets only as many layers
  as it can run in `rpc_timeout`/4 per micro-batch. It copies its units' state from a peer, and the
  router sends it micro-batches when that is cheaper than waiting for the others.
- **Pipeline page → Exclude** (on every worker). From then on the worker gets no new micro-batch. It
  finishes the ones it has, saves the units only it holds, and leaves. Its Slurm job ends once all the
  job's workers have left. **A worker that holds the only copy of some layers cannot be excluded**:
  the button is greyed out (its tooltip names the layers), and the coordinator refuses the request too,
  because training would stop until a new device loaded them (run r1, 10 Dec: excluding the only holder
  of the head stopped training). Include a device that can hold them first.
- **Rescue in every mode.** If layers lose their last copy (a crash, a node taken back), the rescue
  submits compute for them after `rescue_after` (90 s), with or without rotation. Before 10 Dec it
  only ran with rotation on.
- **Impact.** For each include (once the worker is ready) and each exclude, the coordinator compares
  training tokens/s over the `--impact-window` (120 s) before and after the change. The result is shown
  in "Include / exclude by hand" on the Pipeline page and in Activity. Example from the CPU demo:
  - including a CPU 6× slower than the GPUs: 1,095 → 1,094 tok/s, so it did not help (the router
    rarely chose it);
  - excluding one of 4 GPU replicas of the bottleneck stage: −5 % to −21 %.
- In rotation mode, a worker included by hand belongs to the current generation and is retired at the
  next switch. For a longer test, set "Every N steps" to 0 on the Rotation page.
- Periodic fetching is off in rotation mode (it would take the free GPUs first), so don't pass `--loop`.
- **Job slots.** Old and new generations overlap until the switch, so each generation, generation 0 at
  `start` included, takes only the **fewest nodes that hold the whole model** (all their free GPUs, one
  job per node). That leaves job slots for the next generation. With the default max 12 units per GPU,
  the 8B needs 4 GPUs. One node of 4+ A100/H100/H200 is enough; one P5000 node is not (8 x 3 = 24 < 38
  units, 16 GB in fp32), so with P5000s alone a generation needs 2 nodes = 2 job slots.
- **Smoke test first:** `python swarm/scout.py start --run rot1 --coord-local --max-gpus 8 --time 01:00:00
  --coord-args "--rotate-every 2 --max-rows 256 --eval-every 100000"`, then watch the Control page.
  Stop it with `scout.py stop --run rot1`.
- **Not tested yet:** on GPUs (fused AdamW keeps its `step` on the GPU, a path the CPU tests don't
  exercise), the real 8B state-copy time, and the host/GPU memory peak during a handover. Each tensor
  is streamed straight to the GPU, so the peak should stay at about what training itself uses.
- Timing on the 8B: one step is 32 x 2048 tokens, i.e. seconds to a minute depending on the GPUs. The new
  generation's queue time, CUDA start and benchmark take minutes but overlap with training. What stops
  training is the state copy: 16 B/parameter, ~3.1 GB per layer, ~130 GB in total.
- **Why the first real switch took 30 min and timed out (run r1).** Three causes:
  1. Every new worker sat on ONE node (node09), so 160 GB went through one network card.
  2. Replicas were copied 2-3 times each.
  3. Traffic went over the ~1 Gb/s Ethernet name: measured ~90 MB/s in total into node09, ~13 MB/s per stream.

  What changed:
  - **InfiniBand first.** Workers and the coordinator now advertise `node-ib|node:port`. Connections try
    `node-ib` (ib0, e.g. `visu01-ib` = 10.7.18.101) and fall back to the plain name if it does not answer
    within 5 s, then remember what worked. Force a name with `SWARM_HOST=...`; turn IB off with `SWARM_NO_IB=1`.
  - **One copy per unit** (merge on the old side, above).
  - **Probe before pausing** (above).
  - **Spread when the network is slow.** The probe's MB/s into each node is remembered. When planning the
    next generation, if one node would need more than `--rotate-copy-target` (300 s) to receive its
    share, the planner uses fewer GPUs per node, i.e. more nodes and more network cards. It accepts this
    only if a micro-batch gets at most 30 % slower, and never by adding CPU nodes. Tested against fake
    Slurm on the 8B with `max_gpus` 8 and 5 free 4×A100 nodes:
    - at 110 MB/s it plans 4 nodes × 2 GPUs: the slowest node receives its state in ~359 s instead of ~639 s, same speed;
    - at 2500 MB/s it keeps 2 nodes × 4 GPUs.

    When the planner already uses every free node (more GPUs = faster), there is nothing to spread to.
  - The old-side merge also happens while training is stopped. The probe estimates it too (bytes into each
    merging node at that node's measured rate) and adds it to the estimate that `--rotate-copy-max` checks.
- Try it on one machine: `python swarm/local_demo.py --rotate-every 10` (random 2-6 simulated free GPUs
  at each check, max units 2/3/4 per generation). With CPUs: `--rotate-pool local:0:3:1:4:6` means
  0-3 simulated GPUs and 1-4 simulated CPU nodes at each check, CPUs 6× slower.

### Any compute: GPUs and CPU nodes
The goal is that training keeps going on whatever exists. Each pipeline generation is planned over every
free device:
- **Free GPUs**, and **free CPU-only nodes**: at least `cpu_min_cores` (16) idle cores and 48 GB of free
  RAM. A CPU worker gets up to 64 cores and 240 GB; it trains in fp32 in RAM.
- **Strongest first.** Device speed starts as a table guess (H200 400 … P5000 7 TFLOP/s; CPU 0.025
  TFLOP/s per core). Once a device type has done 3 micro-batches, its **measured** speed replaces the
  guess.
- The planner looks for the smallest per-stage time T. It fills stages from the strongest device down,
  by memory and speed. It adds replicas only when one device cannot meet T. A stage never mixes GPUs and
  CPUs. It uses the fewest nodes (= Slurm jobs) whose plan is within 15 % of the best. A device whose
  micro-batch would exceed `rpc_timeout`/4 is not used.
- The plan becomes **slots**: each joining worker takes the strongest open slot of its kind that fits its
  memory. CPU workers never pick a span of their own, because a CPU on the wrong span would slow down
  everything.
- **Policy:** `rotate_slower_ok` = 0 means always switch, even to a slower pipeline (this emulates GPUs
  going away). Set it to 1.2 to switch only if the new pipeline is at most 20 % slower. `--no-cpus` or the
  Rotation-page checkbox turns CPU nodes off.

### Rescue: when units lose every holder
If some units have had no live holder for `rescue_after` (90 s), the coordinator plans a small pipeline
over free compute for **only those units** and submits it. Those workers join the current generation
immediately. They take the weights from a peer if one is back, else from the last checkpoint, else from
the base model, and log which. If nothing can be planned, it retries every `--rescue-wait` (300 s).
Checkpoints hold weights only, so restored units restart their AdamW moments. Tested locally: all
workers killed, units restored from checkpoint, training resumed.

**Honest notes.** CPU speeds are estimates until measured. Nothing has run on a real CPU node of the
cluster yet: the Slurm side (`sbatch` options, environment, `free_cpus`) was tested against fake Slurm
commands. An 8B layer on a 64-core CPU takes about 10 s per micro-batch, so CPUs keep training alive
rather than keep it fast.

## Job limits (AssocMaxJobsLimit)
The cluster limits the number of jobs per user, not the number of GPUs. So scout submits **one job per node
holding all its free GPUs**, with one worker process per GPU inside the job. A free 8×H200 node therefore
costs a single job slot.
- **Where the budget comes from:** `sacctmgr` (association + QOS: MaxJobs, MaxSubmit, MaxTRES `gres/gpu`), or
  `--max-jobs N`. If any of your jobs pends with a `*MaxJobs*` reason, what you are running now is taken as
  the limit.
- **What counts:** all your jobs, not only the swarm's.
- **Which nodes get the slots:** when slots are scarce, the nodes bringing the most compute (free GPUs × GPU
  speed) are chosen first.
- **Checking:** `scout.py inventory` prints your limits and slots.
- **Saving a slot:** `start --coord-local` runs the coordinator on the login node instead of in a job.

## Files
| file | role |
|---|---|
| `model.py` | Ministral written from scratch (RMSNorm, GQA 32/8, RoPE θ=1e8, SwiGLU), cut into units; memory planner |
| `parity_test.py` | checks our units against HF transformers (logits, split-by-hand grads, packed docs) |
| `prep_data.py` | ultrafeedback `chosen` → chat template → packed 2048-token rows, loss on assistant tokens only |
| `coordinator.py` | registry, planner, router, trainers, eval, checkpoints, dashboard HTTP |
| `worker.py` | one GPU, one span; fwd / bwd (recompute) / per-unit AdamW / gossip averaging / save |
| `scout.py` | GPU harvesting on Slurm (inventory, start, harvest --loop, status, stop) |
| `dashboard.html` | the live platform: sidebar + Overview, Training, Pipeline, Workers, Activity, Free Compute, Control, Rotation |
| `rotation.py` | pipeline generations: compute pools (Slurm GPUs + CPU nodes / local test), the planner (strongest first, slots, spread over nodes) |
| `control.py` | the Free Compute / Control pages: cluster snapshot, start/stop fetching nodes, release jobs |
| `serve_dashboard.py` | the same pages from `state.json` on visu01, without reaching the coordinator |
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
`start --loop` keeps running and follows the Control page. Put it in `tmux`/`screen`. You can also leave it out
and keep `serve_dashboard.py` running on visu01 instead: that also executes the Control page.

**4. Live dashboard.** `scout.py status --run r1` prints the address and the ssh tunnel to use.
The link ends in `?key=...`, the control key from `runs/r1/control.key` (mode 600). Only a browser that
opened the link **with** the key can change anything; without it the pages are read-only. Keep the link
private: anyone on the network who has it can submit or cancel your jobs.
- Coordinator's own server: `ssh -N -L 8080:<coordinator-node>:<port> iseddik@factoryia`, then `http://localhost:8080/?key=...`
- Or on visu01: `python swarm/serve_dashboard.py --run-dir runs/r1`, then
  `ssh -N -L 8080:127.0.0.1:8080 iseddik@factoryia` and open the URL it prints.

The page is minimal: a left **sidebar** (☰ collapses it; under 900 px it becomes a drawer) and,
on the **Overview**, only the work in progress. Everything else is one click away in the sidebar.
The ◐ button switches light / dark.

| sidebar | page | what is on it |
|---|---|---|
| | **Overview** (`#overview`, old `#dashboard` still works) | state and step N of M, ETA, progress line; last-step train loss (large) with its trend; eval loss, tokens/s, GPUs / stages, generation; training loss chart (each micro-batch as a faint line, each step as a point, eval in blue); "Running on": the current pipeline as one strip (GPU type per stage); the 3 latest events |
| Run | **Training** (`#training`) | run settings, step / eval / sequences / tokens / bytes figures, the loss chart large, throughput |
| | **Pipeline** (`#pipeline`) | stages, GPUs, micro-batches in flight, bottleneck, coverage; the **stage flow** (one column per stage, its GPUs as replicas with busy %, memory and the micro-batches on them ● forward ○ backward; the busiest stage marked "bottleneck"); a **layer map** (which stage holds each layer, number of copies, uncovered layers); spare copies and workers that left |
| | **Workers** (`#workers`) | GPU types in the swarm, per-worker table (status, generation, units, busy, memory, timings, network) |
| | **Activity** (`#activity`) | full event log |
| Cluster | **Free Compute** (`#gpus`) | **Include** button on every GPU and CPU node; every GPU node: used by others / this run / free, state, the partition that would be used, why a free GPU is not usable; free GPUs by type; your Slurm limits and job slots; **what "Harvest now" would submit** (refreshed every 10 s) |
| Operate | **Control** (`#control`) | **Start / Stop fetching nodes**, Harvest now; settings (interval, max GPUs, max per node, GPU types to never take, partitions, job time limit); micro-batches in flight; the run's Slurm jobs with **release** buttons and "cancel pending"; the control log |
| | **Rotation** (`#rotation`) | current pipeline generation, rotation/CPU/rescue/copy settings, planning (measured speeds and links), "switch now", history of switches |

*Stop fetching* only stops asking for **new** nodes: the swarm keeps the GPUs it has. To shrink it,
*release* jobs one by one: a released node is not re-taken by harvesting for 2 h (the Free Compute page says
so). To end the run, `scout.py stop`. A process other than the coordinator submits workers only while the
coordinator answers, so a crashed run never keeps collecting GPUs.

All settings live in `runs/r1/harvest.json`. Exactly one process talks to Slurm, the first of these that
is alive: the coordinator, `serve_dashboard.py` on visu01, or `scout.py harvest --loop` on visu01. The
others step aside while its heartbeat is fresh, and one of them takes over about 90 s after it stops. The
"Slurm actions run by ..." line on the Control page says which process it is. `start --loop 300` begins
with fetching **ON**; plain `start` begins with fetching OFF, so you switch it on from the page.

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
