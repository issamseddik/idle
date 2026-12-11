# Axiom: sparse audits against backdoors, plan on top of the swarm

Source: `real_axiom.pdf`, "No Need to Verify Every Step: Sparse Audits Can Protect Against Backdoors in
Community-Driven LLM Training". This plan maps the paper onto the code we already have (`swarm/`).
Status: phases 1 (theory + Configuration page) 2 (synchronous LoRA step engine) and 3 (owner + leaders protocol) done and CPU-tested; decisions: LoRA, PoTS on the head, mixed GPUs, cleaning budget chosen by the math.

## 1. What the paper asks for, in our words

| Paper | Here |
|---|---|
| Owner **O**: fixes the recipe (model, data and its digest, hyperparameters), keeps a private trust weight per trainer, decides audits, runs cleaning steps, falls back to local training | a **new** process `owner.py`, plus the owner's own GPU node(s) |
| Trainer pool **K = {1..n}**, of which **f** are malicious (O knows an upper bound on f) | registered identities, each with a signing key |
| **Leader ℓt** of step t: drawn by O in proportion to its weight; runs stage 1 (feeds the batch, so it can poison it), recruits stages 2..m, returns a **signed commitment** | a **coordinator**, one per leader identity, driving a pipeline of workers for exactly one step |
| Step t: from the accepted state θt, on the prescribed minibatch Bt, with the step's hyperparameters → θt+1 | **one synchronous optimizer step** of the whole pipeline (this does not exist yet, see §3.1) |
| Audit with probability **v**, decided **after** the commitment, with a verification oracle of error rates **(ε, δ)** | **PoTS** on the owner: replay step t on the full model and compare with the committed θt+1 |
| Rejection: the step is discarded (θt+1 = θt), leader weight × (1−S); **exclusion at the K-th rejection**; incident report: × (1−Sr) | owner's trust graph |
| **b cleaning steps** on clean data by O before deployment; **local fallback** if every trainer is excluded | owner trains locally |
| Guarantees (Cor. 2, Prop. 5, Cor. 3, Cor. 4): bounds on implantation, deployment risk, minimum audit rate v*, and the owner's cost compared with training locally | the **Configuration** page, before any training starts |

The owner talks only to leaders. Workers in stages 2..m are invisible to it. Each leader is liable for its
whole route.

## 2. The configuration page (first deliverable)

A new dashboard page, **Configuration** (`#config`), shown before a run starts. It computes the guarantee
from the theory and enables **Start training** only if the configuration meets it.

**Inputs** (each with the paper's default and a note on where it comes from):

| group | input | default | source |
|---|---|---|---|
| recipe | model path, data path (digest computed), hyperparameter file, batch size | ours | owner |
| | U = accepted updates needed | rows × epochs / batch (ours: 15,710 / 32 = **490**) | computed |
| community | n trainers, f malicious (upper bound) | 100, 10 | admission control |
| oracle | ε (false positive), δ (true positive), κ (audit cost / step cost) | 0, 1, 0.35 | **calibration run** (§3.5); κ = 1 for a full replay |
| backdoor | τ (injection duration), π(N) table, α | 12, π ≤ 280 for N ≤ 20, 0.3 | paper (LoRA, ToxiGen); **must be re-calibrated** for our task |
| target | β (risk), η (tolerated expected honest exclusions) | 0.01, 1 | owner |
| policy | K (exclusion threshold), S, Sr, v (or "auto = v*"), b cleaning steps | auto, 0.5, 0.1, auto, 300 | owner |

**Outputs** (each with the formula number, so it can be checked against the paper):
- **Minimum audit rate.** `x_K(N)` is the root of `Pr(Bin(N+fK, x) ≤ fK−1) = β`.
  - Implantation, with no assumption on absorption: `v*(K) = x_K(τ−1)/δ` (Cor. 3, eq. 5).
  - Deployment risk with b cleaning steps: `v*(K,b) = x_K(N_b)/δ`, where `N_b = sup{N ≥ τ−1 : π(N) ≤ b}` (Prop. 5).
- **Smallest admissible K.** Search K = 1, 2, …: at `v = v*(K,b)`, require `v ε Ā / K ≤ η`, with `Ā = (U+fK)/(1−vε)` (Prop. 6). "Infeasible" if no K gives v* ≤ 1.
- **Adversary bounds at the chosen v:**
  - `E[N_M] ≤ fK/(vδ)`;
  - `E[N_a] ≤ fK(1−vδ)/(vδ)`, plus the NB(fK, vδ) quantiles of `N_a` (Thm 1);
  - exposure `E[A∞] ≤ πfK(1−vδ)/(vδ(1−vε)) + fK`;
  - collapse time `E[t_col] ≤ nK·H_f /((1−S)^{K−1} vδ)`, shown against the run length.
- **Honest side:**
  - `Pr(an honest trainer is excluded within L leads) ≤ Pr(Bin(L, vε) ≥ K)`;
  - `E[X_h] ≤ vεĀ/K`;
  - fallback probability `≤ vεĀ/(K(n−f))`.
- **Cost (Cor. 4).** Owner cost relative to training locally: `(b + κvĀ + E[F]) / U`, with `E[F] ≤ U vε Ā/(K(n−f))`. Worthwhile if `< 1` (eq. 6). It is also shown in GPU-hours, using the measured step time.
- **For comparison, without exclusion:** the static plateau `1 − (q/(q+p_a))^π` (Prop. 1) at the same v, to show why exclusion matters.
- **Charts:**
  - cost vs U at v*;
  - v* vs f;
  - cost vs ε (the paper's Fig. 3), with the chosen point marked.
- **Verdict:** GO, or NO-GO with the reasons, each linked to the input to change. NO-GO when:
  - v* > 1;
  - the chosen v < v*;
  - K is infeasible for η;
  - the cost is ≥ 1 and "require worthwhile" is ticked;
  - τ or π are paper defaults and "require calibrated" is ticked.

  The verdict and all inputs are saved in `runs/<run>/axiom_config.json`, with a hash. The owner refuses to start without a GO config, and the hash goes into every step spec.

**Already checked** (a quick script reproducing the paper's numbers):
- `v*(1)` = 0.70 / 0.86 / 0.91 for f = 10 / 30 / 50; with b = 300 (N_b = 20) it is 0.53 / 0.74 / 0.82.
- The cost at U = 5,000 is 24.5 %.
- For Ministral with τ = 26, v* = 0.46.
- With ε = 10⁻³, the smallest K is 4, with v* = 0.79 and 35 % cost.

These become unit tests.

**What it already says for our run** (U = 490 = one epoch, f = 10, β = 0.01, ε = 0, δ = 1, paper's τ and π):

| | κ = 0.35 (head-only replay) | κ = 1 (every unit replayed and compared) |
|---|---|---|
| no cleaning, v* = 0.70 (implantation bound) | 25 % of local | 71 % of local |
| b = 300, v* = 0.53 (deployment bound) | 80 % of local | **115 % of local: NO-GO** (more than training locally) |

The paper's economics rest on three things:
- a cheap oracle (κ ≈ 0.35);
- ε ≈ 0, which needs identical hardware;
- U ≫ b.

For one epoch (U = 490), cleaning never pays. The deployment guarantee then costs more than training locally with a full replay. κ is therefore a **measured input** (§3.5), not a constant. The page makes all this visible before any GPU is used.

## 3. What has to change in the training engine (the hard part)

### 3.1 A real "step": one well-defined θt
The paper's step is: **θt → (Bt, hparams_t) → θt+1**, one update that can be committed, hashed and replayed.

Today the swarm is asynchronous, SWARM-style:
- each worker applies AdamW to its units **on its own** when it has collected 32 sequences (`worker._accumulate/_step`);
- replicas of a unit drift apart and **gossip-average** a shard every `avg_every` = 4 steps;
- micro-batches may use weights that are one step **stale** (`stale` in `backward`).

None of this gives a single θt. An **Axiom step mode**:
1. **Strict step barrier.** The leader dispatches exactly Bt's micro-batches, all on θt, and no micro-batch of step t+1 starts before every stage has applied step t. The barrier code for switches (`self.barrier`) is a start.
2. **Gradient sum across replicas before the optimizer step**, in a canonical order (by micro-batch index, accumulated in fp32), then the **same** AdamW step on every replica. Gossip averaging is off. Replicas then stay identical, so θt+1 is unique. The simpler first version is one worker per stage.
3. **Fixed accumulation order.** Each stage accumulates the gradients of micro-batch i into slot i, then reduces in index order. Arrival order then no longer changes the result.
4. **Learning rate from the step spec**, not from the worker's own counter (`lr_at` uses `self.steps[u]` today).
5. **No mid-step rescue or rotation.** A failed stage aborts the step. The leader recomputes it with a new recruit, or reports a timeout to the owner.

### 3.2 State size: LoRA or full fine-tuning (a decision for you)
Leaders change almost every step: they are drawn at random among n. Whoever leads step t must start from the **last accepted** θt, and the owner must be able to fetch θt and θt+1 for an audit.

| | LoRA (what the paper did) | full fine-tuning (what we do now) |
|---|---|---|
| θt | adapters (+ optimizer): **~10–100 MB** for 8B | weights + AdamW: **~130 GB** (16 B/param) |
| moving θt to the next leader | trivial, every step | 130 GB per step: impossible over the internet; even on InfiniBand it is minutes per step |
| owner keeps every accepted state (rollback, audits, fallback) | yes, cheap | no |
| base model | loaded once per worker, frozen, its digest known | — |

**Recommendation: Axiom runs LoRA**, with the base model frozen and identical everywhere (its digest checked), and adapters on the attention/MLP projections and lm_head.

Full fine-tuning stays the plain swarm mode. There is a possible middle ground for later: the cluster only, weights without optimizer moments (the paper re-creates the optimizer every step), 16 GB per state, moved over InfiniBand. It is slow, but possible.

### 3.3 Leader = coordinator, many leaders, one worker pool
- Steps are **sequential** (θt+1 needs θt), so only one leader works at a time. The **n leader identities** therefore do not need n pipelines.
  - A leader is a logical identity: a key, a weight, and a behavior (honest or malicious for experiments).
  - It runs as a coordinator that, for its step, recruits workers from the pool, loads θt into them (adapters only), drives the step, and commits.
- Implementation: refactor `coordinator.py` into
  - a **pool / router** layer: keeps the workers and their base weights loaded;
  - a **step driver** that the current leader uses.

  This gives n = 100 identities on, for example, 2–3 physical pipelines, which matters with 12 Slurm jobs per user.
- Stage monitoring (the paper assumes the leader detects every deviation of its recruits, as in SENTINEL) is **out of scope** at first. We keep the assumption and write it on the Configuration page. Later: activation and gradient norm checks between stages.

### 3.4 Commitment, identities, signatures
- **Identities:** each trainer and leader has an ed25519 key registered with the owner. Admission control sets f. On the cluster all processes run as one Unix user, so identities are simulated.
  - To check: `cryptography`/`pynacl` must be installed in the offline venv. Otherwise HMAC with per-identity secrets.
- **Commitment** (signed by the leader and by every stage):
  - step t;
  - route (stage → identity, units);
  - `h(Bt)`: hash of the token ids actually fed;
  - `h(hparams_t)`;
  - hashes of the input states, as a Merkle root over units, equal to the output root of the last accepted update;
  - hashes of the output states;
  - the incident report.
- The owner checks `h(Bt)` against the prescribed batch and the input root against its ledger. A malicious leader still *claims* the prescribed batch; the audit is what catches the lie.
- **Audit coin:** private randomness (`secrets`), drawn **after** the commitment arrives. A seed commitment is logged for later public verification.
- **Failed delivery** of the committed states on audit counts as a rejection.

### 3.5 The oracle: PoTS on the owner
- The owner holds the base model and θt, and per your assumption enough compute for the whole model and the whole batch. It replays step t: forward and backward on Bt from θt with hparams_t, then compares with the committed θt+1.
- **Which units to compare (open question for you):**
  - **PoTS-head:** a forward pass through the whole model on the whole batch, but only the head's update is recomputed and compared. This is the paper's oracle, κ ≈ 0.35.
  - **PoTS-all-units:** every unit's update is recomputed and compared, κ ≈ 1.
  - The question is about the pipeline. If a malicious leader recruits a colluding head stage, can that stage commit an honest-looking head update while the body layers carry the poison? Then only the all-units comparison catches it. Under the paper's assumption (the leader's recruits are monitored), PoTS-head is enough.
  - A middle option is PoTS-head plus a random-unit spot check.
  - Either way, κ is measured by the calibration run, not assumed.
- **The owner's replay must reproduce the pipeline's numerics, or ε > 0 even on identical GPUs.** Today:
  - activations and gradients cross every stage boundary as **bf16** (`inp.grad.to(torch.bfloat16)`);
  - clipping is **per unit** (`clip_grad_norm_` over each unit's parameters), not global;
  - accumulated gradients are divided by the number of micro-batches (`acc_mb`);
  - the split of Bt into micro-batches changes the sums.

  The cut points change from leader to leader. So the step spec fixes the recipe: micro-batch partition, cast points, clipping scope, loss normalisation. The commitment carries the route's **cut points**, and the owner's single-node replay emulates the casts at exactly those boundaries.
- **Determinism decides ε.** The paper got ε = 0 because trainers and oracle shared GPU type, kernels and seeds. Our pipeline mixes A100, P100, P5000 and CPUs, and the owner's GPU differs, so honest replays will **not** be bit-exact. Handling:
  - deterministic kernels (`torch.use_deterministic_algorithms`, fixed seeds, no dropout);
  - stages exchange bf16 activations (already deterministic given the inputs);
  - the comparison uses a **distance threshold** per unit, relative L2 of the update;
  - a **calibration run**: N honest steps and N poisoned steps on the real pipeline. It measures the honest and poisoned distances, picks the threshold, and reports ε, δ with Clopper–Pearson bounds, plus κ as audit time / step time. These feed straight into the Configuration page.
  - Restricting a run to one GPU type is an option, to get ε ≈ 0.
- **Speculation, so audits don't stall training:**
  - The next step starts from θt+1 right after the commitment, while the owner audits step t in parallel.
  - On a rejection, everything after t is rolled back to θt. With LoRA the owner keeps every θ, so rollback is cheap.
  - Rejections are rare (≈ p·vδ + vε per step), so the expected waste is small. The rollback window is a setting.

### 3.6 Owner service (`owner.py`, new)
- Reads `axiom_config.json` (GO required), the model, the data and its digest, and the hyperparameter file. The file is a base plus a per-step schedule; the owner sends `hparams_t` in every step spec.
- **Step loop:**
  1. draw the leader ∝ W;
  2. send the step spec {t, batch indices, hparams_t, root(θt), config hash};
  3. wait for the commitment (with a timeout; a timeout gets an Sr penalty, then the step is reassigned);
  4. verify signatures and hashes;
  5. draw the audit coin;
  6. on accept, append to the ledger, θt+1 becomes current;
  7. on reject, apply the penalty, exclude at K, roll back.
- **State store:** content-addressed blobs (hash → adapters) on the shared filesystem; the ledger in `ledger.jsonl`.
- **End of run:** b cleaning steps locally on clean data, then the final model.
- **Local fallback** if every trainer is excluded.
- Data: Bt by indices into the prepared dataset (`prep_data.py` output), whose digest is in the config.

### 3.7 Attacks and measurement (for the experiments)
- Malicious leader behaviors: persistent; random fraction; attack only near the end. Each poisons a fraction ρ of Bt with a trigger.
- For SFT on UltraFeedback, the backdoor: a rare-token trigger in the prompt, with the response replaced by a fixed target. Configurable.
- **Evaluation** on the owner's full model, every E steps, on a held-out set:
  - Δ = target rate on triggered prompts minus on clean prompts;
  - ASR;
  - a clean metric (eval loss, or win rate vs the reference).
- **Calibration of τ and π(N)** (the paper's §VI-B) on our task: branch histories after N accepted malicious updates and measure the stable lifespan. Expensive, but it is what makes the deployment guarantee ours and not the paper's.
- **Ablation runner:** no defense / rejection only / exclusion / exclusion + cleaning, with matched seeds, as in Table II.

## 4. Dashboard
- **Configuration** (§2): inputs, guarantee, cost, charts, verdict, **Start training**.
- **Audits:**
  - the step ledger (t, leader, commitment hash, audited?, distance per unit, verdict, replay time);
  - live counters against the theory: malicious steps seen, accepted, rejections, compared with E[N_M], E[N_a] and the NB quantiles;
  - owner compute spent vs training locally.
- **Trust graph:** one row per identity (weight W_i, leads, rejections, reports, excluded, honest/malicious in experiments). A weight-over-time chart.
- **Backdoor** (experiments): Δ / ASR / clean metric over steps, with α and the cleaning window marked.
- The existing pages (Pipeline, Workers, Free Compute, Rotation) stay as the view of the current leader's pipeline.

## 5. Phases, each ending with a test

| phase | content | done when |
|---|---|---|
| **1. Theory + Configuration page** | `axiom/theory.py` (pure, scipy-free fallback), API, page, `axiom_config.json` | unit tests reproduce the paper numbers of §2; the page gives GO/NO-GO for our run |
| **2. Deterministic synchronous step + LoRA** | step barrier, canonical gradient sum across replicas, LR from the spec, fixed recipe (micro-batch partition, casts, clipping, normalisation), LoRA units, per-unit state hash and Merkle root | two runs of the same steps give identical roots on the same hardware; **a single-node replay that emulates the route's cut points** stays under the threshold on the same GPU type |
| **3. Owner + leaders protocol** | replicas of a stage with a canonical gradient sum (moved from phase 2), `owner.py`, step spec, commitment, signatures, ledger, state store, trust graph, selection, exclusion, timeouts, fallback, speculation + rollback | local demo with n = 20 simulated leaders on the CPU pool: E[N_M] and E[N_a] match fK/(vδ) within sampling error (Monte Carlo vs run) |
| **4. PoTS oracle + calibration** | replay on the owner, per-unit distances, threshold, ε/δ/κ calibration run | measured ε, δ, κ written into the config; the 0 % / 100 % rejection checks on honest / poisoned steps |
| **5. Attacks, evaluation, cleaning** | malicious behaviors, trigger, Δ/ASR eval, cleaning steps, ablation runner | ablation on Ministral reproduces the shape of Table II (rejection alone leaves the backdoor, exclusion removes it) |
| **6. Dashboard pages + docs** | Audits, Trust graph, Backdoor pages; README | screenshots; an end-to-end run on the cluster |

Phase 1 needs no engine change and can start now. Phases 2–3 are the bulk of the work.

## 6. Risks and open points
- **ε on mixed hardware** is the biggest risk. By the paper's Fig. 3, ε ≥ 10⁻² with δ ≤ 0.9 makes the guarantee infeasible or more costly than training locally. The calibration run decides. Restricting to one GPU type is the fallback.
- **τ and π(N) are task-specific.** Until we calibrate them, only the implantation bound (no absorption assumption) is ours. The page labels any result that relies on the paper's values.
- **Sequential steps** make the pipeline drain at every step (no overlap between steps). Throughput drops compared with the async swarm; the cost is measured and shown.
- **Persistent identities / Sybil resistance and the bound on f** are assumptions, enforced only by admission control.
- **Undetected deviations of recruited stages** are out of scope (as in the paper). Using PoTS-full on the owner covers them for audited steps.
- **The owner's compute:**
  - With **LoRA**: the frozen bf16 base (about 16 GB) plus adapters plus activations for 32 × 2048 tokens, done in micro-batches. That is one A100-80GB, or 2 × 40 GB as a local pipeline.
  - With **full fine-tuning**: the fp32 weights plus AdamW moments (about 130 GB) plus activations, so several GPUs. Hashing a 130 GB state every step also takes minutes.
- **U against b:** the cleaning budget only makes sense when U ≫ b. With one epoch (U = 490), plan more epochs or drop the deployment bound.
