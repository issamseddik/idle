"""
engine.py - what the stage workers, the leader and the owner's replay must compute IDENTICALLY
(AXIOM_PLAN.md 3.1, 3.2, 3.5). One copy of each piece of math, imported by all of them:

- LoRA adapters on the frozen base model (q_proj / v_proj / ... / lm_head), seeded init;
- a step = the token-mean loss over the step's micro-batches; each micro-batch's gradient goes to
  its own SLOT and the slots are summed in micro-batch index order (arrival order cannot change bits);
- per-unit gradient clipping (so PoTS on the head can recompute the head update alone);
- AdamW written out op by op (no fused / foreach kernels that differ between devices);
- the stage computation (forward, backward, head loss) used by stage.py AND replay.py;
- per-unit state hashes and their Merkle root (the commitment's "state hashes");
- the learning-rate schedule of the recipe.
"""
import hashlib
import math
import os
import struct

import torch
import torch.nn as nn

from model import Span


# ------------------------------------------------------------------ LoRA --
class LoRALinear(nn.Module):
    """y = base(x) + scale * (x A^T) B^T. base frozen; A, B trained in fp32. B = 0 at init (no change)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, gen: torch.Generator):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        fin, fout = base.in_features, base.out_features
        bound = 1.0 / math.sqrt(fin)                          # kaiming_uniform(a=sqrt(5)) as in LoRA / nn.Linear
        self.lora_A = nn.Parameter(torch.empty(r, fin).uniform_(-bound, bound, generator=gen))
        self.lora_B = nn.Parameter(torch.zeros(fout, r))
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        d = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return y + (self.scale * d).to(y.dtype)


def _seed(seed, u, path):
    return int.from_bytes(hashlib.sha256(f"{seed}/{u}/{path}".encode()).digest()[:8], "little") & ((1 << 63) - 1)


def lora_targets_of(unit: nn.Module, targets):
    """(path, parent, attr) of every nn.Linear in the unit whose attribute name is a target."""
    out = []
    for path, mod in unit.named_modules():
        for name, child in mod.named_children():
            if name in targets and isinstance(child, nn.Linear):
                out.append(((path + "." if path else "") + name, mod, name))
    return out


def apply_lora(span: Span, lora: dict, seed: int = 0):
    """Wrap the target linears of every unit; freeze all base weights. Init depends only on (seed, unit, path),
    so every machine builds the same adapters for a unit."""
    r, alpha, targets = int(lora.get("r", 8)), float(lora.get("alpha", 16)), set(lora.get("targets", []))
    for p in span.parameters():
        p.requires_grad_(False)
    for u in range(span.start, span.end):
        unit = span.unit(u)
        for path, parent, attr in lora_targets_of(unit, targets):
            g = torch.Generator().manual_seed(_seed(seed, u, path))
            base = getattr(parent, attr)
            w = LoRALinear(base, r, alpha, g)
            w.lora_A.data = w.lora_A.data.to(base.weight.device)
            w.lora_B.data = w.lora_B.data.to(base.weight.device)
            setattr(parent, attr, w)
    return span


def lora_params(span: Span, u: int):
    """[(name, param)] of unit u's trainable adapters, sorted by name (the canonical order everywhere)."""
    return sorted(((n, p) for n, p in span.unit(u).named_parameters() if p.requires_grad), key=lambda x: x[0])


# ----------------------------------------------------------- unit state --
class UnitState:
    """Optimizer state of one unit's adapters: moments m, v and the step count (params live in the module)."""

    def __init__(self, span, u):
        self.u = u
        self.names = [n for n, _ in lora_params(span, u)]
        self.m = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in lora_params(span, u)}
        self.v = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in lora_params(span, u)}
        self.step = 0


def export_unit(span, st: UnitState):
    """-> {'<u>/<name>/p|m|v': cpu fp32 tensor}, step. The wire / storage format of a unit's state."""
    out = {}
    for n, p in lora_params(span, st.u):
        out[f"{st.u}/{n}/p"] = p.detach().float().cpu().clone()       # clone: never alias the live state
        out[f"{st.u}/{n}/m"] = st.m[n].cpu().clone()
        out[f"{st.u}/{n}/v"] = st.v[n].cpu().clone()
    return out, st.step


def import_unit(span, st: UnitState, tensors: dict, step: int):
    with torch.no_grad():
        for n, p in lora_params(span, st.u):
            p.copy_(tensors[f"{st.u}/{n}/p"].to(p.device, p.dtype))
            st.m[n] = tensors[f"{st.u}/{n}/m"].to(p.device, torch.float32).clone()
            st.v[n] = tensors[f"{st.u}/{n}/v"].to(p.device, torch.float32).clone()
    st.step = int(step)


def unit_hash(tensors: dict, u: int, step: int) -> str:
    """sha256 over the unit's exported state in canonical order (name, shape, dtype, bytes) + step."""
    h = hashlib.sha256(f"unit{u}/step{step}".encode())
    for k in sorted(k for k in tensors if k.split("/", 1)[0] == str(u)):
        t = tensors[k].float().cpu().contiguous()
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def merkle_root(hashes: list) -> str:
    """Binary Merkle tree over the per-unit hashes (unit order). A leaf: sha256('leaf' + hex)."""
    level = [hashlib.sha256(b"leaf" + h.encode()).digest() for h in hashes] or [hashlib.sha256(b"empty").digest()]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(b"node" + level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


# ----------------------------------------------------------- optimizer --
def reduce_slots(slots: dict, n_mb: int, names):
    """slots: {mb: {name: grad}} -> {name: sum over mb = 0..n_mb-1 IN THAT ORDER}. Missing slot -> KeyError."""
    out = {}
    for n in names:
        g = slots[0][n].clone()
        for i in range(1, n_mb):
            g.add_(slots[i][n])
        out[n] = g
    return out


def clip_unit(grads: dict, names, clip: float):
    """Per-unit clipping by the global norm of THIS unit's adapters (fixed name order)."""
    if not clip or not names:
        return 0.0
    sq = torch.zeros((), dtype=torch.float32, device=grads[names[0]].device)
    for n in names:
        sq = sq + grads[n].float().pow(2).sum()
    norm = float(sq.sqrt())
    if math.isfinite(norm) and norm > clip:
        f = clip / (norm + 1e-6)
        for n in names:
            grads[n].mul_(f)
    return norm


def adamw_step(span, st: UnitState, grads: dict, lr: float, hp: dict):
    """AdamW, op by op (decoupled weight decay as torch.optim.AdamW): identical on every device."""
    b1, b2, eps, wd = float(hp.get("beta1", 0.9)), float(hp.get("beta2", 0.95)), float(hp.get("eps", 1e-8)), \
        float(hp.get("weight_decay", 0.0))
    st.step += 1
    c1, c2 = 1.0 - b1 ** st.step, 1.0 - b2 ** st.step
    with torch.no_grad():
        for n, p in lora_params(span, st.u):
            g = grads[n].float()
            if wd:
                p.mul_(1.0 - lr * wd)
            st.m[n].mul_(b1).add_(g, alpha=1.0 - b1)
            st.v[n].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = (st.v[n] / c2).sqrt_().add_(eps)
            p.addcdiv_(st.m[n], denom, value=-lr / c1)


def grad_distance(before: dict, replayed: dict, committed: dict, b1: float):
    """PoTS distance on the STEP GRADIENT recovered from the first moment, g = (m_t - b1 m_{t-1}) / (1 - b1):
    ||g_replay - g_commit|| / ||g_replay||  =  ||m_rep - m_com|| / ||m_rep - b1 m_prev||.
    Linear in the gradient, so AdamW's per-coordinate normalisation (which turns rounding noise on
    near-zero coordinates into +-lr updates) does not inflate it. -> (distance, {unit: distance})"""
    num, den, per = 0.0, 0.0, {}
    for k in replayed:
        if not k.endswith("/m"):
            continue
        u = k.split("/", 1)[0]
        r, c, b = replayed[k].float(), committed[k].float(), before[k].float()
        n_, d_ = float((r - c).pow(2).sum()), float((r - b1 * b).pow(2).sum())
        num += n_; den += d_
        a = per.setdefault(u, [0.0, 0.0]); a[0] += n_; a[1] += d_
    rel = lambda n_, d_: 0.0 if n_ == 0 else (n_ ** 0.5) / max(d_ ** 0.5, 1e-30)
    return rel(num, den), {u: rel(*x) for u, x in per.items()}


def adam_consistency(before: dict, steps_before: dict, committed: dict, steps_after: dict, lr: float, hp: dict):
    """Is the committed (p, v) what AdamW gives from theta_t and the committed gradient (recovered from m)?
    The gradient distance only looks at m; this closes the gap (a poisoned p with an honest m).
    -> (worst relative error of p and v over units, offending unit or None)."""
    b1, b2, eps, wd = float(hp.get("beta1", 0.9)), float(hp.get("beta2", 0.95)), float(hp.get("eps", 1e-8)), \
        float(hp.get("weight_decay", 0.0))
    worst, where = 0.0, None
    for u, s in steps_after.items():
        if int(s) != int(steps_before.get(u, 0)) + 1:
            return float("inf"), u
    for k in committed:
        if not k.endswith("/m"):
            continue
        base, u = k[:-2], k.split("/", 1)[0]
        n_step = int(steps_after[u])
        c1, c2 = 1.0 - b1 ** n_step, 1.0 - b2 ** n_step
        m0, v0, p0 = before[base + "/m"].double(), before[base + "/v"].double(), before[base + "/p"].double()
        m1, v1, p1 = committed[base + "/m"].double(), committed[base + "/v"].double(), committed[base + "/p"].double()
        g = (m1 - b1 * m0) / (1 - b1)
        v_exp = b2 * v0 + (1 - b2) * g * g
        p_exp = p0 * (1 - lr * wd) - (lr / c1) * m1 / ((v1 / c2).sqrt() + eps)
        for err, scale in ((float((v_exp - v1).norm()), float(v1.norm()) + 1e-30),
                           (float((p_exp - p1).norm()), float((p1 - p0).norm()) + 1e-30)):
            if err / scale > worst:
                worst, where = err / scale, u
    return worst, where


def lr_at(hp: dict, t: int, U: int) -> float:
    """The recipe's learning rate at step t of U (linear warmup, then cosine to min_lr_frac); 'steps' overrides."""
    over = (hp.get("steps") or {}).get(str(t), {})
    if "lr" in over:
        return float(over["lr"])
    lr, warm, mn = float(hp["lr"]), int(hp.get("warmup", 0)), float(hp.get("min_lr_frac", 0.1))
    w = min(1.0, (t + 1) / max(1, warm)) if warm else 1.0
    if hp.get("schedule", "cosine") == "constant":
        return lr * w
    prog = min(1.0, t / max(1, U))
    return lr * w * (mn + (1 - mn) * 0.5 * (1 + math.cos(math.pi * prog)))


# ------------------------------------------------- the stage computation --
def to_wire(h):
    """What crosses a stage boundary: activations and gradients in bf16 (the cast PoTS must emulate)."""
    return h.to(torch.bfloat16)


def from_wire(x, a):
    return x if a == 0 else x.float()


def autocast_for(dev, span=None):
    """bf16 autocast for a 'bf16' stage (Ampere+ GPU), none for an 'fp32' stage (CPU, Pascal, Volta)."""
    amp = getattr(span, "amp", None)
    if amp is None:
        amp = dev.type == "cuda"
    if amp and dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def precision_for(dev) -> str:
    """A stage's numeric precision, part of what it commits to: 'bf16' (bf16 weights + bf16 autocast) on
    GPUs with bf16 tensor cores (compute capability >= 8), else 'fp32'. The owner's replay emulates it."""
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8:
        return "bf16"
    return "fp32"


def build_span(cfg, model_dir, a, b, dev, prec, lora, seed=0):
    """Units [a, b) of the frozen base in the given precision, with the seeded LoRA adapters (fp32)."""
    from model import load_units_from_hf
    # built directly on the device, in its final dtype: the host only ever holds one weight tensor at a time
    # (the cluster's GPU nodes often have little free RAM left)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16 if prec == "bf16" else torch.float32)
        with torch.device(dev):
            sp = Span(cfg, a, b)
    finally:
        torch.set_default_dtype(old)
    load_units_from_hf(sp, model_dir)
    sp = apply_lora(sp, lora, seed=seed)
    sp.amp = prec == "bf16"
    sp.prec = prec
    return sp


def stage_forward(span, x, pos, a, b, dev):
    """Non-head stage, no grad: returns the wire activations."""
    with torch.no_grad(), autocast_for(dev, span):
        h = span.run(from_wire(x, a), pos, a, b)
    return to_wire(h)


def stage_backward(span, x, pos, a, b, g, dev):
    """Recompute the stage with grad and backprop the incoming wire gradient. Returns the input's wire grad."""
    inp = from_wire(x, a)
    if a != 0:
        inp = inp.requires_grad_()
    with autocast_for(dev, span):
        out = span.run(inp, pos, a, b, ckpt=True)
    out.float().backward(g.float())
    return None if a == 0 else to_wire(inp.grad)


def stage_head(span, x, pos, a, b, y, m, T_step, dev, want_input_grad=True):
    """Stage that holds the head: loss_sum of the micro-batch, backward of loss_sum / T_step (so the summed
    slots are the gradient of the STEP's token-mean loss). Returns (loss_sum, n_tokens, input wire grad)."""
    inp = from_wire(x, a)
    if a != 0 and want_input_grad:
        inp = inp.requires_grad_()
    with autocast_for(dev, span):
        loss, n = span.run(inp, pos, a, b, y=y, m=m, ckpt=True)
    (loss / float(T_step)).backward()
    g = to_wire(inp.grad) if (a != 0 and want_input_grad) else None
    return float(loss.detach()), float(n), g


def take_grads(span, units):
    """Move the adapters' .grad of `units` into a slot dict {u: {name: grad}} and clear them."""
    slot = {}
    for u in units:
        d = {}
        for n, p in lora_params(span, u):
            d[n] = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            p.grad = None
        slot[u] = d
    return slot


def set_determinism(threads=None):
    torch.manual_seed(0)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    strict = os.environ.get("AXIOM_STRICT_DET") == "1"      # tests: a nondeterministic kernel is an error
    torch.use_deterministic_algorithms(True, warn_only=not strict)
    if torch.cuda.is_available():
        if strict:                                          # flash / mem-efficient SDPA backward are not deterministic
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if threads:
        torch.set_num_threads(threads)


def batch_tensors(data, rows):
    """rows: list of dataset row indices -> tok, pos, y, m tensors (B, T)."""
    tok, pos, tgt, msk = data
    import numpy as np
    r = np.asarray(rows, dtype=np.int64)
    return (torch.from_numpy(np.ascontiguousarray(tok[r])).long(), torch.from_numpy(np.ascontiguousarray(pos[r])).long(),
            torch.from_numpy(np.ascontiguousarray(tgt[r])).long(), torch.from_numpy(np.ascontiguousarray(msk[r])).float())


def load_data(data_dir, split="train"):
    import numpy as np
    return tuple(np.load(os.path.join(data_dir, f"{split}_{k}.npy"), mmap_mode="r") for k in ("tok", "pos", "tgt", "msk"))


def batch_digest(tok, pos, y, m) -> str:
    """h(B_t): sha256 of the token ids, positions, targets and loss mask actually fed (commitment field)."""
    h = hashlib.sha256()
    for t in (tok, pos, y, m):
        a = t.cpu().contiguous()
        h.update(struct.pack("<" + "q" * a.dim(), *a.shape)); h.update(a.numpy().tobytes())
    return h.hexdigest()
