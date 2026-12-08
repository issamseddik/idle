"""
model.py - Ministral/Mistral cut into UNITS, each loadable on its own.

    unit 0          : token embedding                   (model.embed_tokens)
    unit 1 .. L     : transformer layer 0 .. L-1         (model.layers.i)
    unit L+1        : final RMSNorm + LM head            (model.norm, lm_head)

A worker holds a contiguous SPAN of units [a, b) and can run any sub-range of it.
It reads ONLY its own tensors from the HF safetensors shards (never the whole
model), so a 16 GB GPU can host 3 layers of an 8B model.

Written from scratch (RMSNorm, GQA, RoPE, SwiGLU) to stay independent of the
transformers version; `parity_test.py` checks it against HF transformers.
Ministral's 'sliding_attention' layers use a 32768 window > our sequence length,
so they are plain causal attention here.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class MCfg:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    sliding_window: int | None = None

    @staticmethod
    def from_dir(model_dir: str) -> "MCfg":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        theta = c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return MCfg(c["vocab_size"], c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"],
                    c["num_attention_heads"], c["num_key_value_heads"], hd, float(theta),
                    c["rms_norm_eps"], c.get("sliding_window"))

    @property
    def n_units(self) -> int:
        return self.num_hidden_layers + 2


# --------------------------------------------------------------------------- #
# sizes (for the memory planner)
# --------------------------------------------------------------------------- #
def unit_params(cfg: MCfg, u: int) -> int:
    D, V = cfg.hidden_size, cfg.vocab_size
    if u == 0:
        return V * D
    if u == cfg.n_units - 1:
        return V * D + D
    q = cfg.num_attention_heads * cfg.head_dim
    kv = cfg.num_key_value_heads * cfg.head_dim
    return D * q + 2 * D * kv + q * D + 3 * D * cfg.intermediate_size + 2 * D


def unit_flops_weight(cfg: MCfg, u: int) -> float:
    """Relative compute of a unit (a transformer layer = 1.0). The embedding is a
    lookup (~0); the LM head is a D x V matmul (~2.8 layers for Ministral)."""
    if u == 0:
        return 0.02
    layer = unit_params(cfg, 1) - 2 * cfg.hidden_size
    if u == cfg.n_units - 1:
        return cfg.vocab_size * cfg.hidden_size / layer
    return 1.0


TRAIN_BYTES_PER_PARAM = 16      # fp32 weight + fp32 grad + AdamW m, v


def unit_train_bytes(cfg: MCfg, u: int, micro_tokens: int) -> int:
    """Static (weights+grads+optimizer) + a little per-unit activation memory."""
    act = micro_tokens * cfg.hidden_size * 4 * 2            # saved fp32 layer input + slack
    if u == cfg.n_units - 1:
        act += 1024 * cfg.vocab_size * 4 * 3          # one logits chunk + its grad
    return unit_params(cfg, u) * TRAIN_BYTES_PER_PARAM + act


def peak_overhead_bytes(cfg: MCfg, micro_tokens: int, cache_entries: int, act_bytes: int = 2) -> int:
    """Memory not tied to a unit: CUDA context, recompute of ONE layer, input cache.
    act_bytes = 2 for bf16 autocast GPUs, 4 for fp32-only GPUs (Pascal/Volta)."""
    one_layer_peak = micro_tokens * (cfg.hidden_size * 12 + cfg.intermediate_size * 4) * act_bytes
    cache = cache_entries * micro_tokens * cfg.hidden_size * 2
    attn = 0
    if act_bytes == 4:   # pre-Ampere: SDPA may fall back to the math kernel (T x T scores)
        attn = 3 * cfg.num_attention_heads * micro_tokens * micro_tokens * 4
    return int(1.5e9) + one_layer_peak + cache + attn


# --------------------------------------------------------------------------- #
# modules (parameter names match HF so weights load by name)
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: MCfg):
        super().__init__()
        D, H, KV, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.H, self.KV, self.hd = H, KV, hd
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        rep = self.H // self.KV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.H * self.hd))


class MLP(nn.Module):
    def __init__(self, cfg: MCfg):
        super().__init__()
        D, I = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: MCfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Embed(nn.Module):
    def __init__(self, cfg: MCfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

    def forward(self, tok):
        return self.embed_tokens(tok)


class Head(nn.Module):
    def __init__(self, cfg: MCfg):
        super().__init__()
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def loss_sum(self, h, y, m, chunk: int = 1024, use_ckpt: bool = True):
        """Sum of masked token losses, computed in chunks of tokens so the full
        (T x 131072) logits never exist at once."""
        h = self.norm(h)
        B, T, D = h.shape
        hf, yf, mf = h.reshape(B * T, D), y.reshape(-1).long(), m.reshape(-1).float()

        def part(hh, yy, mm):
            logits = self.lm_head(hh).float()
            return (F.cross_entropy(logits, yy, reduction="none") * mm).sum()

        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, B * T, chunk):
            sl = slice(i, i + chunk)
            if mf[sl].sum() == 0:
                continue
            if use_ckpt and torch.is_grad_enabled():
                total = total + checkpoint(part, hf[sl], yf[sl], mf[sl], use_reentrant=False)
            else:
                total = total + part(hf[sl], yf[sl], mf[sl])
        return total

    def forward(self, h):
        return self.lm_head(self.norm(h))


def hf_prefix(cfg: MCfg, u: int) -> str:
    if u == 0:
        return "model."
    if u == cfg.n_units - 1:
        return ""          # 'model.norm.weight' and 'lm_head.weight' handled in hf_key
    return f"model.layers.{u - 1}."


def hf_key(cfg: MCfg, u: int, local: str) -> str:
    if u == cfg.n_units - 1:
        return "model.norm.weight" if local == "norm.weight" else local
    return hf_prefix(cfg, u) + local


def build_unit(cfg: MCfg, u: int) -> nn.Module:
    if u == 0:
        return Embed(cfg)
    if u == cfg.n_units - 1:
        return Head(cfg)
    return Layer(cfg)


# --------------------------------------------------------------------------- #
# positions, RoPE, masks (every node recomputes them: nothing extra on the wire)
# --------------------------------------------------------------------------- #
def rope_cos_sin(cfg: MCfg, pos: torch.Tensor, device):
    """pos: (B, T) int positions (reset to 0 at each packed document)."""
    hd = cfg.head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    f = pos.to(device).float()[..., None] * inv            # (B, T, hd/2)
    emb = torch.cat((f, f), dim=-1)
    return emb.cos()[:, None], emb.sin()[:, None]          # (B, 1, T, hd)


def doc_mask(pos: torch.Tensor, device):
    """Causal attention restricted to the same packed document. Returns None when
    every row is a single document (lets SDPA use its fast causal kernel)."""
    B, T = pos.shape
    pos = pos.to(device)
    if bool((pos == torch.arange(T, device=device)).all()):
        return None
    seg = torch.cumsum((pos == 0).int(), dim=1)
    same = seg[:, :, None] == seg[:, None, :]
    causal = torch.ones(T, T, dtype=torch.bool, device=device).tril()
    return (same & causal)[:, None]                        # (B, 1, T, T)


# --------------------------------------------------------------------------- #
# a span of units = what one worker holds
# --------------------------------------------------------------------------- #
class Span(nn.Module):
    def __init__(self, cfg: MCfg, start: int, end: int):
        super().__init__()
        self.cfg, self.start, self.end = cfg, start, end
        self.units = nn.ModuleDict({str(u): build_unit(cfg, u) for u in range(start, end)})

    def unit(self, u) -> nn.Module:
        return self.units[str(u)]

    def run(self, x, pos, a: int, b: int, *, y=None, m=None, ckpt: bool = False):
        """Run units [a, b). x = token ids if a == 0 else hidden states.
        If b == n_units (the head is included), returns (loss_sum, n_tokens)
        and needs targets y and loss mask m; otherwise returns hidden states."""
        assert self.start <= a < b <= self.end, (a, b, self.start, self.end)
        cfg = self.cfg
        dev = x.device
        need_attn = any(1 <= u <= cfg.num_hidden_layers for u in range(a, b))
        if need_attn:
            cos, sin = rope_cos_sin(cfg, pos, dev)
            mask = doc_mask(pos, dev)
        h = x
        for u in range(a, b):
            mod = self.unit(u)
            if u == 0:
                h = mod(h)
            elif u == cfg.n_units - 1:
                return mod.loss_sum(h, y, m, use_ckpt=ckpt), m.sum()
            elif ckpt and torch.is_grad_enabled():
                h = checkpoint(mod, h, cos, sin, mask, use_reentrant=False)
            else:
                h = mod(h, cos, sin, mask)
        return h


# --------------------------------------------------------------------------- #
# loading weights for a set of units from HF safetensors shards
# --------------------------------------------------------------------------- #
def _weight_map(model_dir: str) -> dict:
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open
    single = os.path.join(model_dir, "model.safetensors")
    with safe_open(single, framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def load_units_from_hf(span: Span, model_dir: str, units=None):
    """Copy the base-model weights of `units` (default: whole span) into span."""
    from safetensors import safe_open
    cfg = span.cfg
    wmap = _weight_map(model_dir)
    todo = defaultdict(list)                 # shard file -> [(param tensor, key)]
    for u in (units if units is not None else range(span.start, span.end)):
        for local, p in span.unit(u).named_parameters():
            key = hf_key(cfg, u, local)
            todo[wmap[key]].append((p, key))
    with torch.no_grad():
        for fname, items in todo.items():
            with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
                for p, key in items:
                    p.copy_(f.get_tensor(key).to(p.dtype))


def unit_state(span: Span, u: int) -> dict:
    return {k: v for k, v in span.unit(u).state_dict().items()}


def save_unit(span: Span, u: int, path: str, dtype=torch.float32):
    from safetensors.torch import save_file
    sd = {hf_key(span.cfg, u, k): v.detach().to(dtype).cpu().contiguous()
          for k, v in span.unit(u).state_dict().items()}
    tmp = path + ".tmp"
    save_file(sd, tmp)
    os.replace(tmp, path)


def load_unit_file(span: Span, u: int, path: str):
    from safetensors.torch import load_file
    sd = load_file(path)
    mod = span.unit(u)
    with torch.no_grad():
        for local, p in mod.named_parameters():
            p.copy_(sd[hf_key(span.cfg, u, local)].to(p.dtype))


# --------------------------------------------------------------------------- #
# memory planner: how many units fit on this GPU, starting at unit a?
# --------------------------------------------------------------------------- #
def fit_span(cfg: MCfg, a: int, mem_bytes: int, micro_tokens: int, cache_entries: int,
             max_units: int, mem_frac: float = 0.90, act_bytes: int = 2) -> int:
    """Largest b such that units [a, b) fit in mem_bytes. Returns a if none fits."""
    budget = mem_bytes * mem_frac - peak_overhead_bytes(cfg, micro_tokens, cache_entries, act_bytes)
    b, used = a, 0
    while b < cfg.n_units and b - a < max_units:
        need = unit_train_bytes(cfg, b, micro_tokens)
        if used + need > budget:
            break
        used += need
        b += 1
    return b


def gb(x):
    return x / 1e9


if __name__ == "__main__":    # print the memory table for the real model
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "models",
                                                             "Ministral-8B-Instruct-2410")
    cfg = MCfg.from_dir(d)
    tot = sum(unit_params(cfg, u) for u in range(cfg.n_units))
    print(f"{cfg.n_units} units, {tot / 1e9:.2f} B params, full-FT state {gb(tot * 16):.0f} GB")
    for u in (0, 1, cfg.n_units - 1):
        print(f"  unit {u:2d}: {unit_params(cfg, u) / 1e6:7.1f} M params, "
              f"{gb(unit_train_bytes(cfg, u, 2048)):5.2f} GB train state, flops x{unit_flops_weight(cfg, u):.2f}")
    for name, mem in [("P5000/P100/V100-16", 16), ("P6000", 24), ("V100-32", 32), ("A100-40", 40),
                      ("A100-80/H100", 80), ("H200", 141)]:
        n_mid = fit_span(cfg, 1, int(mem * 1e9), 2048, 4, 99) - 1
        print(f"  {name:20s}: {n_mid:2d} layers")
