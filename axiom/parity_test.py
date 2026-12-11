"""
parity_test.py - check that our unit-by-unit Ministral equals HF transformers.

  python parity_test.py                 # tiny random Mistral (seconds)
  python parity_test.py --real DIR      # real Ministral weights, truncated to 2 layers (CPU, ~8 GB RAM)

Checks
  1. logits of the full chain of units == HF logits
  2. the chain cut into 3 spans with detach()/backward(g) (= the network cut)
     gives the same parameter gradients as one un-cut backward (course brick 1)
  3. a packed sequence (2 documents) gives the same per-document loss as
     running the two documents separately
"""
import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import MCfg, Span, load_units_from_hf  # noqa: E402


def tiny_dir(tmp):
    from transformers import MistralConfig, MistralForCausalLM
    hc = MistralConfig(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                       num_attention_heads=8, num_key_value_heads=2, head_dim=8, rope_theta=1e8,
                       rms_norm_eps=1e-5, tie_word_embeddings=False, max_position_embeddings=512)
    torch.manual_seed(0)
    m = MistralForCausalLM(hc)
    m.save_pretrained(tmp, safe_serialization=True)
    return tmp


def truncated_real_dir(real, tmp, n_layers=2):
    """Write a 2-layer copy of the real checkpoint (embedding, 2 layers, head)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    with open(os.path.join(real, "config.json")) as f:
        c = json.load(f)
    c["num_hidden_layers"] = n_layers
    if "layer_types" in c:
        c["layer_types"] = c["layer_types"][:n_layers]
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(c, f)
    with open(os.path.join(real, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    keep = {k: v for k, v in wmap.items()
            if not k.startswith("model.layers.") or int(k.split(".")[2]) < n_layers}
    sd = {}
    for fname in sorted(set(keep.values())):
        with safe_open(os.path.join(real, fname), framework="pt") as f:
            for k in keep:
                if keep[k] == fname:
                    sd[k] = f.get_tensor(k).float()
    save_file(sd, os.path.join(tmp, "model.safetensors"))
    return tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        d = truncated_real_dir(args.real, tmp) if args.real else tiny_dir(tmp)
        cfg = MCfg.from_dir(d)
        U = cfg.n_units
        T = 64 if args.real else 32
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager")
        hf.eval()

        full = Span(cfg, 0, U)
        load_units_from_hf(full, d)
        tok = torch.randint(0, min(cfg.vocab_size, 30000), (2, T))
        pos = torch.arange(T).expand(2, T)

        # 1. logits
        with torch.no_grad():
            ref = hf(tok).logits
            h = full.run(tok, pos, 0, U - 1)
            ours = full.unit(U - 1)(h)
        err = (ref - ours).abs().max().item() / ref.abs().max().item()
        print(f"[1] logits   max rel diff vs HF = {err:.2e}")
        assert err < 1e-4, err

        # 2. cut into spans: [0,2) [2,U-1) [U-1,U)  vs one backward
        y = torch.randint(0, min(cfg.vocab_size, 30000), (2, T))
        m = torch.ones(2, T)
        full.zero_grad()
        loss, n = full.run(tok, pos, 0, U, y=y, m=m)
        (loss / n).backward()
        ref_g = {k: p.grad.clone() for k, p in full.named_parameters()}
        full.zero_grad()
        cuts = [0, 2, U - 1, U]
        inputs, outs = [], []
        hcur = tok
        for a, b in zip(cuts[:-1], cuts[1:]):
            inp = hcur if a == 0 else hcur.detach().requires_grad_()
            out = full.run(inp, pos, a, b, y=y, m=m, ckpt=True)
            inputs.append(inp); outs.append(out)
            hcur = out
        loss2, n2 = outs[-1]
        (loss2 / n2).backward()
        for i in range(len(outs) - 2, -1, -1):
            outs[i].backward(inputs[i + 1].grad)
        gerr = max((p.grad - ref_g[k]).abs().max().item() / (ref_g[k].abs().max().item() + 1e-12)
                   for k, p in full.named_parameters())
        print(f"[2] split-by-hand grads (with activation ckpt) max rel diff = {gerr:.2e}  "
              f"(loss {loss.item() / n.item():.4f} vs {loss2.item() / n2.item():.4f})")
        assert gerr < 1e-4, gerr

        # 3. packing: doc A (len 20) + doc B (len T-20) in one row
        L = 20
        tokp = tok[:1].clone()
        posp = torch.cat([torch.arange(L), torch.arange(T - L)])[None]
        with torch.no_grad():
            lp, _ = full.run(tokp, posp, 0, U, y=y[:1], m=torch.ones(1, T))
            la, _ = full.run(tokp[:, :L], torch.arange(L)[None], 0, U, y=y[:1, :L], m=torch.ones(1, L))
            lb, _ = full.run(tokp[:, L:], torch.arange(T - L)[None], 0, U, y=y[:1, L:], m=torch.ones(1, T - L))
        perr = abs(lp.item() - (la.item() + lb.item())) / abs(lp.item())
        print(f"[3] packed docs vs separate docs rel diff = {perr:.2e}")
        assert perr < 1e-4, perr
    print("PARITY OK")


if __name__ == "__main__":
    main()
