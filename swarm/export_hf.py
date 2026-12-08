"""
export_hf.py - merge the per-unit checkpoints of a run into a normal HF model folder.

    python export_hf.py --run-dir runs/r1 [--out runs/r1/final_model] [--model-dir models/Ministral-8B-Instruct-2410]

Units missing from the checkpoint index (never trained) are taken from the base
model. The result loads with transformers.AutoModelForCausalLM.from_pretrained(out).
"""
import argparse
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MCfg, _weight_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-dir", default=None, help="base model (default: read from run_dir/state.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--shard-gb", type=float, default=5.0)
    args = ap.parse_args()
    out = args.out or os.path.join(args.run_dir, "final_model")
    model_dir = args.model_dir
    if model_dir is None:
        with open(os.path.join(args.run_dir, "run_config.json")) as f:
            model_dir = json.load(f)["model_dir"]
    cfg = MCfg.from_dir(model_dir)
    with open(os.path.join(args.run_dir, "ckpt", "index.json")) as f:
        index = json.load(f)
    dt = getattr(torch, args.dtype)
    os.makedirs(out, exist_ok=True)
    wmap = _weight_map(model_dir)
    tensors, from_base = {}, []
    for u in range(cfg.n_units):
        ent = index.get(str(u))
        if ent and os.path.exists(ent["path"]):
            for k, v in load_file(ent["path"]).items():
                tensors[k] = v.to(dt)
        else:
            from_base.append(u)
    if from_base:
        print(f"units {from_base} not in the checkpoint: copying base weights")
        missing = [k for k in wmap if k not in tensors]
        by_file = {}
        for k in missing:
            by_file.setdefault(wmap[k], []).append(k)
        for fname, keys in by_file.items():
            with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
                for k in keys:
                    tensors[k] = f.get_tensor(k).to(dt)
    assert set(tensors) == set(wmap), f"missing {set(wmap) - set(tensors)}"
    # shard
    limit = args.shard_gb * 1e9
    shards, cur, size = [], {}, 0
    for k in sorted(tensors, key=lambda k: list(wmap).index(k) if k in wmap else 0):
        nb = tensors[k].numel() * tensors[k].element_size()
        if cur and size + nb > limit:
            shards.append(cur); cur, size = {}, 0
        cur[k] = tensors[k].contiguous(); size += nb
    shards.append(cur)
    weight_map, total = {}, 0
    for i, sh in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, os.path.join(out, name), metadata={"format": "pt"})
        for k, v in sh.items():
            weight_map[k] = name
            total += v.numel() * v.element_size()
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1)
    for fn in os.listdir(model_dir):
        if fn.endswith((".json", ".model")) and not fn.startswith("model.safetensors") and fn != "params.json":
            shutil.copy(os.path.join(model_dir, fn), os.path.join(out, fn))
    with open(os.path.join(out, "config.json")) as f:
        c = json.load(f)
    c["torch_dtype"] = args.dtype
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(c, f, indent=2)
    print(f"exported {len(tensors)} tensors ({total / 1e9:.1f} GB, {len(shards)} shards) -> {out}")


if __name__ == "__main__":
    main()
