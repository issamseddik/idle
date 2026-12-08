"""
prep_data.py - turn ultrafeedback_binarized into packed SFT arrays (run ONCE).

SFT on the `chosen` conversations, with Ministral's chat template:
    <s>[INST]user[/INST]assistant</s>[INST]user[/INST]assistant</s>
Loss only on assistant tokens (and their closing </s>).

Documents are packed into fixed rows of SEQ tokens. For every row we store
    tok  (int32)  input token ids
    pos  (int16)  position inside its document (reset to 0 at each document start;
                  stages rebuild RoPE and the block-diagonal causal mask from it)
    tgt  (int32)  next token
    msk  (uint8)  1 if tgt is an assistant token of the same document
Compute nodes then need no tokenizer and no pyarrow: just numpy.

    python prep_data.py --seq 2048
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_tok = None


def _init(model_dir):
    global _tok
    from transformers import AutoTokenizer
    try:
        _tok = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=True)
    except TypeError:
        _tok = AutoTokenizer.from_pretrained(model_dir)


def _ids(msgs):
    out = _tok.apply_chat_template(msgs, tokenize=True)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def encode(msgs):
    """-> (ids, amask) with amask[i]=1 when ids[i] is produced by the assistant."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
    if not msgs or msgs[0]["role"] != "user":
        return None
    ids, amask = [], []
    for k, m in enumerate(msgs):
        if m["role"] == "assistant" and not m["content"].strip():
            return None
        full = _ids(msgs[: k + 1])
        if full[: len(ids)] != ids:             # template not prefix-stable here: skip sample
            return None
        new = full[len(ids):]
        ids += new
        amask += [1 if m["role"] == "assistant" else 0] * len(new)
    return ids, amask


def pack(docs, seq):
    """Greedy packing of whole documents into rows of `seq` positions."""
    rows = {"tok": [], "pos": [], "tgt": [], "msk": []}
    cur = {k: [] for k in rows}
    n_trunc = 0

    def flush():
        n = len(cur["tok"])
        if n == 0:
            return
        pad = seq - n
        cur["tok"] += [0] * pad
        cur["pos"] += list(range(pad))          # padding = its own (masked) document
        cur["tgt"] += [0] * pad
        cur["msk"] += [0] * pad
        for k in rows:
            rows[k].append(cur[k])
            cur[k] = []

    for ids, am in docs:
        if len(ids) - 1 > seq:
            ids, am = ids[: seq + 1], am[: seq + 1]
            n_trunc += 1
        x, y, mk = ids[:-1], ids[1:], am[1:]
        if sum(mk) == 0:
            continue
        if len(cur["tok"]) + len(x) > seq:
            flush()
        cur["tok"] += x
        cur["pos"] += list(range(len(x)))
        cur["tgt"] += y
        cur["msk"] += mk
    flush()
    return {"tok": np.asarray(rows["tok"], np.int32), "pos": np.asarray(rows["pos"], np.int16),
            "tgt": np.asarray(rows["tgt"], np.int32), "msk": np.asarray(rows["msk"], np.uint8)}, n_trunc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "Ministral-8B-Instruct-2410"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "ultrafeedback_binarized"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="only the first N conversations (debug)")
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "data", f"sft_ministral_{args.seq}")
    os.makedirs(out, exist_ok=True)
    import pyarrow.parquet as pq
    stats = {"seq": args.seq}
    for split, fname in [("train", "train-00000-of-00001.parquet"), ("test", "test-00000-of-00001.parquet")]:
        convs = pq.read_table(os.path.join(args.data, fname), columns=["chosen"]).column("chosen").to_pylist()
        if args.limit:
            convs = convs[: args.limit]
        with Pool(args.workers, initializer=_init, initargs=(args.model,)) as pool:
            enc = pool.map(encode, convs, chunksize=64)
        docs = [e for e in enc if e is not None]
        rng = np.random.default_rng(0)
        order = rng.permutation(len(docs))
        docs = [docs[i] for i in order]
        arrs, n_trunc = pack(docs, args.seq)
        for k, v in arrs.items():
            np.save(os.path.join(out, f"{split}_{k}.npy"), v)
        n_tok = int((arrs["pos"] >= 0).sum())
        st = {"conversations": len(convs), "kept": len(docs), "truncated": n_trunc,
              "rows": int(arrs["tok"].shape[0]), "loss_tokens": int(arrs["msk"].sum()),
              "fill": float(1 - (arrs["tok"] == 0).mean())}
        stats[split] = st
        print(split, st, flush=True)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
