"""
replay.py - the owner's oracle: PoTS on all the LoRA units (full_update) or on the head only (head_update).

Given the accepted state theta_t, the PRESCRIBED batch B_t, the step's learning rate and the route's cut
points, re-execute step t on one machine: a forward pass through the whole model (no grad), with the bf16
cast at exactly the cut points the leader committed to, then the head stage with grad, the per-micro-batch
slots summed in order, per-unit clipping and AdamW on the HEAD unit only. Compare the head's adapters with
the committed theta_{t+1}: equal on identical hardware, a relative distance otherwise.

The stage computation is engine.py's, the same code the stages run.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import engine as E  # noqa: E402
from leader import micro_batches  # noqa: E402
from model import MCfg, Span, load_units_from_hf  # noqa: E402


class Replayer:
    """Holds the frozen base model as spans in the committed precisions. Spans are cached by (start, end,
    precision) within a memory budget, so switching between routes does not reload the model each audit."""

    def __init__(self, model_dir, hp, device="cpu", base_dtype="bf16", threads=None, cache_gb=None):
        """threads: CPU replays must use the stages' thread count: a matmul's rounding depends on how many
        threads split it, so a different count gives a (tiny) honest mismatch, i.e. eps > 0."""
        if threads:
            torch.set_num_threads(threads)
        self.model_dir, self.hp, self.dev = model_dir, hp, torch.device(device)
        self.base_dtype = base_dtype
        self.cfg = MCfg.from_dir(model_dir)
        self.U = self.cfg.n_units
        self.cuts, self.spans = None, None
        self.cache, self.cache_gb = {}, cache_gb if cache_gb is not None else (60 if self.dev.type == "cuda" else 1e9)

    def default_prec(self):
        return "bf16" if (self.dev.type == "cuda" and self.base_dtype == "bf16") else "fp32"

    def _span(self, a, b, prec, keep):
        key = (a, b, prec)
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)                  # most recently used last
            return self.cache[key]
        sp = E.build_span(self.cfg, self.model_dir, a, b, self.dev, prec, self.hp["lora"],
                          seed=int(self.hp.get("seed", 0)))
        self.cache[key] = sp
        size = lambda m: sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9
        while sum(size(m) for m in self.cache.values()) > self.cache_gb:
            old = next((k for k in self.cache if k not in keep and k != key), None)
            if old is None:
                break
            del self.cache[old]
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()
        return sp

    def _build(self, cuts, precs=None):
        bounds = [0] + list(cuts) + [self.U]
        precs = list(precs) if precs else [self.default_prec()] * (len(bounds) - 1)
        keys = set(zip(bounds[:-1], bounds[1:], precs))
        self.spans = [self._span(a, b, pr, keys) for a, b, pr in zip(bounds[:-1], bounds[1:], precs)]
        self.cuts = list(cuts)

    def load_theta(self, tens, steps):
        for sp in self.spans:
            for u in range(sp.start, sp.end):
                st = E.UnitState(sp, u)
                if st.names:
                    E.import_unit(sp, st, tens, steps[str(u)])

    def full_update(self, theta, spec, route, data, progress=None):
        """PoTS on ALL the LoRA units: re-execute step t exactly as the committed route did (same cut points,
        same precision per stage, bf16 at every boundary, one gradient slot per micro-batch summed in order,
        per-unit clipping, AdamW). theta = (tensors, steps) BEFORE step t.
        -> (tensors after, steps after, unit hashes, seconds)"""
        t0 = time.time()
        self._build([s["b"] for s in route[:-1]], [s.get("prec") or self.default_prec() for s in route])
        tens, steps = theta
        sts = {}
        for sp in self.spans:
            for u in range(sp.start, sp.end):
                st = E.UnitState(sp, u)
                if st.names:
                    E.import_unit(sp, st, tens, steps[str(u)])
                else:
                    st.step = int(steps.get(str(u), 0))
                sts[u] = (sp, st)
                for _, p in sp.named_parameters():
                    p.grad = None
        mbs = micro_batches(list(spec["rows"]), int(spec.get("mb_seqs", 1)))
        fed = [E.batch_tensors(data, rows) for rows in mbs]
        T_step = float(sum(f[3].sum() for f in fed))
        slots = {}
        head = self.spans[-1]
        for i, (tok, pos, y, m) in enumerate(fed):
            x, pos_d = tok.to(self.dev), pos.to(self.dev)
            inputs = []
            for sp in self.spans[:-1]:
                inputs.append(x)
                x = E.stage_forward(sp, x, pos_d, sp.start, sp.end, self.dev)
            _, _, g = E.stage_head(head, x, pos_d, head.start, head.end, y.to(self.dev), m.to(self.dev), T_step, self.dev)
            slot = E.take_grads(head, range(head.start, head.end))
            for sp, inp in zip(reversed(self.spans[:-1]), reversed(inputs)):
                g = E.stage_backward(sp, inp, pos_d, sp.start, sp.end, g, self.dev)
                slot.update(E.take_grads(sp, range(sp.start, sp.end)))
            slots[i] = slot
            if progress:
                progress(i + 1, len(fed))
        hp = dict(self.hp, **(spec.get("hp") or {}))
        out, steps_out, hashes = {}, {}, {}
        for u in range(self.U):
            sp, st = sts[u]
            if st.names:
                grads = E.reduce_slots({i: slots[i][u] for i in range(len(mbs))}, len(mbs), st.names)
                E.clip_unit(grads, st.names, float(hp.get("clip", 0) or 0))
                E.adamw_step(sp, st, grads, float(spec["lr"]), hp)
            else:
                st.step += 1
            t_, s_ = E.export_unit(sp, st)
            out.update(t_); steps_out[str(u)] = s_
            hashes[str(u)] = E.unit_hash(t_, u, s_)
        return out, steps_out, hashes, time.time() - t0

    def head_update(self, theta, spec, cuts, data):
        """-> (head tensors after the step, head hash, seconds). theta = (tensors, steps) BEFORE step t."""
        t0 = time.time()
        self._build(cuts)
        tens, steps = theta
        self.load_theta(tens, steps)
        head_span = self.spans[-1]
        h = self.U - 1
        st = E.UnitState(head_span, h)
        E.import_unit(head_span, st, tens, steps[str(h)])
        mbs = micro_batches(list(spec["rows"]), int(spec.get("mb_seqs", 1)))
        fed = [E.batch_tensors(data, rows) for rows in mbs]
        T_step = float(sum(f[3].sum() for f in fed))
        slots = {}
        for i, (tok, pos, y, m) in enumerate(fed):
            x, pos_d = tok.to(self.dev), pos.to(self.dev)
            for sp in self.spans[:-1]:
                x = E.stage_forward(sp, x, pos_d, sp.start, sp.end, self.dev)
            E.stage_head(head_span, x, pos_d, head_span.start, head_span.end, y.to(self.dev), m.to(self.dev),
                         T_step, self.dev)
            slots[i] = E.take_grads(head_span, range(head_span.start, head_span.end))[h]
        hp = dict(self.hp, **(spec.get("hp") or {}))
        grads = E.reduce_slots(slots, len(mbs), st.names)
        E.clip_unit(grads, st.names, float(hp.get("clip", 0) or 0))
        E.adamw_step(head_span, st, grads, float(spec["lr"]), hp)
        out, step = E.export_unit(head_span, st)
        return out, E.unit_hash(out, h, step), time.time() - t0


def compare_head(replayed, committed, before, h):
    """Relative distance of the head adapters: ||replay - committed|| / ||committed - before|| (params only)."""
    num = den = 0.0
    for k in replayed:
        if not k.endswith("/p") or int(k.split("/", 1)[0]) != h:
            continue
        r, c, b = replayed[k].float(), committed[k].float(), before[k].float()
        num += float((r - c).pow(2).sum())
        den += float((c - b).pow(2).sum())
    return (num ** 0.5) / max(den ** 0.5, 1e-30), num ** 0.5, den ** 0.5


class HeadReplayer:
    """PoTS on the head adapters (real_axiom.pdf): the owner holds ONE copy of the whole model per precision,
    split over whatever devices it has (one big GPU, several small ones, or CPU RAM), and re-executes step t up to
    the head: a no-grad forward of the prescribed batch with the committed route's cut points (bf16 on the wire)
    and per-stage precision, then the head's loss and backward, the per-micro-batch slots summed in order,
    per-unit clipping and AdamW on the head unit. Device boundaries are NOT cut points: moving a tensor between
    devices does not change it."""

    def __init__(self, model_dir, hp, devices=None, threads=None, reserve_gb=3.0):
        if threads:
            torch.set_num_threads(threads)
        self.model_dir, self.hp = model_dir, hp
        self.cfg = MCfg.from_dir(model_dir)
        self.U = self.cfg.n_units
        if devices is None:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
        self.devices = [torch.device(d) for d in devices]
        self.reserve = reserve_gb * 1e9
        self.copies = {}                      # prec -> [(span, device)] covering units 0..U-1
        self.dev = self.devices[-1]

    def _free(self, d):
        if d.type == "cuda":
            return torch.cuda.mem_get_info(d)[0]
        import os as _os
        try:                                  # available RAM: the file cache is reclaimable, so it counts as free
            with open("/proc/meminfo") as fh:
                return next(int(x.split()[1]) * 1024 for x in fh if x.startswith("MemAvailable:"))
        except (OSError, StopIteration, ValueError):
            pass
        try:
            return _os.sysconf("SC_AVPHYS_PAGES") * _os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            return 64e9

    def _copy(self, prec):
        if prec in self.copies:
            return self.copies[prec]
        from model import unit_params
        wb = 2 if prec == "bf16" else 4
        if prec == "bf16" and not all(E.precision_for(d) == "bf16" for d in self.devices):
            raise ValueError("the owner's devices cannot replay a bf16 stage (needs compute capability >= 8)")
        chunks, a = [], 0
        for k, d in enumerate(self.devices):
            budget = self._free(d) - self.reserve - (2.5e9 if k == len(self.devices) - 1 else 0)
            b, used = a, 0
            while b < self.U and used + unit_params(self.cfg, b) * wb <= budget:
                used += unit_params(self.cfg, b) * wb
                b += 1
            if k == len(self.devices) - 1 and b < self.U:
                raise MemoryError(f"the owner's devices cannot hold the model in {prec} (units {b}..{self.U} left)")
            if b > a:
                chunks.append((E.build_span(self.cfg, self.model_dir, a, b, d, prec, self.hp["lora"],
                                            seed=int(self.hp.get("seed", 0))), d))
            a = b
            if a >= self.U:
                break
        self.copies[prec] = chunks
        return chunks

    def prepare(self, precs):
        for p in sorted(set(precs)):
            self._copy(p)

    def _load_theta(self, chunks, tens, steps):
        for sp, _ in chunks:
            for u in range(sp.start, sp.end):
                st = E.UnitState(sp, u)
                if st.names:
                    E.import_unit(sp, st, tens, steps[str(u)])
                for _, p in sp.named_parameters():
                    p.grad = None

    def _run(self, chunks, h, pos, a, b):
        """Units [a, b) over the device chunks, no cast between devices (the caller handles the wire)."""
        for sp, d in chunks:
            lo, hi = max(a, sp.start), min(b, sp.end)
            if lo >= hi:
                continue
            h = h.to(d)
            h = sp.run(h, pos.to(d), lo, hi)
        return h

    def eval_loss(self, theta, rows, data):
        """Token-mean loss of the state theta on `rows` of `data` (no gradient): the held-out loss."""
        prec = "bf16" if "bf16" in self.copies else next(iter(self.copies), None) or \
            ("bf16" if all(E.precision_for(d) == "bf16" for d in self.devices) else "fp32")
        chunks = self._copy(prec)
        self._load_theta(chunks, *theta)
        h_u, num, den = self.U - 1, 0.0, 0.0
        d0 = chunks[0][1]
        hs, hd = next((sp, d) for sp, d in chunks if sp.start <= h_u < sp.end)
        for r in rows:
            tok, pos, y, m = E.batch_tensors(data, [r])
            with torch.no_grad(), E.autocast_for(d0, chunks[0][0]):
                h = self._run(chunks, E.from_wire(tok.to(d0), 0), pos, 0, h_u).to(hd)
                num += float(hs.unit(h_u).loss_sum(h, y.to(hd), m.to(hd), use_ckpt=False))
            den += float(m.sum())
        return num / max(1.0, den)

    def head_update(self, theta, spec, route, data, progress=None):
        """-> (head tensors after the step, head step count, head hash, seconds)."""
        t0 = time.time()
        segs = [(s["a"], s["b"], s.get("prec") or "fp32") for s in route]
        tens, steps = theta
        for p in {x[2] for x in segs}:
            self._load_theta(self._copy(p), tens, steps)
        h_u = self.U - 1
        mbs = micro_batches(list(spec["rows"]), int(spec.get("mb_seqs", 1)))
        fed = [E.batch_tensors(data, rows) for rows in mbs]
        T_step = float(sum(f[3].sum() for f in fed))
        slots = {}
        for i, (tok, pos, y, m) in enumerate(fed):
            x = tok
            for k, (a, b, prec) in enumerate(segs):
                chunks = self.copies[prec]
                last = k == len(segs) - 1
                d0 = next(d for sp, d in chunks if sp.start <= a < sp.end)
                h = E.from_wire(x.to(d0), a)
                end = h_u if last else b
                if end > a:
                    with torch.no_grad(), E.autocast_for(d0, chunks[0][0]):
                        h = self._run(chunks, h, pos, a, end)
                if not last:
                    x = E.to_wire(h)
                    continue
                hs, hd = next((sp, d) for sp, d in chunks if sp.start <= h_u < sp.end)
                h = h.to(hd).detach()
                with E.autocast_for(hd, hs):
                    loss = hs.unit(h_u).loss_sum(h, y.to(hd), m.to(hd), use_ckpt=True)
                (loss / float(T_step)).backward()
                slots[i] = E.take_grads(hs, [h_u])[h_u]
            if progress:
                progress(i + 1, len(fed))
        hs = next(sp for sp, _ in self.copies[segs[-1][2]] if sp.start <= h_u < sp.end)
        st = E.UnitState(hs, h_u)
        E.import_unit(hs, st, tens, steps[str(h_u)])
        hp = dict(self.hp, **(spec.get("hp") or {}))
        grads = E.reduce_slots(slots, len(mbs), st.names)
        E.clip_unit(grads, st.names, float(hp.get("clip", 0) or 0))
        E.adamw_step(hs, st, grads, float(spec["lr"]), hp)
        out, step = E.export_unit(hs, st)
        return out, step, E.unit_hash(out, h_u, step), time.time() - t0
