# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane OLN: the per-expert loop of the LoRA delta, as plain autograd (``old``) and as one autograd node (``new``), on one GPU. The bars are in
PREREG-oln.md. Three stages, each writing one JSON file:

    oln_box.py calls  --out DIR                                    single calls, no model: the bits, then time and peak; exit 40 on a changed bit
    oln_box.py step   --out DIR --model M --data F --e4b CLONE     whole training steps, layer-major with four micro-batches pooled
    oln_box.py reduce --out DIR                                    verdict.json; exit 41 when a bar has no answer

Both bodies are in the installed kernel. An arm is which of them the dispatcher finds under the loop's name, so nothing else differs.
``--smoke`` shrinks the sizes so that the path runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bucket-admission"))
from bka_box import CUDA, counters, delta_unit, dump, finite, skewed, timed  # noqa: E402

ORDERS = (("old", "new", "new", "old"), ("new", "old", "old", "new"))
E, R, SEED, MIB = 128, 16, 3407, 2 ** 20
ROWS, HOT, BLOCKS = (65536, 131072), (0.7, 0.9), 12               # routed rows a call, the hottest expert's share of the tokens, timed blocks
PROJ = (("gate_up", 2048, 1536), ("down", 768, 2048))            # Qwen3-30B-A3B's two expert projections
TOKENS, STEP_BLOCKS = (2048, 4096), 3                             # tokens a micro-batch; four micro-batches a step
BAR_CALLS, BAR_STEP, BAR_LOOP, BAR_PEAK = 1.00, {4096: 0.60, 2048: 0.80}, 0.90, 32 * MIB
TENSORS = ("out", "a", "A", "B")
LOOPED = {"loop": 2, "adm_byte_refused": 2}                       # a timed call's counters: forward and recompute, on the loop because of the byte limit


def put(arm):
    import nf4_qlora as q
    if not hasattr(put, "new"):
        put.new = q._lora_delta_grouped_loop
    q._lora_delta_grouped_loop = {"old": q._lora_delta_loop_reference, "new": put.new}[arm]


def at(*what):
    print("OLN_AT", *what, flush=True)                            # the last such line of the log names what was running when a stage stopped


def same_bits(x, y):
    whole = {2: torch.int16, 4: torch.int32}[x.element_size()]
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.contiguous().view(whole), y.contiguous().view(whole))


# ----------------------------------------------------------------------------------------------------------------- calls --

def calls_stage(a):
    from nf4_qlora import lora_delta_grouped
    dev, div, wide = ("cuda" if CUDA else "cpu"), 64 if a.smoke else 1, 8 if a.smoke else 1
    blocks = 2 if a.smoke else BLOCKS
    if a.smoke:
        os.environ["NF4_QLORA_PAD_BYTES_LIMIT"] = "1"
    g = torch.Generator(device=dev).manual_seed(SEED)
    out = {"smoke": a.smoke, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "cells": []}
    for ad, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for rows in ROWS:
            for hot in HOT:
                for proj, K, N in PROJ:
                    n, k, w = rows // div, K // wide, N // wide
                    sizes = skewed(int(hot * n // 8), n, E, n // 8)
                    x, A, B, go = ((torch.randn(*s, generator=g, device=dev) * 0.05).to(t) for s, t in (
                        ((n, k), torch.bfloat16), ((E, R, k), dtype), ((E, w, R), dtype), ((n, w), dtype)))

                    def delta(*t, sizes=sizes):
                        return lora_delta_grouped(*t, sizes, list(range(E)), 1.0)

                    def whole(arm):
                        at("bits", ad, rows, hot, proj, arm)
                        put(arm)
                        t = [v.detach().requires_grad_(True) for v in (x, A, B)]
                        o = delta(*t)
                        o.backward(go)
                        return [o.detach(), *(v.grad for v in t)]
                    cell = {"adapters": ad, "rows": n * div, "hot": hot, "proj": proj, "widest": max(sizes), "timed": []}
                    ref = whole("old")
                    cell["old_repeats"] = [same_bits(u, v) for u, v in zip(ref, whole("old"))]
                    cell["same"] = [same_bits(u, v) for u, v in zip(ref, whole("new"))]
                    del ref
                    for i in range(-1, blocks):                              # the first block is not counted: it fills the allocator
                        for arm in ORDERS[i % 2]:
                            at("time", ad, rows, hot, proj, "block", i, arm)
                            put(arm)
                            rec, _ = timed(lambda: delta_unit(delta, x, A, B, go))
                            if i >= 0:
                                cell["timed"].append({"block": i, "arm": arm, **rec})
                    out["cells"].append(cell)
                    dump(a.out, "calls.json", out)                           # after each cell, so that a crash keeps the finished ones
                    print("OLN_CALL " + json.dumps({k: v for k, v in cell.items() if k != "timed"} | {
                        arm: round(statistics.median(r["ms"] for r in cell["timed"] if r["arm"] == arm), 2) for arm in ("old", "new")}), flush=True)
    put("new")
    return 40 if any(all(c["old_repeats"]) and not all(c["same"]) for c in out["cells"]) else 0


# ------------------------------------------------------------------------------------------------------------------ step --

def digest(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.grad.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def step_stage(a):
    sys.path.insert(0, os.path.join(a.e4b, "bench", "ofp"))
    import ofp_common as C
    if C.refuse_levers() and not a.smoke:
        raise SystemExit(f"OLN REFUSED: levers set: {C.refuse_levers()}")
    data, sha = C.read_rows(a.data, a.data_sha)
    tok, pad_id, model, handles = C.load_offloaded(a.model, a.smoke)
    enc = [C.P.encode(tok, ex) for ex in data]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = C.optimizer(params, a.smoke)
    tokens = [t // 32 for t in TOKENS] if a.smoke else TOKENS
    batches = {t: [C.P.pad(mb, pad_id, "cpu" if a.smoke else "cuda") for mb in C.packed(enc, t // 2, C.P.ACCUM)] for t in tokens}
    out = {"smoke": a.smoke, "versions": C.versions(a.revision), "data_sha256": sha, "layers": len(handles), "warm": [], "steps": []}

    def step(t, arm, loop="lm4", update=False, **more):
        at("step", t, loop, arm, "update" if update else more)
        put(arm)
        c0 = counters()
        C.clean(handles)
        rec = C.step(model, batches[t], loop, handles, opt, update=update)
        rec.update(tokens=t, loop=loop, arm=arm, calls={k: v - c0[k] for k, v in counters().items() if v != c0[k]}, **more)
        if not update:
            rec["grads"] = digest(params)
        return rec
    for t in tokens:                                   # no times are read here: every arm and length once. They update the adapters, which start with
        for arm, loop in (("old", "lm4"), ("new", "lm4"), ("new", "lm1")):        # lora_B at zero, so that every gradient is a real one afterwards
            out["warm"].append(step(t, arm, loop, update=True))
    for t in tokens:
        for i in range(STEP_BLOCKS):
            for arm in ORDERS[i % 2]:
                out["steps"].append(step(t, arm, block=i))
        out["steps"] += [step(t, "new", "lm1", block=None) for _ in range(2)]
        dump(a.out, "steps.json", out)
        print("OLN_STEPS " + json.dumps({"tokens": t, **{f"{r['loop']}-{r['arm']}{i}": round(r["wall_s"], 2) for i, r in enumerate(out["steps"])
                                                       if r["tokens"] == t}, "calls": out["steps"][-3]["calls"]}), flush=True)
    put("new")
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def held(ratios, bar, split):
    """HELD or FALSIFIED by the median of the blocks' ratios. UNTESTED when the parts of the run that ``split`` names disagree on it."""
    sides = {statistics.median(p) <= bar for p in split(ratios)}
    return "UNTESTED" if len(sides) != 1 else "HELD" if statistics.median(ratios) <= bar else "FALSIFIED"


def block_ratios(recs, key, blocks):
    """New over old of each block. None unless every block holds exactly the registered order, each time finite and above 0."""
    out = []
    for i in range(blocks):
        got = [r for r in recs if r["block"] == i]
        if [r["arm"] for r in got] != list(ORDERS[i % 2]) or not all(finite(r[key]) and r[key] > 0 for r in got):
            return None
        out.append(sum(r[key] for r in got if r["arm"] == "new") / sum(r[key] for r in got if r["arm"] == "old"))
    return out if len(recs) == 4 * blocks else None


def read_calls(doc):
    """Bars BITS, PEAK and CALLS over the sixteen cells."""
    v = {"BITS": "UNTESTED", "PEAK": "UNTESTED", "CALLS": "UNTESTED", "call_ratio": {}}
    want = [(ad, rows, hot, p[0]) for ad in ("bf16", "fp32") for rows in ROWS for hot in HOT for p in PROJ]
    cells = (doc or {}).get("cells", [])
    if [(c["adapters"], c["rows"], c["hot"], c["proj"]) for c in cells] != want:
        return v | {"calls_defect": "not the sixteen registered cells"}
    if any(len(c["old_repeats"]) != 4 or len(c["same"]) != 4 for c in cells):
        return v | {"calls_defect": "a cell without its four comparisons"}
    if all(all(c["old_repeats"]) for c in cells):
        v["BITS"] = "HELD" if all(all(c["same"]) for c in cells) else "FALSIFIED"
    v["changed"] = [f"{c['adapters']} {c['rows']} {c['hot']} {c['proj']}: {t}" for c in cells for t, ok in zip(TENSORS, c["same"]) if not ok]
    if any(r["calls"] != LOOPED for c in cells for r in c["timed"]):
        return v | {"calls_defect": "a call that did not take the loop twice, or not because of the byte limit"}
    if any(block_ratios(c["timed"], "ms", BLOCKS) is None or not all(finite(r["peak_over_start"]) and r["peak_over_start"] > 0 for r in c["timed"]) for c in cells):
        return v | {"calls_defect": "blocks missing, out of order, or a number that is not finite"}
    peak = {arm: [max(r["peak_over_start"] for r in c["timed"] if r["arm"] == arm) for c in cells] for arm in ("old", "new")}
    v["PEAK"] = "HELD" if all(n <= o + BAR_PEAK for n, o in zip(peak["new"], peak["old"])) else "FALSIFIED"
    v["call_peak_mib"] = {arm: [round(p / MIB, 1) for p in peak[arm]] for arm in peak}
    sides = []
    for ad in ("bf16", "fp32"):
        for rows in ROWS:                                                    # a layer's two projections, both routings: one sum a block
            recs = [r for c in cells if (c["adapters"], c["rows"]) == (ad, rows) for r in c["timed"]]
            ratios = [sum(r["ms"] for r in recs if (r["block"], r["arm"]) == (i, "new")) / sum(r["ms"] for r in recs if (r["block"], r["arm"]) == (i, "old"))
                      for i in range(BLOCKS)]
            v["call_ratio"][f"{ad} {rows}"] = statistics.median(ratios)
            sides.append(held(ratios, BAR_CALLS, lambda x: (x[:len(x) // 2], x[len(x) // 2:])))
    v["CALLS"] = next((s for s in ("FALSIFIED", "UNTESTED") if s in sides), "HELD")
    return v


def read_steps(doc):
    """Bars LOOP, STEP_4096, STEP_2048 and STEP_PEAK. The one-micro-batch loop is reported and read by no bar."""
    v = {"LOOP": "UNTESTED", "STEP_4096": "UNTESTED", "STEP_2048": "UNTESTED", "STEP_PEAK": "UNTESTED", "steps": {}}
    peaks = []
    for t in TOKENS:
        recs = [r for r in (doc or {}).get("steps", []) if r["tokens"] == t]
        pooled = [r for r in recs if r["loop"] == "lm4"]
        ratios = block_ratios(pooled, "wall_s", STEP_BLOCKS)
        if ratios is None or not all(finite(r["loss"]) and finite(r["peak_requested"]) and r["peak_requested"] > 0 for r in pooled):
            v["steps_defect"] = f"{t} tokens: steps missing, out of order, or a number that is not finite"
            continue
        v[f"STEP_{t}"] = held(ratios, BAR_STEP[t], lambda x: [[r] for r in x])
        share = [min(r["calls"].get("loop", 0), r["calls"].get("adm_byte_refused", 0)) / max(1, sum(n for k, n in r["calls"].items() if k[:4] != "adm_"))
                 for r in pooled]
        if t == max(TOKENS):
            v["LOOP"] = "HELD" if min(share) >= BAR_LOOP else "FALSIFIED"
        top = {arm: max(r["peak_requested"] for r in pooled if r["arm"] == arm) for arm in ("old", "new")}
        peaks.append(top["new"] <= top["old"] + BAR_PEAK)
        old = {r["grads"] for r in pooled if r["arm"] == "old"}
        one = [r for r in recs if r["loop"] == "lm1"]
        v["steps"][t] = {"ratios": ratios, "peak_with_update": {f"{r['loop']}-{r['arm']}": r["peak_requested"] for r in doc["warm"] if r["tokens"] == t}, "loop_share": [min(share), max(share)], "calls": pooled[0]["calls"], "peak": top,
                         "wall_s": {arm: statistics.median(r["wall_s"] for r in pooled if r["arm"] == arm) for arm in ("old", "new")},
                         "gradients": "the old body does not repeat itself" if len(old) != 1 else
                         "the same bits" if {r["grads"] for r in pooled} == old else "other bits",
                         "one_micro_batch": {"wall_s": [r["wall_s"] for r in one], "peak": [r["peak_requested"] for r in one],
                                             "calls": one[0]["calls"] if one else None}}
    if len(peaks) == len(TOKENS):
        v["STEP_PEAK"] = "HELD" if all(peaks) else "FALSIFIED"
    return v


def reduce(a):
    docs = {}
    for name in ("calls", "steps"):
        try:
            with open(os.path.join(a.out, name + ".json")) as f:
                docs[name] = json.load(f)
        except (OSError, ValueError):
            docs[name] = None
        if docs[name] and docs[name]["smoke"]:
            docs[name] = None
    v = read_calls(docs["calls"]) | read_steps(docs["steps"])
    bars = {k: x for k, x in v.items() if k.isupper()}
    v["may_merge"] = all(bars[k] == "HELD" for k in ("BITS", "PEAK", "CALLS", "STEP_PEAK")) and all(
        s["gradients"] != "other bits" for s in v["steps"].values())
    dump(a.out, "verdict.json", v)
    print("OLN_VERDICT " + json.dumps(bars | {"may_merge": v["may_merge"]}), flush=True)
    return 0 if bars["BITS"] == "FALSIFIED" or "UNTESTED" not in bars.values() else 41


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("calls", "step", "reduce"))
    p.add_argument("--out", required=True)
    for name in ("--model", "--data", "--data-sha", "--revision", "--e4b"):
        p.add_argument(name)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    return {"calls": calls_stage, "step": step_stage, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
