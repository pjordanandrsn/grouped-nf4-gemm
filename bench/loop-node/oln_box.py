# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane OLN: the per-expert loop of the LoRA delta, as plain autograd (``old``) and as one autograd node (``new``), on one GPU. The bars are in
PREREG-oln.md. One trial and five stages, each of which writes one JSON file:

    oln_box.py trial  --out DIR --model T --data F --e4b CLONE     the calls below at a small size with `old` alone, and the steps below on a tiny random
                                                                   model it writes into T, to see that they run on this card and that `old` repeats
                                                                   itself in the deterministic mode. It says that it passed, or raises. Nothing about
                                                                   `new`, no time and no peak is told
    oln_box.py calls  --out DIR                                    single calls, no model: the bits, then time and peak; exit 40 on a changed bit
    oln_box.py tiny   --out DIR --model T --data F --e4b CLONE     the next stage on that tiny model, before the checkpoint is fetched; exit 41 if the
                                                                   deterministic mode says nothing about bits here
    oln_box.py strict --out DIR --model M --data F --e4b CLONE     whole training steps in the deterministic mode: the bits; exit 40 on a changed one
    oln_box.py step   --out DIR --model M --data F --e4b CLONE     whole training steps as shipped: time and peak
    oln_box.py reduce --out DIR --tests LOG --tests-rc N           verdict.json; exit 40 when a bit changed, else 41 when a bar has no answer

Both bodies are in the installed kernel. An arm is which of them the dispatcher finds under the loop's name, so nothing else differs.
``--smoke`` shrinks the sizes so that the path runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bucket-admission"))
import bka_box  # noqa: E402
from bka_box import CUDA, counters, delta_unit, finite, skewed, timed  # noqa: E402

ORDERS = (("old", "new", "new", "old"), ("new", "old", "old", "new"))
E, R, SEED, MIB = 128, 16, 3407, 2 ** 20
ROWS, HOT, BLOCKS = (65536, 131072), (0.7, 0.9), 12               # routed rows a call, the hottest expert's share of the tokens, timed blocks
PROJ = (("gate_up", 2048, 1536), ("down", 768, 2048))            # Qwen3-30B-A3B's two expert projections
TOKENS, STEP_BLOCKS = (2048, 4096), 3                             # tokens a micro-batch; four micro-batches a step
STRICT = ("old", "old", "new")                                    # the steps of the deterministic mode, at each length; "old" once more if "new" differs
BAR_CALLS, BAR_STEP, BAR_TIME, BAR_LOOP, BAR_PEAK = 1.00, {4096: 0.60, 2048: 0.80}, 1.00, 0.90, 32 * MIB
OFP_PEAK = {2048: 9.968e9, 4096: 13.567e9}                        # lane OFP's peaks of the pooled step with its update, in bytes
MERGE = ("BITS", "GRADS", "PEAK", "CALLS", "STEP_PEAK", "STEP_TIME")
TENSORS = ("out", "a", "A", "B")
CELLS = [(ad, rows, hot, p[0]) for ad in ("bf16", "fp32") for rows in ROWS for hot in HOT for p in PROJ]
LOOPED = {"loop": 2, "adm_byte_refused": 2}                       # a timed call's counters: forward and recompute, on the loop because of the byte limit


def put(arm):
    import nf4_qlora as q
    if not hasattr(put, "new"):
        put.new = q._lora_delta_grouped_loop
    q._lora_delta_grouped_loop = {"old": q._lora_delta_loop_reference, "new": put.new}[arm]


def dump(out, name, doc):
    """In one step, so that a stage stopped while it writes leaves the file as it was."""
    bka_box.dump(out, name + ".part", doc)
    os.replace(os.path.join(out, name + ".part"), os.path.join(out, name))


def at(*what):
    print("OLN_AT", *what, flush=True)                            # the last such line of the log names what was running when a stage stopped


def same_bits(x, y):
    whole = {2: torch.int16, 4: torch.int32}[x.element_size()]
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.contiguous().view(whole), y.contiguous().view(whole))


def bits(repeats, same):
    """The one rule for bits, for the stages' exit codes and for the bars. A tensor says something only where ``old`` repeats its own bits:
    FALSIFIED if any such tensor changed, else UNTESTED if some tensor did not repeat, else HELD."""
    pairs = list(zip(repeats, same, strict=True))
    return "FALSIFIED" if any(r and not s for r, s in pairs) else "HELD" if pairs and all(r for r, _ in pairs) else "UNTESTED"


def confirmed(old_repeats, same, again):
    """``old_repeats`` after ``old`` has run once more, when a tensor changed: ``again()`` says which of its tensors are still the first run's."""
    return [r and x for r, x in zip(old_repeats, again(), strict=True)] if any(r and not s for r, s in zip(old_repeats, same, strict=True)) else old_repeats


def worst(verdicts):
    """Of the parts of one bar: one FALSIFIED part is enough, whatever the others read."""
    return next((x for x in ("FALSIFIED", "UNTESTED") if x in verdicts), "HELD" if verdicts else "UNTESTED")


# ----------------------------------------------------------------------------------------------------------------- calls --

def calls_stage(a, trial=False):
    """``trial``: two cells, which have both dtypes and both projections, with the old body in both places. No result is told."""
    body = {"old": "old", "new": "old" if trial else "new"}
    from nf4_qlora import lora_delta_grouped
    dev, div, wide = ("cuda" if CUDA else "cpu"), 64 if a.smoke else 1, 8 if a.smoke else 1
    blocks = 2 if a.smoke else BLOCKS
    if a.smoke:
        os.environ["NF4_QLORA_PAD_BYTES_LIMIT"] = "1"
    out = {"smoke": a.smoke, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "cells": []}
    cells = [(ad, rows, hot, *p) for ad in ("bf16", "fp32") for rows in ROWS for hot in HOT for p in PROJ][::9 if trial else 1]

    def made(i):
        """Cell ``i``: its call, the largest group, and its inputs, the same ones for the bits and for the time."""
        ad, rows, hot, _, K, N = cells[i]
        n, k, w, dtype = rows // div, K // wide, N // wide, {"bf16": torch.bfloat16, "fp32": torch.float32}[ad]
        sizes = skewed(int(hot * n // 8), n, E, n // 8)
        g = torch.Generator(device=dev).manual_seed(SEED + i)
        return (lambda *t: lora_delta_grouped(*t, sizes, list(range(E)), 1.0)), max(sizes), [(torch.randn(*s, generator=g, device=dev) * 0.05).to(t) for s, t in (
            ((n, k), torch.bfloat16), ((E, R, k), dtype), ((E, w, R), dtype), ((n, w), dtype))]

    def whole(i, arm, delta, *inputs, go):
        at("bits", *cells[i][:4], body[arm])
        put(body[arm])
        t = [v.detach().requires_grad_(True) for v in inputs]
        o = delta(*t)
        o.backward(go)
        return [o.detach(), *(v.grad for v in t)]

    for i, (ad, rows, hot, proj, *_) in enumerate(cells):                        # every cell's bits before any time, so that a crash there loses none
        delta, widest, (*inputs, go) = made(i)
        ref = whole(i, "old", delta, *inputs, go=go)

        def like(arm, i=i, delta=delta, inputs=inputs, go=go, ref=ref):
            return [same_bits(u, v) for u, v in zip(ref, whole(i, arm, delta, *inputs, go=go))]
        cell = {"adapters": ad, "rows": rows // div * div, "hot": hot, "proj": proj, "widest": widest, "timed": [], "old_repeats": like("old"), "same": like("new")}
        cell["old_repeats"] = confirmed(cell["old_repeats"], cell["same"], lambda like=like: like("old"))
        out["cells"].append(cell)
        dump(a.out, "calls.json", out)
    del ref, like, inputs, go
    for i, cell in enumerate(out["cells"]):
        delta, _, inputs = made(i)
        for b in range(-1, blocks):                                              # the first block is not counted: it fills the allocator
            for arm in ORDERS[b % 2]:
                at("time", *cells[i][:4], "block", b, body[arm])
                put(body[arm])
                rec, _ = timed(lambda delta=delta, inputs=inputs: delta_unit(delta, *inputs))
                if b >= 0:
                    cell["timed"].append({"block": b, "arm": arm, **rec})
        dump(a.out, "calls.json", out)
        trial or print("OLN_CALL " + json.dumps({k: v for k, v in cell.items() if k != "timed"} | {
            arm: round(statistics.median(r["ms"] for r in cell["timed"] if r["arm"] == arm), 2) for arm in ("old", "new")}), flush=True)
    put("new")
    return 40 if worst([bits(c["old_repeats"], c["same"]) for c in out["cells"]]) == "FALSIFIED" else 0


# ------------------------------------------------------------------------------------------------------------------ step --

def digests(params):
    return [hashlib.sha256(p.grad.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()[:32] for p in params]


def training(a, out):
    """Lane OFP's model, text and step, for both step stages. Fills ``out`` with what was loaded; returns the token counts and the step."""
    sys.path.insert(0, os.path.join(a.e4b, "bench", "ofp"))
    import ofp_common as C
    if C.refuse_levers() and not a.smoke:
        raise SystemExit(f"OLN REFUSED: levers set: {C.refuse_levers()}")
    if a.stage in ("trial", "tiny"):
        from bka_rehearse import tiny_checkpoint
        os.makedirs(a.model, exist_ok=True)
        tiny_checkpoint(a.model)
        os.environ.update(E4B_CHUNKED_LM_LOSS="1", NF4_QLORA_PAD_BYTES_LIMIT="1")          # what the registered lengths do by their size: the loss in chunks, the loop
    data, sha = C.read_rows(a.data, a.data_sha)
    tok, pad_id, model, handles = C.load_offloaded(a.model, a.smoke)
    enc = [C.P.encode(tok, ex) for ex in data]
    names, params = zip(*((n, p) for n, p in model.named_parameters() if p.requires_grad))
    opt = C.optimizer(list(params), a.smoke)
    from experts4bit_qlora.engines.chunked_lm_loss import CHUNKED_LM_LOSS_STATS as LOSS
    tokens = [t // 32 for t in TOKENS] if a.smoke else TOKENS
    batches = {t: [C.P.pad(mb, pad_id, "cpu" if a.smoke else "cuda") for mb in C.packed(enc, t // 2, C.P.ACCUM)] for t in tokens}
    out.update(smoke=a.smoke, versions=C.versions(a.revision), data_sha256=sha, layers=len(handles), names=names, steps=[])

    def step(t, arm, loop="lm4", update=False, **more):
        at("step", t, loop, arm, "update" if update else more)
        put(arm)
        c0, l0 = counters(), LOSS["chunked_calls"]
        C.clean(handles)
        rec = C.step(model, batches[t], loop, handles, opt, update=update)
        rec.update(tokens=t, loop=loop, arm=arm, calls={k: v - c0[k] for k, v in counters().items() if v != c0[k]}, chunked_losses=LOSS["chunked_calls"] - l0, **more)
        if not update:
            rec["grads"] = digests(params)
        return rec
    return tokens, step


def deterministic():
    from experts4bit_qlora.engines.train_determinism import enable_training_determinism
    enable_training_determinism()                                # refuses unless CUBLAS_WORKSPACE_CONFIG was set before the process started
    os.environ["E4B_TRAIN_DETERMINISTIC"] = "1"


def trial_stage(a):
    """The single-call stage at a small size, with ``old`` in both places and its files thrown away. Then every kind of step the later stages take, on
    the tiny model: as shipped, then in the deterministic mode. The one comparison that counts is ``old`` with itself in that mode. It says nothing
    about ``new``, and without it GRADS can have no answer."""
    tokens, step = training(a, {})                                               # first, because it refuses a lever, and the calls set one
    with tempfile.TemporaryDirectory() as gone:
        calls_stage(argparse.Namespace(smoke=True, out=gone), trial=True)
    seen = [step(tokens[0], "new", update=True)] + [step(t, arm, loop) for t in tokens for arm, loop in (("old", "lm4"), ("new", "lm4"), ("new", "lm1"))]
    deterministic()
    for t in tokens:
        runs = [step(t, arm) for arm in STRICT]
        seen += runs
        one, two = ((r["loss"], r["grads"]) for r in runs[:2])
        if one != two:
            raise SystemExit(f"OLN TRIAL FAILED: the old body does not repeat itself in the deterministic mode, {t} tokens")
    put("new")
    if not all(r["chunked_losses"] and r["calls"].get("loop") for r in seen):
        raise SystemExit("OLN TRIAL FAILED: a step in which no call took the loop, or whose loss was not taken in chunks")
    print("OLN_TRIAL the tiny model's steps passed", flush=True)
    return 0


def strict_stage(a):
    """Old, old again, new at each length, from the same weights, in experts4bit-qlora's deterministic mode. A process of its own: the mode picks
    other kernels, so nothing here is timed, and nothing timed runs after it. It ends at the first length with a changed bit."""
    out, name = {}, "tiny.json" if a.stage == "tiny" else "strict.json"
    tokens, step = training(a, out)
    deterministic()
    step(tokens[0], "new", update=True)                          # lora_B starts at zero, and lora_A has no gradient until it moves
    for t in tokens:
        out["steps"] += [step(t, arm) for arm in STRICT]
        dump(a.out, name, out)
        if read_strict(out, (t,))["GRADS"] == "FALSIFIED":
            out["steps"].append(step(t, "old"))
            dump(a.out, name, out)
        got = read_strict(out, tokens)
        print("OLN_STRICT " + json.dumps(got), flush=True)
        if got["GRADS"] == "FALSIFIED":
            break
    put("new")
    if a.stage == "tiny" and got["GRADS"] == "HELD" and not all(r["chunked_losses"] for r in out["steps"]):
        got["GRADS"] = "UNTESTED"                                # the loss in chunks is one of the things this stage is for
    return {"HELD": 0, "FALSIFIED": 40, "UNTESTED": 41 if a.stage == "tiny" else 0}[got["GRADS"]]


def step_stage(a):
    out = {"warm": []}
    tokens, step = training(a, out)
    step(tokens[0], "new", update=True)                # not kept: it makes the optimizer's state, which every peak below then holds, as lane OFP's did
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


def read_bits(doc):
    """Bar BITS over the cells' four comparisons. A changed bit counts from any cell that has them, whatever the rest of the file lacks."""
    v = {"BITS": "UNTESTED", "changed": [], "not_repeated": []}
    parts = []
    for c in (doc or {}).get("cells", []):
        try:
            repeats, same = c["old_repeats"], c["same"]
            if len(repeats) == len(same) == 4 and all(type(x) is bool for x in (*repeats, *same)):
                parts.append(bits(repeats, same))
                where = [(f"{c['adapters']} {c['rows']} {c['hot']} {c['proj']}: {t}", r, x) for t, r, x in zip(TENSORS, repeats, same)]
                v["changed"] += [w for w, r, x in where if r and not x]
                v["not_repeated"] += [w for w, r, _ in where if not r]
        except (KeyError, TypeError):
            continue
    v["BITS"] = worst(parts + ["UNTESTED"] * (len(parts) != len(CELLS)))
    return v


def read_calls(doc):
    """Bars PEAK and CALLS over the sixteen cells."""
    v = {"PEAK": "UNTESTED", "CALLS": "UNTESTED", "call_ratio": {}}
    cells = (doc or {}).get("cells", [])
    if [(c["adapters"], c["rows"], c["hot"], c["proj"]) for c in cells] != CELLS:
        return v | {"calls_defect": "not the sixteen registered cells"}
    if any(len(c["old_repeats"]) != 4 or len(c["same"]) != 4 for c in cells):
        return v | {"calls_defect": "a cell without its four comparisons"}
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
    v["CALLS"] = worst(sides)
    return v


def strict_length(doc, t):
    """One length of the deterministic mode: its verdict and what to report. A ValueError says what is wrong with its steps."""
    recs = [r for r in doc["steps"] if r["tokens"] == t]
    seen, names = [[float(r["loss"]).hex(), *r["grads"]] for r in recs], ["loss", *doc["names"]]
    if [r["arm"] for r in recs] not in (list(STRICT), [*STRICT, "old"]) or not all(finite(r["loss"]) for r in recs if r["arm"] == "old") or not all(
            len(x) == len(names) > 1 and all(isinstance(d, str) for d in x) for x in seen):
        raise ValueError("steps missing, out of order, or without their gradients")
    if not all(r["calls"].get("loop", 0) > 0 for r in recs):
        raise ValueError("a step in which no call took the loop")
    repeats, same, *again = ([x == y for x, y in zip(seen[0], other)] for other in seen[1:])
    for more in again:
        repeats = [x and y for x, y in zip(repeats, more)]
    return bits(repeats, same), {"tensors": len(names), "changed": [n for n, r, x in zip(names, repeats, same) if r and not x],
                                 "not_repeated": [n for n, r in zip(names, repeats) if not r], "loop_calls": [r["calls"]["loop"] for r in recs]}


def read_strict(doc, tokens=TOKENS):
    """Bar GRADS from the steps in the deterministic mode: the loss and every adapter's gradient, each a tensor of its own. Each length is read by
    itself, so that a damaged one hides nothing the other shows."""
    v, parts = {"GRADS": "UNTESTED", "strict": {}}, []
    for t in tokens:
        try:
            part, v["strict"][t] = strict_length(doc, t)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
            part = "UNTESTED"
            v["strict_defect"] = f"{t} tokens: {e}"
        parts.append(part)
    v["GRADS"] = worst(parts)
    return v


def read_steps(doc):
    """Bars LOOP, STEP_4096, STEP_2048, STEP_TIME and STEP_PEAK. The one-micro-batch loop is reported and read by no bar."""
    v = {"LOOP": "UNTESTED", "STEP_4096": "UNTESTED", "STEP_2048": "UNTESTED", "STEP_TIME": "UNTESTED", "STEP_PEAK": "UNTESTED", "steps": {}}
    peaks, sides = [], []
    for t in TOKENS:
        recs = [r for r in (doc or {}).get("steps", []) if r["tokens"] == t]
        pooled = [r for r in recs if r["loop"] == "lm4"]
        ratios = block_ratios(pooled, "wall_s", STEP_BLOCKS)
        if ratios is None or not all(finite(r["loss"]) and finite(r["peak_requested"]) and r["peak_requested"] > 0 for r in pooled):
            v["steps_defect"] = f"{t} tokens: steps missing, out of order, or a number that is not finite"
            continue
        if not all(len(r["grads"] or ()) == len(doc["names"]) > 0 and all(isinstance(d, str) for d in r["grads"]) for r in pooled):
            v["steps_defect"] = f"{t} tokens: a step without its gradients"
            continue
        v[f"STEP_{t}"] = held(ratios, BAR_STEP[t], lambda x: [[r] for r in x])
        sides.append(held(ratios, BAR_TIME, lambda x: [[r] for r in x]))
        share = [min(r["calls"].get("loop", 0), r["calls"].get("adm_byte_refused", 0)) / max(1, sum(n for k, n in r["calls"].items() if k[:4] != "adm_"))
                 for r in pooled]
        if t == max(TOKENS):
            v["LOOP"] = "HELD" if min(share) >= BAR_LOOP else "FALSIFIED"
        top = {arm: max(r["peak_requested"] for r in pooled if r["arm"] == arm) for arm in ("old", "new")}
        peaks.append(top["new"] <= top["old"] + BAR_PEAK)
        old, new = ({tuple(r["grads"]) for r in pooled if r["arm"] == arm} for arm in ("old", "new"))
        one = [r for r in recs if r["loop"] == "lm1"]
        warm = {f"{r['loop']}-{r['arm']}": r["peak_requested"] for r in doc["warm"] if r["tokens"] == t}
        v["steps"][t] = {"ratios": ratios, "peak_with_update": warm, "old_peak_over_ofp": warm["lm4-old"] / OFP_PEAK[t], "loop_share": [min(share), max(share)], "calls": pooled[0]["calls"], "peak": top,
                         "wall_s": {arm: statistics.median(r["wall_s"] for r in pooled if r["arm"] == arm) for arm in ("old", "new")},
                         "gradients": "the old body does not repeat itself" if len(old) != 1 else "the new body does not repeat itself" if len(new) != 1 else
                         "the same bits" if new == old else "other bits",
                         "one_micro_batch": {"wall_s": [r["wall_s"] for r in one], "peak": [r["peak_requested"] for r in one],
                                             "calls": one[0]["calls"] if one else None}}
    whole = len(peaks) == len(TOKENS)
    v["STEP_PEAK"] = "FALSIFIED" if not all(peaks) else "HELD" if whole else "UNTESTED"
    v["STEP_TIME"] = worst(sides + ["UNTESTED"] * (not whole))
    return v


def careful(read, doc):
    """A file that lacks a field, or holds the wrong kind of thing in one, reads nothing."""
    try:
        return read(doc)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return read(None) | {read.__name__[5:] + "_defect": f"unreadable: {type(e).__name__} {e}"}


def tests_that_changed_a_bit(path):
    """How many of the card's tests printed the words kernel/test_lora_delta_loop.py has for a tensor that ``old`` repeats and ``new`` changes. It
    prints them when it finds one, so a run that was killed still counts."""
    try:
        with open(path, errors="replace") as f:
            return len(re.findall(r"^BITS CHANGED: ", f.read(), re.M))
    except (OSError, TypeError):
        return 0


def reduce(a):
    docs = {}
    for name in ("calls", "tiny", "strict", "steps"):
        try:
            with open(os.path.join(a.out, name + ".json")) as f:
                docs[name] = json.load(f)
        except (OSError, ValueError):
            docs[name] = None
        if not isinstance(docs[name], dict) or docs[name].get("smoke") is not False:
            docs[name] = None
    v = careful(read_bits, docs["calls"]) | careful(read_calls, docs["calls"]) | read_strict(docs["strict"]) | careful(read_steps, docs["steps"])
    v["changed_in_tests"], v["tests_passed"] = tests_that_changed_a_bit(a.tests), a.tests_rc == 0
    if v["changed_in_tests"]:
        v["BITS"] = "FALSIFIED"                                              # wherever the change was found
    elif not v["tests_passed"]:
        v["BITS"] = worst([v["BITS"], "UNTESTED"])                           # the card's tests are half of what the bar reads
    v["tiny"] = read_strict(docs["tiny"])
    if v["tiny"]["GRADS"] == "FALSIFIED" or any(x["gradients"] == "other bits" for x in v["steps"].values()):
        v["GRADS"] = "FALSIFIED"                                             # as shipped: each body repeated itself in every block, and they differ
    bars = {k: x for k, x in v.items() if k.isupper()}
    v["may_merge"] = all(bars[k] == "HELD" for k in MERGE)
    dump(a.out, "verdict.json", v)
    print("OLN_VERDICT " + json.dumps(bars | {"may_merge": v["may_merge"]}), flush=True)
    return 40 if "FALSIFIED" in (bars["BITS"], bars["GRADS"]) else 41 if "UNTESTED" in bars.values() else 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("trial", "calls", "tiny", "strict", "step", "reduce"))
    p.add_argument("--out", required=True)
    for name in ("--model", "--data", "--data-sha", "--revision", "--e4b", "--tests"):
        p.add_argument(name)
    p.add_argument("--tests-rc", type=int, default=1, help="0 when every test of the card's passed and none was skipped")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    return {"trial": trial_stage, "calls": calls_stage, "tiny": strict_stage, "strict": strict_stage, "step": step_stage, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
