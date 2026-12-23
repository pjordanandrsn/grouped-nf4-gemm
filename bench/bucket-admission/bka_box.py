# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Bucket-aware admission (#609) on one GPU: is a skewed LoRA delta faster as buckets than on the per-expert loop, and does it cost
memory? The bars are in PREREG-bka.md. Three stages, each writing one JSON file:

    bka_box.py replay --out DIR                                    single calls, no model; exit 40 at the stop rule
    bka_box.py model  --out DIR --model M --data F --adapters bf16|fp32    one load, each micro-batch with the flag off and on
    bka_box.py reduce --out DIR                                    verdict.json

``--smoke`` shrinks every size so the whole path runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

FLAG = "NF4_QLORA_BUCKET_ADMISSION"
ORDERS = (("off", "on", "on", "off"), ("on", "off", "off", "on"))          # ABBA, then BAAB, so drift inside a row cancels
SHAPES = {"packed": (1, 4096), "short": (32, 128)}                         # both 4,096 tokens: 32,768 routed rows a call at top-8
E, TOPK, R, ALPHA, SEED = 128, 8, 16, 16, 3407
ROWS, ROUNDS, COS_ROWS = 8, 2, 2
STOP_MS = 10.0                       # replay: stop when a counted call saves less than this with either adapter dtype
TIME_BAR, SELF_LO, SELF_HI, MIN_ADMITTED, COS_BAR, PEAK_BAR = 0.985, 0.99, 1.01, 10, 0.999, 32 * 2 ** 20
CUDA = torch.cuda.is_available()


def sync():
    if CUDA:
        torch.cuda.synchronize()


def peak_reset():
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated() if CUDA else 0


def peak():
    return torch.cuda.max_memory_allocated() if CUDA else 0


def counters():
    import nf4_qlora as q
    return {**q.LORA_PATH_STATS, **{"adm_" + k: v for k, v in q.BUCKET_ADMISSION_STATS.items()}}


def timed(fn):
    """``fn`` once: synchronized wall, peak bytes above the start, and the delta-path counters' change."""
    c0 = counters()
    base = peak_reset()
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    wall = (time.perf_counter() - t0) * 1e3
    return {"ms": wall, "peak": peak(), "peak_over_start": peak() - base, "calls": {k: v - c0[k] for k, v in counters().items() if v != c0[k]}}, out


# ---------------------------------------------------------------------------------------------------------------- replay --

def skewed(hot, total, experts, cap):
    """Rows per expert: one expert with ``hot`` rows, the rest shared as 1/rank among the others, every expert present."""
    w = [1.0 / (i + 1) ** 0.7 for i in range(experts - 1)]
    left = total - hot - (experts - 1)
    out = [1 + min(cap - 1, int(left * x / sum(w))) for x in w]
    out[0] += total - hot - sum(out)
    out.insert(experts // 3, hot)
    assert sum(out) == total and min(out) > 0
    return out


def delta_unit(fn, a, A, B, gout):
    """What one projection does in a checkpointed step: the forward, its recompute, and the backward. Two counted calls."""
    with torch.no_grad():
        fn(a, A, B)
    a, A, B = (t.detach().requires_grad_(True) for t in (a, A, B))
    fn(a, A, B).backward(gout)
    return a.grad, A.grad, B.grad


def saves_too_little(saved_ms):
    """The stop rule: T needs both adapter dtypes, so one that saves under ``STOP_MS`` a counted call ends the run."""
    return not all(v >= STOP_MS for v in saved_ms.values())


def replay(a):
    from nf4_qlora import lora_delta_grouped
    dev = "cuda" if CUDA else "cpu"
    div = 32 if a.smoke else 1
    reps = 2 if a.smoke else 15
    total, g = 4096 * TOPK // div, torch.Generator(device=dev).manual_seed(SEED)
    out = {"smoke": a.smoke, "cells": [], "per_row": None}

    def tensors(rows, n_exp, r, K, N, act, ad):
        def t(*s, dtype):
            return (torch.randn(*s, generator=g, device=dev) * 0.05).to(dtype)
        return t(rows, K, dtype=act), t(n_exp, r, K, dtype=ad), t(n_exp, N, r, dtype=ad), t(rows, N, dtype=ad)

    def compare(arms, inputs):
        got = {k: [] for k in arms}
        for i in range(reps + 1):
            for k in (ORDERS[i % 2] if "off" in arms else tuple(arms)[:: 1 if i % 2 else -1]):
                rec, _ = timed(lambda k=k: arms[k](*inputs))
                if i:                                                       # the first round compiles and fills the allocator
                    got[k].append(rec)
        return {k: {"ms": statistics.median(x["ms"] for x in v), "peak_over_start": max(x["peak_over_start"] for x in v), "calls": v[0]["calls"]}
                for k, v in got.items()}

    for ad in ("bf16", "fp32"):
        for proj, K, N in (("gate_up", 2048, 1536), ("down", 768, 2048)):
            for hot in (3072, 3600, 4000):
                sizes = skewed(hot // div, total, E, 4096 // div)
                inputs = tensors(total, E, R, K // (8 if a.smoke else 1), N // (8 if a.smoke else 1), torch.bfloat16,
                                 torch.bfloat16 if ad == "bf16" else torch.float32)
                if a.smoke:
                    os.environ["NF4_QLORA_PAD_BYTES_LIMIT"] = str(E * (hot // div - 1) * (K + N) // 8 * 2)
                    os.environ["NF4_QLORA_PAD_BUCKETS_MIN_ROWS"] = "1"

                def arm(flag, sizes=sizes):
                    def run(x, A, B, gout):
                        os.environ[FLAG] = flag
                        return delta_unit(lambda *t: lora_delta_grouped(*t, sizes, list(range(E)), ALPHA / R), x, A, B, gout)
                    return run
                rec = compare({"off": arm("0"), "on": arm("1")}, inputs)
                rec.update(adapters=ad, proj=proj, hot=hot, saved_ms_per_call=(rec["off"]["ms"] - rec["on"]["ms"]) / 2)
                out["cells"].append(rec)
                print("BKA_REPLAY " + json.dumps(rec), flush=True)
    os.environ.pop(FLAG, None)

    # #598, reported only: ExpertsMxfp4LoRA's per-row gather against the same delta as buckets, at GPT-OSS-20B's widths
    n_exp, rows, K, N = 32, 8192 // div, 2880 // (8 if a.smoke else 1), 5760 // (8 if a.smoke else 1)
    sizes = skewed(rows // 6, rows, n_exp, rows)
    owner = torch.repeat_interleave(torch.arange(n_exp, device=dev), torch.tensor(sizes, device=dev))
    inputs = tensors(rows, n_exp, R, K, N, torch.bfloat16, torch.float32)
    os.environ["NF4_QLORA_PAD_BUCKETS"] = "1"

    def gather(x, A, B):                                                    # ExpertsMxfp4LoRA._lora_rows at a scale of 1, which #612 removed
        return torch.einsum("tr,tnr->tn", torch.einsum("tk,trk->tr", x.to(A.dtype), A[owner]), B[owner]).to(x.dtype)
    out["per_row"] = compare({
        "gather": lambda x, A, B, go: delta_unit(gather, x, A, B, go.to(x.dtype)),
        "buckets": lambda x, A, B, go: delta_unit(lambda *t: lora_delta_grouped(*t, sizes, list(range(n_exp)), 1.0), x, A, B, go)}, inputs)
    os.environ.pop("NF4_QLORA_PAD_BUCKETS")
    print("BKA_PER_ROW " + json.dumps(out["per_row"]), flush=True)

    out["saved_ms"] = {ad: statistics.median(c["saved_ms_per_call"] for c in out["cells"] if c["adapters"] == ad) for ad in ("bf16", "fp32")}
    out["routed_as_meant"] = all(c["off"]["calls"].get("loop") == 2 and c["on"]["calls"].get("adm_admitted") == 2 for c in out["cells"])
    out["stop"] = not a.smoke and saves_too_little(out["saved_ms"])
    dump(a.out, "replay.json", out)
    if not out["routed_as_meant"]:
        raise SystemExit("BKA REFUSED: a replayed call did not take the path it was meant to; nothing is read from it")
    print("BKA_REPLAY_DONE " + json.dumps({k: out[k] for k in ("saved_ms", "routed_as_meant", "stop")}), flush=True)
    return 40 if out["stop"] else 0


# ----------------------------------------------------------------------------------------------------------------- model --

def token_rows(tok, path, n, width):
    """The staged examples as one token stream, end-of-text between them, cut into ``n`` rows of ``width``."""
    ids = []
    with open(path) as f:
        for ex in json.load(f):
            ids += tok(ex["text"])["input_ids"] + [tok.eos_token_id]
            if len(ids) >= n * width:
                break
    if len(ids) < n * width:
        raise SystemExit(f"BKA REFUSED: {len(ids)} tokens < {n * width}")
    return torch.tensor(ids[:n * width]).view(n, width)


def grads_cos(params, ref):
    dot = na = nb = 0.0
    for p, r in zip(params, ref):
        g, r = p.grad.double(), r.to(p.device).double()
        dot, na, nb = dot + float((g * r).sum()), na + float((g * g).sum()), nb + float((r * r).sum())
    return dot / (na * nb) ** 0.5


def model_stage(a):
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    from transformers import AutoTokenizer
    dev = "cuda" if CUDA else "cpu"
    torch.manual_seed(SEED)
    os.environ[FLAG] = "0"
    model, _ = load_moe_4bit_streaming(a.model, dev, torch.float32 if a.smoke else torch.bfloat16, r=R, alpha=ALPHA, offload=False,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = []
    g = torch.Generator().manual_seed(SEED)
    for n, p in model.named_parameters():
        if p.requires_grad:
            if "lora_B" in n:                                               # zero at init, which would zero every lora_A gradient
                p.data = (torch.randn(p.shape, generator=g) * 1e-3).to(p.device, p.dtype)
            if a.adapters == "fp32":
                p.data = p.data.float()
            params.append(p)
            p.grad = torch.zeros_like(p)                                    # live from the start, as in an accumulating step
    n_fast = enable_fast_train(model, dgrad=True)
    if n_fast <= 0 or not params:
        raise SystemExit(f"BKA REFUSED: enable_fast_train patched {n_fast} modules, {len(params)} trainable tensors")
    shapes = {"packed": (1, 64), "short": (4, 16)} if a.smoke else SHAPES
    rows = token_rows(AutoTokenizer.from_pretrained(a.model), a.data, ROWS, shapes["packed"][1])
    out = {"smoke": a.smoke, "adapters": a.adapters, "n_fast": n_fast, "trainable": sum(p.numel() for p in params),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "presentations": []}

    def step(ids):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach()

    def present(shape, i, arm):
        os.environ[FLAG] = "1" if arm == "on" else "0"
        for p in params:
            p.grad.zero_()
        rec, loss = timed(lambda: step(rows[i].view(*shapes[shape]).to(dev)))
        return rec | {"shape": shape, "row": i, "arm": arm, "loss": float(loss)}

    admits = {shape: [] for shape in shapes}
    for shape in shapes:                                                    # uncounted: every row once with each arm, so nothing compiles,
        for i in range(len(rows)):                                          # allocates or fills a memo for the first time inside a reading
            present(shape, i, "off")
            if present(shape, i, "on")["calls"].get("adm_admitted", 0):
                admits[shape].append(i)
    out["cos_rows"] = {shape: got[:COS_ROWS] for shape, got in admits.items()}   # the first rows on which the arms differ at all
    for rnd in range(ROUNDS):
        for i in range(len(rows)):
            for shape in shapes:
                ref = None
                for pos, arm in enumerate(ORDERS[(rnd + i) % 2]):
                    rec = present(shape, i, arm) | {"round": rnd, "pos": pos}
                    if rnd == 0 and i in out["cos_rows"][shape]:            # against the row's first presentation; outside the timing
                        if ref is None:
                            ref = [p.grad.to("cpu", copy=True) for p in params]
                        else:
                            rec["cos"] = grads_cos(params, ref)
                    out["presentations"].append(rec)
                got = out["presentations"][-4:]
                print("BKA_ROW " + json.dumps({"round": rnd, "row": i, "shape": shape, "ms": {f"{p['arm']}{p['pos']}": round(p["ms"], 1) for p in got},
                                               "loop_off": max(p["calls"].get("loop", 0) for p in got),
                                               "admitted_on": max(p["calls"].get("adm_admitted", 0) for p in got)}), flush=True)
    os.environ.pop(FLAG, None)
    dump(a.out, f"model-{a.adapters}.json", out)
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def defects(pres):
    """Why one cell cannot be read, as a list; empty when it is whole. A cell is ``ROWS`` rows x ``ROUNDS`` rounds x 4 presentations."""
    calls = lambda p, k: p["calls"].get(k, 0)                                                       # noqa: E731
    bad = []
    want = {(i, rnd, pos): arm for rnd in range(ROUNDS) for i in range(ROWS) for pos, arm in enumerate(ORDERS[(rnd + i) % 2])}
    if len(pres) != len(want) or {(p["row"], p["round"], p["pos"]): p["arm"] for p in pres} != want:
        return [f"{len(pres)} presentations, or not the registered rows, rounds and order; {len(want)} registered"]
    if not all(finite(p["ms"]) and p["ms"] > 0 and finite(p["loss"]) and finite(p["peak"]) and p["peak"] > 0 for p in pres):
        bad.append("a time, loss or peak is not finite, or a time or peak is not above 0")
    if any(calls(p, "loop") != calls(p, "adm_byte_refused") or calls(p, "adm_admitted") for p in pres if p["arm"] == "off"):
        bad.append("an off presentation's loop calls are not its refused calls")
    if any(calls(p, "loop") != calls(p, "adm_byte_refused") - calls(p, "adm_admitted") for p in pres if p["arm"] == "on"):
        bad.append("an on presentation's loop calls are not its refused calls less its admitted ones")
    if any(len({delta_calls(p) for p in pres if p["row"] == i}) != 1 for i in range(ROWS)):
        bad.append("one row's presentations made different numbers of delta calls")
    if not any(calls(p, "adm_admitted") for p in pres):
        bad.append("no call was admitted, so the arms are the same")
    return bad


def delta_calls(p):
    return sum(v for k, v in p["calls"].items() if not k.startswith("adm_"))


def cos_defects(pres):
    """Why a cell's gradients cannot be read: ``COS_ROWS`` rows, three finite cosines each, an admitted call in each."""
    rows = sorted({p["row"] for p in pres if "cos" in p})
    bad = [] if len(rows) == COS_ROWS else [f"cosines on {len(rows)} rows, {COS_ROWS} registered"]
    for i in rows:
        got = [p for p in pres if p["row"] == i and p["round"] == 0]
        if sum("cos" in p for p in got) != 3 or not all(finite(p["cos"]) for p in got if "cos" in p):
            bad.append(f"row {i}: not three finite cosines")
        if not all(p["calls"].get("adm_admitted") for p in got if p["arm"] == "on"):
            bad.append(f"row {i}: an on presentation admitted no call, so its cosine compares the loop with itself")
    return bad


def read_cell(pres):
    """One adapter dtype at one shape. Rows are paired: the same tokens, twice off and twice on, side by side."""
    bad = defects(pres)
    if bad:
        return {"defects": bad}
    off, on = [p for p in pres if p["arm"] == "off"], [p for p in pres if p["arm"] == "on"]
    t_off, t_on = sum(p["ms"] for p in off), sum(p["ms"] for p in on)
    admitted = sum(p["calls"].get("adm_admitted", 0) for p in on)
    cos_bad = cos_defects(pres)
    blocks = [sorted((p for p in pres if (p["row"], p["round"]) == k), key=lambda p: p["pos"]) for k in sorted({(p["row"], p["round"]) for p in pres})]
    ms = [{arm: [p["ms"] for p in b if p["arm"] == arm] for arm in ("off", "on")} for b in blocks]
    return {"defects": [], "cos_defects": cos_bad, "on_over_off": t_on / t_off,
            # each row's earlier off presentation over its later one, summed over rows and rounds: 1 when nothing drifts
            "off_self_pair": sum(p["ms"] for p in off if p["pos"] < 2) / sum(p["ms"] for p in off if p["pos"] >= 2),
            # reported, no bar reads them: the same two as medians over the row-and-round blocks, which a few stalled steps cannot move
            "reported_medians": {"on_over_off": statistics.median(sum(m["on"]) / sum(m["off"]) for m in ms),
                                 "off_self_pair": statistics.median(m["off"][0] / m["off"][1] for m in ms)},
            "admitted": admitted, "saved_ms_per_admitted_call": (t_off - t_on) / admitted,
            "loop_share_of_calls": sum(p["calls"].get("loop", 0) for p in off) / sum(map(delta_calls, off)),
            "off_ms_median": statistics.median(p["ms"] for p in off),
            "peak_rise_by_row": [max(p["peak"] for p in on if p["row"] == i) - max(p["peak"] for p in off if p["row"] == i) for i in range(ROWS)],
            "peak_off": max(p["peak"] for p in off), "peak_on": max(p["peak"] for p in on),
            "cos_min": None if cos_bad else min(p["cos"] for p in pres if "cos" in p),
            "loss_max_diff": max(abs(x["loss"] - y["loss"]) for x in off for y in on if x["row"] == y["row"])}


def verdict(cells):
    """``cells``: {(adapters, shape): read_cell}. Time is read on the packed rows; peak and gradients on every cell. One cell that is
    missing or not whole leaves every bar UNTESTED."""
    v = {"T": "UNTESTED", "M": "UNTESTED", "G": "UNTESTED"}
    if set(cells) == {(ad, s) for ad in ("bf16", "fp32") for s in SHAPES} and not any(c["defects"] for c in cells.values()):
        packed = [c for (_, s), c in cells.items() if s == "packed"]
        if all(SELF_LO <= c["off_self_pair"] <= SELF_HI and c["admitted"] >= MIN_ADMITTED for c in packed):
            v["T"] = "HELD" if all(c["on_over_off"] <= TIME_BAR for c in packed) else "FALSIFIED"
        v["M"] = "HELD" if all(max(c["peak_rise_by_row"]) <= PEAK_BAR for c in cells.values()) else "FALSIFIED"
        if not any(c["cos_defects"] for c in cells.values()):
            v["G"] = "HELD" if all(c["cos_min"] >= COS_BAR for c in cells.values()) else "FALSIFIED"
    v["default_on_licensed"] = all(v[k] == "HELD" for k in "TMG")
    return v


def reduce(a):
    cells, why = {}, []
    for ad in ("bf16", "fp32"):
        p = os.path.join(a.out, f"model-{ad}.json")
        if not os.path.exists(p):
            why.append(f"no model-{ad}.json")
            continue
        with open(p) as f:
            d = json.load(f)
        if d["smoke"]:
            why.append(f"model-{ad}.json is a smoke file")
        for s in SHAPES:
            cells[ad, s] = read_cell([x for x in d["presentations"] if x["shape"] == s])
    v = {"void": why, "cells": {f"{a_}/{s}": c for (a_, s), c in cells.items()}}
    v.update(verdict({} if why else cells))
    dump(a.out, "verdict.json", v)
    print("BKA_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 0


def dump(out, name, obj):
    with open(os.path.join(out, name), "w") as f:
        json.dump(obj, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("replay", "model", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--adapters", choices=("bf16", "fp32"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return {"replay": replay, "model": model_stage, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
