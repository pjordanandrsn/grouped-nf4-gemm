# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Which is nearer the exact gradient in a whole model, the per-expert loop or the bucketed delta (#609)? One GPU. The bar is in PREREG-exact.md.

    exact_box.py model  --out DIR --model M --data F --adapters bf16|fp32    one load; every row once with each arm of ``ARMS``
    exact_box.py reduce --out DIR                                            verdict.json; exit 41 when the files cannot be read

The arms differ only in the delta calls the byte limit refuses. No step is taken, so every arm of a row starts from the same weights.
``--smoke`` shrinks every size so the path runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import json
import math
import os
import statistics
import sys

import torch

import bka_box as K

ARMS = ("exact", "loop", "buckets", "jitter", "loop2")          # exact first: the others are measured against its gradients
LAYERS, TENSORS = 48, 4                                         # adapter tensors a layer: A and B of both projections
RATIO_BAR = 1.25                                                # N: the most the median ratio may be
FARTHER, FARTHER_BAR = 1.05, 12                                 # N: a row counts against the buckets past this ratio, and in how many rows it may
REPEAT, USABLE = 1e-3, 0.15                                     # not whole: the loop's two losses apart by more, or a loop farther from exact than this
DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}


class _Nudge(torch.autograd.Function):
    """Every value that is not 0 moved to a neighbour in its own dtype, by ``sign``; the gradient passes unchanged."""

    @staticmethod
    def forward(ctx, d, sign):
        whole = torch.int16 if d.dtype == torch.bfloat16 else torch.int32
        return torch.where(d == 0, d, (d.view(whole) + sign.to(whole)).view(d.dtype))

    @staticmethod
    def backward(ctx, g):
        return g, None


def loop_body(kernel):
    """The loop lane BEX compared the buckets with: plain autograd. Since #623 the shipped name is another body, so a later run of this kit takes
    the reference by its own name. A kernel before #623 has it under the shipped name only."""
    return getattr(kernel, "_lora_delta_loop_reference", kernel._lora_delta_grouped_loop)


def refused_call(arm, real, seen, layer=lambda: None):
    """What an arm runs in place of ``nf4_qlora._lora_delta_grouped_loop``. ``seen`` gets each call's layer, output width and group sizes. The
    buckets never come here."""
    signs = {}

    def exact(a_cat, A, B, sizes, ids, scaling):
        return real(a_cat.double(), A.double(), B.double(), sizes, ids, scaling).to(A.dtype)      # the same code in float64, rounded once

    def jitter(a_cat, A, B, sizes, ids, scaling):
        d = real(a_cat, A, B, sizes, ids, scaling)
        if d.shape not in signs:                                            # fixed, so a checkpoint's recompute moves each value as its forward did
            g = torch.Generator(device=d.device).manual_seed(K.SEED)
            signs[d.shape] = torch.randint(0, 2, d.shape, generator=g, device=d.device, dtype=torch.int8) * 2 - 1
        return _Nudge.apply(d, signs[d.shape])
    body = {"exact": exact, "jitter": jitter}.get(arm, real)

    def call(a_cat, A, B, sizes, ids, scaling=1.0):
        seen.append([layer(), B.shape[1], [int(n) for n in sizes]])
        return body(a_cat, A, B, sizes, ids, scaling)
    return call


def squares(params, ref):
    """Per layer and adapter tensor: the squared distance of the gradient to ``ref``, in float64."""
    return [[float(((p.grad.double() - r.to(p.device).double()) ** 2).sum()) for p, r in zip(ps, rs)] for ps, rs in zip(params, ref)]


def model_stage(a):
    import nf4_qlora
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    from experts4bit_qlora.lora import ExpertsLoRA
    from transformers import AutoTokenizer
    dev = "cuda" if K.CUDA else "cpu"
    torch.manual_seed(K.SEED)
    os.environ[K.FLAG] = "0"
    model, _ = load_moe_4bit_streaming(a.model, dev, torch.float32 if a.smoke else torch.bfloat16, r=K.R, alpha=K.ALPHA, offload=False,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    g = torch.Generator().manual_seed(K.SEED)
    for n, p in model.named_parameters():                                   # as in bka_box.py, so the weights are that run's
        if p.requires_grad:
            if "lora_B" in n:
                p.data = (torch.randn(p.shape, generator=g) * 1e-3).to(p.device, p.dtype)
            p.data = p.data.to(DTYPE[a.adapters])
            p.grad = torch.zeros_like(p)
    n_fast = enable_fast_train(model, dgrad=True)
    experts = [m for m in model.modules() if isinstance(m, ExpertsLoRA)]
    names = [[n for n, p in m.named_parameters() if p.requires_grad] for m in experts]
    params = [[p for p in m.parameters() if p.requires_grad] for m in experts]
    if n_fast <= 0 or n_fast != len(experts) or sum(map(len, params)) != sum(p.requires_grad for p in model.parameters()):
        raise SystemExit(f"EXACT REFUSED: {n_fast} modules patched of {len(experts)}, or a trainable tensor outside them")
    routes, now = {}, [None]

    def note(i):
        def hook(mod, args):
            now[0] = i
            routes.setdefault(i, args[1].sort(dim=1).values.to(torch.int16))              # the forward's; the recompute comes second
        return hook
    for i, m in enumerate(experts):
        m.register_forward_pre_hook(note(i))
    shapes = {"packed": (1, 64), "short": (4, 16)} if a.smoke else K.SHAPES
    rows = K.token_rows(AutoTokenizer.from_pretrained(a.model), a.data, K.ROWS, shapes["packed"][1])
    out = {"smoke": a.smoke, "adapters": a.adapters, "stored_in": sorted({str(p.dtype) for ps in params for p in ps}), "layers": n_fast,
           "tensors": names[0] if all(n == names[0] for n in names) else names, "trainable": sum(p.numel() for ps in params for p in ps),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if K.CUDA else "cpu", "presentations": []}
    shipped = nf4_qlora._lora_delta_grouped_loop
    real = loop_body(nf4_qlora)
    out["loop_body"] = real.__name__

    def present(shape, i, arm):
        seen, forward = [], []
        nf4_qlora._lora_delta_grouped_loop = refused_call(arm, real, seen, lambda: now[0])
        os.environ[K.FLAG] = "1" if arm == "buckets" else "0"
        routes.clear()
        for ps in params:
            for p in ps:
                p.grad.zero_()
        ids = rows[i].view(*shapes[shape]).to(dev)

        def step():
            loss = model(input_ids=ids, labels=ids).loss
            forward.extend(seen)                                            # the recompute's calls come after these
            loss.backward()
            return loss.detach()
        rec, loss = K.timed(step)
        return {"shape": shape, "row": i, "arm": arm, "loss": float(loss), "calls": rec["calls"], "replaced": len(seen), "refused": forward,
                "peak": rec["peak"]}

    def keep():
        return [[p.grad.to("cpu", copy=True) for p in ps] for ps in params], dict(routes)

    try:
        for shape in shapes:
            for i in range(len(rows)):
                ref = {}
                for arm in ARMS:
                    rec = present(shape, i, arm)
                    if arm == "exact":
                        rec["norm2"] = squares(params, [[torch.zeros(()) for _ in ps] for ps in params])
                    for name, (grads, route) in ref.items():
                        rec["to_" + name] = squares(params, grads)
                        rec["routed_unlike_" + name] = [int((routes[j] != route[j]).any(1).sum()) for j in range(len(experts))]
                    if arm in ("exact", "loop"):
                        ref[arm] = keep()
                    out["presentations"].append(rec)
                    if arm != "exact":
                        far = distance(rec["to_exact"], out["presentations"][-1 - ARMS.index(arm)]["norm2"])
                        first = next((j for j, n in enumerate(rec["routed_unlike_exact"]) if n), None)
                        print("EXACT_ROW " + json.dumps({"shape": shape, "row": i, "arm": arm, "to_exact": round(far, 6), "routing_parts_at": first,
                                                         "replaced": rec["replaced"], "loss": rec["loss"]}), flush=True)
    finally:
        nf4_qlora._lora_delta_grouped_loop = shipped
        os.environ.pop(K.FLAG, None)
    K.dump(a.out, f"exact-{a.adapters}.json", out)
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def total(v, k=None):
    return sum(sum(layer) if k is None else layer[k] for layer in v)


def distance(square, norm2, k=None):
    """Over every adapter tensor, or the ``k``-th of each layer: the length of a difference over the length of exact's gradient."""
    return math.sqrt(total(square, k) / total(norm2, k))


def numbers(v, n):
    """One finite number, 0 or more, for each layer and adapter tensor."""
    return isinstance(v, list) and len(v) == n and all(isinstance(t, list) and len(t) == TENSORS and all(K.finite(x) and x >= 0 for x in t) for t in v)


def defects(d, adapters):
    """Why one file cannot be read; empty when it is whole."""
    pres, n = d["presentations"], d["layers"]
    if [(p["shape"], p["row"], p["arm"]) for p in pres] != [(s, i, arm) for s in K.SHAPES for i in range(K.ROWS) for arm in ARMS]:
        return ["the presentations are not the registered ones in the registered order"]
    bad = [] if (d["adapters"], d["stored_in"]) == (adapters, [str(DTYPE[adapters])]) else ["another adapter dtype"]
    if d["smoke"] is not False:
        bad.append("a smoke file")
    if n != LAYERS:
        bad.append(f"{n} layers, {LAYERS} registered")
    if len(set(d["tensors"])) != TENSORS:
        bad.append("the adapter tensors are not the same four in every layer")
    for p in pres:
        at, c, arm = f"{p['shape']} {p['row']} {p['arm']}", lambda k, p=p: p["calls"].get(k, 0), p["arm"]
        refused, loop = c("adm_byte_refused"), c("loop")
        if not K.finite(p["loss"]) or not (numbers(p["norm2"], n) and total(p["norm2"]) > 0 if arm == "exact" else numbers(p["to_exact"], n)):
            bad.append(f"{at}: a number that is missing or not finite")
        elif arm not in ("exact", "loop") and not numbers(p["to_loop"], n):
            bad.append(f"{at}: a distance to the loop that is missing or not finite")
        elif refused == 0 or (loop, p["replaced"], c("adm_admitted")) != ((0, 0, refused) if arm == "buckets" else (refused, refused, 0)):
            bad.append(f"{at}: took another path")
        elif arm in ("loop", "loop2") and total(p["to_exact"]) == 0:
            bad.append(f"{at}: the same gradients as exact, so exact did not run")
    if len({K.delta_calls(p) for p in pres}) != 1:
        bad.append("presentations made different numbers of delta calls")
    if bad:
        return bad
    rows = [dict(zip(ARMS, pres[k:k + len(ARMS)])) for k in range(0, len(pres), len(ARMS))]
    if all(r["exact"]["loss"] == r["loop"]["loss"] for r in rows):
        bad.append("exact and the loop have the same loss on every row, so exact did not run")
    if any(abs(r["loop2"]["loss"] - r["loop"]["loss"]) > REPEAT * abs(r["loop"]["loss"]) for r in rows):
        bad.append("the loop did not repeat its own loss")
    if statistics.median(distance(r["loop"]["to_exact"], r["exact"]["norm2"]) for r in rows) > USABLE:
        bad.append("the loop is too far from exact for exact to be a reference")
    return bad


def read(pres, tensors):
    """One adapter dtype, whole: per row, each arm's distance from exact, and the buckets' over the loop's. By tensor too, which has no bar."""
    rows = []
    for k in range(0, len(pres), len(ARMS)):
        p = dict(zip(ARMS, pres[k:k + len(ARMS)]))
        norm2 = p["exact"]["norm2"]
        far = {arm: distance(p[arm]["to_exact"], norm2) for arm in ARMS[1:]}
        rows.append({"shape": p["exact"]["shape"], "row": p["exact"]["row"], "to_exact": far,
                     "ratio": far["buckets"] / ((far["loop"] + far["loop2"]) / 2),
                     "to_loop": {arm: distance(p[arm]["to_loop"], norm2) for arm in ARMS[2:]},
                     "to_exact_by_tensor": {t: {arm: distance(p[arm]["to_exact"], norm2, j) if total(norm2, j) else None for arm in ARMS[1:]}
                                            for j, t in enumerate(tensors)},
                     "loop_repeats_its_loss": p["loop"]["loss"] == p["loop2"]["loss"],
                     "routing_parts_at": {arm: next((j for j, n in enumerate(p[arm]["routed_unlike_exact"]) if n), None) for arm in ARMS[1:]}})
    ratios = [r["ratio"] for r in rows]
    med = statistics.median(ratios)
    farther = sum(r > FARTHER for r in ratios)
    return {"median_ratio": med, "farther_in": farther, "above_1_in": sum(r > 1 for r in ratios), "of": len(rows), "held": med <= RATIO_BAR and farther <= FARTHER_BAR,
            "median_to_exact": {arm: statistics.median(r["to_exact"][arm] for r in rows) for arm in ARMS[1:]},
            "median_to_loop": {arm: statistics.median(r["to_loop"][arm] for r in rows) for arm in ARMS[2:]}, "rows": rows}


def reduce(a):
    v = {"N": "UNTESTED", "defects": [], "read": {}}
    for ad in ("bf16", "fp32"):
        try:
            with open(os.path.join(a.out, f"exact-{ad}.json")) as f:
                d = json.load(f)
            bad = defects(d, ad)
            if not bad:
                v["read"][ad] = read(d["presentations"], d["tensors"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as e:
            bad = [f"unreadable: {type(e).__name__}"]
        v["defects"] += [f"{ad}: {b}" for b in bad]
    if not v["defects"]:
        v["N"] = "HELD" if all(r["held"] for r in v["read"].values()) else "FALSIFIED"
    K.dump(a.out, "verdict.json", v)
    print("EXACT_VERDICT " + json.dumps({**v, "read": {ad: {k: x for k, x in r.items() if k != "rows"} for ad, r in v["read"].items()}}, indent=1), flush=True)
    return 41 if v["defects"] else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("model", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--adapters", choices=("bf16", "fp32"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return {"model": model_stage, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
