# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FTH: is a training step faster on an RTX 5090 when no forward tile is taller than 64 rows (``GNF4_PREFILL_TILE_MAX=64``), and at which
lengths? Lane GRT's made-up stack of layers (``../device-routes/layer_ab.py``) with lane DTH's setup and other arms. The bars are in PREREG-fth.md.

    fwd_ab.py gate   --out DIR                       gate.json: does a tile height change a bit of the forward's output?
    fwd_ab.py run    --out DIR --tokens N            layers-<N>.json, one of the four registered lengths, on a GPU
    fwd_ab.py run    --out DIR --tokens 200 --smoke  small, on a CPU through Triton's interpreter: wiring only (``gate`` takes it too)
    fwd_ab.py reduce --out DIR                       verdict.json

Arms, each a whole step with one read of the counts a layer (experts4bit-qlora's E4B_ROUTE_PLAN_REUSE=1) and the adapter delta as shipped:
    reuse   today's code: at these lengths every forward call takes tiles of 128 rows, every input gradient tiles of 32
    cap     ``reuse`` with the forward capped at 64 rows. ``cap`` over ``reuse`` is the only comparison with a bar
    dgrad   ``reuse`` with lane DTH's rule: input gradient in tiles of 64 rows. Reported only
    both    both. Reported only
"""
import argparse
import itertools
import json
import os
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "dgrad-tiles"))
import tiles_ab as T                                                                # noqa: E402  lane DTH's kit

G = T.G                                                                             # lane GRT's
ARMS, CAPPED, RULE = ("reuse", "cap", "dgrad", "both"), ("cap", "both"), ("dgrad", "both")
LAYERS, DTYPES, DRAWS, BLOCKS, SMOKE = G.LAYERS, G.DTYPES, 6, 24, (1, 1)            # SMOKE: draws and blocks
LENGTHS, DECIDES = (1536, 2048, 4096, 8192), 4096
BARS = {1536: 1.0, 2048: 1.0, 4096: 0.98, 8192: 1.0}                                # ``cap`` over ``reuse``
PEAK_BAR = 32 * 2 ** 20
DELTA_PATH = {1536: "padded", 2048: "padded_bucketed", 4096: "padded_bucketed", 8192: "padded_bucketed"}       # of every delta call there
#: Bytes, for every arm. At 8,192 tokens 40 % of this routing's delta calls pass the shipped limit of 2 GiB and would take the per-expert loop: the
#: step would then mix two deltas. With 4 GiB every call there stays in buckets. The largest call of the shorter lengths is 1.6 GiB.
PAD_LIMIT = 4 * 2 ** 30
DELTA_CALLS, FORWARD_CALLS, DGRAD_CALLS = 4 * LAYERS, 4 * LAYERS, 2 * LAYERS
PAIRED = ("reuse", "again", "cap", "dgrad", "both")                                 # ``again``: ``reuse`` once more on the routing it has just seen
#: The gate: the shipped height, the one whose output must equal its bit for bit, and one only timed and compared. Two shorter lengths, where the
#: shipped rule already takes 64 rows, are timed as well: they decide nothing.
HEIGHTS, GATED, LOOKED = (128, 64, 32), 64, (1024, 512)
GATE_DRAWS, GATE_REPS = 3, 5


def order_of(block):
    """The arms of one block and then the same backwards. Over four blocks every arm takes every place once and follows every other arm once."""
    p = tuple(ARMS[(block + i) % 4] for i in (0, 1, 3, 2))
    return p + p[::-1]


# ------------------------------------------------------------------------------------------------------------------ gate --

def gate(a):
    """The forward kernel alone, on three routings a length: each height's output against the shipped one's, and its time.
    0 when 64 rows changed no bit, 40 when they did, 41 when there is no sound reference (not finite, all zero, or another one the second time) or
    another height was launched."""
    s, out = T.Setup(a), {"smoke": a.smoke, "lengths": {}}
    torch, ng = s.torch, s.kernels
    s.gr.manual_seed(605)
    whole = True
    for tokens in ((24,) if a.smoke else LENGTHS + LOOKED):
        rows = {(p, h): {"projection": p, "height": h, "equal": True, "tiles": 0, "ms": []} for p in ("gate_up", "down") for h in HEIGHTS}
        for ids in s.routing(tokens)[:GATE_DRAWS]:
            n = torch.bincount(ids, minlength=s.E).tolist()
            sizes, eids = [c for c in n if c], [e for e, c in enumerate(n) if c]
            for p, W in (("gate_up", s.gate_up), ("down", s.down)):
                x = torch.randn(len(ids), 2 * W[0].shape[2], generator=s.g).to(s.dev, torch.bfloat16)

                def fwd(h):
                    return ng.gemm_4bit_grouped(x, *W, sizes, eids, block_m=h)
                ref = fwd(HEIGHTS[0])
                whole &= bool(ref.isfinite().all()) and bool(ref.any())
                for h in HEIGHTS:
                    before = ng.PREFILL_BM_STATS.get(h, 0)
                    torch.full_like(ref, float("nan"))                      # freed at once: a row the kernel leaves out is then NaN, not an old answer
                    rows[p, h]["equal"] &= bool(torch.equal(fwd(h), ref))
                    whole &= ng.PREFILL_BM_STATS.get(h, 0) == before + 1       # the kernel may lower a tile that does not fit the card
                    rows[p, h]["tiles"] += sum(-(-c // h) for c in sizes)
                for _ in range(1 if a.smoke else GATE_REPS):
                    for h in HEIGHTS:
                        fwd(h)                                              # builds the tile table, which the timed call finds again
                        s.sync()
                        t0 = time.perf_counter()
                        fwd(h)
                        s.sync()
                        rows[p, h]["ms"].append((time.perf_counter() - t0) * 1e3)
        whole &= all(r["equal"] for (_, h), r in rows.items() if h == HEIGHTS[0])
        out["lengths"][tokens] = [r | {"ms": sum(r["ms"]) / len(r["ms"]), "tiles": r["tiles"] / GATE_DRAWS} for r in rows.values()]
    out["whole"] = whole
    G.dump(a.out, "gate.json", out)
    print("FTH_GATE " + json.dumps(out), flush=True)
    if not whole:
        return 41
    return 0 if all(r["equal"] for x in out["lengths"].values() for r in x if r["height"] == GATED) else 40


# ------------------------------------------------------------------------------------------------------------------- run --

def run(a):
    os.environ["NF4_QLORA_PAD_BYTES_LIMIT"] = str(PAD_LIMIT)
    if a.smoke:                                                             # with a group over 64 rows, the rule then takes 128. 200 tokens have one
        os.environ["GNF4_PREFILL_TILE_D"] = "1e6"
    s = T.Setup(a)
    import torch.utils.checkpoint as ckpt

    import nf4_qlora
    import nf4_route
    torch, ng, cuda, dev, E, TOPK = s.torch, s.kernels, s.cuda, s.dev, s.E, s.TOPK
    draws, blocks = SMOKE if a.smoke else (DRAWS, BLOCKS)

    def forget():
        """Empty what the kernels remember of earlier group sizes, as lanes GRT and DTH did: before a step and again before its backward."""
        for m in (ng._UPLOAD_MEMO, ng._TILE_MEMO, nf4_qlora._PLAN_MEMO):
            m.clear()
        for m in (ng._UPLOAD_FAST, ng._BLOCK_M_FAST, nf4_route._PLAN_FAST):
            m.entries.clear()
    x0 = (torch.randn(a.tokens, s.HID, generator=s.g) * 0.5).to(dev, torch.bfloat16)

    class Layer(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()

            def p(*shape):
                return torch.nn.Parameter((torch.randn(*shape, generator=s.g) * 0.02).to(dev, dtype))
            self.guA, self.guB, self.dnA, self.dnB = p(E, s.RANK, s.HID), p(E, 2 * s.INTER, s.RANK), p(E, s.RANK, s.INTER), p(E, s.HID, s.RANK)
            self.ids = self.kept = None
            self.reads = 0

        def plan(self):
            kept, self.kept = self.kept, None                               # the recompute takes what its forward left
            if kept is None:
                self.reads += 1
                order = torch.argsort(self.ids, stable=True)
                n = torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, self.ids, torch.ones_like(self.ids)).tolist()
                kept = self.kept = order, [c for c in n if c], [e for e, c in enumerate(n) if c]
            return kept

        def forward(self, x):
            order, sizes, eids = self.plan()
            y = nf4_qlora.fused_grouped_lora(x.index_select(0, order // TOPK), *s.gate_up, sizes, eids, self.guA, self.guB)
            gate_, up = y.chunk(2, dim=-1)
            out = nf4_qlora.fused_grouped_lora(torch.nn.functional.silu(gate_) * up, *s.down, sizes, eids, self.dnA, self.dnB)
            return x + torch.zeros_like(out).index_copy(0, order, out).view(len(x), TOPK, s.HID).sum(1) / TOPK       # token order again

    def step(net, routes, arm):
        os.environ["GNF4_PREFILL_TILE_MAX"] = "64" if arm in CAPPED else "128"
        os.environ["GNF4_DGRAD_TILE_RULE"] = "cost" if arm in RULE else "fixed"
        for layer, ids in zip(net, routes):
            layer.ids, layer.kept, layer.reads = ids, None, 0
        for p in net.parameters():
            p.grad = None
        forget()
        stats = {"delta": nf4_qlora.LORA_PATH_STATS, "forward": ng.PREFILL_BM_STATS, "backward": ng.DGRAD_BM_STATS}
        was = {k: dict(v) for k, v in stats.items()}
        s.sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        h = x0.clone().requires_grad_(True)
        for layer in net:                                                   # re-entrant, as experts4bit-qlora's own checkpoint is
            h = ckpt.checkpoint(layer, h, use_reentrant=True, preserve_rng_state=False)
        loss = h.float().pow(2).mean()
        forget()
        loss.backward()
        s.sync()
        return {"ms": (time.perf_counter() - t0) * 1e3, "peak": torch.cuda.max_memory_allocated() if cuda else 0,
                "loss": float(loss.detach()), "reads": sum(layer.reads for layer in net),
                **{k: {str(n): c - was[k].get(n, 0) for n, c in v.items() if c != was[k].get(n, 0)} for k, v in stats.items()}}

    out = {"smoke": a.smoke, "tokens": a.tokens, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
           "layers": LAYERS, "cells": {}}
    for i, name in enumerate(DTYPES):
        s.gr.manual_seed(607 + i)
        net = torch.nn.ModuleList(Layer({"bf16": torch.bfloat16, "fp32": torch.float32}[name]) for _ in range(LAYERS))
        cell = {"adapters": name, "tokens": a.tokens, "paired": [], "timed": []}
        first = s.routing(a.tokens)
        for arm in ARMS:                                                    # uncounted: compiles, and what a first step allocates for good
            step(net, first, arm)
        for d in range(draws):                                              # one routing under all arms: gradients, loss, peak, and what a new routing costs
            routes = s.routing(a.tokens)
            for arm in PAIRED:
                got = step(net, routes, "reuse" if arm == "again" else arm)
                if arm == "reuse":                                          # kept on the host, so that every arm starts from the same memory
                    ref = [p.grad.to("cpu", copy=True) for p in net.parameters()]
                cell["paired"].append(got | {"draw": d, "arm": arm, "diff": G.worst_diff([p.grad for p in net.parameters()], ref)})
        drawn = [(s.routing(a.tokens), s.drawn) for _ in range(blocks)]     # before the first block, so that the card does not idle between them
        for b, (routes, crc) in enumerate(drawn):
            for arm in order_of(b)[:4]:                                     # uncounted: this routing's shapes, and the clocks
                step(net, routes, arm)
            rows = [step(net, routes, arm) | {"block": b, "pos": pos, "arm": arm, "routing": crc} for pos, arm in enumerate(order_of(b))]
            cell["timed"] += rows
            print("FTH_BLOCK " + json.dumps({"tokens": a.tokens, "adapters": name, "block": b, "ms": {
                m: [round(p["ms"], 1) for p in rows if p["arm"] == m] for m in ARMS}}), flush=True)
        out["cells"][name] = cell
        G.dump(a.out, f"layers-{a.tokens}.json", out)
        del net
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def defects(cell, adapters, tokens):
    """Why one cell cannot be read, as a list; empty when it is whole. A wrong answer of an arm is not a defect: a bar reads it."""
    paired, timed, bad = cell["paired"], cell["timed"], []
    if cell["adapters"] != adapters or cell["tokens"] != tokens:
        return ["the cell is another adapter dtype's or another length's"]
    want = {(b, pos): arm for b in range(BLOCKS) for pos, arm in enumerate(order_of(b))}
    if len(timed) != len(want) or {(p["block"], p["pos"]): p["arm"] for p in timed} != want:
        return [f"{len(timed)} timed steps, or not the registered blocks and order; {len(want)} registered"]
    if len(paired) != DRAWS * len(PAIRED) or {(p["draw"], p["arm"]) for p in paired} != {(d, arm) for d in range(DRAWS) for arm in PAIRED}:
        return [f"not {DRAWS * len(PAIRED)} paired steps, one per draw and arm"]
    every = paired + timed
    if not all(G.finite(p[k]) and p[k] > 0 for p in every for k in ("ms", "peak")):
        bad.append("a time or a peak is not a finite number above 0")
    if not all(G.number(p["loss"]) for p in every) or not all(G.number(p["diff"]) for p in paired):
        bad.append("a loss or a gradient difference is not a number")
    drawn = [{p["routing"] for p in timed if p["block"] == b} for b in range(BLOCKS)]
    if any(len(d) != 1 for d in drawn) or len(set().union(*drawn)) != BLOCKS:
        bad.append("not one routing a block, all different")
    for what, want in (("reads", lambda arm: LAYERS), ("delta", lambda arm: {DELTA_PATH[tokens]: DELTA_CALLS}),
                       ("forward", lambda arm: {"64" if arm in CAPPED else "128": FORWARD_CALLS}),
                       ("backward", lambda arm: {"64" if arm in RULE else "32": DGRAD_CALLS})):
        if any(p[what] != want(p["arm"]) for p in every):
            bad.append(f"{what}: a step did not do what its arm means")
    if not bad and any(not (G.finite(p["loss"]) and p["loss"] > 0) or p.get("diff", 0) != 0 for p in every if p["arm"] == "reuse"):
        bad.append("the reference's loss is not a finite number above 0, or its gradients differ from themselves")
    return bad


def read_cell(cell, adapters, tokens):
    """One adapter dtype at one length. Time is a median over the blocks, so a stalled step moves one block of 20 and not the reading."""
    bad = defects(cell, adapters, tokens)
    if bad:
        return {"defects": bad}
    ms = {arm: [[p["ms"] for p in sorted(cell["timed"], key=lambda p: p["pos"]) if p["block"] == b and p["arm"] == arm] for b in range(BLOCKS)]
          for arm in ARMS}
    paired = {(p["draw"], p["arm"]): p for p in cell["paired"]}

    def over(x, y):
        r = [sum(u) / sum(v) for u, v in zip(ms[x], ms[y])]
        return {"median": statistics.median(r), "quartiles": statistics.quantiles(r)[::2],
                "again": [statistics.median(u[i] / v[i] for u, v in zip(ms[x], ms[y])) for i in (0, 1)]
                + [statistics.median(r[:BLOCKS // 2]), statistics.median(r[BLOCKS // 2:])],     # first pass, second pass, first half, second half
                "peak_rise": max(paired[d, x]["peak"] - paired[d, y]["peak"] for d in range(DRAWS))}
    mid = {arm: statistics.median(itertools.chain(*v)) for arm, v in ms.items()}
    new = statistics.median(paired[d, "reuse"]["ms"] - paired[d, "again"]["ms"] for d in range(DRAWS))
    return {"defects": [],
            "wrong": sorted({p["arm"] for p in cell["paired"] if not G.same_answer(p, paired[p["draw"], "reuse"])}
                            | {p["arm"] for p in cell["timed"] if not G.finite(p["loss"])}),
            "cap": over("cap", "reuse"),
            "reported": {"dgrad": over("dgrad", "reuse"), "both": over("both", "reuse"),
                         "worst_diff": {arm: max((p["diff"] for p in cell["paired"] if p["arm"] == arm and G.finite(p["diff"])), default=None) for arm in PAIRED},
                         "self_pair": {arm: statistics.median(first / second for first, second in v) for arm, v in ms.items()},
                         "ms_median": mid, "new_routing_ms": new, "cap_with_a_new_routing": (mid["cap"] + new) / (mid["reuse"] + new)}}


def bar(cells, limit):
    """One length's outcome over both dtypes; one that clearly fails is enough to fail it. The ratio is read four more ways: from the first pass of the
    blocks, from the second, from the first half of them and from the second. All have to be on the same side of the bar, or it is UNTESTED."""
    if set(cells) != set(DTYPES) or any(c["defects"] for c in cells.values()):
        return "UNTESTED"
    cs = list(cells.values())
    if any("cap" in c["wrong"] for c in cs):
        return "FALSIFIED"
    sides = [{r <= limit for r in (c["cap"]["median"], *c["cap"]["again"])} for c in cs]
    if {False} in sides or any(c["cap"]["peak_rise"] > PEAK_BAR for c in cs):
        return "FALSIFIED"
    return "HELD" if all(s == {True} for s in sides) else "UNTESTED"


def held_range(outcomes):
    """The shortest and the longest length of the unbroken run of HELD lengths around ``DECIDES``; None when that one did not hold."""
    if outcomes[DECIDES] != "HELD":
        return None
    at = LENGTHS.index(DECIDES)
    down = list(itertools.takewhile(lambda n: outcomes[n] == "HELD", LENGTHS[at::-1]))
    return [down[-1], list(itertools.takewhile(lambda n: outcomes[n] == "HELD", LENGTHS[at:]))[-1]]


def read_gate(out):
    try:
        with open(os.path.join(out, "gate.json")) as f:
            d = json.load(f)
        seen = {(int(n), r["projection"], r["height"]): r["equal"] for n, x in d["lengths"].items() for r in x}
        if d["smoke"] is not False or d["whole"] is not True or set(seen) != set(itertools.product(LENGTHS + LOOKED, ("gate_up", "down"), HEIGHTS)):
            return "UNTESTED"
        equal = [e for (_, _, h), e in seen.items() if h == GATED]
        if not all(e in (True, False) for e in equal) or not all(e is True for (_, _, h), e in seen.items() if h == HEIGHTS[0]):
            return "UNTESTED"
        return "HELD" if all(equal) else "FALSIFIED"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "UNTESTED"


def load(out, tokens):
    """One length's cells, and why the file cannot be used."""
    try:
        with open(os.path.join(out, f"layers-{tokens}.json")) as f:
            d = json.load(f)
        if d["smoke"] or d["tokens"] != tokens or d["layers"] != LAYERS:
            return {}, [f"layers-{tokens}.json is a smoke file, or not the registered shape"]
        return {ad: read_cell(c, ad, tokens) for ad, c in d["cells"].items()}, []
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as e:
        return {}, [f"layers-{tokens}.json cannot be read: {type(e).__name__}: {e}"]


def reduce(a):
    """0 when every bar was read, or when the gate failed; 41 when something was left without an answer."""
    v = {"gate": read_gate(a.out), "cap": {}, "cap_tokens": None, "void": [], "cells": {}}
    for n in LENGTHS:
        v["cells"][n], why = load(a.out, n)
        v["void"] += why
        v["cap"][n] = bar(v["cells"][n], BARS[n]) if v["gate"] == "HELD" else "UNTESTED"
    v["cap_tokens"] = held_range(v["cap"])
    G.dump(a.out, "verdict.json", v)
    print("FTH_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 0 if v["gate"] == "FALSIFIED" or "UNTESTED" not in (v["gate"], *v["cap"].values()) else 41


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gate", "run", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "run" and not a.smoke and a.tokens not in LENGTHS:
        ap.error(f"--tokens must be one of {LENGTHS}")
    return {"gate": gate, "run": run, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
