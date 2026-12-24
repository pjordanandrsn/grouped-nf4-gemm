# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DTH: is a training step faster when the frozen input gradient's tile height follows the group sizes (``GNF4_DGRAD_TILE_RULE=cost``),
and from which length on? Lane GRT's made-up stack of layers (``../device-routes/layer_ab.py``) with other arms. The bars are in PREREG-dth.md.

    tiles_ab.py gate   --out DIR                       gate.json: does any tile height change a bit of the gradient?
    tiles_ab.py run    --out DIR --tokens N            layers-<N>.json, one of the four registered lengths, on a GPU
    tiles_ab.py run    --out DIR --tokens 24 --smoke   small, on a CPU through Triton's interpreter: wiring only (``gate`` takes it too)
    tiles_ab.py reduce --out DIR                       verdict.json

Arms, each a whole step with one read of the counts a layer:
    reuse        today's code with experts4bit-qlora's E4B_ROUTE_PLAN_REUSE=1: input gradient in tiles of 32 rows, delta in buckets
    reuse_dgrad  ``reuse`` with the rule: tiles of 32 or 64 rows, whichever cost less by the count of issued instructions
    reuse_tiles  ``reuse`` with the adapter delta in tiles of 64 rows, as the device-routes prototype has it, made from the host's sizes
    reuse_both   both
    device_read  the prototype itself plus a read it does not need: lane GRT's arm of that name
"""
import argparse
import itertools
import json
import os
import pathlib
import statistics
import sys
import time
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "device-routes"))
import layer_ab as G                                                                # noqa: E402  lane GRT's kit

ARMS = ("reuse", "reuse_dgrad", "reuse_tiles", "reuse_both", "device_read")
RULE, TILED = ("reuse_dgrad", "reuse_both"), ("reuse_tiles", "reuse_both", "device_read")
LAYERS, DTYPES, DRAWS, BLOCKS, SMOKE = G.LAYERS, G.DTYPES, 6, 20, (1, 1)            # SMOKE: draws and blocks
LENGTHS = (4096, 2048, 1024, 512)
BARS = {4096: 0.97, 2048: 1.01, 1024: 1.01, 512: 1.01}      # ``reuse_dgrad`` over ``reuse``
DELTA_BAR, SELF_LO, SELF_HI, PEAK_BAR = 0.97, 0.99, 1.01, 32 * 2 ** 20
DELTA_PATH = {4096: "padded_bucketed", 2048: "padded_bucketed", 1024: "padded", 512: "padded"}      # of every host-size delta call there
DELTA_CALLS, DGRAD_CALLS, DELTA_HEIGHT = 4 * LAYERS, 2 * LAYERS, 64
#: (BLOCK_M, BLOCK_N, BLOCK_K, warps): the default, those whose output must equal its bit for bit, and those only timed and compared
BASE, GATED = (32, 64, 64, 2), ((64, 64, 64, 2), (128, 64, 64, 2), (128, 64, 64, 8))
LOOKED = ((64, 64, 64, 4), (64, 128, 64, 4), (128, 128, 64, 4))
GATE_DRAWS, GATE_REPS = 3, 5
#: From this length on every timed step draws its own routing, as in training. Below it the padding of one routing against another's is the noise
#: (``noise.py``), so the ten steps of a block share one, after an uncounted step with each kind of delta: no timed step pays for a new shape.
OWN_ROUTING_FROM, WARM = 4096, ("reuse", "reuse_tiles")


def order_of(block):
    """The arms of one block and then the same backwards. Over the 20 blocks every arm takes every place four times and follows every
    other arm equally often."""
    p = tuple(ARMS[((block // 5 + 1) * i + block % 5) % 5] for i in range(5))
    return p + p[::-1]


class Setup:
    """What ``gate`` and ``run`` share: the shapes, the frozen weights and the routing."""

    def __init__(self, a):
        if a.smoke:
            os.environ["TRITON_INTERPRET"] = "1"
        import torch

        import nf4_grouped
        self.torch, self.kernels, self.cuda = torch, nf4_grouped, torch.cuda.is_available()
        if not self.cuda and not a.smoke:
            raise SystemExit("DTH REFUSED: needs CUDA (or --smoke)")
        if a.smoke:                             # the interpreter does not run the register-LUT loop (test_interp_contract.py)
            nf4_grouped.HAS_TL_GATHER, nf4_grouped._ALLOW_UNVERIFIED_V5 = False, True
        self.dev = torch.device("cuda" if self.cuda else "cpu")
        self.E, self.TOPK, self.HID, self.INTER, self.RANK = (6, 2, 64, 64, 4) if a.smoke else (128, 8, 2048, 768, 16)
        self.g, self.gr = torch.Generator().manual_seed(596), torch.Generator()
        self.gate_up, self.down = self.frozen(2 * self.INTER, self.HID), self.frozen(self.HID, self.INTER)

    def frozen(self, N, K):
        """Any bytes are valid NF4 codes, so every expert gets its own weights without packing any."""
        t = self.torch
        return (t.randint(0, 256, (self.E, N, K // 2), dtype=t.uint8, generator=self.g).to(self.dev),
                (0.02 + 0.06 * t.rand(self.E, N, K // 64, generator=self.g)).to(self.dev))

    def routing(self, tokens):
        ids = G.fresh_routing(self.torch, self.gr, self.E, tokens, self.TOPK)
        self.drawn = zlib.crc32(self.torch.stack(ids).numpy().tobytes())
        return [i.to(self.dev) for i in ids]

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------------------------ gate --

def gate(a):
    """The input-gradient kernel alone, at every length on three routings: each config's output against the default's, and its time.
    0 when no gated height changed a bit, 40 when one did, 41 when a reference is not finite or all zero."""
    s, out = Setup(a), {"smoke": a.smoke, "lengths": {}}
    torch, ng = s.torch, s.kernels
    s.gr.manual_seed(595)
    for tokens in ((24,) if a.smoke else LENGTHS):
        rows = {c: {"config": c, "equal": True, "ms": []} for c in (BASE, *GATED, *LOOKED)}
        finite = True
        for ids in s.routing(tokens)[:GATE_DRAWS]:
            n = torch.bincount(ids, minlength=s.E).tolist()
            sizes, eids = [c for c in n if c], [e for e, c in enumerate(n) if c]
            for W in (s.gate_up, s.down):
                g = torch.randn(len(ids), W[0].shape[1], generator=s.g).to(s.dev, torch.bfloat16)
                ref = ng.dgrad_4bit_grouped(g, *W, sizes, eids, config=BASE)
                finite &= bool(ref.isfinite().all()) and bool(ref.any())
                for c, r in rows.items():
                    r["equal"] &= bool(torch.equal(ng.dgrad_4bit_grouped(g, *W, sizes, eids, config=c), ref))
                for _ in range(1 if a.smoke else GATE_REPS):
                    for c, r in rows.items():
                        s.sync()
                        t0 = time.perf_counter()
                        ng.dgrad_4bit_grouped(g, *W, sizes, eids, config=c)
                        s.sync()
                        r["ms"].append((time.perf_counter() - t0) * 1e3)
        out["lengths"][tokens] = {"finite": finite, "configs": [r | {"ms": sum(r["ms"]) / len(r["ms"]), "calls": len(r["ms"])} for r in rows.values()]}
    G.dump(a.out, "gate.json", out)
    print("DTH_GATE " + json.dumps(out), flush=True)
    if not all(x["finite"] for x in out["lengths"].values()):
        return 41
    return 0 if all(r["equal"] for x in out["lengths"].values() for r in x["configs"] if tuple(r["config"]) in GATED) else 40


# ------------------------------------------------------------------------------------------------------------------- run --

def run(a):
    os.environ["GNF4_DEVICE_ROUTES"] = "1"
    s = Setup(a)
    import torch.utils.checkpoint as ckpt

    import nf4_qlora
    import nf4_route
    from nf4_device_routes import device_routes, fused_grouped_lora_device, lora_delta_device
    torch, ng, cuda, dev, E, TOPK = s.torch, s.kernels, s.cuda, s.dev, s.E, s.TOPK
    draws, blocks = SMOKE if a.smoke else (DRAWS, BLOCKS)

    def forget():
        """Empty what the kernels remember of earlier group sizes, as lane GRT did: before a step and again before its backward."""
        for m in (ng._UPLOAD_MEMO, ng._TILE_MEMO, nf4_qlora._PLAN_MEMO):
            m.clear()
        for m in (ng._UPLOAD_FAST, ng._BLOCK_M_FAST, nf4_route._PLAN_FAST):
            m.entries.clear()
    x0 = (torch.randn(a.tokens, s.HID, generator=s.g) * 0.5).to(dev, torch.bfloat16)

    class HostTiles:
        """What the prototype's delta reads of a ``DeviceRoutes``, from host sizes: exactly the tiles they need, none unused."""
        height = DELTA_HEIGHT

        def __init__(self, sizes, eids):
            h, off, row, at = self.height, 0, 0, []
            tiles = [-(-n // h) for n in sizes]
            self.n_tiles = sum(tiles)
            for n, t in zip(sizes, tiles):                                  # how far this expert's rows move when padded
                at.append(off * h - row)
                off, row = off + t, row + n
            n, t, e, at = (v.long() for v in ng.to_device_i32((sizes, tiles, eids, at), dev))
            self.expert_of_tile = torch.repeat_interleave(e, t, output_size=self.n_tiles)
            self.flat = torch.arange(row, device=dev) + torch.repeat_interleave(at, n, output_size=row)

    class Layer(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()

            def p(*shape):
                return torch.nn.Parameter((torch.randn(*shape, generator=s.g) * 0.02).to(dev, dtype))
            self.guA, self.guB, self.dnA, self.dnB = p(E, s.RANK, s.HID), p(E, 2 * s.INTER, s.RANK), p(E, s.RANK, s.INTER), p(E, s.HID, s.RANK)
            self.ids = self.kept = None
            self.reads = 0

        def counts(self):
            self.reads += 1
            return torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, self.ids, torch.ones_like(self.ids)).tolist()

        def plan(self, arm):
            kept, self.kept = self.kept, None                               # the recompute takes what its forward left
            if kept is not None:
                return kept
            if arm == "device_read":
                self.kept = device_routes(self.ids, E)
                self.counts()
            else:
                order, n = torch.argsort(self.ids, stable=True), self.counts()
                sizes, eids = [c for c in n if c], [e for e, c in enumerate(n) if c]
                self.kept = order, sizes, eids, HostTiles(sizes, eids) if arm in TILED else None
            return self.kept

        def forward(self, x, arm):
            plan = self.plan(arm)
            order = plan.order if arm == "device_read" else plan[0]

            def lin(z, W, A, B):
                if arm == "device_read":
                    return fused_grouped_lora_device(z, *W, plan, A, B)
                if arm in TILED:
                    y = nf4_qlora.fused_grouped_lora(z, *W, *plan[1:3])
                    return y + lora_delta_device(z, A, B, plan[3]).to(y.dtype)
                return nf4_qlora.fused_grouped_lora(z, *W, *plan[1:3], A, B)
            gate_, up = lin(x.index_select(0, order // TOPK), s.gate_up, self.guA, self.guB).chunk(2, dim=-1)
            out = lin(torch.nn.functional.silu(gate_) * up, s.down, self.dnA, self.dnB)
            return x + torch.zeros_like(out).index_copy(0, order, out).view(len(x), TOPK, s.HID).sum(1) / TOPK       # token order again

    def step(net, routes, arm):
        os.environ["GNF4_DGRAD_TILE_RULE"] = "cost" if arm in RULE else "fixed"
        for layer, ids in zip(net, routes):
            layer.ids, layer.kept, layer.reads = ids, None, 0
        for p in net.parameters():
            p.grad = None
        forget()
        c0, h0 = dict(nf4_qlora.LORA_PATH_STATS), dict(ng.DGRAD_BM_STATS)
        s.sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        h = x0.clone().requires_grad_(True)
        for layer in net:                                                   # re-entrant, as experts4bit-qlora's own checkpoint is
            h = ckpt.checkpoint(layer, h, arm, use_reentrant=True, preserve_rng_state=False)
        loss = h.float().pow(2).mean()
        forget()
        loss.backward()
        s.sync()
        return {"ms": (time.perf_counter() - t0) * 1e3, "peak": torch.cuda.max_memory_allocated() if cuda else 0,
                "loss": float(loss.detach()), "reads": sum(layer.reads for layer in net),
                "delta": {k: v - c0[k] for k, v in nf4_qlora.LORA_PATH_STATS.items() if v != c0[k]},
                "heights": {str(k): v - h0.get(k, 0) for k, v in ng.DGRAD_BM_STATS.items() if v != h0.get(k, 0)}}

    out = {"smoke": a.smoke, "tokens": a.tokens, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
           "layers": LAYERS, "kernel_file": ng.__file__, "cells": {}}
    for i, name in enumerate(DTYPES):
        s.gr.manual_seed(597 + i)
        net = torch.nn.ModuleList(Layer({"bf16": torch.bfloat16, "fp32": torch.float32}[name]) for _ in range(LAYERS))
        cell = {"adapters": name, "tokens": a.tokens, "paired": [], "timed": []}
        first = s.routing(a.tokens)
        for arm in ARMS:                                                    # uncounted: compiles, and what a first step allocates for good
            step(net, first, arm)
        for d in range(draws):                                              # one routing under all arms: gradients, loss and peak
            routes = s.routing(a.tokens)
            for arm in ARMS:                                                # the reference first
                got = step(net, routes, arm)
                if arm == "reuse":                                          # kept on the host, so that every arm starts from the same memory
                    ref = [p.grad.to("cpu", copy=True) for p in net.parameters()]
                cell["paired"].append(got | {"draw": d, "arm": arm, "diff": G.worst_diff([p.grad for p in net.parameters()], ref)})
        for b in range(blocks):
            one = s.routing(a.tokens) if a.tokens < OWN_ROUTING_FROM else None
            for arm in WARM if one else ():
                step(net, one, arm)
            rows = [step(net, one or s.routing(a.tokens), arm) | {"block": b, "pos": pos, "arm": arm, "routing": s.drawn} for pos, arm in enumerate(order_of(b))]
            cell["timed"] += rows
            print("DTH_BLOCK " + json.dumps({"tokens": a.tokens, "adapters": name, "block": b, "ms": {
                m: [round(p["ms"], 1) for p in rows if p["arm"] == m] for m in ARMS}}), flush=True)
        out["cells"][name] = cell
        G.dump(a.out, f"layers-{a.tokens}.json", out)
        del net
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def right_heights(arm, tokens, heights):
    """Did the input gradient run in the tiles the arm means? Only at 512 tokens may the rule still take tiles of 32."""
    if arm in RULE:
        return sum(heights.values()) == DGRAD_CALLS and set(heights) <= ({"32", "64"} if tokens == 512 else {"64"})
    return heights == {"64" if arm == "device_read" else "32": DGRAD_CALLS}


def defects(cell, adapters, tokens):
    """Why one cell cannot be read, as a list; empty when it is whole. A wrong answer of an arm is not a defect: a bar reads it."""
    paired, timed, bad = cell["paired"], cell["timed"], []
    if cell["adapters"] != adapters or cell["tokens"] != tokens:
        return ["the cell is another adapter dtype's or another length's"]
    want = {(b, pos): arm for b in range(BLOCKS) for pos, arm in enumerate(order_of(b))}
    if len(timed) != len(want) or {(p["block"], p["pos"]): p["arm"] for p in timed} != want:
        return [f"{len(timed)} timed steps, or not the registered blocks and order; {len(want)} registered"]
    if len(paired) != DRAWS * len(ARMS) or {(p["draw"], p["arm"]) for p in paired} != {(d, arm) for d in range(DRAWS) for arm in ARMS}:
        return [f"not {DRAWS * len(ARMS)} paired steps, one per draw and arm"]
    every = paired + timed
    if not all(G.finite(p[k]) and p[k] > 0 for p in every for k in ("ms", "peak")):
        bad.append("a time or a peak is not a finite number above 0")
    if not all(G.number(p["loss"]) for p in every) or not all(G.number(p["diff"]) for p in paired):
        bad.append("a loss or a gradient difference is not a number")
    drawn, each = [{p["routing"] for p in timed if p["block"] == b} for b in range(BLOCKS)], 1 if tokens < OWN_ROUTING_FROM else 2 * len(ARMS)
    if any(len(d) != each for d in drawn) or len(set().union(*drawn)) != each * BLOCKS:
        bad.append(f"not {each} routings a block, all different")
    if any(p["reads"] != LAYERS for p in every):
        bad.append("a step did not read the counts once a layer")
    if any(p["delta"] != ({} if p["arm"] in TILED else {DELTA_PATH[tokens]: DELTA_CALLS}) for p in every):
        bad.append(f"a bucketed arm's delta did not take the {DELTA_PATH[tokens]} path, or a tiled arm's took a host-size one")
    if not all(right_heights(p["arm"], tokens, p["heights"]) for p in every):
        bad.append("an input gradient did not run in the tiles its arm means")
    if not bad and (not all(G.finite(p["loss"]) and p["loss"] > 0 for p in every if p["arm"] == "reuse")
                    or any(p["diff"] != 0 for p in paired if p["arm"] == "reuse")):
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
        return {"median": statistics.median(r), "quartiles": statistics.quantiles(r)[::2], "peak_rise": max(
            paired[d, x]["peak"] - paired[d, y]["peak"] for d in range(DRAWS))}
    return {"defects": [],
            "wrong": sorted({p["arm"] for p in cell["paired"] if not G.same_answer(p, paired[p["draw"], "reuse"])}
                            | {p["arm"] for p in cell["timed"] if not G.finite(p["loss"])}),
            "self_pair": {arm: statistics.median(first / second for first, second in v) for arm, v in ms.items()},
            "rule": over("reuse_dgrad", "reuse"), "tiles_on_top": over("reuse_both", "reuse_dgrad"),
            "reported": {"tiles_alone": over("reuse_tiles", "reuse"), "both": over("reuse_both", "reuse"), "prototype": over("device_read", "reuse"),
                         "worst_diff": {arm: max((p["diff"] for p in cell["paired"] if p["arm"] == arm and G.finite(p["diff"])), default=None) for arm in ARMS},
                         "ms_median": {arm: statistics.median(itertools.chain(*v)) for arm, v in ms.items()},
                         "share_of_64_row_launches": sum(p["heights"].get("64", 0) for p in cell["timed"] if p["arm"] == "reuse_dgrad")
                         / (2 * BLOCKS * DGRAD_CALLS)}}


def bar(cells, pair, arms, limit):
    """One ratio's outcome over both dtypes: ``pair`` names it, ``arms`` are its two arms."""
    if set(cells) != set(DTYPES) or any(c["defects"] for c in cells.values()):
        return "UNTESTED"
    cs = list(cells.values())
    if any(set(arms) & set(c["wrong"]) for c in cs):
        return "FALSIFIED"
    if not all(SELF_LO <= c["self_pair"][arm] <= SELF_HI for c in cs for arm in arms):
        return "UNTESTED"
    return "HELD" if all(c[pair]["median"] <= limit and c[pair]["peak_rise"] <= PEAK_BAR for c in cs) else "FALSIFIED"


def read_gate(out):
    try:
        with open(os.path.join(out, "gate.json")) as f:
            d = json.load(f)
        seen = {int(n): {tuple(r["config"]): r["equal"] for r in x["configs"]} for n, x in d["lengths"].items()}
        if d["smoke"] is not False or set(seen) != set(LENGTHS) or not all(x["finite"] is True for x in d["lengths"].values()):
            return "UNTESTED"
        equal = [s[c] for s in seen.values() for c in GATED]
        return "UNTESTED" if not all(e in (True, False) for e in equal) else "HELD" if all(equal) else "FALSIFIED"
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
    v = {"gate": read_gate(a.out), "rule": {}, "rule_from_tokens": None, "delta": "UNTESTED", "void": [], "cells": {}}
    for n in LENGTHS:
        v["cells"][n], why = load(a.out, n)
        v["void"] += why
        v["rule"][n] = bar(v["cells"][n], "rule", ("reuse", "reuse_dgrad"), BARS[n]) if v["gate"] == "HELD" else "UNTESTED"
    if v["gate"] == "HELD":
        held = list(itertools.takewhile(lambda n: v["rule"][n] == "HELD", LENGTHS))     # from the longest down, without a gap
        v["rule_from_tokens"] = held[-1] if held else None
        v["delta"] = bar(v["cells"][LENGTHS[0]], "tiles_on_top", ("reuse_dgrad", "reuse_both"), DELTA_BAR)
    G.dump(a.out, "verdict.json", v)
    print("DTH_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 0 if v["gate"] == "FALSIFIED" or "UNTESTED" not in (v["gate"], v["delta"], *v["rule"].values()) else 41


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
