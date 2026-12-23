# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""#596: is a training step faster when the group sizes never reach the host? No model: a stack of fused MoE layers at Qwen3-30B-A3B's
per-layer shape on made-up routing, checkpointed, forward then backward. The bars are in PREREG-grt.md.

    layer_ab.py run    --out DIR --tokens 4096|512          layers-<tokens>.json, on a GPU
    layer_ab.py run    --out DIR --tokens 24 --smoke        small, on a CPU through Triton's interpreter: wiring only
    layer_ab.py tests  --out DIR --name 612 --xml F --rc N  tests-<name>.json from one pytest run on the card
    layer_ab.py reduce --out DIR                            verdict.json

Arms, each a whole step:
    host         the counts are read once per layer pass, in the forward and in the recompute: experts4bit-qlora's default
    reuse        the forward's plan is kept for the recompute, so one read a layer is left: its E4B_ROUTE_PLAN_REUSE=1
    device       device routes, kept for the recompute: no read
    device_read  ``device`` plus the read that ``reuse`` keeps, its result unused: how much of ``device`` against ``reuse`` is the read
"""
import argparse
import itertools
import json
import math
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET

ARMS = ("host", "reuse", "device", "device_read")
LAYERS, DRAWS, BLOCKS, ZIPF = 8, 6, 24, (0.3, 0.6)
SMOKE = 1, 1                                # draws and blocks
READS = {"host": 2 * LAYERS, "reuse": LAYERS, "device": 0, "device_read": LAYERS}
DELTA_CALLS = 4 * LAYERS                    # two projections, in the forward and in the recompute
DELTA_PATH = {4096: "padded_bucketed", 512: "padded"}       # the path of every host-size delta call at 32,768 and at 4,096 routed rows
TIME_BAR, SELF_LO, SELF_HI, LOOK_BAR = 0.97, 0.99, 1.01, 1.0
PEAK_BAR, DIFF_BAR, LOSS_BAR = 32 * 2 ** 20, 0.03, 0.01
DTYPES = ("bf16", "fp32")
#: Every test of the two pull requests that skips without a card: each must have run for its suite to count as passed.
MUST_RUN = {"612": ("test_forward_matches_transformers_reference", "test_lora_delta_exactly_zero_at_init", "test_grads_match_dense_autograd",
                    "test_recompute_retains_no_dense_weights", "test_bytes_bitidentical_after_training_steps", "test_loss_descends",
                    "test_fused_matches_loop", "test_fused_repeated_calls_are_bitwise_identical", "test_the_compiled_fused_path_equals_the_loop"),
            "613": ("test_compiled_call_equals_the_host_one_and_never_synchronizes",)}
#: A failure that says this is about the machine, not the code: too little memory, a missing package, a lost card. Everything else is the
#: code's, an illegal memory access and a device-side assert included.
MACHINE = re.compile(r"out of memory|ALLOC_FAILED|bad_alloc|No space left|ImportError|ModuleNotFoundError|No CUDA|cudaGetDeviceCount|NOT_INITIALIZED"
                     r"|CUDA.{0,40}(unknown error|ECC error|invalid device context|busy or unavailable|initialization|driver)", re.I | re.S)


def order_of(block):
    """The arms of one block: a permutation, then its mirror, so a steady drift cancels. The 24 blocks take the 24 permutations."""
    p = list(itertools.permutations(ARMS))[block * 7 % BLOCKS]
    return p + p[::-1]


def worst_diff(grads, refs):
    """The largest relative difference of any one gradient tensor from its reference: |u - v| / |v|. NaN if any is NaN."""
    d = [float((u.double() - v.to(u.device).double()).norm() / v.to(u.device).double().norm()) for u, v in zip(grads, refs)]
    return math.nan if any(map(math.isnan, d)) else max(d)


def fresh_routing(torch, g, experts, tokens, topk):
    """One step's made-up routing, a tensor per layer: Zipf over the experts, its exponent and its order of the experts drawn anew each
    time. With one exponent for all, the bucket shapes soon repeat, which spares the host-size arms the host time a new shape costs."""
    def one():
        z = ZIPF[0] + (ZIPF[1] - ZIPF[0]) * float(torch.rand((), generator=g))
        w = torch.arange(1, experts + 1).float().pow(-z)[torch.randperm(experts, generator=g)]
        return torch.multinomial(w.expand(tokens, experts), topk, generator=g).reshape(-1)
    return [one() for _ in range(LAYERS)]


# ------------------------------------------------------------------------------------------------------------------- run --

def run(a):
    os.environ["GNF4_DEVICE_ROUTES"] = "1"
    if a.smoke:
        os.environ["TRITON_INTERPRET"] = "1"
    import torch
    import torch.utils.checkpoint as ckpt

    import nf4_grouped
    import nf4_qlora
    import nf4_route
    from nf4_device_routes import device_routes, fused_grouped_lora_device

    cuda = torch.cuda.is_available()
    if not cuda and not a.smoke:
        raise SystemExit("GRT REFUSED: needs CUDA (or --smoke)")
    dev = torch.device("cuda" if cuda else "cpu")
    E, TOPK, HID, INTER, RANK = (6, 2, 64, 64, 4) if a.smoke else (128, 8, 2048, 768, 16)
    draws, blocks = SMOKE if a.smoke else (DRAWS, BLOCKS)
    if a.smoke:                                 # the interpreter does not run the register-LUT loop (test_interp_contract.py)
        nf4_grouped.HAS_TL_GATHER, nf4_grouped._ALLOW_UNVERIFIED_V5 = False, True

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def forget():
        """Empty what the kernels remember of earlier group sizes: before a step, because its routing is new, and before its backward,
        because in a model of 48 layers nearly every recompute finds its sizes gone from the few entries these keep. With eight layers
        a third would still be there, and the host-size arms would be spared work they really do."""
        for m in (nf4_grouped._UPLOAD_MEMO, nf4_grouped._TILE_MEMO, nf4_qlora._PLAN_MEMO):
            m.clear()
        for m in (nf4_grouped._UPLOAD_FAST, nf4_grouped._BLOCK_M_FAST, nf4_route._PLAN_FAST):
            m.entries.clear()

    g = torch.Generator().manual_seed(596)

    def frozen(N, K):
        """Any bytes are valid NF4 codes, so every expert gets its own weights without packing any."""
        return (torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g).to(dev),
                (0.02 + 0.06 * torch.rand(E, N, K // 64, generator=g)).to(dev))
    gate_up, down = frozen(2 * INTER, HID), frozen(HID, INTER)
    gr = torch.Generator()

    def routing():
        return [ids.to(dev) for ids in fresh_routing(torch, gr, E, a.tokens, TOPK)]
    x0 = (torch.randn(a.tokens, HID, generator=g) * 0.5).to(dev, torch.bfloat16)

    class Layer(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()

            def p(*s):
                return torch.nn.Parameter((torch.randn(*s, generator=g) * 0.02).to(dev, dtype))
            self.guA, self.guB, self.dnA, self.dnB = p(E, RANK, HID), p(E, 2 * INTER, RANK), p(E, RANK, INTER), p(E, HID, RANK)
            self.ids = self.kept = None
            self.reads = 0

        def counts(self):
            """experts4bit-qlora's ``_group_by_expert``: the counts, and the one read that brings them back."""
            self.reads += 1
            return torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, self.ids, torch.ones_like(self.ids)).tolist()

        def plan(self, arm):
            kept, self.kept = self.kept, None                               # the recompute takes what its forward left
            if kept is not None:
                return kept
            if arm.startswith("device"):
                made = device_routes(self.ids, E)
                if arm == "device_read":
                    self.counts()
            else:
                order, n = torch.argsort(self.ids, stable=True), self.counts()
                made = order, [c for c in n if c], [e for e, c in enumerate(n) if c]
            if arm != "host":
                self.kept = made
            return made

        def forward(self, x, arm):
            plan = self.plan(arm)
            on_device = arm.startswith("device")
            order = plan.order if on_device else plan[0]

            def lin(z, W, A, B):
                return fused_grouped_lora_device(z, *W, plan, A, B) if on_device else nf4_qlora.fused_grouped_lora(z, *W, *plan[1:], A, B)
            gate, up = lin(x.index_select(0, order // TOPK), gate_up, self.guA, self.guB).chunk(2, dim=-1)
            out = lin(torch.nn.functional.silu(gate) * up, down, self.dnA, self.dnB)
            return x + torch.zeros_like(out).index_copy(0, order, out).view(len(x), TOPK, HID).sum(1) / TOPK      # token order again

    def step(net, routes, arm, strict=False):
        """One step. ``strict``: any synchronizing call between the two clock readings raises."""
        for layer, ids in zip(net, routes):
            layer.ids, layer.kept, layer.reads = ids, None, 0
        for p in net.parameters():
            p.grad = None
        forget()
        c0 = dict(nf4_qlora.LORA_PATH_STATS)
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        if strict:
            torch.cuda.set_sync_debug_mode("error")
        try:
            t0 = time.perf_counter()
            h = x0.clone().requires_grad_(True)
            for layer in net:                                               # re-entrant, as experts4bit-qlora's own checkpoint is
                h = ckpt.checkpoint(layer, h, arm, use_reentrant=True, preserve_rng_state=False)
            loss = h.float().pow(2).mean()
            forget()
            loss.backward()
            issued = time.perf_counter() - t0
        finally:
            if strict:
                torch.cuda.set_sync_debug_mode("default")
        sync()
        wall = time.perf_counter() - t0
        return {"ms": wall * 1e3, "issued_ms": issued * 1e3, "peak": torch.cuda.max_memory_allocated() if cuda else 0,
                "loss": float(loss.detach()), "reads": sum(layer.reads for layer in net),
                "delta": {k: v - c0[k] for k, v in nf4_qlora.LORA_PATH_STATS.items() if v != c0[k]}}

    out = {"smoke": a.smoke, "tokens": a.tokens, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
           "layers": LAYERS, "kernel_file": nf4_grouped.__file__, "cells": {}}
    for i, name in enumerate(DTYPES):
        gr.manual_seed(597 + i)
        net = torch.nn.ModuleList(Layer({"bf16": torch.bfloat16, "fp32": torch.float32}[name]) for _ in range(LAYERS))
        cell = {"adapters": name, "tokens": a.tokens, "synced": None, "paired": [], "timed": []}
        first = routing()
        for arm in ARMS:                                                    # uncounted: compiles, and what a first step allocates for good
            step(net, first, arm)
        for d in range(draws):                                              # one routing under all arms: gradients, loss and peak
            routes = routing()
            for arm in sorted(ARMS, key=lambda m: m != "reuse"):            # the reference first
                got = step(net, routes, arm)
                if arm == "reuse":                                          # kept on the host, so that every arm starts from the same memory
                    ref = [p.grad.to("cpu", copy=True) for p in net.parameters()]
                cell["paired"].append(got | {"draw": d, "arm": arm, "diff": worst_diff([p.grad for p in net.parameters()], ref)})
        if cuda:
            try:
                step(net, first, "device", strict=True)
                cell["synced"] = ""
            except RuntimeError as e:
                cell["synced"] = str(e)[:300] or "RuntimeError"
        for b in range(blocks):                                             # a new routing for every step, as in training
            rows = [step(net, routing(), arm) | {"block": b, "pos": pos, "arm": arm} for pos, arm in enumerate(order_of(b))]
            cell["timed"] += rows
            print("GRT_BLOCK " + json.dumps({"tokens": a.tokens, "adapters": name, "block": b, "ms": {
                m: [round(p["ms"], 1) for p in rows if p["arm"] == m] for m in ARMS}}), flush=True)
        out["cells"][name] = cell
        dump(a.out, f"layers-{a.tokens}.json", out)
        del net
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite(x):
    try:
        return number(x) and math.isfinite(x)
    except OverflowError:                       # an integer no float can hold
        return False


def same_answer(row, ref):
    """Gradients and loss of one paired step against ``reuse`` on the same routing."""
    return 0 <= row["diff"] <= DIFF_BAR and finite(row["loss"]) and abs(row["loss"] / ref["loss"] - 1) <= LOSS_BAR


def defects(cell, adapters, tokens):
    """Why one cell cannot be read, as a list; empty when it is whole. A device arm's own wrong numbers are not a defect: they are bar A's."""
    paired, timed, bad = cell["paired"], cell["timed"], []
    if cell["adapters"] != adapters or cell["tokens"] != tokens:
        return ["the cell is another adapter dtype's or another length's"]
    want = {(b, pos): arm for b in range(BLOCKS) for pos, arm in enumerate(order_of(b))}
    if len(timed) != len(want) or {(p["block"], p["pos"]): p["arm"] for p in timed} != want:
        return [f"{len(timed)} timed steps, or not the registered blocks and order; {len(want)} registered"]
    if len(paired) != DRAWS * len(ARMS) or {(p["draw"], p["arm"]) for p in paired} != {(d, arm) for d in range(DRAWS) for arm in ARMS}:
        return [f"not {DRAWS * len(ARMS)} paired steps, one per draw and arm"]
    every = paired + timed
    if not all(finite(p[k]) and p[k] > 0 for p in every for k in ("ms", "issued_ms", "peak")):
        bad.append("a time or a peak is not a finite number above 0")
    if not all(number(p["loss"]) for p in every) or not all(number(p["diff"]) for p in paired):
        bad.append("a loss or a gradient difference is not a number")
    if any(p["reads"] != READS[p["arm"]] for p in every):
        bad.append("a step read the counts another number of times than its arm does")
    if any(p["delta"] != ({} if p["arm"].startswith("device") else {DELTA_PATH[tokens]: DELTA_CALLS}) for p in every):
        bad.append(f"a host-size delta call did not take the {DELTA_PATH[tokens]} path, or a device arm took a host-size one")
    if cell["synced"] != "":
        bad.append(f"the device arm was not shown free of synchronizing calls: {cell['synced']}")
    if bad:
        return bad
    ref = {p["draw"]: p for p in paired if p["arm"] == "reuse"}
    if not all(finite(p["loss"]) and p["loss"] > 0 for p in every if not p["arm"].startswith("device")) or any(p["diff"] != 0 for p in ref.values()):
        return ["a host-size arm's loss is not a finite number above 0, or the reference's gradients differ from themselves"]
    if not all(same_answer(p, ref[p["draw"]]) for p in paired if p["arm"] == "host"):
        return ["the host arm does not reproduce the reuse arm, so nothing can be compared with either"]
    return []


def read_cell(cell, adapters, tokens):
    """One adapter dtype at one length. Time is a median over the blocks, so a stalled step moves one block of 24 and not the reading."""
    bad = defects(cell, adapters, tokens)
    if bad:
        return {"defects": bad}
    ms = {arm: [[p["ms"] for p in sorted(cell["timed"], key=lambda p: p["pos"]) if p["block"] == b and p["arm"] == arm] for b in range(BLOCKS)]
          for arm in ARMS}
    paired = {(p["draw"], p["arm"]): p for p in cell["paired"]}

    def over(x, y):
        return [sum(u) / sum(v) for u, v in zip(ms[x], ms[y])]

    def total(arm):
        return sum(map(sum, ms[arm]))
    dev = [p for p in cell["paired"] if p["arm"].startswith("device")]
    return {"defects": [],
            "wrong": [f"draw {p['draw']}, {p['arm']}: gradient difference {p['diff']}, loss {p['loss']}" for p in dev
                      if not same_answer(p, paired[p["draw"], "reuse"])]
            + [f"block {p['block']}, {p['arm']}: loss {p['loss']}" for p in cell["timed"] if not finite(p["loss"])],
            "device_over_reuse": statistics.median(over("device", "reuse")), "device_over_reuse_quartiles": statistics.quantiles(over("device", "reuse")),
            "self_pair": {arm: statistics.median(first / second for first, second in v) for arm, v in ms.items()},
            "peak_rise_by_draw": [paired[d, "device"]["peak"] - paired[d, "reuse"]["peak"] for d in range(DRAWS)],
            "worst_diff": max((p["diff"] for p in dev if finite(p["diff"])), default=None),
            "reported": {"device_over_host": statistics.median(over("device", "host")), "reuse_over_host": statistics.median(over("reuse", "host")),
                         "device_over_device_read": statistics.median(over("device", "device_read")),
                         "device_over_reuse_of_sums": total("device") / total("reuse"),
                         "device_over_reuse_first_and_last_8_blocks": [statistics.median(over("device", "reuse")[k]) for k in (slice(8), slice(-8, None))],
                         "ms_median": {arm: statistics.median(itertools.chain(*v)) for arm, v in ms.items()},
                         "issued_share": {arm: sum(p["issued_ms"] for p in cell["timed"] if p["arm"] == arm) / total(arm) for arm in ARMS},
                         "peak": {arm: max(paired[d, arm]["peak"] for d in range(DRAWS)) for arm in ARMS}}}


def verdict(cells):
    """``cells``: {adapters: read_cell} at 4,096 tokens. A dtype that is missing or not whole leaves every bar UNTESTED, and a wrong answer
    leaves time and peak unread."""
    v = {"T": "UNTESTED", "M": "UNTESTED", "A": "UNTESTED"}
    if set(cells) == set(DTYPES) and not any(c["defects"] for c in cells.values()):
        cs = list(cells.values())
        v["A"] = "FALSIFIED" if any(c["wrong"] for c in cs) else "HELD"
        if v["A"] == "HELD":
            v["M"] = "HELD" if all(max(c["peak_rise_by_draw"]) <= PEAK_BAR for c in cs) else "FALSIFIED"
            if all(SELF_LO <= c["self_pair"][arm] <= SELF_HI for c in cs for arm in ("reuse", "device")):
                v["T"] = "HELD" if all(c["device_over_reuse"] <= TIME_BAR for c in cs) else "FALSIFIED"
    v["go_on_to_e4b"] = all(v[k] == "HELD" for k in "TMA")
    v["offloaded_look_justified"] = (v["T"], v["M"], v["A"]) == ("FALSIFIED", "HELD", "HELD") and all(
        c["device_over_reuse"] <= LOOK_BAR for c in cells.values())
    return v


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
    """0 when the A/B gave an answer, 41 when T, M or A was left without one."""
    cells, why = load(a.out, 4096)
    short, short_why = load(a.out, 512)
    v = {"void": why, "cells": cells} | verdict(cells) | {"reported_512": {"void": short_why, "cells": short}, "tests": {}}
    for name in MUST_RUN:
        try:
            with open(os.path.join(a.out, f"tests-{name}.json")) as f:
                v["tests"][name] = json.load(f)["outcome"]
        except (OSError, ValueError, KeyError, TypeError):
            v["tests"][name] = "UNTESTED"
    dump(a.out, "verdict.json", v)
    print("GRT_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 0 if v["A"] == "FALSIFIED" or "UNTESTED" not in (v["T"], v["M"], v["A"]) else 41


def tests(a):
    """One suite's outcome. PASSED: pytest ended 0, nothing was skipped, and the tests that need the card ran. FAILED: pytest ended 1 and
    a test failed for a reason that is not the machine's. Anything else (a crash, a timeout, no report, a skip, a lost card) is UNTESTED."""
    out = {"name": a.name, "rc": a.rc, "outcome": "UNTESTED", "failed": [], "skipped": [], "ran": 0}
    try:
        cases = [(c.get("name"), {x.tag for x in c}) for c in ET.parse(a.xml).iter("testcase")]
        out["failed"] = [n for n, k in cases if k & {"failure", "error"}]
        out["skipped"] = [n for n, k in cases if "skipped" in k]
        ok = {n.split("[")[0] for n, k in cases if not k & {"failure", "error", "skipped"}}
        out["ran"] = len(cases) - len(out["skipped"])
        if a.rc == 0 and not out["failed"] and not out["skipped"] and set(MUST_RUN[a.name]) <= ok:
            out["outcome"] = "PASSED"
        elif a.rc == 1 and any(f.tag == "failure" and not MACHINE.search(f.get("message") or "") for f in ET.parse(a.xml).iter()):
            out["outcome"] = "FAILED"
    except (OSError, ET.ParseError) as e:
        out["why"] = f"{type(e).__name__}: {e}"
    dump(a.out, f"tests-{a.name}.json", out)
    print("GRT_TESTS " + json.dumps(out), flush=True)
    return {"PASSED": 0, "FAILED": 40, "UNTESTED": 41}[out["outcome"]]


def dump(out, name, obj):
    with open(os.path.join(out, name), "w") as f:
        json.dump(obj, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "tests", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", choices=tuple(MUST_RUN))
    ap.add_argument("--xml")
    ap.add_argument("--rc", type=int)
    a = ap.parse_args(argv)
    if a.stage == "run" and not a.smoke and a.tokens not in DELTA_PATH:
        ap.error("--tokens must be 4096 or 512")
    return {"run": run, "tests": tests, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
