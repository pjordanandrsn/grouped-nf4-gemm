# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TRS: do 64-row forward tiles (``GNF4_PREFILL_TILE_MAX=64``) pay in a real Qwen3-30B-A3B training step on an RTX 5090? The bars are in PREREG-trs.md.

    trs_box.py gate   --out DIR       reads DIR/gate/gate.json: 0 go on, 40 the run ends here and its verdict is written
    trs_box.py cause  --out DIR       cause.json: on eight stand-in layers, does an emptied allocator cache make a row new again? Reported only
    trs_box.py model  --out DIR --model M --data F --adapters bf16|fp32       model-<dtype>.json, one load, both arms in one process
    trs_box.py clock  --out DIR --rule card_clock_timed.py                    clock.json: each arm's own steps against the card-clock floor
    trs_box.py early  --out DIR       after bf16: 0 when no bar failed and none is without an answer. If not, the run ends here with its verdict: 40 failed, 41 no answer
    trs_box.py reduce --out DIR       verdict.json: 0 when every bar was read, 41 when something was left without an answer

``--smoke`` shrinks every size so that a stage runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bucket-admission"))
import bka_box as K                                                                 # noqa: E402  lane BKA's kit: timed, grads_cos, dump

#: The switch is read at every call, so one process runs both arms on one loaded model. ``ship`` sets nothing.
SWITCH = "GNF4_PREFILL_TILE_MAX"
ARMS = {"ship": {}, "cap": {SWITCH: "64"}}
DTYPES, LENGTHS, LAYERS = ("bf16", "fp32"), (4096, 2048), 48
#: (dtype, tokens): (rows that both arms run, more rows that only say what a new row costs). That cost scatters with fp32 adapters, hardly with bf16.
PLAN = {("bf16", 4096): (12, 0), ("fp32", 4096): (12, 20), ("bf16", 2048): (12, 0), ("fp32", 2048): (12, 12)}
CHECKS, CHECK_ARMS, OPT_STEPS = 2, ("ship", "ship", "cap"), 6
#: ``cap`` over ``ship``: (tokens, at most, how far the arms' prices of a new row may lie apart, as a share of ``ship``'s step on one)
BARS = {"C4": (4096, 0.985, 0.01), "C2": (2048, 1.00, 0.04)}
READINGS = ("again", "new")                                                         # a row's repeats, and the same with one price of a new row in both arms
#: What a bar can read, the word that wins over the others first. ``HELD_ON_REPEATS``: it holds on routings that the process has met, and on new ones only if both
#: arms pay one price for them. With each arm's own price it does not, so it says nothing about training, where nearly every row is new.
WORDS = ("FALSIFIED", "UNTESTED", "HELD_ON_REPEATS", "HELD")
PATHS, HEIGHTS = {"padded", "padded_bucketed", "loop"}, {"16", "32", "64", "128"}      # what a run's calls may be counted under
TRIM = 0.2                                                                          # of the rows, cut on each side before the mean
SELF_LO, SELF_HI, COS_BAR, PEAK_BAR = 0.995, 1.005, 0.999, 32 * 2 ** 20
STOP, FLOOR_MHZ = 0.92, 2700
SEED = K.SEED
DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}
ODD = (KeyError, TypeError, AttributeError, IndexError, ValueError, ZeroDivisionError)      # what a damaged file raises. StatisticsError is a ValueError


# ------------------------------------------------------------------------------------------------------------------ gate --

def kernel_ratio(gate):
    """The forward kernel alone at 4,096 tokens: the time of 64-row tiles over 128-row ones, both projections together."""
    ms = {h: sum(r["ms"] for r in gate["lengths"]["4096"] if r["height"] == h) for h in (64, 128)}
    return ms[64] / ms[128]


def gate(a):
    """Lane FTH's reading of its gate, then the stop rule, before the checkpoint is fetched. An end here is an outcome with its own name, never FALSIFIED."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fwd-tiles"))
    import fwd_ab                                                           # lane FTH's kit
    v = {"outcome": "READ", "gate": fwd_ab.read_gate(os.path.join(a.out, "gate")), "kernel_ratio": None}
    if v["gate"] == "UNTESTED":
        raise SystemExit("TRS REFUSED: the gate had no sound reference, or its file is not whole")
    with open(os.path.join(a.out, "gate", "gate.json")) as f:
        v["kernel_ratio"] = kernel_ratio(json.load(f))
    if not K.finite(v["kernel_ratio"]) or v["kernel_ratio"] <= 0:
        raise SystemExit(f"TRS REFUSED: the gate's times are not numbers above 0: {v['kernel_ratio']}")
    if v["gate"] == "FALSIFIED":
        v["outcome"] = "BITS_CHANGED"
    elif v["kernel_ratio"] > STOP:
        v["outcome"] = "STOPPED_EARLY"
    print("TRS_GATE " + json.dumps(v), flush=True)
    if v["outcome"] == "READ":
        return 0
    K.dump(a.out, "verdict.json", v | {"bars": {}, "licensed": False})
    return 40


def cause(a):
    """No bar reads this. Lane FTH's stand-in step on a routing it has not seen, a repeat, one more after the allocator's cache was emptied, and a last
    repeat. If the third costs what the first did, the cost of a new row is the allocator's. If it costs what a repeat does, the process keeps what it paid for."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fwd-tiles"))
    import fwd_ab

    class Steps:
        def __iter__(self):
            yield from ("reuse", "again")                                   # that kit's name for the shipped rule, which it takes for any other name too
            torch.cuda.empty_cache()
            yield from ("emptied", "last")
    fwd_ab.ARMS, fwd_ab.PAIRED, fwd_ab.BLOCKS, fwd_ab.SMOKE = ("reuse",), Steps(), 0, (1, 0)
    a.tokens, folder = 200 if a.smoke else 4096, os.path.join(a.out, "cause")
    os.makedirs(folder, exist_ok=True)
    fwd_ab.run(argparse.Namespace(out=folder, tokens=a.tokens, smoke=a.smoke))
    with open(os.path.join(folder, f"layers-{a.tokens}.json")) as f:
        cells = json.load(f)["cells"]
    out = {"smoke": a.smoke, "layers": fwd_ab.LAYERS, "tokens": a.tokens}
    for ad, cell in cells.items():
        ms = {(p["draw"], p["arm"]): p["ms"] for p in cell["paired"]}
        out[ad] = {what: [ms[d, x] - ms[d, y] for d in sorted({d for d, _ in ms})] for what, x, y in (("new_ms", "reuse", "again"), ("emptied_ms", "emptied", "last"))}
    K.dump(a.out, "cause.json", out)
    print("TRS_CAUSE " + json.dumps({ad: {k: round(statistics.median(v), 1) for k, v in out[ad].items()} for ad in cells}), flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------- model --

def token_stream(tok, path, n):
    """The pinned examples (experts4bit-qlora's lane tp4) in their order, each one's parts with a blank line between, then end-of-text."""
    ids = []
    with open(path) as f:
        for ex in json.load(f)["train"]:
            ids += tok("\n\n".join(p for p in (ex["instruction"], ex["input"], ex["output"]) if p))["input_ids"] + [tok.eos_token_id]
    if len(ids) < n:
        raise SystemExit(f"TRS REFUSED: {len(ids)} tokens < {n}")
    return torch.tensor(ids[:n])


def rows_of(ad, tokens):
    return sum(PLAN[ad, tokens])


def blocks():
    """What the text is cut into, in this order: (name, tokens a row, rows). Both dtypes take a length's rows from its first one on."""
    return [("check", 4096, CHECKS), *((n, n, max(rows_of(ad, n) for ad in DTYPES)) for n in LENGTHS)]


def cut(stream, width):
    """No text is used twice: the gradient check's rows, then each length's own. ``width(n)`` is ``n`` tokens of a real row, or fewer in a rehearsal."""
    out, at = {}, 0
    for name, n, count in blocks():
        w = width(n)
        out[name] = stream[at:at + w * count].view(count, w)
        at += w * count
    return out


def needed(width):
    return sum(width(n) * count for _, n, count in blocks())


def schedule(ad, tokens):
    """(row, its runs in order), a run being (arm, "first" or "again"). The arm that leads runs a row the first time the process ever meets it, then once more. The
    other arm runs it twice, and the leader a last time. An extra row has the first two runs only. The lead goes ship, cap, cap, ship along the rows."""
    both, more = PLAN[ad, tokens]
    for row in range(both + more):
        lead, other = list(ARMS)[::1 if row % 4 in (0, 3) else -1]
        yield row, [(lead, "first"), (lead, "again")] + ([(other, "again"), (other, "again"), (lead, "again")] if row < both else [])


def loop_body():
    """Which body of the per-expert loop this kernel runs. Some delta calls take it in both arms, and grouped-nf4-gemm#623 rewrites it."""
    import nf4_qlora
    src = inspect.getsource(nf4_qlora._lora_delta_grouped_loop)
    return {"body": "one autograd node a call (#623)" if hasattr(nf4_qlora, "_LoopDelta") else "plain autograd, as before #623",
            "sha256": hashlib.sha256(src.encode()).hexdigest()}


def model_stage(a):
    import nf4_grouped as ng
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    from transformers import AutoTokenizer
    dev = "cuda" if K.CUDA else "cpu"
    torch.manual_seed(SEED)                                                 # the load and the adapters are lane BKA's, line for line
    model, _ = load_moe_4bit_streaming(a.model, dev, torch.float32 if a.smoke else torch.bfloat16, r=K.R, alpha=K.ALPHA, offload=False,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params, largest_b, g = [], [], torch.Generator().manual_seed(SEED)
    for n, p in model.named_parameters():
        if p.requires_grad:
            if "lora_B" in n:                                               # zero at init, which would zero every lora_A gradient
                p.data = (torch.randn(p.shape, generator=g) * 1e-3).to(p.device, p.dtype)
            p.data = p.data.to(DTYPE[a.adapters])
            if "lora_B" in n:
                largest_b.append(float(p.detach().abs().max()))
            params.append(p)
            p.grad = torch.zeros_like(p)                                    # live from the start, as in an accumulating step
    n_fast = enable_fast_train(model, dgrad=True)
    if n_fast <= 0 or not params:
        raise SystemExit(f"TRS REFUSED: enable_fast_train patched {n_fast} modules, {len(params)} trainable tensors")

    def width(n):
        return {4096: 512, 2048: 384}[n] if a.smoke else n
    rows = cut(token_stream(AutoTokenizer.from_pretrained(a.model), a.data, needed(width)).to(dev), width)
    out = {"smoke": a.smoke, "adapters": a.adapters, "adapter_dtypes": sorted({str(p.dtype) for p in params}), "smallest_lora_B": min(largest_b),
           "layers": n_fast, "trainable": sum(p.numel() for p in params), "arms": ARMS,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if K.CUDA else "cpu", "loop": loop_body(),
           "checks": [], "runs": [], "optimizer_ms": None}

    def step(ids):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach()

    def run(arm, ids):
        os.environ.pop(SWITCH, None)
        os.environ.update(ARMS[arm])
        for p in params:
            p.grad.zero_()
        stats = {"forward": ng.PREFILL_BM_STATS, "backward": ng.DGRAD_BM_STATS}
        was = {k: dict(v) for k, v in stats.items()}
        K.sync()                                                            # before the stamp: it belongs to the step, not to the zeroing
        t = time.time()
        rec, loss = K.timed(lambda: step(ids[None]))
        return {"arm": arm, "t": t, "ms": rec["ms"], "peak": rec["peak"], "loss": float(loss), "delta": rec["calls"],
                **{k: {str(h): c - was[k].get(h, 0) for h, c in v.items() if c != was[k].get(h, 0)} for k, v in stats.items()}}

    for i, ids in enumerate(rows["check"]):                                 # no bar on time: the arms' gradients, and what a first run at either length sets up
        ref = None
        for arm in CHECK_ARMS:
            run(arm, ids[:width(2048)])
            rec = run(arm, ids)
            if ref is None:
                ref = [p.grad.to("cpu", copy=True) for p in params]
            else:
                rec["cos"] = K.grads_cos(params, ref)
            out["checks"].append(rec | {"row": i})
        del ref
    part = os.path.join(a.out, f"partial-{a.adapters}.json")                # what a run that is cut short leaves. ``reduce`` never reads it
    for tokens in LENGTHS:
        for row, todo in schedule(a.adapters, tokens):
            got = [run(arm, rows[tokens][row]) | {"tokens": tokens, "row": row, "time": when} for arm, when in todo]
            out["runs"] += got
            K.dump(a.out, os.path.basename(part) + ".new", out)
            os.replace(part + ".new", part)
            print("TRS_ROW " + json.dumps({"tokens": tokens, "row": row, "ms": [[p["arm"], p["time"], round(p["ms"], 1)] for p in got]}), flush=True)
    os.environ.pop(SWITCH, None)
    with open("/proc/self/status" if os.path.exists("/proc/self/status") else os.devnull) as f:
        out["host_ram"] = {k: v.strip() for k, _, v in (ln.partition(":") for ln in f) if k in ("VmHWM", "RssAnon", "RssFile", "RssShmem")}
    K.dump(a.out, f"model-{a.adapters}.json", out)                          # before the optimizer, whose state may not fit
    os.remove(part)
    try:                                                                    # reported only; at a rate of 0, so nothing moves
        opt = torch.optim.AdamW(params, lr=0.0, fused=K.CUDA)
        ms = [K.timed(opt.step)[0]["ms"] for _ in range(OPT_STEPS)]
        out["optimizer_ms"] = ms[1:]                                        # the first one allocates the state
        K.dump(a.out, f"model-{a.adapters}.json", out)
    except torch.OutOfMemoryError as e:
        print(f"TRS_OPTIMIZER not timed: {str(e)[:200]}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------- clock --

def stamps(runs, arm):
    """One arm's timed steps as ``card_clock_timed.read_draw`` wants a draw: a stamp before each step and one after the last."""
    mine = sorted((r for r in runs if r["arm"] == arm), key=lambda r: r["t"])
    edges = [{"i": i, "t": r["t"]} for i, r in enumerate(mine)]
    if mine:
        edges.append({"i": len(mine), "t": mine[-1]["t"] + mine[-1]["ms"] / 1e3})
    return {"step_ms": [r["ms"] for r in mine], "arm_hook": {"record": {"edges": edges}}}


def clock(a):
    """Each arm's own steps, both lengths together, against the floor. The rule is experts4bit-qlora's file, unchanged."""
    spec = importlib.util.spec_from_file_location("card_clock_timed", a.rule)
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    out = {}
    for ad in DTYPES:
        try:
            with open(os.path.join(a.out, f"model-{ad}.json")) as f:
                runs = json.load(f)["runs"]
        except (OSError, ValueError, KeyError):
            runs = []
        for arm in ARMS:
            out[f"{ad}/{arm}"] = rule.read_draw(os.path.join(a.out, f"gpuclk-{ad}.txt"), stamps(runs, arm), FLOOR_MHZ)
    K.dump(a.out, "clock.json", out)
    print("TRS_CLOCK " + json.dumps({k: [v["verdict"], v.get("sm_median")] for k, v in out.items()}), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------- reduce --

def took(calls, layers, arm):
    """Whether one run did what its arm means: every call of the step, and the tile heights the switch allows."""
    fwd, bwd = calls["forward"], calls["backward"]
    n = {k: sum(v.values()) for k, v in (("forward", fwd), ("backward", bwd))}
    delta = {k: v for k, v in calls["delta"].items() if not k.startswith("adm_")}
    n["delta"] = sum(delta.values())
    if not (set(delta) <= PATHS and set(fwd) | set(bwd) <= HEIGHTS):
        return False
    if n != {"forward": 4 * layers, "backward": 2 * layers, "delta": 4 * layers}:     # two projections, each forward again in the backward
        return False
    return bool(fwd.get("128")) == (arm == "ship") and set(bwd) == {"32"}


def sound(p, layers):
    """One run's numbers are numbers, and it took the tiles that its arm means in every call."""
    return all(K.finite(p[k]) and p[k] > 0 for k in ("ms", "peak", "loss", "t")) and took(p, layers, p["arm"])


def defects(runs, ad, tokens, layers):
    """Why the arms cannot be compared at one length, as a list; empty when they can."""
    want = [(row, arm, when) for row, todo in schedule(ad, tokens) for arm, when in todo]
    if [(p["row"], p["arm"], p["time"]) for p in runs] != want:
        return [f"{len(runs)} runs, or not the registered rows and order; {len(want)} registered"]
    return [] if all(sound(p, layers) for p in runs) else ["a run's time, peak or loss is not a finite number above 0, or a call did not take its arm's tiles"]


def middle(x):
    """The registered mean: a fifth of the values, rounded down, is cut from each side."""
    k = int(TRIM * len(x))
    return statistics.fmean(sorted(x)[k:len(x) - k])


def times(runs):
    """{(arm, row, first or again): its times, in the order they ran}"""
    ms = {}
    for p in runs:
        ms.setdefault((p["arm"], p["row"], p["time"]), []).append(p["ms"])
    return ms


def prices(runs):
    """{row: (the arm that led it, what the row's very first run took over that arm's repeats of it)}, in the order of the rows."""
    ms = times(runs)
    return {i: (arm, v[0] - statistics.fmean(ms[arm, i, "again"])) for (arm, i, when), v in ms.items() if when == "first"}


def reading(runs):
    """``cap`` over ``ship`` at one length. The rows are the sample: each gives one ratio, of the arms' mean repeats, and ``middle`` and its two halves are over
    the rows. ``new`` adds ONE price of a new row to both arms, from all rows together. ``gap`` is how far the arms' own prices lie apart, over ``ship``'s step on
    a new row. ``self_pair`` is an arm's first repeat of a row over its last."""
    ms, cost = times(runs), prices(runs)
    rows = sorted(i for i in cost if all((arm, i, "again") in ms for arm in ARMS))
    again = {arm: [statistics.fmean(ms[arm, i, "again"]) for i in rows] for arm in ARMS}
    price, own = middle([x for _, x in cost.values()]), {arm: middle([x for lead, x in cost.values() if lead == arm]) for arm in ARMS}

    def over(more):
        r = [(c + more["cap"]) / (s + more["ship"]) for c, s in zip(again["cap"], again["ship"])]
        half = len(r) // 2
        return {"middle": middle(r), "halves": [middle(r[:half]), middle(r[half:])], "quartiles": statistics.quantiles(r)[::2]}
    return {"again": over(dict.fromkeys(ARMS, 0)), "new": over(dict.fromkeys(ARMS, price)), "price_ms": price, "own_price_ms": own,
            "new_at_own_prices": over(own)["middle"], "gap": (own["cap"] - own["ship"]) / (statistics.median(again["ship"]) + price),
            "self_pair": {arm: middle([ms[arm, i, "again"][0] / ms[arm, i, "again"][-1] for i in rows]) for arm in ARMS}}


def one_side(r, limit):
    """True under the bar, False over it, None when all rows and the two halves do not agree."""
    sides = {v <= limit for v in (r["middle"], *r["halves"])}
    return sides.pop() if len(sides) == 1 else None


def bar(r, limit, apart):
    """One dtype's word on a bar. Both readings have to agree, ``ship`` has to repeat itself, and the arms' prices of a new row may not lie too far apart. A HELD also
    needs the ratio on new rows with each arm's own price under the bar: what ``cap`` saves may be lost while the card waits for the host on a new row."""
    if not (SELF_LO <= r["self_pair"]["ship"] <= SELF_HI and abs(r["gap"]) <= apart):
        return "UNTESTED"
    word = {(True, True): "HELD", (False, False): "FALSIFIED"}.get(tuple(one_side(r[k], limit) for k in READINGS), "UNTESTED")
    return "HELD_ON_REPEATS" if word == "HELD" and not r["new_at_own_prices"] <= limit else word


def worst(outcomes):
    """Both dtypes together: one that clearly fails is enough, whatever the other one says or fails to say. Then one without an answer is, then one that only
    holds on repeats."""
    return min(outcomes, key=WORDS.index)


def same_answer(d):
    """X for one dtype: one loss a row in every run of both arms, and the gradient's cosine on the two check rows."""
    losses = {}
    for p in d["runs"] + [c | {"tokens": "check"} for c in d["checks"]]:
        losses.setdefault((p["tokens"], p["row"]), {}).setdefault(p["arm"], set()).add(p["loss"])
    cos = {arm: [c.get("cos") for c in d["checks"] if c["arm"] == arm and "cos" in c] for arm in ARMS}
    whole = [(c["row"], c["arm"], "cos" in c) for c in d["checks"]] == [(i, arm, k > 0) for i in range(CHECKS) for k, arm in enumerate(CHECK_ARMS)]
    if not whole or not all(sound(c, d["layers"]) for c in d["checks"]) or any(len(v["ship"]) != 1 for v in losses.values() if "ship" in v) \
            or not all(K.finite(c) for v in cos.values() for c in v) or min(cos["ship"]) < COS_BAR:
        return "UNTESTED"                                                   # ship does not repeat itself, or the check is not the six registered runs
    same = all(len(v["cap"]) == 1 and v["cap"] == v.get("ship", v["cap"]) for v in losses.values() if "cap" in v)
    return "HELD" if same and min(cos["cap"]) >= COS_BAR else "FALSIFIED"


def peak_rise(d):
    """M for one dtype: the highest peak of ``cap`` on a row less ``ship``'s, the worst row of both lengths."""
    top = {}
    for p in d["runs"]:
        k = p["tokens"], p["row"], p["arm"]
        top[k] = max(top.get(k, 0), p["peak"])
    return max(v - top[n, i, "ship"] for (n, i, arm), v in top.items() if arm == "cap" and (n, i, "ship") in top)


def report(d):
    """No bar reads these: how a new row's price scatters and whether it falls along the run, tile heights, and the ratio with an optimizer's step."""
    out = {}
    for n in LENGTHS:
        runs = [p for p in d["runs"] if p["tokens"] == n]
        r, cost, half = reading(runs), prices(runs), rows_of(d["adapters"], n) // 2
        step = {arm: statistics.median(p["ms"] for p in runs if (p["arm"], p["time"]) == (arm, "again")) for arm in ARMS}
        led, x = {arm: [c for lead, c in cost.values() if lead == arm] for arm in ARMS}, [c for _, c in cost.values()]
        error = sum(statistics.variance(v) / len(v) for v in led.values()) ** 0.5
        ship = [p["delta"] for p in runs if p["arm"] == "ship"]
        out[str(n)] = {
            "again_ms_median": step,
            "price": {"rows": len(x), "sd": statistics.stdev(x), "halves": [middle(x[:half]), middle(x[half:])], "gap_standard_error": error / (step["ship"] + r["price_ms"])},
            "heights": {arm: {k: {h: sum(p[k].get(h, 0) for p in runs if p["arm"] == arm) for h in ("16", "32", "64", "128")} for k in ("forward", "backward")} for arm in ARMS},
            "loop_share": sum(c.get("loop", 0) for c in ship) / sum(v for c in ship for k, v in c.items() if not k.startswith("adm_"))}
        if d.get("optimizer_ms"):
            opt, new = statistics.median(d["optimizer_ms"]), {arm: step[arm] + r["price_ms"] for arm in ARMS}
            out[str(n)]["with_optimizer"] = {f"1 step in {m}": (m * new["cap"] + opt) / (m * new["ship"] + opt) for m in (1, 4)}
    return out


def load(out, ad):
    """One dtype's file, and why it cannot be used."""
    try:
        with open(os.path.join(out, f"model-{ad}.json")) as f:
            d = json.load(f)
        if d["smoke"] is not False or d["adapters"] != ad or d["layers"] != LAYERS or d["arms"] != ARMS:
            return None, f"model-{ad}.json is a smoke file, or not the registered dtype, layers or arms"
        if d["adapter_dtypes"] != [str(DTYPE[ad])] or not d["smallest_lora_B"] > 0:
            return None, f"model-{ad}.json: the adapters were {d['adapter_dtypes']}, or a lora_B was all zero ({d['smallest_lora_B']})"
        return d, None
    except (OSError, *ODD) as e:
        return None, f"model-{ad}.json cannot be read: {type(e).__name__}"


def read(d, ad, clocks):
    """Everything one dtype says: its word on each bar, the readings behind it, and why something cannot be read."""
    one = {"loop": d.get("loop"), "says": dict.fromkeys((*BARS, "X", "M"), "UNTESTED"), "times": {}, "peak_rise": None, "why": []}
    broken = {}
    for n in LENGTHS:
        try:
            broken[n] = defects([p for p in d["runs"] if p["tokens"] == n], ad, n, d["layers"])
        except ODD as e:
            broken[n] = [f"cannot be read: {type(e).__name__}: {e}"]
    for name, (n, limit, apart) in BARS.items():
        why = broken[n] + [f"the card's clock during {arm}'s steps: {clocks.get(f'{ad}/{arm}', {}).get('verdict')}" for arm in ARMS
                           if clocks.get(f"{ad}/{arm}", {}).get("verdict") != "PASS"]
        if not why:
            one["times"][name] = reading([p for p in d["runs"] if p["tokens"] == n])
            one["says"][name] = bar(one["times"][name], limit, apart)
        one["why"] += [f"{ad} {name}: {w}" for w in why]
    if not any(broken.values()):
        try:
            one["says"]["X"], one["peak_rise"] = same_answer(d), peak_rise(d)
            one["says"]["M"] = "HELD" if one["peak_rise"] <= PEAK_BAR else "FALSIFIED"
        except ODD as e:
            one["why"].append(f"{ad} X: the gradient check cannot be read: {type(e).__name__}: {e}")
    try:
        one["reported"] = report(d)
    except ODD as e:
        one["reported"] = f"cannot be read: {type(e).__name__}: {e}"
    return one


def judge(out, dtypes):
    """The verdict of the dtypes that have run."""
    v = {"outcome": "READ", "kernel_ratio": None, "why": [], "bars": {}, "dtypes": {}}
    try:
        with open(os.path.join(out, "gate", "gate.json")) as f:
            v["kernel_ratio"] = kernel_ratio(json.load(f))
    except (OSError, *ODD) as e:
        v["why"].append(f"gate.json cannot be read: {type(e).__name__}")
    try:
        with open(os.path.join(out, "clock.json")) as f:
            clocks = json.load(f)
    except (OSError, ValueError):
        clocks = {}
    for ad in dtypes:
        d, why = load(out, ad)
        if why:
            v["why"].append(why)
        else:
            v["dtypes"][ad] = read(d, ad, clocks)
            v["why"] += v["dtypes"][ad].pop("why")
    v["bars"] = {name: worst(v["dtypes"][ad]["says"][name] if ad in v["dtypes"] else "UNTESTED" for ad in dtypes) for name in (*BARS, "X", "M")}
    return v


def early(a):
    """After the first dtype. Every bar needs both, so nothing that fp32 says can mend one that failed or has no answer with bf16: the run ends here. One that holds on
    repeats goes on: that much can still be read."""
    v = judge(a.out, DTYPES[:1])
    print("TRS_EARLY " + json.dumps(v["bars"]), flush=True)
    if not {"FALSIFIED", "UNTESTED"} & set(v["bars"].values()):
        return 0
    v["bars"] = {k: "FALSIFIED" if o == "FALSIFIED" else "UNTESTED" for k, o in v["bars"].items()}  # a bar that held with one dtype has not held
    K.dump(a.out, "verdict.json", v | {"outcome": "STOPPED_AFTER_BF16", "licensed": False})
    return 40 if "FALSIFIED" in v["bars"].values() else 41


def reduce(a):
    v = judge(a.out, DTYPES)
    v["licensed"] = set(v["bars"].values()) == {"HELD"} and v["kernel_ratio"] is not None
    K.dump(a.out, "verdict.json", v)
    print("TRS_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 41 if "UNTESTED" in v["bars"].values() else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gate", "cause", "model", "clock", "early", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--rule")
    ap.add_argument("--adapters", choices=DTYPES)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return {"gate": gate, "cause": cause, "model": model_stage, "clock": clock, "early": early, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
