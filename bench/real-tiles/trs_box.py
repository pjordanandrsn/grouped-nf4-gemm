# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TRS: do 64-row forward tiles (``GNF4_PREFILL_TILE_MAX=64``) pay in a real Qwen3-30B-A3B training step on an RTX 5090, and does lane DTH's
rule for the input gradient (``GNF4_DGRAD_TILE_RULE=cost``) add to them? The bars are in PREREG-trs.md.

    trs_box.py gates  --out DIR       reads DIR/gate-forward and DIR/gate-backward: 0 go on, 40 the run ends here and its verdict is written
    trs_box.py model  --out DIR --model M --data F --adapters bf16|fp32       model-<dtype>.json, one load, every arm in one process
    trs_box.py clock  --out DIR --rule card_clock_timed.py                    clock.json: each arm's own steps against the card-clock floor
    trs_box.py reduce --out DIR       verdict.json: 0 when every bar was read, 41 when something was left without an answer

``--smoke`` shrinks every size so that the model stage runs on a CPU. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bucket-admission"))
import bka_box as K                                                                 # noqa: E402  lane BKA's kit: timed, grads_cos, dump

#: Both switches are read at every call, so one process runs all arms on one loaded model. ``ship`` sets nothing.
ARMS = {"ship": {}, "cap": {"GNF4_PREFILL_TILE_MAX": "64"}, "both": {"GNF4_PREFILL_TILE_MAX": "64", "GNF4_DGRAD_TILE_RULE": "cost"}}
SWITCHES = ("GNF4_PREFILL_TILE_MAX", "GNF4_DGRAD_TILE_RULE")
ORDERS = tuple(itertools.permutations(ARMS))                                        # one a group of rows, then the same backwards
ROWS = {4096: 4, 2048: 2}                                                           # rows a group: 24 of 4,096 tokens and 12 of 2,048
TIMES = ("new", "again")                                                            # a row's first run since the pass began, and its second
CHECKS, CHECK_ARMS, OPT_STEPS = 2, ("ship", "ship", "cap", "both"), 6
DTYPES, LAYERS = ("bf16", "fp32"), 48
#: name: (arm, over arm, tokens, at most)
BARS = {"C4": ("cap", "ship", 4096, 0.985), "C2": ("cap", "ship", 2048, 1.00), "B4": ("both", "cap", 4096, 0.99)}
SELF_LO, SELF_HI, COS_BAR, PEAK_BAR = 0.995, 1.005, 0.999, 32 * 2 ** 20
STOP, FLOOR_MHZ = 0.92, 2700
SEED = K.SEED


# ----------------------------------------------------------------------------------------------------------------- gates --

def kernel_ratio(gate):
    """The forward kernel alone at 4,096 tokens: the time of 64-row tiles over 128-row ones, both projections together."""
    ms = {h: sum(r["ms"] for r in gate["lengths"]["4096"] if r["height"] == h) for h in (64, 128)}
    return ms[64] / ms[128]


def gates(a):
    """Both gates' own readings, then the stop rule, before the checkpoint is fetched. An end here is an outcome with its own name, never FALSIFIED."""
    here = pathlib.Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(here / "fwd-tiles"), str(here / "dgrad-tiles")]
    import fwd_ab                                                           # lane FTH's kit
    import tiles_ab                                                         # lane DTH's
    v = {"outcome": "READ", "gates": {"forward": fwd_ab.read_gate(os.path.join(a.out, "gate-forward")),
                                      "backward": tiles_ab.read_gate(os.path.join(a.out, "gate-backward"))}, "kernel_ratio": None}
    if "UNTESTED" in v["gates"].values():
        raise SystemExit(f"TRS REFUSED: a gate had no sound reference, or its file is not whole: {v['gates']}")
    with open(os.path.join(a.out, "gate-forward", "gate.json")) as f:
        v["kernel_ratio"] = kernel_ratio(json.load(f))
    if not K.finite(v["kernel_ratio"]) or v["kernel_ratio"] <= 0:
        raise SystemExit(f"TRS REFUSED: the forward gate's times are not numbers above 0: {v['kernel_ratio']}")
    if "FALSIFIED" in v["gates"].values():
        v["outcome"] = "BITS_CHANGED"
    elif v["kernel_ratio"] > STOP:
        v["outcome"] = "STOPPED_EARLY"
    print("TRS_GATES " + json.dumps(v), flush=True)
    if v["outcome"] == "READ":
        return 0
    K.dump(a.out, "verdict.json", v | {"bars": {}, "licences": {"cap": False, "rule": False}})
    return 40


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


def cut(stream, width):
    """No text is used twice: the gradient check's rows, the row every pass starts on, and each length's own rows. ``width(n)`` is ``n`` tokens
    of a real row, or fewer in a rehearsal."""
    out, at = {}, 0
    for name, n, count in (("check", 4096, CHECKS), ("first", 4096, 1), *((n, n, len(ORDERS) * per) for n, per in ROWS.items())):
        w = width(n)
        out[name] = stream[at:at + w * count].view(count, w)
        at += w * count
    return out


def needed(width):
    return width(4096) * (CHECKS + 1) + sum(width(n) * len(ORDERS) * per for n, per in ROWS.items())


def schedule(tokens):
    """(group, pass, arm, the group's rows) in the order they run: a group's three arms in one of the six orders, then the same backwards."""
    per = ROWS[tokens]
    for g, order in enumerate(ORDERS):
        for i, arm in enumerate(order + order[::-1]):
            yield g, i, arm, range(g * per, (g + 1) * per)


def loop_body():
    """Which body of the per-expert loop this kernel runs. Some delta calls take it in every arm, and grouped-nf4-gemm#623 rewrites it."""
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
    params, g = [], torch.Generator().manual_seed(SEED)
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
        raise SystemExit(f"TRS REFUSED: enable_fast_train patched {n_fast} modules, {len(params)} trainable tensors")

    def width(n):
        return {4096: 512, 2048: 384}[n] if a.smoke else n
    rows = cut(token_stream(AutoTokenizer.from_pretrained(a.model), a.data, needed(width)).to(dev), width)
    out = {"smoke": a.smoke, "adapters": a.adapters, "layers": n_fast, "trainable": sum(p.numel() for p in params), "arms": ARMS,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if K.CUDA else "cpu", "loop": loop_body(), "checks": [], "runs": [], "optimizer_ms": None}

    def step(ids):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach()

    def run(arm, ids):
        for k in SWITCHES:
            os.environ.pop(k, None)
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

    for i, ids in enumerate(rows["check"]):                                 # not timed: the arms' gradients, and what a first run compiles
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
    for tokens in ROWS:
        for group, i, arm, mine in schedule(tokens):
            # Every pass starts from the same memory, empty but for the model, on a row that is not counted. So "new" costs an arm what a new row
            # costs, on the same rows and from the same state as the other arms.
            if K.CUDA:
                torch.cuda.empty_cache()
            run(arm, rows["first"][0][:width(tokens)])
            got = [run(arm, rows[tokens][r]) | {"tokens": tokens, "group": group, "pass": i, "row": r, "time": when} for when in TIMES for r in mine]
            out["runs"] += got
            print("TRS_PASS " + json.dumps({"tokens": tokens, "group": group, "pass": i, "arm": arm,
                                            **{when: [round(p["ms"], 1) for p in got if p["time"] == when] for when in TIMES}}), flush=True)
    for k in SWITCHES:
        os.environ.pop(k, None)
    with open("/proc/self/status" if os.path.exists("/proc/self/status") else os.devnull) as f:
        out["host_ram"] = {k: v.strip() for k, _, v in (ln.partition(":") for ln in f) if k in ("VmHWM", "RssAnon", "RssFile", "RssShmem")}
    K.dump(a.out, f"model-{a.adapters}.json", out)                          # before the optimizer, whose state may not fit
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
    """Every arm's own steps, both lengths together, against the floor. The rule is experts4bit-qlora's file, unchanged."""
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
    """Whether one run did what its arm means: every call of the step, and the tile heights the switches allow."""
    fwd, bwd = calls["forward"], calls["backward"]
    n = {k: sum(v.values()) for k, v in (("forward", fwd), ("backward", bwd))}
    n["delta"] = sum(v for k, v in calls["delta"].items() if not k.startswith("adm_"))
    if n != {"forward": 4 * layers, "backward": 2 * layers, "delta": 4 * layers}:     # two projections, each forward again in the backward
        return False
    return (bool(fwd.get("128")) if arm == "ship" else not fwd.get("128")) and (bool(bwd.get("64")) if arm == "both" else set(bwd) == {"32"})


def defects(runs, tokens, layers, arms):
    """Why these arms cannot be compared at one length, as a list; empty when they can."""
    want = [(g, i, arm, r, when) for g, i, arm, mine in schedule(tokens) for when in TIMES for r in mine]
    if [(p["group"], p["pass"], p["arm"], p["row"], p["time"]) for p in runs] != want:
        return [f"{len(runs)} runs, or not the registered rows, passes and order; {len(want)} registered"]
    bad, mine = [], [p for p in runs if p["arm"] in arms]
    if not all(K.finite(p[k]) and p[k] > 0 for p in mine for k in ("ms", "peak", "loss", "t")):
        bad.append("a time, a peak or a loss is not a finite number above 0")
    if not all(took(p, layers, p["arm"]) for p in mine):
        bad.append("a run did not take the tiles its arm means, or not every call")
    return bad


def ratio(runs, x, y, when):
    """``x`` over ``y``: each row's two runs of one kind, one from the way there and one from the way back. The rows are the sample, so the median and
    its two halves are over rows. ``self_pair``: the way there over the way back, for each of the two."""
    ms = {(p["arm"], p["row"], p["pass"] > 2): p["ms"] for p in runs if p["time"] == when}
    rows = sorted({k[1] for k in ms})
    r = [sum(ms[x, i, w] for w in (False, True)) / sum(ms[y, i, w] for w in (False, True)) for i in rows]
    half = len(rows) // 2
    return {"median": statistics.median(r), "halves": [statistics.median(r[:half]), statistics.median(r[half:])], "quartiles": statistics.quantiles(r)[::2],
            "self_pair": {arm: statistics.median(ms[arm, i, False] / ms[arm, i, True] for i in rows) for arm in (x, y)}}


def one_side(r, limit):
    """True under the bar, False over it, None when the median and its two halves do not agree."""
    sides = {v <= limit for v in (r["median"], *r["halves"])}
    return sides.pop() if len(sides) == 1 else None


def bar(reads, limit, base):
    """``reads``: {dtype: {"new": ratio, "again": ratio}}, or None for a dtype that cannot be read. The two readings of a dtype have to agree, and the arm
    it is read against (``base``) has to repeat itself in its repeats. One dtype that clearly fails is enough to fail the bar."""
    if set(reads) != set(DTYPES) or None in reads.values():
        return "UNTESTED"
    sides = [{one_side(r[when], limit) for when in TIMES} if SELF_LO <= r["again"]["self_pair"][base] <= SELF_HI else {None} for r in reads.values()]
    if {False} in sides:
        return "FALSIFIED"
    return "HELD" if all(s == {True} for s in sides) else "UNTESTED"


def worst(outcomes):
    outcomes = list(outcomes)
    return next((o for o in ("FALSIFIED", "UNTESTED") if o in outcomes), "HELD")


def same_answer(d, arm):
    """X for one dtype: one loss a row in every run of ``ship`` and of ``arm``, and the gradient's cosine on the two check rows."""
    losses = {}
    for p in d["runs"] + [c | {"tokens": "check"} for c in d["checks"]]:
        losses.setdefault((p["tokens"], p["row"]), {}).setdefault(p["arm"], set()).add(p["loss"])
    cos = {arm_: [c.get("cos") for c in d["checks"] if c["arm"] == arm_ and "cos" in c] for arm_ in ("ship", arm)}
    if any(len(v["ship"]) != 1 for v in losses.values()) or [len(v) for v in cos.values()] != [CHECKS, CHECKS] \
            or not all(K.finite(c) for v in cos.values() for c in v) or min(cos["ship"]) < COS_BAR:
        return "UNTESTED"                                                   # ship does not repeat itself, or the check is not whole
    return "HELD" if all(v[arm] == v["ship"] for v in losses.values()) and min(cos[arm]) >= COS_BAR else "FALSIFIED"


def peak_rise(d, arm):
    """M for one dtype: the highest peak of ``arm`` on a row less ``ship``'s, the worst row of both lengths."""
    top = {}
    for p in d["runs"]:
        k = p["tokens"], p["row"], p["arm"]
        top[k] = max(top.get(k, 0), p["peak"])
    return max(v - top[n, i, "ship"] for (n, i, arm_), v in top.items() if arm_ == arm)


def report(d):
    """No bar reads these: what a new row costs each arm, the backward rule over ``ship``, tile heights, and the ratios with an optimizer's step."""
    out = {}
    for n in ROWS:
        runs = [p for p in d["runs"] if p["tokens"] == n]
        ms = {arm: {when: statistics.median(p["ms"] for p in runs if p["arm"] == arm and p["time"] == when) for when in TIMES} for arm in ARMS}
        one = {"ms_median": ms, "new_row_ms": {}, "both_over_ship": {when: ratio(runs, "both", "ship", when) for when in TIMES},
               "both_over_cap": {when: ratio(runs, "both", "cap", when) for when in TIMES}, "heights": {}, "loop_share": None}
        for arm in ARMS:
            got = {(p["row"], p["pass"], p["time"]): p["ms"] for p in runs if p["arm"] == arm}
            one["new_row_ms"][arm] = statistics.median(got[r, i, "new"] - got[r, i, "again"] for r, i, when in got if when == "new")
            one["heights"][arm] = {k: {h: sum(p[k].get(h, 0) for p in runs if p["arm"] == arm) for h in ("16", "32", "64", "128")} for k in ("forward", "backward")}
        ship = [p["delta"] for p in runs if p["arm"] == "ship"]
        one["loop_share"] = sum(c.get("loop", 0) for c in ship) / sum(v for c in ship for k, v in c.items() if not k.startswith("adm_"))
        if d.get("optimizer_ms"):
            opt = statistics.median(d["optimizer_ms"])
            one["with_optimizer"] = {f"1 step in {m}": {arm: (m * ms[arm]["new"] + opt) / (m * ms["ship"]["new"] + opt) for arm in ("cap", "both")} for m in (1, 4)}
        out[str(n)] = one
    return out


def load(out, ad):
    """One dtype's file, and why it cannot be used."""
    try:
        with open(os.path.join(out, f"model-{ad}.json")) as f:
            d = json.load(f)
        if d["smoke"] is not False or d["adapters"] != ad or d["layers"] != LAYERS or d["arms"] != ARMS:
            return None, f"model-{ad}.json is a smoke file, or not the registered dtype, layers or arms"
        return d, None
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"model-{ad}.json cannot be read: {type(e).__name__}"


def read(d, ad, clocks):
    """Everything one dtype says: each bar's two ratios, X and M for each arm, and why something cannot be read."""
    one = {"loop": d.get("loop"), "bars": {}, "X": {}, "M": {}, "why": []}
    for name, (x, y, tokens, _) in BARS.items():
        try:
            runs = [p for p in d["runs"] if p["tokens"] == tokens]
            why = defects(runs, tokens, d["layers"], (x, y))
            why += [f"the card's clock during {arm}'s steps: {clocks.get(f'{ad}/{arm}', {}).get('verdict')}" for arm in (x, y)
                    if clocks.get(f"{ad}/{arm}", {}).get("verdict") != "PASS"]
            one["bars"][name] = None if why else {when: ratio(runs, x, y, when) for when in TIMES}
        except (KeyError, TypeError, AttributeError, IndexError, ValueError) as e:
            one["bars"][name], why = None, [f"cannot be read: {type(e).__name__}: {e}"]
        one["why"] += [f"{ad} {name}: {w}" for w in why]
    for arm in ("cap", "both"):
        try:
            whole = not any(defects([p for p in d["runs"] if p["tokens"] == n], n, d["layers"], ("ship", arm)) for n in ROWS)
            one["X"][arm] = same_answer(d, arm) if whole else "UNTESTED"
            one["M"][arm] = peak_rise(d, arm) if whole else None
        except (KeyError, TypeError, AttributeError, IndexError, ValueError):
            one["X"][arm], one["M"][arm] = "UNTESTED", None
    try:
        one["reported"] = report(d)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, ZeroDivisionError, statistics.StatisticsError) as e:
        one["reported"] = f"cannot be read: {type(e).__name__}: {e}"
    return one


def reduce(a):
    v = {"outcome": "READ", "why": [], "bars": {}, "dtypes": {}}
    with open(os.path.join(a.out, "gate-forward", "gate.json")) as f:
        v["kernel_ratio"] = kernel_ratio(json.load(f))
    try:
        with open(os.path.join(a.out, "clock.json")) as f:
            clocks = json.load(f)
    except (OSError, ValueError):
        clocks = {}
    for ad in DTYPES:
        d, why = load(a.out, ad)
        if why:
            v["why"].append(why)
        else:
            v["dtypes"][ad] = read(d, ad, clocks)
            v["why"] += v["dtypes"][ad].pop("why")
    whole = set(v["dtypes"]) == set(DTYPES)
    for name, (_, base, _, limit) in BARS.items():
        v["bars"][name] = bar({ad: one["bars"][name] for ad, one in v["dtypes"].items()}, limit, base)
    for arm in ("cap", "both"):
        v["bars"][f"X_{arm}"] = worst(one["X"][arm] for one in v["dtypes"].values()) if whole else "UNTESTED"
        rises = [one["M"][arm] for one in v["dtypes"].values()]
        v["bars"][f"M_{arm}"] = "UNTESTED" if not whole or None in rises else "HELD" if max(rises) <= PEAK_BAR else "FALSIFIED"
    held = lambda *names: all(v["bars"][n] == "HELD" for n in names)                                # noqa: E731
    v["licences"] = {"cap": held("C4", "C2", "X_cap", "M_cap")}             # decided without B4 or any run of ``both``
    v["licences"]["rule"] = v["licences"]["cap"] and held("B4", "X_both", "M_both")
    K.dump(a.out, "verdict.json", v)
    print("TRS_VERDICT " + json.dumps(v, indent=1), flush=True)
    return 41 if "UNTESTED" in v["bars"].values() else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gates", "model", "clock", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--rule")
    ap.add_argument("--adapters", choices=DTYPES)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return {"gates": gates, "model": model_stage, "clock": clock, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
