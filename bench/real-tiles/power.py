# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What does lane TRS expect, and how sure can its bars be? CPU only; every number comes from receipts in this repository.

    power.py [--out receipts/power.json]

``forecast``  what lane FTH's stand-in saved in a step of eight layers, times six, over the step lane BKA timed on the real model
``outcomes``  20,000 runs of the registered design. THE ROWS ARE THE SAMPLE: a run draws its rows from BKA's eight, with replacement, and all of a row's
              runs keep that row's step. On top come the row's own saving (as far from the median as FTH's routings were), each run's own noise (how far
              BKA's four runs of that row were from their mean), and the cost of a new row. ``price`` says whose: none, or what a new routing cost the
              eight layers on lane FTH's box or on lane DTH's, six draws added up for 48 layers. ``by row``: a row costs both arms and every run the
              same. ``by run``: every run draws its own. ``half``: by run, with half the spread. ``true`` is the ratio on the repeats, ``new`` is what it
              comes to on new rows with fp32 adapters. A HELD with ``new`` over the bar is a wrong answer.
``edge``      the same for C4 with ``new`` set to the bar and to just over it: how often a pass is wrong
The readings, the halves, the self-pairs and the bars are ``trs_box.py``'s; ``test_trs_power.py`` holds the two to each other.
"""
import argparse
import json
import pathlib
import statistics
import sys

import numpy as np

import trs_box as T

HERE, N = pathlib.Path(__file__).resolve().parent, 20000
BKA, FTH, DTH = (HERE.parent / p for p in ("bucket-admission/receipts/bka-5090-1", "fwd-tiles/receipts/fth-5090-1-r1", "dgrad-tiles/receipts/dth-5090-1"))
TRUES = {4096: (0.970, 0.975, 0.979, 0.980, 0.982, 0.984, 0.985, 0.986, 0.988, 0.990, 1.000), 2048: (0.979, 0.990, 0.998, 1.000, 1.002, 1.010)}
STACKS = T.LAYERS // 8                                                      # FTH's and DTH's step has eight layers


def cell(folder, tokens, ad):
    return json.loads((folder / f"layers-{tokens}.json").read_text())["cells"][ad]


def steps(ad):
    """BKA's shipped step at 4,096 tokens: eight rows by four runs, in ms."""
    pres = json.loads((BKA / f"model-{ad}.json").read_text())["presentations"]
    return np.array([[p["ms"] for p in pres if (p["shape"], p["arm"], p["row"]) == ("packed", "off", i)] for i in range(8)])


def price(box, ad, tokens=4096):
    """What a new routing cost eight layers, six draws, in ms. On DTH's box no arm ran a routing twice: the second arm's step stands for the repeat."""
    p = {(x["draw"], x["arm"]): x["ms"] for x in cell(box, tokens, ad)["paired"]}
    return np.array([p[d, "reuse"] - p[d, "again" if box is FTH else "reuse_dgrad"] for d in range(6)])


def savings(ad):
    """How far each routing's own ``cap`` over ``reuse`` was from the median, as a share of the saving."""
    ms = {}
    for p in cell(FTH, 4096, ad)["timed"]:
        ms[p["block"], p["arm"]] = ms.get((p["block"], p["arm"]), 0) + p["ms"]
    r = np.array([ms[b, "cap"] / ms[b, "reuse"] for b in range(24)])
    return (1 - r) / (1 - np.median(r))


def forecast():
    out = {}
    for ad in T.DTYPES:
        step = float(np.median(steps(ad)))
        saves = {n: STACKS * float(np.subtract(*(statistics.median(p["ms"] for p in cell(FTH, n, ad)["timed"] if p["arm"] == arm) for arm in ("reuse", "cap")))) for n in (4096, 2048)}
        out[ad] = {"step_ms": step, "cap_saves_ms": saves[4096], "cap/ship": 1 - saves[4096] / step, "cap/ship at 2,048, half the step": 1 - saves[2048] / (step / 2),
                   "new_row_ms": {name: STACKS * float(np.median(price(box, ad))) for name, box in (("fth", FTH), ("dth", DTH))}}
        for name, p in out[ad]["new_row_ms"].items():
            out[ad][f"cap/ship, a new row as on {name}'s box"] = 1 - saves[4096] / (step + max(p, 0))
    return out


def middle(x):
    """``trs_box.middle`` along the rows, for many runs at once."""
    k = int(T.TRIM * x.shape[1])
    return np.sort(x, 1)[:, k:x.shape[1] - k].mean(1)


def one_side(r, limit, own):
    """``trs_box.bar``'s word on one reading, for many runs at once: +1 under the bar, -1 over it, 0 no answer. ``r``: runs x rows. ``own``: a run's self-pair."""
    half = r.shape[1] // 2
    under = np.stack([middle(x) <= limit for x in (r, r[:, :half], r[:, half:])])
    sound = (T.SELF_LO <= own) & (own <= T.SELF_HI)
    return np.where(sound & under.all(0), 1, np.where(sound & ~under.any(0), -1, 0))


def on_new_rows(true, box, ad="fp32"):
    """What ``true`` on the repeats comes to on new rows: the same milliseconds out of a longer step."""
    step = float(np.median(steps(ad)))
    return true if box is None else 1 - (1 - true) * step / (step + STACKS * float(price(box, ad).mean()))


def draw(ad, box, how, true, tokens, times, rng, n):
    """({"new", "again"}: ratio a row, ``ship``'s self-pair) for ``n`` runs of one dtype."""
    ms, own, rows, count = steps(ad), savings(ad), T.rows_of(ad, tokens), {"new": T.PLAN[ad, tokens][1], "again": 2}
    mean = ms.mean(1)
    dev = (ms / mean[:, None] - 1) * np.sqrt(4 / 3) * times                 # each row's mean took a quarter of the variance away
    row = rng.integers(0, 8, (n, rows))
    share_ = {"cap": 1 - (1 - true) * own[rng.integers(0, len(own), (n, rows))], "ship": 1}
    extra = np.zeros(6) if box is None else price(box, ad)

    def costs(shape):
        x = extra[rng.integers(0, 6, (*shape, STACKS))].sum(-1)
        return x if how != "half" else (x + STACKS * extra.mean()) / 2
    shared, out = costs((n, rows, 1)), {}
    for when in T.TIMES:
        t = {arm: (mean[row] * f)[..., None] * (1 + dev[row[..., None], rng.integers(0, 4, (n, rows, count[when]))]) for arm, f in share_.items()}
        if when == "new":
            t = {arm: v + (shared if how == "row" else costs(v.shape)) for arm, v in t.items()}
        out[when] = t["cap"].mean(-1) / t["ship"].mean(-1)
    return out, middle(t["ship"][..., 0] / t["ship"][..., -1])              # of the repeats, which come last


def share(sides):
    """``trs_box.bar`` for many runs at once. ``sides``: one row a dtype and reading."""
    fails = np.any([(s == -1).all(0) for s in sides], 0)
    held = np.all([(s == 1).all(0) for s in sides], 0)
    return {"HELD": float(held.mean()), "FALSIFIED": float(fails.mean()), "UNTESTED": float((~held & ~fails).mean())}


def outcome(box, how, name, true, times, rng, n=N):
    (tokens, limit), sides = T.BARS[name], []
    for ad in T.DTYPES:
        reads, own = draw(ad, box, how, true, tokens, times, rng, n)
        sides.append(np.stack([one_side(r, limit, own) for r in reads.values()]))
    return share(sides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, out = np.random.default_rng(0), {"runs": N, "forecast": forecast(), "outcomes": [], "edge": []}
    prices = [("none", None, "row"), *((f"{name}, {how if how == 'half' else 'by ' + how}", box, how) for name, box in (("fth", FTH), ("dth", DTH)) for how in ("row", "run", "half"))]
    for bar, (tokens, _) in T.BARS.items():
        for name, box, how in prices:
            for times in (1, 5):
                for true in TRUES[tokens]:
                    out["outcomes"].append({"bar": bar, "price": name, "times": times, "true": true, "new": on_new_rows(true, box), **outcome(box, how, bar, true, times, rng)})
    for name, box in (("fth", FTH), ("dth", DTH)):
        for over in (0, 0.0005, 0.001, 0.002):
            new = T.BARS["C4"][1] + over
            true = 1 - (1 - new) * (1 - 0.5) / (1 - on_new_rows(0.5, box))
            out["edge"].append({"price": f"{name}, by run", "over": over, "true": true, "new": on_new_rows(true, box), **outcome(box, "run", "C4", true, 1, rng)})
    print(json.dumps(out["forecast"], indent=1))
    for part in ("outcomes", "edge"):
        print(part)
        for r in out[part]:
            print("{b}  price {price:12} x{t}  true {true:.4f}, new {new:.4f}:  HELD {HELD:.4f}  FALSIFIED {FALSIFIED:.4f}  UNTESTED {UNTESTED:.4f}".format(**r, b=r.get("bar", "C4"), t=r.get("times", 1)))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
