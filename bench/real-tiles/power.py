# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What does lane TRS expect, and how sure can its bars be? CPU only; every number comes from receipts in this repository.

    power.py [--out receipts/power.json]

``forecast``  what lane FTH's stand-in saved in a step of eight layers, times six, over the step lane BKA timed on the real model
``outcomes``  20,000 runs of the registered design. THE ROWS ARE THE SAMPLE: a run draws its 24 rows from BKA's eight, with replacement, and all of a
              row's runs keep that row's step. On top come the row's own saving (as far from the median as FTH's routings were), each run's own noise (how far
              BKA's four runs of that row were from their mean), and the price of a new row. ``price`` says whose: none, or what a new routing cost the eight
              layers on lane FTH's box or on lane DTH's, six draws added up for 48 layers. ``by row``: a row costs every arm and both ways the same.
              ``by run``: every run draws its own.
``approved``  the same truths under the first form of this design, where each arm's price came from the eight rows that it alone met first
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
TRUES = {0.985: (0.970, 0.975, 0.979, 0.980, 0.982, 0.984, 0.985, 0.986, 0.988, 0.990, 1.000), 0.99: (0.975, 0.979, 0.982, 0.985, 0.988, 0.989, 0.990, 0.991, 0.993, 1.000),
         1.00: (0.975, 0.990, 0.998, 1.000, 1.002, 1.010)}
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
        stack = {n: {arm: statistics.median(p["ms"] for p in cell(FTH, n, ad)["timed"] if p["arm"] == arm) for arm in ("reuse", "cap", "both")} for n in (4096, 2048)}
        cap, both = (STACKS * (stack[4096]["reuse"] - stack[4096][arm]) for arm in ("cap", "both"))
        out[ad] = {"step_ms": step, "cap_saves_ms": cap, "both_saves_ms": both, "cap/ship": 1 - cap / step, "both/cap": 1 - (both - cap) / (step - cap),
                   "cap/ship at 2,048, half the step": 1 - STACKS * (stack[2048]["reuse"] - stack[2048]["cap"]) / (step / 2),
                   "new_row_ms": {name: STACKS * float(np.median(price(box, ad))) for name, box in (("fth", FTH), ("dth", DTH))}}
        rule = json.loads((DTH / "verdict.json").read_text())["cells"]["4096"][ad]["rule"]["median"]        # over a step in which every routing was new
        out[ad]["both/cap, by DTH's own bar"] = 1 - STACKS * (1 - rule) * statistics.median(p["ms"] for p in cell(DTH, 4096, ad)["timed"] if p["arm"] == "reuse") / (step - cap)
        for name, p in out[ad]["new_row_ms"].items():
            out[ad][f"cap/ship, a new row as on {name}'s box"] = 1 - cap / (step + max(p, 0))
            out[ad][f"both/cap, a new row as on {name}'s box"] = 1 - (both - cap) / (step - cap + max(p, 0))
    return out


def one_side(r, limit, own):
    """``trs_box.bar``'s word on one reading, for many runs at once: +1 under the bar, -1 over it, 0 no answer. ``r``: runs x rows. ``own``: a run's self-pair."""
    half = r.shape[1] // 2
    under = np.stack([np.median(x, 1) <= limit for x in (r, r[:, :half], r[:, half:])])
    sound = (T.SELF_LO <= own) & (own <= T.SELF_HI)
    return np.where(sound & under.all(0), 1, np.where(sound & ~under.any(0), -1, 0))


def draw(ad, box, by_row, true, rows, times, rng, n):
    """({"new", "again"}: ratio a row, the self-pair of the arm it is read against) for ``n`` runs of one dtype."""
    ms, own = steps(ad), savings(ad)
    mean = ms.mean(1)
    dev = (ms / mean[:, None] - 1) * np.sqrt(4 / 3) * times                 # each row's mean took a quarter of the variance away
    row = rng.integers(0, 8, (n, rows))
    ratio = {"y": 1, "x": 1 - (1 - true) * own[rng.integers(0, len(own), (n, rows))]}
    extra = np.zeros(6) if box is None else price(box, ad)

    def costs(shape):
        return extra[rng.integers(0, 6, (*shape, STACKS))].sum(-1)
    shared, out = costs((n, rows, 1)), {}
    for when in T.TIMES:
        t = {arm: (mean[row] * ratio[arm])[..., None] * (1 + dev[row[..., None], rng.integers(0, 4, (n, rows, 2))]) for arm in ("x", "y")}
        if when == "new":
            t = {arm: v + (shared if by_row else costs((n, rows, 2))) for arm, v in t.items()}
        out[when] = t["x"].sum(-1) / t["y"].sum(-1)
    return out, np.median(t["y"][..., 0] / t["y"][..., 1], 1)               # of the repeats, which come last


def share(sides):
    """``trs_box.bar`` for many runs at once. ``sides``: one row a dtype and reading."""
    fails = np.any([(s == -1).all(0) for s in sides], 0)
    held = np.all([(s == 1).all(0) for s in sides], 0)
    return {"HELD": float(held.mean()), "FALSIFIED": float(fails.mean()), "UNTESTED": float((~held & ~fails).mean())}


def outcome(box, by_row, limit, true, rows, times, rng, n=N):
    sides = []
    for ad in T.DTYPES:
        reads, own = draw(ad, box, by_row, true, rows, times, rng, n)
        sides.append(np.stack([one_side(r, limit, own) for r in reads.values()]))
    return share(sides)


def approved(box, limit, true, rng, n=N):
    """The first form: repeats as here, but the second reading adds each arm's own price, the median over the eight rows it met first."""
    sides = []
    for ad in T.DTYPES:
        reads, own = draw(ad, None, True, true, 24, 1, rng, n)
        r = reads["again"]
        base = np.median(steps(ad))
        p = [np.median(price(box, ad)[rng.integers(0, 6, (n, 8, STACKS))].sum(-1), 1)[:, None] for _ in range(2)]
        sides.append(np.stack([one_side(x, limit, own) for x in (r, (r * base + p[0]) / (base + p[1]))]))
    return share(sides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, out = np.random.default_rng(0), {"runs": N, "forecast": forecast(), "outcomes": [], "approved": []}
    prices = [("none", None, True), *((f"{name}, by {how}", box, how == "row") for name, box in (("fth", FTH), ("dth", DTH)) for how in ("row", "run"))]
    for limit, rows in ((0.985, 24), (0.99, 24), (1.00, 12)):
        for name, box, by_row in prices:
            for times in (1, 5):
                for true in TRUES[limit]:
                    out["outcomes"].append({"bar": limit, "rows": rows, "price": name, "times": times, "true": true, **outcome(box, by_row, limit, true, rows, times, rng)})
    for limit in (0.985, 0.99):
        for name, box in (("fth", FTH), ("dth", DTH)):
            for true in TRUES[limit]:
                out["approved"].append({"bar": limit, "price": name, "true": true, **approved(box, limit, true, rng)})
    print(json.dumps(out["forecast"], indent=1))
    for part in ("outcomes", "approved"):
        print(part)
        for r in out[part]:
            print("bar {bar:5}  price {price:12} x{t}  true {true:5}:  HELD {HELD:.4f}  FALSIFIED {FALSIFIED:.4f}  UNTESTED {UNTESTED:.4f}".format(**r, t=r.get("times", 1)))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
