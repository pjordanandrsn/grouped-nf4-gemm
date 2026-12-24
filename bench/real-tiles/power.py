# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What does lane TRS expect, and how sure can its bars be? CPU only; every number comes from receipts in this repository.

    power.py [--out receipts/power.json]

``forecast``  what lane FTH's stand-in saved in a step of eight layers, times six, over the step lane BKA timed on the real model
``outcomes``  20,000 runs of the registered design. THE ROWS ARE THE SAMPLE: a run draws its rows from BKA's eight, with replacement, and all of a row's
              runs keep that row's step. On top come the row's own saving (as far from the median as FTH's routings were), each run's own noise (how far
              BKA's four runs of that row were from their mean), and what a new row costs. ``box`` says whose: none, or what a new routing cost the eight
              layers on lane FTH's box or on lane DTH's, six draws added up for 48 layers. ``who`` says which runs pay it (see ``WHO``).
              ``true`` is the ratio on the repeats, ``new`` what it comes to on new rows with fp32 adapters. A HELD with ``new`` over the bar is wrong.
``edge``      the same with ``new`` just over the bar: how often a pass is wrong
``lost``      a share of what ``cap`` saves does not show on a new row with fp32 adapters: the card waits for the host there. ``cap`` then pays that much more for
              one than ``ship``. How often the price check refuses the run, and what is said if not
In a run's words, ``passes`` is HELD and HELD_ON_REPEATS together: the bar holds with one price of a new row in both arms.
The readings, the halves, the self-pairs, the price and the bars are ``trs_box.py``'s; ``test_trs_power.py`` holds the two to each other.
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
#: Who pays for a new row. ``row``: every run since the cache was emptied, all the same. ``run``: the same runs, each its own draw. ``half``: that with half
#: the scatter. ``first``: only the first run the process ever does of the row. The design never empties the cache between a row's runs, so in all four
#: exactly one run pays, the row's first. ``arm``: the row is new to each arm, so the other arm's first run pays as well, which the design does not allow for.
WHO = ("row", "run", "half", "first", "arm")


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


def on_new_rows(true, box, ad="fp32", tokens=4096, more=0.0):
    """What ``true`` on the repeats comes to on new rows: the same milliseconds out of a longer step. ``more``: what ``cap`` pays on top, over that step."""
    step = float(np.median(steps(ad))) * tokens / 4096                      # at 2,048 tokens nobody timed the step: half the longer one
    return (true if box is None else 1 - (1 - true) * step / (step + STACKS * float(price(box, ad, tokens).mean()))) + more


def draw(ad, box, who, true, tokens, times, rng, n, more=0.0):
    """The times of ``n`` runs of one dtype at one length: {(arm, "first" or "again"): runs x rows x its runs}, NaN where an arm does not run a row."""
    ms, own, (both, extra) = steps(ad) * tokens / 4096, savings(ad), T.PLAN[ad, tokens]
    mean, rows = ms.mean(1), both + extra
    dev = (ms / mean[:, None] - 1) * np.sqrt(4 / 3) * times                 # each row's mean took a quarter of the variance away
    row, plan = rng.integers(0, 8, (n, rows)), list(T.schedule(ad, tokens))
    paid = np.zeros(6) if box is None else price(box, ad, tokens)
    share_ = {"cap": 1 - (1 - true) * own[rng.integers(0, len(own), (n, rows))], "ship": np.ones((n, rows))}
    above = more * (np.median(ms) + STACKS * paid.mean())

    def cost():
        x = paid[rng.integers(0, 6, (n, STACKS))].sum(-1)
        return (x + STACKS * paid.mean()) / 2 if who == "half" else x
    out = {(arm, when): np.full((n, rows, k), np.nan) for arm in T.ARMS for when, k in (("first", 1), ("again", 2))}
    for i, todo in plan:
        met = set()
        for arm, when in todo:
            t = mean[row[:, i]] * share_[arm][:, i] * (1 + dev[row[:, i], rng.integers(0, 4, n)])
            if not met or (who == "arm" and arm not in met):
                t = t + cost() + above * (arm == "cap")
            met.add(arm)
            at = out[arm, when][:, i]
            at[:, 0 if np.isnan(at[0, 0]) else 1] = t
    return out


def readings(t, both):
    """``trs_box.reading`` for many runs at once: each row's ratio on repeats, on new rows, and on those with each arm's own price; the gap between the arms' prices, and ``ship``'s self-pair."""
    again = {arm: np.where(np.isnan(x[..., 1]), x[..., 0], x.mean(-1)) for arm, x in ((arm, t[arm, "again"]) for arm in T.ARMS)}
    cost = {arm: t[arm, "first"][..., 0] - again[arm] for arm in T.ARMS}
    led = {arm: cost[arm][:, ~np.isnan(cost[arm][0])] for arm in T.ARMS}
    p, own = middle(np.concatenate(list(led.values()), 1))[:, None], {arm: middle(x)[:, None] for arm, x in led.items()}
    ship, cap = again["ship"][:, :both], again["cap"][:, :both]
    pair = t["ship", "again"][:, :both]
    return ({"again": cap / ship, "new": (cap + p) / (ship + p), "own": (cap + own["cap"]) / (ship + own["ship"])},
            (own["cap"] - own["ship"])[:, 0] / (np.median(ship, 1) + p[:, 0]), middle(pair[..., 0] / pair[..., 1]))


def one_bar(r, gap, own, limit, apart):
    """``trs_box.bar`` for many runs at once, as places in ``trs_box.WORDS``."""
    half = r["again"].shape[1] // 2
    under = np.stack([middle(x) <= limit for w in T.READINGS for x in (r[w], r[w][:, :half], r[w][:, half:])])
    ok = (T.SELF_LO <= own) & (own <= T.SELF_HI) & (np.abs(gap) <= apart)
    fails, unread, repeats, held = range(4)
    return np.where(ok & under.all(0), np.where(middle(r["own"]) <= limit, held, repeats), np.where(ok & ~under.any(0), fails, unread))


def share(sides):
    """``trs_box.worst`` for many runs at once. ``sides``: one row a dtype."""
    word = np.stack(sides).min(0)
    out = {w: float((word == i).mean()) for i, w in enumerate(T.WORDS)}
    return out | {"passes": out["HELD"] + out["HELD_ON_REPEATS"]}


def outcome(box, who, name, true, times, rng, n=N, more=0.0):
    (tokens, limit, apart), sides, seen = T.BARS[name], [], {}
    for ad in T.DTYPES:
        r, gap, own = readings(draw(ad, box, who, true, tokens, times, rng, n, more if ad == "fp32" else 0.0), T.PLAN[ad, tokens][0])
        sides.append(one_bar(r, gap, own, limit, apart))
        seen[ad] = {"gap_sd": float(gap.std()), "refused_by_price": float((np.abs(gap) > apart).mean())}
    return {"new": on_new_rows(true, box, "fp32", tokens, more), **share(sides), **seen["fp32"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, out, boxes = np.random.default_rng(0), {"runs": N, "forecast": forecast(), "outcomes": [], "edge": [], "lost": []}, (("fth", FTH), ("dth", DTH))
    for bar, (tokens, limit, _) in T.BARS.items():
        for name, box, who in (("none", None, "first"), *((name, box, who) for name, box in boxes for who in WHO)):
            for true in TRUES[tokens]:
                for times in (1, 5) if who == "first" else (1,):
                    out["outcomes"].append({"bar": bar, "box": name, "who": who, "times": times, "true": true, **outcome(box, who, bar, true, times, rng)})
        for name, box in boxes:
            for lost in (0, 0.1, 0.25, 0.5, 1):
                more = lost * (1 - on_new_rows(0.979, box, "fp32", tokens))
                out["lost"].append({"bar": bar, "box": name, "true": 0.979, "lost": lost, "more": more, **outcome(box, "first", bar, 0.979, 1, rng, more=more)})
    for name, box in boxes:
        for over in (0, 0.0005, 0.001, 0.002):
            true = 1 - (1 - T.BARS["C4"][1] - over) * (1 - 0.5) / (1 - on_new_rows(0.5, box))
            out["edge"].append({"bar": "C4", "box": name, "over": over, "true": true, **outcome(box, "first", "C4", true, 1, rng)})
    print(json.dumps(out["forecast"], indent=1))
    for part in ("outcomes", "edge", "lost"):
        print(part)
        for r in out[part]:
            print("{bar} {box:4} {w:5} x{t}  true {true:.4f} new {new:.4f} lost {m:.2f}:  passes {passes:.4f}  HELD {HELD:.4f}  FALSIFIED {FALSIFIED:.4f}  UNTESTED {UNTESTED:.4f}  price check refuses "
                  "{refused_by_price:.4f}, its sd {gap_sd:.4f}".format(**r, w=r.get("who", "first"), t=r.get("times", 1), m=r.get("lost", 0)))
    if a.out:
        lists = {k: "[\n" + ",\n".join(map(json.dumps, v)) + "\n]" if isinstance(v, list) else json.dumps(v, indent=1) for k, v in out.items()}      # a line a row
        pathlib.Path(a.out).write_text("{" + ",\n".join(f'"{k}": {v}' for k, v in lists.items()) + "}\n")


if __name__ == "__main__":
    sys.exit(main())
