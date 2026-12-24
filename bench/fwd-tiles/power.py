# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How sure can lane FTH's bars be? Resamples the noise of the two RTX 5090 boxes that ran this stack before. CPU only.

    power.py [--out receipts/power.json]

``grt-512``, ``grt-4096``            lane GRT's steps, each on its own routing, with the routing's share fitted out (``../dgrad-tiles/noise.py``): what the
                                     fit misses is still in there, so this noise is on the high side. A block is eight steps in a row of that series
``dth-512``, ``-1024``, ``-2048``    lane DTH's blocks of ten steps on one routing, each step over its arm's mean and its block's. A block here is
                                     eight steps in a row of one of those, so what drifted within a block there drifts here
The arms' places, the medians, the rule for the readings that have to agree and the bars are ``fwd_ab.py``'s. ``true`` is how much time ``cap`` really takes over ``reuse``.
8,192 tokens were never timed: their noise is a guess, which is why every row is there with twice the noise too.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

import fwd_ab as F

HERE, N = pathlib.Path(__file__).resolve().parent, 20000
DTH, SAME = HERE.parent / "dgrad-tiles/receipts/dth-5090-1", ("reuse", "reuse_dgrad", "reuse_tiles", "reuse_both")
TRUES = {0.98: (0.96, 0.965, 0.97, 0.975, 0.985, 0.99, 1.0), 1.0: (0.96, 0.98, 0.985, 0.99, 0.995, 1.01, 1.02)}


def dth(tokens, dtype):
    """20 rows of ten steps, each 1 plus its noise."""
    steps = json.loads((DTH / f"layers-{tokens}.json").read_text())["cells"][dtype]["timed"]
    ms, arm = np.zeros((20, 10)), np.empty((20, 10), object)
    for p in steps:
        ms[p["block"], p["pos"]], arm[p["block"], p["pos"]] = p["ms"], p["arm"]
    for a in np.unique(arm.astype(str)):
        ms[arm == a] /= ms[arm == a].mean()
    ms /= ms.mean(1, keepdims=True)
    return 1 + (ms - 1) * np.sqrt(10 / 9)                                   # the block's own mean took a tenth of the variance away


def grt(tokens, dtype):
    from importlib import import_module
    s = import_module("noise").series(tokens, dtype)["shared"]             # ../dgrad-tiles, on the path through fwd_ab
    return np.stack([s[i:i + 8] for i in range(len(s) - 7)])


SOURCES = {**{f"grt-{n}": (grt, n) for n in (512, 4096)}, **{f"dth-{n}": (dth, n) for n in (512, 1024, 2048)}}


def outcome(noise, limit, true, times, rng):
    """The share of ``N`` runs that end HELD, FALSIFIED and UNTESTED, and would end UNTESTED by lane DTH's rule, by which each arm has to repeat
    itself within 1 %. ``noise``: {dtype: rows of steps, each 1 plus noise}."""
    fails, split, old, half = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, bool), F.BLOCKS // 2
    at = {arm: np.array([[p for p, m in enumerate(F.order_of(b)) if m == arm] for b in range(F.BLOCKS)]) for arm in ("reuse", "cap")}
    for s in noise.values():
        row, first = rng.integers(0, len(s), (N, F.BLOCKS)), rng.integers(0, s.shape[1] - 7, (N, F.BLOCKS))
        ms = {arm: (1 + times * (s[row[..., None], first[..., None] + k] - 1)) * (true if arm == "cap" else 1) for arm, k in at.items()}
        for v in ms.values():
            own = np.median(v[..., 0] / v[..., 1], 1)
            old |= (own < 0.99) | (own > 1.01)
        r = ms["cap"].sum(2) / ms["reuse"].sum(2)
        over = np.stack([np.median(x, 1) > limit for x in (r, *(ms["cap"][..., i] / ms["reuse"][..., i] for i in (0, 1)), r[:, :half], r[:, half:])])
        fails |= over.all(0)
        split |= over.any(0) & ~over.all(0)
    return {"HELD": float((~fails & ~split).mean()), "FALSIFIED": float(fails.mean()), "UNTESTED": float((~fails & split).mean()),
            "UNTESTED_by_dth_rule": float(old.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    rng, out = np.random.default_rng(0), {"runs": N, "sd_pct": {}, "outcomes": []}
    noise = {name: {d: fn(n, d) for d in F.DTYPES} for name, (fn, n) in SOURCES.items()}
    for name, cells in noise.items():
        out["sd_pct"][name] = {d: round(100 * float(s.std()), 3) for d, s in cells.items()}
        for limit, trues in TRUES.items():
            for times in (1, 2):
                for true in trues:
                    out["outcomes"].append({"noise_of": name, "times": times, "bar": limit, "true": true, **outcome(cells, limit, true, times, rng)})
    print(json.dumps(out["sd_pct"]))
    for r in out["outcomes"]:
        print("{noise_of:9} x{times}, bar {bar:4}, true {true:5}:  HELD {HELD:.4f}  FALSIFIED {FALSIFIED:.4f}  UNTESTED {UNTESTED:.4f}  (lane DTH's rule: {UNTESTED_by_dth_rule:.4f})".format(**r))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
