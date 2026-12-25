# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How sure can lane DTH's time bars be? Resamples the noise of lane GRT's own steps (``../device-routes/receipts/grt-5090-1``). CPU only.

    noise.py [--out receipts/noise.json]

A GRT step took its routing's time and some noise on top. Its routing is replayed from the seed. The time ``reuse`` and ``host`` need is fitted to
the padded rows of that routing (both adapter dtypes and lengths apart), and what is left over is the noise, with whatever the fit misses still in it.
Only those two arms are used: the prototype's are quieter. A simulated block takes ten steps in a row from that series, so a slow stretch stays one.

``own``     every step draws its own routing: the steps as they were, fit and noise
``shared``  the ten steps of a block share one: the noise alone
The arms, the order, the bars and the drift rule are ``tiles_ab.py``'s. ``true`` is how much time the rule's arm really takes over ``reuse``'s.
"""
import argparse
import json
import pathlib

import numpy as np

import tiles_ab as T

G, GRT, N = T.G, pathlib.Path(__file__).resolve().parents[1] / "device-routes/receipts/grt-5090-1", 20000


def padded_rows(q, routes, tokens, dtype):
    """The rows ``reuse``'s delta works on, over all layers of one step."""
    total = 0
    for ids in routes:
        n = [c for c in np.bincount(ids.numpy(), minlength=128).tolist() if c]
        total += (sum(g * w for g, w in q._pad_buckets(n)[1]) if T.DELTA_PATH[tokens] == "padded_bucketed"
                  else q._ladder_up(len(n)) * q._ladder_up(max(n)) if dtype == "fp32" else len(n) * max(n))
    return total


def series(tokens, dtype):
    """The 96 timed steps of ``reuse`` and ``host`` in one GRT cell, in order, over their arm's mean: with the routing's share, and without it."""
    import nf4_qlora as q
    import torch
    steps = sorted(json.loads((GRT / f"layers-{tokens}.json").read_text())["cells"][dtype]["timed"], key=lambda p: (p["block"], p["pos"]))
    g = torch.Generator().manual_seed(597 + T.DTYPES.index(dtype))

    def routes():
        return G.fresh_routing(torch, g, 128, tokens, 8)
    for _ in range(1 + G.DRAWS):
        routes()
    x = np.array([padded_rows(q, routes(), tokens, dtype) for _ in steps], float)
    y, arm = np.array([p["ms"] for p in steps]), np.array([p["arm"] for p in steps])
    own, left, r2 = np.empty(len(y)), np.empty(len(y)), {}
    for a in ("host", "reuse"):
        i = arm == a
        slope, at0 = np.polyfit(x[i], y[i], 1)
        own[i], left[i] = y[i] / y[i].mean(), y[i] / (at0 + slope * x[i])
        r2[a] = 1 - (y[i] - at0 - slope * x[i]).var() / y[i].var()
    both = np.isin(arm, ("host", "reuse"))
    return {"own": own[both], "shared": left[both], "r2": r2["reuse"], "sd": {
        "own": float(own[arm == "reuse"].std()), "shared": float(left[arm == "reuse"].std())}}


def outcome(noise, how, true, limit, times, rng, blocks=T.BLOCKS):
    """The share of ``N`` runs that end HELD, FALSIFIED and UNTESTED, when both adapter dtypes have to hold and the noise is ``times`` GRT's."""
    drift, over = np.zeros(N, bool), np.zeros(N, bool)
    at = {arm: np.array([[p for p, m in enumerate(T.order_of(b)) if m == arm] for b in range(blocks)]) for arm in ("reuse", "reuse_dgrad")}
    for dtype in T.DTYPES:
        s = 1 + times * (noise[dtype][how] - 1)
        start = rng.integers(0, len(s) - 9, (N, blocks))
        ms = {arm: s[start[..., None] + at[arm]] * (true if arm == "reuse_dgrad" else 1) for arm in at}
        for v in ms.values():
            pair = np.median(v[..., 0] / v[..., 1], 1)
            drift |= (pair < T.SELF_LO) | (pair > T.SELF_HI)
        over |= np.median(ms["reuse_dgrad"].sum(2) / ms["reuse"].sum(2), 1) > limit
    return {"HELD": float((~drift & ~over).mean()), "FALSIFIED": float((~drift & over).mean()), "UNTESTED": float(drift.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    noise, rng, out = {n: {d: series(n, d) for d in T.DTYPES} for n in (512, 4096)}, np.random.default_rng(0), {"runs": N, "noise": {}, "outcomes": []}
    for n, cells in noise.items():
        out["noise"][n] = {d: {"r2": c["r2"], "sd": c["sd"]} for d, c in cells.items()}
    for source, how, limit, trues, scales in ((512, "own", 1.01, (1.0, 1.003, 1.02), (1,)), (512, "shared", 1.01, (1.0, 1.003, 1.006, 1.015, 1.02), (1, 2, 3)),
                                              (4096, "shared", 1.01, (1.0, 1.003, 1.006, 1.015, 1.02), (1, 2, 3)),
                                              (4096, "own", 0.97, (0.95, 0.96, 0.98, 0.99), (1, 2, 3))):
        for times in scales:
            for true in trues:
                out["outcomes"].append({"noise_of": source, "routing": how, "times": times, "bar": limit, "true": true,
                                        **outcome(noise[source], how, true, limit, times, rng)})
    for n, c in out["noise"].items():
        print(n, {d: f"R2 {v['r2']:.2f}, sd {100 * v['sd']['own']:.2f} % -> {100 * v['sd']['shared']:.2f} %" for d, v in c.items()})
    for r in out["outcomes"]:
        print("{noise_of:5} {routing:7} noise x{times}, bar {bar}, true {true:5}:  HELD {HELD:.4f}  FALSIFIED {FALSIFIED:.4f}  UNTESTED {UNTESTED:.4f}".format(**r))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
