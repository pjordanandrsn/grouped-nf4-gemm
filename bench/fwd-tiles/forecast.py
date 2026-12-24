# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What lane FTH expects before it runs, and what share of a real training step the cap could touch. CPU only; every number comes from receipts.

    forecast.py --e4b CHECKOUT --out receipts/forecast.json       CHECKOUT: an experts4bit-qlora clone that has commit ``E4B``

``cards``    July 2026's sweep (``bench/phase2/arch/sweep_20260715``, uniform groups): what a 128-row forward tile costs over a 64-row one, card by card
``lane``     the four lengths, bf16 and fp32: the step of ``cap`` over ``reuse``
``recipes``  experts4bit-qlora's profiled 5090 training steps: how much of the wall time the cap could save
The weak number is the 5090's ratio: an older kernel, and groups all of one size.
"""
import argparse
import collections
import json
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "kernel"), str(ROOT / "bench/dgrad-tiles")]
E4B = "7fb83832e5c2cdd32de70c72a866a19eb78b2f95"
TC1, BIX = "bench/h2h-2026-10-02/tc1/receipts", "bench/bix/receipts/bix-5090-1/speed.json"
PROFILES = {"packed, 1 x 4,096 tokens, 4 micro-batches": ("tc1-5090-133", True), "short rows, 2 a micro-batch, 4 micro-batches": ("tc1-5090-125", False),
            "short rows again, another box": ("tc1-5090-141", False)}
PAIRS, STACK_PAIRS, PROJ = 48 * 2 * 4, 16, ("gate_up", "down")                      # a gate_up and a down call: per training step, per step of the stack


def cards():
    """{card: {model and projection: [rows a group, us per 64-row tile, us per 128-row tile]}} at the config the forward uses today."""
    out = {}
    for f in sorted((ROOT / "bench/phase2/arch/sweep_20260715").glob("*/hw_matrix.json")):
        d = json.loads(f.read_text())
        for x in d["cells"]:
            ms = {c["block_m"]: c["ms"] for c in x["combos"]["V1G1_regLUT"]["configs"]
                  if c["status"] == "ok" and (c["block_n"], c["warps"], c["stages"]) == (128, 4, 3)}
            rows = x["tokens"] // x["E"]
            out.setdefault(d["env"]["gpu"], {})[f"{x['model'].split('/')[-1]} {x['proj']}"] = [
                rows, *(round(1e3 * ms[h] / (x["E"] * -(-rows // h)), 3) for h in (64, 128))]
    return out


def tiles(sizes, h):
    return sum(-(-c // h) for c in sizes)


def inputs(repo):
    """Everything the forecast is made of, as it stands in the receipts."""
    import torch

    import nf4_grouped as ng
    import tiles_ab as T

    def show(path):
        return json.loads(subprocess.run(["git", "-C", repo, "show", f"{E4B}:{path}"], check=True, capture_output=True).stdout)

    def names(folder):
        return subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", E4B, folder], check=True, capture_output=True, text=True).stdout.split()
    out = {"e4b": E4B, "cards": cards(), "lane_tiles": {}, "real_tiles": {}, "profiles": {}, "stack_ms": {}}
    g = torch.Generator().manual_seed(606)
    for n in (1536, 2048, 4096, 8192):
        calls = [[int(c) for c in torch.bincount(ids, minlength=128) if c] for _ in range(6) for ids in T.G.fresh_routing(torch, g, 128, n, 8)]
        assert {ng._prefill_block_m_cost(s) for s in calls} == {128}
        out["lane_tiles"][str(n)] = [statistics.fmean(tiles(s, h) for s in calls) for h in (64, 128)]
    for box, tokens, folder in (("dth-5090-1", 2048, "dgrad-tiles"), ("grt-5090-1", 4096, "device-routes")):
        cells = json.loads((ROOT / f"bench/{folder}/receipts/{box}/layers-{tokens}.json").read_text())["cells"]
        out["stack_ms"][str(tokens)] = {ad: statistics.median(p["ms"] for p in c["timed"] if p["arm"] == "reuse") for ad, c in cells.items()}
    calls = []                                                              # the real router: 8 micro-batches, 4 layers, each call once
    for c in show("bench/tc1/routecalls-qwen3.json")["calls"]:
        one = dict(zip(c["eids"], c["sizes"]))
        if c["op"] == "fwd" and c["N"] == 1536 and one not in calls:
            calls.append(one)
    assert len(calls) == 32
    layers = [calls[i::4] for i in range(4)]
    pooled = [sum(map(collections.Counter, layer), collections.Counter()) for layer in layers]
    at4096 = [[max(1, round(v * 32768 / sum(p.values()))) for v in p.values()] for p in pooled]
    pairs = [list((collections.Counter(a) + collections.Counter(b)).values()) for layer in layers for a, b in zip(layer[::2], layer[1::2])]
    tall = [s for s in [list(c.values()) for c in calls] + pairs if ng._prefill_block_m_cost(s) == 128]       # one or two micro-batches: 900 to 1,700 tokens
    for name, group in (("4096", at4096), ("tall short calls", tall)):
        out["real_tiles"][name] = [[tiles(s, h) for h in (64, 128)] for s in group]
    for name, (run, packed) in PROFILES.items():
        rows = []
        for path in names(f"{TC1}/{run}"):
            d = show(path) if path.endswith(".json") and "profile" not in path and "tokens" not in path else None
            p = d.get("profile") if isinstance(d, dict) else None
            top = {t["name"]: t for t in p["top_device"]}.get("_gemm_nf4_grouped") if isinstance(p, dict) and "tile_ab" in d else None
            if top:
                assert d["tokens"]["pack"] is packed and top["count"] == 2 * PAIRS * p["profiled_steps"]
                h = d["tile_ab"]["prefill_bm_launches"]
                rows.append([d["tag"], top["self_device_ms"] / p["profiled_steps"], p["device_ms"] / p["profiled_steps"], 1e3 * d["s_per_step_median_11plus"],
                             h["128"] / sum(h.values())])
        out["profiles"][name] = rows
    launches, wall = collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for s in show(BIX)["steps"]:
        for p in s["presentations"]:
            if p["arm"] in ("off1", "off4"):
                launches[p["arm"]].update(p["kernel"]["PREFILL_BM_STATS"])
                wall[p["arm"]].append(1e3 * p["wall_s"])
    out["layer_major"] = {arm: [sum(c.values()) / 2 / len(wall[arm]), c["128"] / sum(c.values()), statistics.median(wall[arm])] for arm, c in launches.items()}
    return out


def compute(x):
    """The forecast from ``inputs``. A pair's time is the packed profile's, moved to other sizes by the 5090's cost per tile."""
    us = {h: [x["cards"]["NVIDIA GeForce RTX 5090"][f"Qwen3-30B-A3B {p}"][i] for p in PROJ] for i, h in ((1, 64), (2, 128))}

    def pair(t, h):                                                         # ms of one gate_up and one down call, by the sweep
        return t * sum(us[h]) / 1e3
    packed = x["profiles"]["packed, 1 x 4,096 tokens, 4 micro-batches"]
    measured = statistics.median(r[1] for r in packed) / PAIRS
    scale = measured / statistics.fmean(pair(t128, 128) for _, t128 in x["real_tiles"]["4096"])

    def saved(t):
        return scale * (pair(t[1], 128) - pair(t[0], 64))
    out = {"tile_ratio": {c: [round(v[2] / v[1], 2) for v in d.values()] for c, d in x["cards"].items()}, "ms_a_pair": measured, "sweep_to_profile": scale,
           "lane": {}, "recipes": {}}
    for n, t in x["lane_tiles"].items():
        out["lane"][n] = {"forward": round(pair(t[0], 64) / pair(t[1], 128), 3)}
        for ad in ("bf16", "fp32"):
            a, b = x["stack_ms"]["2048"][ad], x["stack_ms"]["4096"][ad]     # one line through the two lengths that were timed with steady steps
            out["lane"][n][ad] = round(1 - STACK_PAIRS * saved(t) / (a + (b - a) * (int(n) - 2048) / 2048), 3)
    full = statistics.fmean(map(saved, x["real_tiles"]["4096"]))
    tall = [saved(t) for t in x["real_tiles"]["tall short calls"]]
    for name, rows in x["profiles"].items():
        lo, hi = (full, full) if "packed" in name else (min(tall), max(tall))
        out["recipes"][name] = {"tall_launches": [round(f(r[4] for r in rows), 3) for f in (min, max)], "forward_of_device": [round(f(r[1] / r[2] for r in rows), 3) for f in (min, max)],
                                "saved_of_wall_pct": [round(100 * min(PAIRS * r[4] * lo / r[3] for r in rows), 1), round(100 * max(PAIRS * r[4] * hi / r[3] for r in rows), 1)]}
    for arm, (pairs, share, wall) in x["layer_major"].items():
        out["recipes"][f"layer-major, offloaded experts, {arm[3]} micro-batch(es) pooled"] = {
            "tall_launches": [round(share, 3)] * 2, "saved_of_wall_pct": [round(100 * pairs * share * s / wall, 1) for s in (min(tall), max(tall))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4b", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    x = inputs(a.e4b)
    d = {"inputs": x, "forecast": compute(x)}
    print(json.dumps(d["forecast"], indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    main()
