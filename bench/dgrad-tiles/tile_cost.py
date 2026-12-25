# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What one M-tile of the frozen input-gradient kernel costs, counted in the compiled code: no GPU, no timing (lane DTH, PREREG-dth.md).

    tile_cost.py count --out FILE            compile ``nf4_grouped._dgrad_nf4_grouped`` for sm_120, sm_90 and sm_86 and count (Linux, triton)
    tile_cost.py check FILE SWEEP CALLS      hold the sm_90 counts against experts4bit-qlora's H100 timings of the same kernel:
                                             FUSEDSWEEP.json of tc1c-h100-8, and routecalls-qwen3.json, the calls it timed

The count for a config (BLOCK_M, BLOCK_N, BLOCK_K, warps) is the instructions all warps of one row of tiles issue: the loop's body times
its iterations, plus the rest once, times the warps, times K / BLOCK_K. Every instruction counts one, a memory load like an addition."""
import argparse
import json
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHAPES = {"gate_up": (1536, 2048), "down": (2048, 768)}                             # N, K at Qwen3-30B-A3B
GRID = [(h, n, 64, w) for h in (32, 64, 128) for n in (32, 64, 128) for w in (1, 2, 4)] + [(128, 64, 64, 8)]
SWEPT = [(32, 64, 64, 2), (64, 64, 64, 4), (64, 128, 64, 4), (128, 128, 64, 8), (64, 64, 64, 8), (128, 64, 64, 4), (32, 128, 64, 4),
         (64, 64, 32, 4)]                                                           # what the H100 timed
PAIR = [(32, 64, 64, 2), (64, 64, 64, 2)]                                           # what the rule chooses between
JOBS = [(120, "gate_up", c) for c in GRID] + [(120, "down", c) for c in PAIR] + [(86, "gate_up", c) for c in PAIR] + [
    (90, s, c) for s in SHAPES for c in SWEPT + PAIR[1:]]
POINTERS = {"g_ptr": "bf16", "b_ptr": "u8", "amax_ptr": "fp32", "out_ptr": "bf16", "lut_ptr": "fp32"}


def count(arch, shape, config):
    """One compile, counted. ``spills``: loads and stores of registers that did not fit."""
    for d in ("kernel", "bench/sass_count"):
        if str(ROOT / d) not in sys.path:
            sys.path.insert(0, str(ROOT / d))
    import sass_count as S

    from nf4_grouped import _dgrad_nf4_grouped as fn
    (N, K), (bm, bn, bk, warps) = SHAPES[shape], config
    sig = {n: "constexpr" if n.startswith("BLOCK") else f"*{POINTERS.get(n, 'i32')}" if n.endswith("_ptr") else "i32" for n in fn.arg_names}
    values = {"K": K, "N": N, "stride_be": N * K // 2, "stride_bn": K // 2, "stride_ae": N * (K // 64), "stride_an": K // 64}
    with tempfile.TemporaryDirectory() as tmp:
        rec = S.compile_and_count(fn, sig, {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, values, arch=arch, num_warps=warps, num_stages=3,
                                  weights_per_iteration=bn * bk, out_dir=tmp, tag="k")
        raw = (pathlib.Path(tmp) / f"k.sm{arch}.sass").read_text()
    rows = S.parse_sass(raw)
    loop = S.inner_loop(rows)
    n = loop["instructions"]
    return {"arch": rec["arch"], "shape": shape, "config": config, "triton": rec["triton"], "registers": max(map(int, re.findall(r"\bR(\d+)\b", raw))),
            "spills": sum(bool(re.match(r"(STL|LDL)\b", r[1])) for r in rows), "loop": n, "rest": len(rows) - n,
            "multiply": sorted(op for op in loop["opcodes"] if S.classify(op) == "mma"),
            "per_tile": (n * (N // bn) + len(rows) - n) * warps, "per_tile_row": (n * (N // bn) + len(rows) - n) * warps * (K // bk)}


def check(counts, sweep, calls):
    """[config, counted over default, timed over default] for the configs the H100 timed, over the unique calls it timed."""
    per = {(r["shape"], tuple(r["config"])): r["per_tile_row"] for r in counts if r["arch"] == "sm_90"}
    names, seen, tiles = {nk: s for s, nk in SHAPES.items()}, set(), {}
    for c in calls["calls"]:
        key = (c["op"], c["N"], c["K"], tuple(c["sizes"]), tuple(c["eids"]))
        if c["op"] != "fwd" and key not in seen:
            seen.add(key)
            for h in (32, 64, 128):
                at = names[c["N"], c["K"]], h
                tiles[at] = tiles.get(at, 0) + sum(-(-n // h) for n in c["sizes"])
    total = {c: sum(tiles[s, c[0]] * per[s, c] for s in SHAPES) for c in SWEPT}
    timed = {tuple(r["config"]): r["total_ms"] for r in sweep["dgrad"] if r["config"]}
    return [[list(c), round(total[c] / total[SWEPT[0]], 3), round(timed[c] / timed[SWEPT[0]], 3)] for c in SWEPT]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count").add_argument("--out", required=True)
    c = sub.add_parser("check")
    for name in ("counts", "sweep", "calls"):
        c.add_argument(name, type=lambda p: json.loads(pathlib.Path(p).read_text()))
    a = ap.parse_args(argv)
    if a.cmd == "check":
        for row in check(a.counts, a.sweep, a.calls):
            print(*row)
        return 0
    out = []
    for job in JOBS:
        out.append(count(*job))
        print(json.dumps(out[-1]), flush=True)
    pathlib.Path(a.out).write_text("[\n" + ",\n".join(json.dumps(r) for r in out) + "\n]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
