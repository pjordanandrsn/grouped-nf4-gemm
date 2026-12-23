# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One skewed LoRA delta call against float64: does the per-expert loop or the bucketed delta carry an error (#609)? CPU only.
The bars and what each outcome licenses are in PREREG-acc.md.

    acc.py run    --out DIR     one JSON line a call, in DIR/calls.jsonl, which must not exist yet
    acc.py reduce --out DIR     verdict.json; exit 0 when the calls are whole, 41 when nothing can be read

``--smoke`` shrinks every size. A smoke file is never a reading: ``reduce`` refuses it.
"""
import argparse
import itertools
import json
import math
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys

HOTS, DRAWS, SEED, TORCH, THREADS, ROWS, EXPERTS = (3072, 3600, 4000), 2, 610, "2.8.0", 2, 32768, 128
PROJ = {"gate_up": (2048, 1536), "down": (768, 2048)}
ADAPTERS, PATHS, PARTS = ("bf16", "fp32"), ("loop", "buckets", "planted"), ("out", "x", "A", "B")
BARS = {"bf16": 1e-2, "fp32": 1e-5}                    # by the dtype a part is stored in; x is bf16 with either adapter dtype
CELLS = tuple(itertools.product(ADAPTERS, PROJ, HOTS, range(DRAWS)))


def bar(adapters, part):
    return BARS["bf16" if part == "x" else adapters]


def exact(x, A, B, gout, sizes):
    """The delta and its three gradients in float64, written out rather than taken from autograd."""
    import torch
    x, A, B, gout = (t.double() for t in (x, A, B, gout))
    out, gx, gA, gB = torch.zeros_like(gout), torch.zeros_like(x), torch.zeros_like(A), torch.zeros_like(B)
    row = 0
    for e, n in enumerate(sizes):
        s = slice(row, row + n)
        z, gz = x[s] @ A[e].T, gout[s] @ B[e]
        out[s], gx[s], gA[e], gB[e] = z @ B[e].T, gz @ A[e], gz.T @ x[s], gout[s].T @ z
        row += n
    return out, gx, gA, gB


def errors(got, want, sizes):
    """Per part: |u - v| / |v| over everything, and the largest one of any single expert. NaN if any is NaN."""
    import torch
    owner = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    rec = {}
    for name, u, v in zip(PARTS, got, want):
        d2, v2 = ((u.double() - v) ** 2).flatten(1).sum(1), (v ** 2).flatten(1).sum(1)
        if name in ("out", "x"):
            d2, v2 = (torch.zeros(len(sizes), dtype=torch.float64).index_add_(0, owner, t) for t in (d2, v2))
        each = [math.sqrt(a / b) if b > 0 else math.nan for a, b in zip(d2.tolist(), v2.tolist())]
        rec[name] = {"all": math.sqrt(float(d2.sum()) / float(v2.sum())), "worst_expert": math.nan if any(map(math.isnan, each)) else max(each)}
    return rec


def place(threads):
    """Where the calls are made. A CPU with bf16 instructions of its own runs other matrix code, so it is noted."""
    here, info = pathlib.Path(__file__).resolve().parent, pathlib.Path("/proc/cpuinfo")
    text = info.read_text() if info.exists() else ""

    def git(*args):
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True).stdout.strip()
    name = re.search(r"model name\s*: (.*)", text)
    return {"system": platform.system(), "machine": platform.machine(), "cpu": name[1] if name else platform.processor(),
            "native_bf16": bool(re.search(r"\b(avx512_bf16|amx_bf16)\b", text)), "threads": threads, "commit": git("rev-parse", "HEAD"),
            "changed": git("status", "--porcelain", "--untracked-files=no") != ""}


def run(a):
    import torch

    import bka_box as K
    import nf4_qlora as Q
    levers = sorted(k for k in os.environ if k.startswith(("NF4_QLORA_", "GNF4_")))
    if levers and not a.smoke:
        raise SystemExit(f"ACC REFUSED: {levers} set; the registered run takes every default")
    torch.set_num_threads(THREADS)
    box = place(torch.get_num_threads())
    div, w = (32, 8) if a.smoke else (1, 1)
    total = 4096 * K.TOPK // div
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "calls.jsonl"), "x") as f:
        for i, (ad, proj, hot, draw) in enumerate(CELLS):
            g, (k, n), dt = torch.Generator().manual_seed(SEED + i), PROJ[proj], torch.bfloat16 if ad == "bf16" else torch.float32
            k, n, sizes = k // w, n // w, K.skewed(hot // div, total, K.E, 4096 // div)
            if a.smoke:
                os.environ["NF4_QLORA_PAD_BYTES_LIMIT"], os.environ["NF4_QLORA_PAD_BUCKETS_MIN_ROWS"] = str(K.E * (hot // div - 1) * (k + n) * 2), "1"

            def t(*s, dtype=dt):
                return (torch.randn(*s, generator=g) * 0.05).to(dtype)
            x, A, B, gout = t(total, k, dtype=torch.bfloat16), t(K.E, K.R, k), t(K.E, n, K.R), t(total, n)
            want = exact(x, A, B, gout, sizes)
            small = sorted(range(K.E), key=sizes.__getitem__)[:2]
            for path in PATHS:
                ids = list(range(K.E))
                if path == "planted":                                       # the two smallest experts trade adapters: a real error, and a small one
                    ids[small[0]], ids[small[1]] = small[1], small[0]
                os.environ[K.FLAG] = "0" if path == "loop" else "1"
                c0, n0, leaf = K.counters(), Q.COMPACT_BUCKETS_STATS["calls"], [v.clone().requires_grad_(True) for v in (x, A, B)]
                out = Q.lora_delta_grouped(*leaf, sizes, ids, 1.0)
                out.backward(gout)
                rec = {"smoke": a.smoke, "cell": [ad, proj, hot, draw], "path": path, "torch": torch.__version__, "box": box, "widths": [k, n], "sizes": sizes,
                       "calls": {m: v - c0[m] for m, v in K.counters().items() if v != c0[m]}, "compact": Q.COMPACT_BUCKETS_STATS["calls"] - n0,
                       "err": errors((out.detach(), *(v.grad for v in leaf)), want, sizes)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print("ACC " + json.dumps({m: rec[m] for m in ("cell", "path", "calls", "compact", "err")}), flush=True)
    os.environ.pop(K.FLAG, None)
    return 0


TOOK = {"loop": {"loop": 1, "adm_byte_refused": 1}, "buckets": {"padded_bucketed": 1, "adm_byte_refused": 1, "adm_admitted": 1}}
TOOK["planted"] = TOOK["buckets"]


def defects(rows):
    """Why nothing can be read; empty when the calls are the registered ones, each took its path, and every planted error was seen."""
    want = [[list(c), p] for c in CELLS for p in PATHS]
    if [[r["cell"], r["path"]] for r in rows] != want:
        return ["the calls are not the registered ones in the registered order"]
    bad = ["a smoke file"] if any(r["smoke"] is not False for r in rows) else []
    if any(r["torch"].split("+")[0] != TORCH for r in rows):
        bad.append(f"not torch {TORCH}")
    b = rows[0]["box"]
    if any(r["box"] != b for r in rows) or (b["system"], b["machine"], b["native_bf16"], b["threads"], b["changed"]) != ("Linux", "x86_64", False, THREADS, False):
        bad.append("not one x86-64 Linux CPU without bf16 instructions, with two threads and an unchanged checkout")
    if not re.fullmatch("[0-9a-f]{40}", b["commit"]):
        bad.append("no commit")
    for r in rows:
        at = f"{r['cell']} {r['path']}"
        vals = [r["err"][p][k] for p in PARTS for k in ("all", "worst_expert")]
        s = r["sizes"]
        if (len(s), sum(s), max(s), min(s) > 0, tuple(r["widths"])) != (EXPERTS, ROWS, r["cell"][2], True, PROJ[r["cell"][1]]):
            bad.append(f"{at}: not the registered size")
        elif not all(type(v) is float and math.isfinite(v) and v > 0 for v in vals):
            bad.append(f"{at}: an error that is not a number above 0")
        elif any(r["err"][p]["all"] > r["err"][p]["worst_expert"] * (1 + 1e-9) for p in PARTS):
            bad.append(f"{at}: the whole is farther off than its worst expert")
        elif (r["calls"], r["compact"]) != (TOOK[r["path"]], int(r["path"] != "loop")):
            bad.append(f"{at}: took another path")
        elif r["path"] == "planted" and any(r["err"][p]["worst_expert"] <= bar(r["cell"][0], p) for p in PARTS):
            bad.append(f"{at}: the planted error was not seen")
    return bad


def reduce(a):
    pathlib.Path(a.out, "verdict.json").unlink(missing_ok=True)
    try:
        rows = [json.loads(x) for x in pathlib.Path(a.out, "calls.jsonl").read_text().splitlines()]
        bad = defects(rows)
    except Exception as e:                                                  # whatever a damaged file does, it reads nothing
        rows, bad = [], [f"unreadable: {type(e).__name__}"]
    v = {"defects": bad, "outcome": "UNREAD", "over": [], "read": {}}
    if not bad:
        by = {(tuple(r["cell"]), r["path"]): r["err"] for r in rows}
        for path in ("loop", "buckets"):
            v["over"] += [{"path": path, "cell": list(c), "part": p, "worst_expert": by[c, path][p]["worst_expert"]}
                          for c in CELLS for p in PARTS if by[c, path][p]["worst_expert"] > bar(c[0], p)]
        who = {o["path"] for o in v["over"]}
        v["outcome"] = {0: "NO ERROR FOUND", 1: "ERROR IN " + "".join(who).upper(), 2: "BOTH OVER"}[len(who)]
        for ad, p in itertools.product(ADAPTERS, PARTS):
            cs = [c for c in CELLS if c[0] == ad]
            v["read"][f"{ad}/{p}"] = {
                "bar": bar(ad, p), **{path: max(by[c, path][p]["worst_expert"] for c in cs) for path in ("loop", "buckets")},
                "buckets_over_loop": statistics.median(by[c, "buckets"][p]["all"] / max(by[c, "loop"][p]["all"], 1e-300) for c in cs)}
    pathlib.Path(a.out, "verdict.json").write_text(json.dumps(v, indent=1))
    print("ACC_VERDICT " + json.dumps(v, indent=1))
    return 41 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "reduce"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return {"run": run, "reduce": reduce}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
