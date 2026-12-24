"""tiles_ab.py on a CPU: the verdict rule on made-up files, whole and damaged, and the measurement itself on a small stack (PREREG-dth.md)."""
import json
import os

import noise
import pytest
import tiles_ab as T

GB, NAN, INF = 10 ** 9, float("nan"), float("inf")
MS = {"reuse": 100.0, "reuse_dgrad": 95.0, "reuse_tiles": 97.0, "reuse_both": 92.0, "device_read": 92.0}
OPEN = {4096: "UNTESTED", 2048: "UNTESTED", 1024: "UNTESTED", 512: "UNTESTED"}


def _heights(arm, tokens):
    if arm in T.RULE and tokens == 512:
        return {"32": T.DGRAD_CALLS - 2, "64": 2}
    return {"64" if arm in (*T.RULE, "device_read") else "32": T.DGRAD_CALLS}


def _cell(adapters, tokens=4096):
    def step(arm):
        return {"arm": arm, "ms": MS[arm], "loss": 0.5, "peak": 3 * GB, "reads": T.LAYERS, "heights": _heights(arm, tokens),
                "delta": {} if arm in T.TILED else {T.DELTA_PATH[tokens]: T.DELTA_CALLS}}
    def routing(b, pos):
        return 10 * b + pos * (tokens >= T.OWN_ROUTING_FROM)
    return {"adapters": adapters, "tokens": tokens,
            "paired": [step(arm) | {"draw": d, "diff": 0.0 if arm == "reuse" else 0.004} for d in range(T.DRAWS) for arm in T.ARMS],
            "timed": [step(arm) | {"block": b, "pos": pos, "routing": routing(b, pos)} for b in range(T.BLOCKS) for pos, arm in enumerate(T.order_of(b))]}


def _files():
    return {n: {"smoke": False, "tokens": n, "layers": T.LAYERS, "cells": {ad: _cell(ad, n) for ad in T.DTYPES}} for n in T.LENGTHS}


def _gate():
    return {"smoke": False, "lengths": {n: {"finite": True, "configs": [{"config": c, "equal": True, "ms": 1.0, "calls": 30}
                                                                        for c in (T.BASE, *T.GATED, *T.LOOKED)]} for n in T.LENGTHS}}


def _reduce(tmp_path, files, gate=None):
    for name, d in [("gate", _gate() if gate is None else gate)] + [(f"layers-{n}", d) for n, d in files.items()]:
        (tmp_path / f"{name}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    rc = T.main(["reduce", "--out", str(tmp_path)])
    v = json.loads((tmp_path / "verdict.json").read_text())
    whole = "UNTESTED" not in (v["gate"], v["delta"], *v["rule"].values())
    assert rc == (0 if whole or v["gate"] == "FALSIFIED" else 41)
    return v


def _bars(v):
    """The four lengths from 4,096 down, the length the rule applies from, and the delta's bar."""
    s = {"HELD": "H", "FALSIFIED": "f", "UNTESTED": "-"}
    return "".join(s[v["rule"][str(n)]] for n in T.LENGTHS), v["rule_from_tokens"], s[v["delta"]]


def _set(part, key, value, **where):
    def change(cell):
        hit = [p for p in cell[part] if all(p[k] == v for k, v in where.items())]
        assert hit
        for p in hit:
            p[key] = value
    return change


def _rows(part, fn):
    def change(cell):
        cell[part] = fn(cell[part])
    return change


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _files())
    assert _bars(v) == ("HHHH", 512, "H") and v["gate"] == "HELD" and v["void"] == []
    c = v["cells"]["4096"]["bf16"]
    assert c["rule"]["median"] == 0.95 and c["tiles_on_top"]["median"] == pytest.approx(92 / 95) and c["reported"]["prototype"]["median"] == 0.92
    assert c["reported"]["share_of_64_row_launches"] == 1 and v["cells"]["512"]["fp32"]["reported"]["share_of_64_row_launches"] == 2 / 16


@pytest.mark.parametrize("dtype", T.DTYPES)
@pytest.mark.parametrize("slow,bars,start", [
    ({4096: 97.0}, "HHHH", 512), ({4096: 97.1}, "fHHH", None), ({4096: 100.0}, "fHHH", None),          # nothing ships without 4,096
    ({512: 101.0}, "HHHH", 512), ({512: 101.1}, "HHHf", 1024), ({1024: 101.1}, "HHfH", 2048),         # a gap ends it, whatever is below
    ({2048: 101.1}, "HfHH", 4096), ({2048: 102.0, 512: 102.0}, "HfHf", 4096)])
def test_the_bars_and_the_length_the_rule_applies_from(slow, bars, start, dtype, tmp_path):
    files = _files()
    for n, ms in slow.items():
        _set("timed", "ms", ms, arm="reuse_dgrad")(files[n]["cells"][dtype])
    assert _bars(_reduce(tmp_path, files))[:2] == (bars, start)


def test_the_length_the_rule_applies_from_for_every_pattern_of_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "read_gate", lambda out: "HELD")
    monkeypatch.setattr(T, "load", lambda out, tokens: ({}, []))
    for pattern in T.itertools.product("Hf-", repeat=4):
        said = iter(pattern + ("H",))
        monkeypatch.setattr(T, "bar", lambda *a: {"H": "HELD", "f": "FALSIFIED", "-": "UNTESTED"}[next(said)])
        rc = T.main(["reduce", "--out", str(tmp_path)])
        held = len("".join(pattern)) - len("".join(pattern).lstrip("H"))
        assert json.loads((tmp_path / "verdict.json").read_text())["rule_from_tokens"] == ([None] + list(T.LENGTHS))[held]
        assert rc == (41 if "-" in pattern else 0)


@pytest.mark.parametrize("dtype", T.DTYPES)
@pytest.mark.parametrize("ms,delta", [(0.97 * 95, "H"), (0.971 * 95, "f"), (99.0, "f")])
def test_the_delta_is_read_on_top_of_the_rule_at_4096_only(ms, delta, dtype, tmp_path):
    files = _files()
    _set("timed", "ms", ms, arm="reuse_both")(files[4096]["cells"][dtype])
    _set("timed", "ms", 200.0, arm="reuse_both")(files[512]["cells"][dtype])
    assert _bars(_reduce(tmp_path, files)) == ("HHHH", 512, delta)


def test_the_peak_belongs_to_the_bar(tmp_path):
    for rise, want in ((T.PEAK_BAR, ("HHHH", 512, "H")), (T.PEAK_BAR + 1, ("HHfH", 2048, "H"))):
        files = _files()
        _set("paired", "peak", 3 * GB + rise, arm="reuse_dgrad", draw=2)(files[1024]["cells"]["fp32"])
        assert _bars(_reduce(tmp_path, files)) == want


@pytest.mark.parametrize("change,arm,bars", [
    (_set("paired", "diff", 0.0301, draw=3, arm="reuse_dgrad"), "reuse_dgrad", ("fHHH", None, "f")),
    (_set("paired", "diff", NAN, draw=3, arm="reuse_dgrad"), "reuse_dgrad", ("fHHH", None, "f")),
    (_set("paired", "loss", 0.506, draw=3, arm="reuse_both"), "reuse_both", ("HHHH", 512, "f")),
    (_set("timed", "loss", NAN, block=3, arm="reuse_both"), "reuse_both", ("HHHH", 512, "f")),
    (_set("paired", "diff", 0.5, draw=0, arm="reuse_tiles"), "reuse_tiles", ("HHHH", 512, "H")),            # reported arms: no bar reads them
    (_set("paired", "diff", 0.03, draw=0, arm="reuse_dgrad"), None, ("HHHH", 512, "H"))])
def test_a_wrong_answer_fails_the_bars_of_its_arm(change, arm, bars, tmp_path):
    files = _files()
    change(files[4096]["cells"]["bf16"])
    v = _reduce(tmp_path, files)
    assert _bars(v) == bars and v["cells"]["4096"]["bf16"]["wrong"] == ([arm] if arm else [])


@pytest.mark.parametrize("arm,bars", [("reuse", ("-HHH", None, "H")), ("reuse_dgrad", ("-HHH", None, "-")), ("reuse_both", ("HHHH", 512, "-")),
                                      ("device_read", ("HHHH", 512, "H"))])
def test_drift_leaves_a_bar_untested(arm, bars, tmp_path):
    files = _files()
    for p in files[4096]["cells"]["fp32"]["timed"]:
        if p["arm"] == arm and p["pos"] < 5:
            p["ms"] *= 1.03
    assert _bars(_reduce(tmp_path, files)) == bars


def test_one_stalled_step_moves_nothing(tmp_path):
    files = _files()
    for cell in files[4096]["cells"].values():
        next(p for p in cell["timed"] if p["arm"] == "reuse_dgrad" and p["block"] == 7)["ms"] *= 5
    assert _bars(_reduce(tmp_path, files)) == ("HHHH", 512, "H")


ONE, PAIR = {"block": 14, "pos": 5}, {"draw": 3, "arm": "reuse_dgrad"}
DAMAGE = [
    ("a block missing", _rows("timed", lambda ps: [p for p in ps if p["block"]])), ("a step missing", _rows("timed", lambda ps: ps[:-1])),
    ("a step twice, another missing", _rows("timed", lambda ps: ps[:-1] + [ps[0]])), ("an extra step", _rows("timed", lambda ps: ps + [ps[0]])),
    ("a paired step missing", _rows("paired", lambda ps: ps[:-1])), ("a paired step twice", _rows("paired", lambda ps: ps[:-1] + [ps[0]])),
    ("another dtype's cell", lambda c: c.update(adapters={"bf16": "fp32", "fp32": "bf16"}[c["adapters"]])),
    ("another length's cell", lambda c: c.update(tokens=8)),
    *[(f"one {key} {value!r}", _set("timed", key, value, **ONE)) for key in ("ms", "peak") for value in (NAN, INF, 0, -1.0, "96", None, True)],
    *[(f"the reference's loss {value!r}", _set("paired", "loss", value, draw=1, arm="reuse")) for value in (NAN, 0, "0.5", None)],
    ("the reference differs from itself", _set("paired", "diff", 0.001, draw=1, arm="reuse")), ("a difference missing", _set("paired", "diff", None, **PAIR)),
    ("a step read the counts twice", _set("timed", "reads", 2 * T.LAYERS, **ONE)), ("a step read nothing", _set("paired", "reads", 0, **PAIR)),
    ("a bucketed arm took the loop", _set("timed", "delta", {"loop": T.DELTA_CALLS}, arm="reuse_dgrad", block=2)),
    ("a tiled arm took the buckets", _set("timed", "delta", {"padded_bucketed": T.DELTA_CALLS}, arm="reuse_both", block=2)),
    ("the rule arm kept tiles of 32", _set("timed", "heights", {"32": T.DGRAD_CALLS}, arm="reuse_dgrad", block=2)),
    ("the rule arm took tiles of 128", _set("timed", "heights", {"128": T.DGRAD_CALLS}, arm="reuse_both", block=2)),
    ("the reference took tiles of 64", _set("timed", "heights", {"64": T.DGRAD_CALLS}, arm="reuse", block=2)),
    ("one step had another block's routing", _set("timed", "routing", 0, **ONE)),
    ("an input gradient went another way", _set("paired", "heights", {"64": T.DGRAD_CALLS - 1}, **PAIR))]


@pytest.mark.parametrize("dtype", T.DTYPES)
@pytest.mark.parametrize("name,change", DAMAGE, ids=[n for n, _ in DAMAGE])
def test_a_damaged_cell_reads_nothing_of_its_length(name, change, dtype, tmp_path):
    for n, bars in ((4096, ("-HHH", None, "-")), (2048, ("H-HH", 4096, "H"))):
        files = _files()
        change(files[n]["cells"][dtype])
        assert _bars(_reduce(tmp_path, files)) == bars


@pytest.mark.parametrize("d", ["", "{", "[]", "null", {"smoke": True}, {"layers": 2}, {"tokens": 512}, {"cells": {}}, {"cells": {"bf16": _cell("bf16")}},
                               {"cells": {ad: _cell("bf16") for ad in T.DTYPES}}, {"cells": {"bf16": _cell("bf16"), "fp32": {}}}])
def test_a_damaged_file_reads_nothing_of_its_length(d, tmp_path):
    files = _files()
    files[4096] = d if isinstance(d, str) else files[4096] | d
    assert _bars(_reduce(tmp_path, files)) == ("-HHH", None, "-")


def test_a_block_shares_one_routing_below_4096_tokens_and_none_from_there_on(tmp_path):
    for n, bars in ((4096, ("-HHH", None, "-")), (512, ("HHH-", 1024, "H"))):
        files = _files()
        for p in files[n]["cells"]["fp32"]["timed"]:
            p["routing"] = p["block"] if n == 4096 else 10 * p["block"] + p["pos"]
        assert _bars(_reduce(tmp_path, files)) == bars


def test_the_noise_receipt_says_what_the_plan_builds_on():
    pytest.importorskip("torch")
    import numpy as np
    d = json.loads((T.pathlib.Path(__file__).parent / "receipts/noise.json").read_text())
    for dtype in T.DTYPES:                                                   # 512 tokens again from lane GRT's receipt; 4,096 takes too long here
        c, was = noise.series(512, dtype), d["noise"]["512"][dtype]
        assert [c["r2"], c["sd"]["own"], c["sd"]["shared"]] == pytest.approx([was["r2"], was["sd"]["own"], was["sd"]["shared"]], rel=1e-6)
    p = {(r["noise_of"], r["routing"], r["times"], r["true"]): r for r in d["outcomes"]}
    assert p[512, "own", 1, 1.003]["UNTESTED"] > 0.5
    for n in (512, 4096):
        assert p[n, "shared", 1, 1.006]["HELD"] > 0.99 and p[n, "shared", 1, 1.015]["FALSIFIED"] > 0.99
        assert p[n, "shared", 2, 1.003]["HELD"] > 0.98 and p[n, "shared", 2, 1.02]["FALSIFIED"] > 0.98
    assert p[4096, "own", 2, 0.95]["HELD"] > 0.99 and p[4096, "own", 2, 0.99]["FALSIFIED"] > 0.99
    flat = {dtype: {"shared": np.ones(192)} for dtype in T.DTYPES}
    assert noise.outcome(flat, "shared", 1.009, 1.01, 1, np.random.default_rng(0))["HELD"] == 1
    assert noise.outcome(flat, "shared", 1.011, 1.01, 1, np.random.default_rng(0))["FALSIFIED"] == 1


def test_nothing_is_read_without_the_gate(tmp_path):
    def broken(change):
        g = _gate()
        change(g["lengths"])
        return g
    for i, c in enumerate((T.BASE, *T.GATED, *T.LOOKED)):                    # only a gated config decides
        v = _reduce(tmp_path, _files(), broken(lambda x: x[1024]["configs"][i].update(equal=False)))
        assert v["gate"] == ("FALSIFIED" if c in T.GATED else "HELD") and _bars(v) == (("----", None, "-") if c in T.GATED else ("HHHH", 512, "H"))
    for g in ("", "{}", _gate() | {"smoke": True}, broken(lambda x: x.pop(512)), broken(lambda x: x[512].update(finite=False)),
              broken(lambda x: x[512]["configs"].pop(2)), broken(lambda x: x[512]["configs"][1].update(equal=None))):
        v = _reduce(tmp_path, _files(), g)
        assert v["gate"] == "UNTESTED" and _bars(v) == ("----", None, "-")


def test_the_blocks_are_balanced_and_mirrored():
    seen = [T.order_of(b) for b in range(T.BLOCKS)]
    assert len(set(seen)) == 20 and all(s == s[::-1] and set(s[:5]) == set(T.ARMS) for s in seen)
    assert {(arm, k): sum(s[k] == arm for s in seen) for arm in T.ARMS for k in range(5)} == {(arm, k): 4 for arm in T.ARMS for k in range(5)}
    pairs = [p for s in seen for p in zip(s[:4], s[1:5])]
    assert {pairs.count((x, y)) for x in T.ARMS for y in T.ARMS if x != y} == {4}


def test_the_registered_routing_takes_the_paths_and_heights_the_reducer_asks_for(monkeypatch):
    torch = pytest.importorskip("torch")
    import nf4_grouped
    import nf4_qlora
    from nf4_device_routes import device_routes
    monkeypatch.setenv("GNF4_DGRAD_TILE_RULE", "cost")
    for seed in (597, 598):
        g = torch.Generator().manual_seed(seed)
        for tokens in T.LENGTHS:
            took = []
            for _ in range(1 + T.DRAWS + T.BLOCKS):                         # below 4,096 tokens: every routing the run draws
                for ids in T.G.fresh_routing(torch, g, 128, tokens, 8):
                    sizes = [int(n) for n in torch.bincount(ids, minlength=128) if n]
                    assert len(sizes) * max(sizes) * (2048 + 1536) * 2 < 2 ** 31                               # never the per-expert loop
                    assert nf4_qlora._pad_buckets_enabled(sum(sizes)) == (T.DELTA_PATH[tokens] == "padded_bucketed")
                    took.append(nf4_grouped._dgrad_config(sizes)[0])
            assert set(took) == {64} if tokens > 512 else 32 in took, (tokens, took)
            monkeypatch.setenv("GNF4_DEVICE_ROUTES", "1")
            assert device_routes(ids, 128).height == 64                                                        # the prototype's


def _dense(z, W, sizes, eids, transpose=False):
    """A frozen projection without Triton: any fixed linear map per expert will do, made here from the expert's own bytes."""
    torch = pytest.importorskip("torch")
    out, r = [], 0
    for n, e in zip(sizes, eids):
        w = W[e].float().repeat_interleave(2, dim=1) / 2550 - 0.05
        out.append(z[r:r + n].float() @ (w if transpose else w.T))
        r += n
    return torch.cat(out).to(z.dtype)


@pytest.mark.parametrize("fault,wrong", [(None, []), ("a routing for every step", []), ("tiled gradients halved", ["device_read", "reuse_both", "reuse_tiles"]),
                                         ("64-row tiles lose their last row", ["device_read", "reuse_both", "reuse_dgrad"])])
def test_what_run_and_gate_write_is_what_reduce_reads(fault, wrong, tmp_path, monkeypatch):
    """Both measurements on a small stack, every draw and block, with stand-ins for the compiled kernels only: as they are, and with a fault."""
    pytest.importorskip("torch")
    import nf4_device_routes
    import nf4_grouped as ng
    for k, v in (("GNF4_TRAIN_GEMM", "fused"), ("GNF4_DEVICE_ROUTES", "1"), ("TRITON_INTERPRET", "1"), ("GNF4_DGRAD_TILE_RULE", "fixed")):
        monkeypatch.setenv(k, v)
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)     # ``Setup`` sets them: put them back after

    def live(t):
        rows = [(n, e) for _, n, e in zip(*(v.tolist() for v in t)) if n > 0]
        return [n for n, _ in rows], [e for _, e in rows]

    def dgrad(g, W, s, sizes, eids, config=None, tiles=None):
        h = (config or ng._dgrad_config(sizes))[0]
        ng.DGRAD_BM_STATS[h] = ng.DGRAD_BM_STATS.get(h, 0) + 1
        out = _dense(g, W, *(live(tiles) if tiles is not None else (sizes, eids)), True)
        if fault and "last row" in fault and h == 64:
            out[-1] = 0
        return out
    monkeypatch.setattr(ng, "gemm_4bit_grouped", lambda z, W, s, sizes, eids, *a, **k: _dense(z, W, sizes, eids))
    monkeypatch.setattr(nf4_device_routes, "gemm_4bit_grouped_captured", lambda z, W, s, *t, block_m: _dense(z, W, *live(t)))
    for m in (ng, nf4_device_routes):
        monkeypatch.setattr(m, "dgrad_4bit_grouped", dgrad)
        monkeypatch.setattr(m, "dgrad_eligible", lambda *a, **k: None)
    if fault and "halved" in fault:
        real = nf4_device_routes._TiledDelta.backward
        monkeypatch.setattr(nf4_device_routes._TiledDelta, "backward",
                            staticmethod(lambda ctx, g: tuple(t * 0.5 if i in (1, 2) else t for i, t in enumerate(real(ctx, g)))))
    # so few rows would take lower tiles; the registered lengths take 64 (the test above, and the prototype's own rule)
    monkeypatch.setattr(ng, "_dgrad_config", lambda sizes: (64 if os.environ["GNF4_DGRAD_TILE_RULE"] == "cost" else 32, 64, 64, 2))
    monkeypatch.setattr(nf4_device_routes, "_HEIGHTS", (64,))
    monkeypatch.setattr(T, "SMOKE", (T.DRAWS, T.BLOCKS))
    if fault == "a routing for every step":                                  # as from 4,096 tokens on: not a fault, the other branch
        monkeypatch.setattr(T, "OWN_ROUTING_FROM", 24)
    monkeypatch.setitem(T.DELTA_PATH, 24, "padded")
    assert T.main(["run", "--smoke", "--tokens", "24", "--out", str(tmp_path)]) == 0
    f = tmp_path / "layers-24.json"
    d = json.loads(f.read_text()) | {"smoke": False}
    for c in d["cells"].values():
        assert {p["peak"] for p in c["paired"] + c["timed"]} == {0}
        for p in c["paired"] + c["timed"]:                                  # what only a card can fill in
            p["peak"] = 1
    f.write_text(json.dumps(d))
    cells, why = T.load(str(tmp_path), 24)
    assert not why and [c["defects"] for c in cells.values()] == [[], []]
    assert [c["wrong"] for c in cells.values()] == [wrong, wrong]

    if fault == "a routing for every step":
        return
    rc = T.main(["gate", "--smoke", "--out", str(tmp_path)])
    assert rc == (40 if fault and "last row" in fault else 0)
    g = json.loads((tmp_path / "gate.json").read_text())
    (tmp_path / "gate.json").write_text(json.dumps({"smoke": False, "lengths": {n: g["lengths"]["24"] for n in T.LENGTHS}}))
    assert T.read_gate(str(tmp_path)) == ("FALSIFIED" if rc else "HELD")


def test_a_reference_that_is_not_finite_ends_the_gate(tmp_path, monkeypatch):
    """The runner stops on any code but 0 and 40, so no A/B is paid for."""
    torch = pytest.importorskip("torch")
    import nf4_grouped as ng
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for value in (NAN, 0.0):
        monkeypatch.setattr(ng, "dgrad_4bit_grouped", lambda g, *a, **k: torch.full((len(g), 8), value))
        assert T.main(["gate", "--smoke", "--out", str(tmp_path)]) == 41
