"""fwd_ab.py on a CPU: the verdict rule on made-up files, whole and damaged, the measurement itself on a small stack, and the receipts the plan builds on
(PREREG-fth.md)."""
import json
import math
import os
import pathlib

import fwd_ab as F
import pytest

GB, NAN, INF, HERE = 10 ** 9, float("nan"), float("inf"), pathlib.Path(__file__).parent
MS = {"reuse": 100.0, "again": 100.0, "cap": 95.0, "dgrad": 97.0, "both": 92.0}


def _cell(adapters, tokens=4096):
    def step(arm):
        return {"arm": arm, "ms": MS[arm], "loss": 0.5, "peak": 3 * GB, "reads": F.LAYERS, "delta": {F.DELTA_PATH[tokens]: F.DELTA_CALLS},
                "forward": {"64" if arm in F.CAPPED else "128": F.FORWARD_CALLS}, "backward": {"64" if arm in F.RULE else "32": F.DGRAD_CALLS}}
    return {"adapters": adapters, "tokens": tokens,
            "paired": [step(arm) | {"draw": d, "diff": 0.0 if arm == "reuse" else 0.004} for d in range(F.DRAWS) for arm in F.PAIRED],
            "timed": [step(arm) | {"block": b, "pos": pos, "routing": 1000 + b} for b in range(F.BLOCKS) for pos, arm in enumerate(F.order_of(b))]}


def _files():
    return {n: {"smoke": False, "tokens": n, "layers": F.LAYERS, "cells": {ad: _cell(ad, n) for ad in F.DTYPES}} for n in F.LENGTHS}


def _gate():
    return {"smoke": False, "whole": True, "lengths": {n: [{"projection": p, "height": h, "equal": True, "tiles": 100, "ms": 1.0}
                                                           for p in ("gate_up", "down") for h in F.HEIGHTS] for n in F.LENGTHS + F.LOOKED}}


def _reduce(tmp_path, files, gate=None):
    for name, d in [("gate", _gate() if gate is None else gate)] + [(f"layers-{n}", d) for n, d in files.items()]:
        (tmp_path / f"{name}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    rc = F.main(["reduce", "--out", str(tmp_path)])
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert rc == (0 if v["gate"] == "FALSIFIED" or "UNTESTED" not in (v["gate"], *v["cap"].values()) else 41)
    return v


def _bars(v):
    """The four lengths from 1,536 up, and the range the cap may be proposed for."""
    return "".join({"HELD": "H", "FALSIFIED": "f", "UNTESTED": "-"}[v["cap"][str(n)]] for n in F.LENGTHS), v["cap_tokens"]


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


WHOLE = ("HHHH", [1536, 8192])


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _files())
    assert _bars(v) == WHOLE and v["gate"] == "HELD" and v["void"] == []
    c = v["cells"]["4096"]["bf16"]
    assert c["cap"]["median"] == 0.95 and c["cap"]["again"] == [0.95] * 4 and c["reported"]["both"]["median"] == 0.92 and c["reported"]["new_routing_ms"] == 0 and c["reported"]["cap_with_a_new_routing"] == 0.95


@pytest.mark.parametrize("dtype", F.DTYPES)
@pytest.mark.parametrize("slow,bars", [
    ({4096: 98.0}, WHOLE), ({4096: 98.1}, ("HHfH", None)), ({4096: 100.0}, ("HHfH", None)),                    # nothing is proposed without 4,096
    ({8192: 100.0}, WHOLE), ({8192: 100.1}, ("HHHf", [1536, 4096])), ({2048: 100.1}, ("HfHH", [4096, 8192])),   # a gap ends the range on its side
    ({1536: 100.1}, ("fHHH", [2048, 8192])), ({1536: 100.1, 8192: 100.1}, ("fHHf", [2048, 4096])), ({2048: 101, 8192: 101}, ("HfHf", [4096, 4096]))])
def test_each_bar_and_the_range(slow, bars, dtype, tmp_path):
    files = _files()
    for n, ms in slow.items():
        _set("timed", "ms", ms, arm="cap")(files[n]["cells"][dtype])
    assert _bars(_reduce(tmp_path, files)) == bars


def test_the_reported_arms_decide_nothing(tmp_path):
    files = _files()
    for arm in ("dgrad", "both"):
        _set("timed", "ms", 300.0, arm=arm)(files[4096]["cells"]["bf16"])
        _set("paired", "diff", 0.5, arm=arm)(files[4096]["cells"]["bf16"])
    v = _reduce(tmp_path, files)
    assert _bars(v) == WHOLE and v["cells"]["4096"]["bf16"]["wrong"] == ["both", "dgrad"]


def test_the_peak_belongs_to_the_bar(tmp_path):
    for rise, want in ((F.PEAK_BAR, WHOLE), (F.PEAK_BAR + 1, ("HfHH", [4096, 8192]))):
        files = _files()
        _set("paired", "peak", 3 * GB + rise, arm="cap", draw=2)(files[2048]["cells"]["fp32"])
        assert _bars(_reduce(tmp_path, files)) == want


@pytest.mark.parametrize("change", [_set("paired", "diff", 0.0301, draw=3, arm="cap"), _set("paired", "diff", NAN, draw=3, arm="cap"),
                                    _set("paired", "loss", 0.506, draw=3, arm="cap"), _set("timed", "loss", NAN, block=3, arm="cap")])
def test_a_wrong_answer_fails_the_bar(change, tmp_path):
    files = _files()
    change(files[4096]["cells"]["bf16"])
    v = _reduce(tmp_path, files)
    assert _bars(v) == ("HHfH", None) and v["cells"]["4096"]["bf16"]["wrong"] == ["cap"]


@pytest.mark.parametrize("part", [lambda p: p["pos"] < 4, lambda p: p["pos"] >= 4, lambda p: p["block"] < 12, lambda p: p["block"] >= 12],
                         ids=["first pass", "second pass", "first half", "second half"])
def test_a_reading_that_does_not_repeat_leaves_a_bar_untested(part, tmp_path):
    for arms, by, want in ((F.ARMS, 1.2, "H"), (("cap",), 1.03, "H"), (("cap",), 1.035, "-"), (("reuse",), 0.96, "-"), (("dgrad", "both"), 1.2, "H"),
                           (("cap",), 0.5, "H")):                           # slower for all arms alike cancels
        files = _files()
        for p in files[4096]["cells"]["fp32"]["timed"]:
            if p["arm"] in arms and part(p):
                p["ms"] *= by
        assert _bars(_reduce(tmp_path, files)) == (f"HH{want}H", [1536, 8192] if want == "H" else None), (arms, by)
        _set("timed", "ms", 99.0, arm="cap")(files[4096]["cells"]["bf16"])   # a dtype that clearly fails is enough, whatever the other one reads
        assert _bars(_reduce(tmp_path, files)) == ("HHfH", None)


def test_the_reviewers_two_cases_read_untested(tmp_path):
    """0.970 in the first pass and 0.9895 in the second; 0.979 in blocks 0 to 10 and 1.03 after. Both medians are under 0.98."""
    for ms in (lambda p: 97.0 if p["pos"] < 4 else 98.95, lambda p: 97.9 if p["block"] < 13 else 103.0):
        files = _files()
        for cell in files[4096]["cells"].values():
            for p in cell["timed"]:
                if p["arm"] == "cap":
                    p["ms"] = ms(p)
        v = _reduce(tmp_path, files)
        assert v["cells"]["4096"]["bf16"]["cap"]["median"] < 0.98 and _bars(v) == ("HH-H", None)


def test_one_stalled_step_moves_nothing(tmp_path):
    files = _files()
    for cell in files[4096]["cells"].values():
        next(p for p in cell["timed"] if p["arm"] == "cap" and p["block"] == 7)["ms"] *= 5
    assert _bars(_reduce(tmp_path, files)) == WHOLE


ONE, PAIR = {"block": 14, "pos": 5}, {"draw": 3, "arm": "cap"}
DAMAGE = [
    ("a block missing", _rows("timed", lambda ps: [p for p in ps if p["block"]])), ("a step missing", _rows("timed", lambda ps: ps[:-1])),
    ("a step twice, another missing", _rows("timed", lambda ps: ps[:-1] + [ps[0]])), ("an extra step", _rows("timed", lambda ps: ps + [ps[0]])),
    ("a paired step missing", _rows("paired", lambda ps: ps[:-1])), ("a paired step twice", _rows("paired", lambda ps: ps[:-1] + [ps[0]])),
    ("another dtype's cell", lambda c: c.update(adapters={"bf16": "fp32", "fp32": "bf16"}[c["adapters"]])),
    ("another length's cell", lambda c: c.update(tokens=8)),
    *[(f"one {key} {value!r}", _set("timed", key, value, **ONE)) for key in ("ms", "peak") for value in (NAN, INF, 0, -1.0, "96", None, True)],
    *[(f"the reference's loss {value!r}", _set("paired", "loss", value, draw=1, arm="reuse")) for value in (NAN, 0, "0.5", None)],
    ("the reference differs from itself", _set("paired", "diff", 0.001, draw=1, arm="reuse")), ("a difference missing", _set("paired", "diff", None, **PAIR)),
    ("a step read the counts twice", _set("timed", "reads", 2 * F.LAYERS, **ONE)), ("a step read nothing", _set("paired", "reads", 0, **PAIR)),
    ("an arm took the loop", _set("timed", "delta", {"loop": F.DELTA_CALLS}, arm="cap", block=2)),
    ("the capped arm kept tiles of 128", _set("timed", "forward", {"128": F.FORWARD_CALLS}, arm="cap", block=2)),
    ("the capped arm took tiles of 32 once", _set("timed", "forward", {"64": F.FORWARD_CALLS - 1, "32": 1}, arm="cap", block=2)),
    ("the reference took tiles of 64", _set("timed", "forward", {"64": F.FORWARD_CALLS}, arm="reuse", block=2)),
    ("the capped arm moved the input gradient too", _set("timed", "backward", {"64": F.DGRAD_CALLS}, arm="cap", block=2)),
    ("a forward went another way", _set("paired", "forward", {"64": F.FORWARD_CALLS - 1}, **PAIR)),
    ("one step had another routing", _set("timed", "routing", 0, **ONE)), ("two blocks had one routing", _set("timed", "routing", 1003, block=4))]


@pytest.mark.parametrize("dtype", F.DTYPES)
@pytest.mark.parametrize("name,change", DAMAGE, ids=[n for n, _ in DAMAGE])
def test_a_damaged_cell_reads_nothing_of_its_length(name, change, dtype, tmp_path):
    for n, bars in ((4096, ("HH-H", None)), (2048, ("H-HH", [4096, 8192]))):
        files = _files()
        change(files[n]["cells"][dtype])
        assert _bars(_reduce(tmp_path, files)) == bars


@pytest.mark.parametrize("d", ["", "{", "[]", "null", {"smoke": True}, {"layers": 2}, {"tokens": 512}, {"cells": {}}, {"cells": {"bf16": _cell("bf16")}},
                               {"cells": {ad: _cell("bf16") for ad in F.DTYPES}}, {"cells": {"bf16": _cell("bf16"), "fp32": {}}}])
def test_a_damaged_file_reads_nothing_of_its_length(d, tmp_path):
    files = _files()
    files[4096] = d if isinstance(d, str) else files[4096] | d
    assert _bars(_reduce(tmp_path, files)) == ("HH-H", None)


def test_nothing_is_read_without_the_gate(tmp_path):
    def broken(change):
        g = _gate()
        change(g)
        return g
    rows = [(n, i) for n in F.LENGTHS + F.LOOKED for i in range(6)]
    for n, i in rows:                                                       # 64 rows decide, 32 do not, and 128 that do not repeat read nothing
        v = _reduce(tmp_path, _files(), broken(lambda g: g["lengths"][n][i].update(equal=False)))
        want = {128: "UNTESTED", 64: "FALSIFIED", 32: "HELD"}[_gate()["lengths"][n][i]["height"]]
        assert v["gate"] == want and _bars(v) == (WHOLE if want == "HELD" else ("----", None))
    for g in ("", "{}", "[]", broken(lambda g: g.update(smoke=True)), broken(lambda g: g.update(whole=False)), broken(lambda g: g["lengths"].pop(8192)),
              broken(lambda g: g["lengths"][2048].pop(1)), broken(lambda g: g["lengths"][2048][1].update(equal=None))):
        v = _reduce(tmp_path, _files(), g)
        assert v["gate"] == "UNTESTED" and _bars(v) == ("----", None)


def test_the_blocks_are_balanced_and_mirrored():
    seen = [F.order_of(b) for b in range(F.BLOCKS)]
    assert F.BLOCKS % 4 == 0 and len(set(seen)) == 4 and all(s == s[::-1] and set(s[:4]) == set(F.ARMS) for s in seen)
    four = seen[:4]
    assert {(arm, k): sum(s[k] == arm for s in four) for arm in F.ARMS for k in range(4)} == {(arm, k): 1 for arm in F.ARMS for k in range(4)}
    pairs = [p for s in four for p in zip(s[:3], s[1:4])]
    assert sorted(pairs) == sorted((x, y) for x in F.ARMS for y in F.ARMS if x != y)


def test_the_registered_routing_takes_the_heights_and_paths_the_reducer_asks_for(monkeypatch):
    """Every routing the run draws, at every length: the shipped rule takes 128 rows, the cap 64, lane DTH's rule 64."""
    torch = pytest.importorskip("torch")
    import nf4_grouped
    import nf4_qlora
    monkeypatch.setenv("GNF4_DGRAD_TILE_RULE", "cost")
    monkeypatch.delenv("GNF4_PREFILL_TILE_D", raising=False)
    over, most = dict.fromkeys(F.LENGTHS, 0), dict.fromkeys(F.LENGTHS, 0)   # delta calls that would take the per-expert loop at the shipped limit; bytes
    for i in range(len(F.DTYPES)):
        for tokens in F.LENGTHS:
            g = torch.Generator().manual_seed(607 + i)                      # ``run`` seeds each dtype of each length anew
            for _ in range(1 + F.DRAWS + F.BLOCKS):
                for ids in F.G.fresh_routing(torch, g, 128, tokens, 8):
                    sizes = [int(n) for n in torch.bincount(ids, minlength=128) if n]
                    for width in (2048 + 1536, 768 + 2048):                 # gate_up, down
                        padded = len(sizes) * max(sizes) * width * 2
                        most[tokens] = max(most[tokens], padded)
                        over[tokens] += padded > nf4_qlora._PAD_BYTES_LIMIT
                    assert nf4_qlora._pad_buckets_enabled(sum(sizes)) == (F.DELTA_PATH[tokens] == "padded_bucketed")
                    for top in (128, 64):
                        monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", str(top))
                        assert nf4_grouped._prefill_block_m_cost(sizes) == top
                    assert nf4_grouped._dgrad_config(sizes)[0] == 64
    assert over == {1536: 0, 2048: 0, 4096: 0, 8192: 399} and most[8192] < F.PAD_LIMIT and round(most[4096] / 2 ** 30, 1) == 1.6


@pytest.mark.parametrize("fault,wrong", [(None, []), ("64-row forward tiles lose their last row", ["both", "cap"]),
                                         ("64-row backward tiles lose their last row", ["both", "dgrad"])])
def test_what_run_and_gate_write_is_what_reduce_reads(fault, wrong, tmp_path, monkeypatch):
    """Both measurements on a small stack, every draw and block, with stand-ins for the compiled kernels only: as they are, and with a fault."""
    pytest.importorskip("torch")
    import nf4_grouped as ng
    from test_dth import _dense                                             # any fixed linear map per expert will do
    for k, v in (("GNF4_TRAIN_GEMM", "fused"), ("TRITON_INTERPRET", "1"), ("GNF4_DGRAD_TILE_RULE", "fixed"), ("GNF4_PREFILL_TILE_MAX", "128"),
                 ("GNF4_PREFILL_TILE_D", "96"), ("NF4_QLORA_PAD_BYTES_LIMIT", "1")):
        monkeypatch.setenv(k, v)                                            # ``run`` sets the last four: put them back after
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)

    def forward(z, W, s, sizes, eids, *a, block_m=None, **k):
        h = block_m or ng._prefill_block_m_cost(sizes)
        ng.PREFILL_BM_STATS[h] = ng.PREFILL_BM_STATS.get(h, 0) + 1
        out = _dense(z, W, sizes, eids)
        if fault and "forward" in fault and h == 64:
            out[-1] = 0
        return out

    def dgrad(g, W, s, sizes, eids, config=None, tiles=None):
        h = 64 if os.environ["GNF4_DGRAD_TILE_RULE"] == "cost" else 32      # so few rows would take lower tiles
        ng.DGRAD_BM_STATS[h] = ng.DGRAD_BM_STATS.get(h, 0) + 1
        out = _dense(g, W, sizes, eids, True)
        if fault and "backward" in fault and h == 64:
            out[-1] = 0
        return out
    monkeypatch.setattr(ng, "gemm_4bit_grouped", forward)
    monkeypatch.setattr(ng, "dgrad_4bit_grouped", dgrad)
    monkeypatch.setattr(ng, "dgrad_eligible", lambda *a, **k: None)
    monkeypatch.setattr(F, "SMOKE", (F.DRAWS, F.BLOCKS))
    monkeypatch.setitem(F.DELTA_PATH, 200, "padded")                         # 400 rows on 6 experts: one always has more than 64
    assert F.main(["run", "--smoke", "--tokens", "200", "--out", str(tmp_path)]) == 0
    f = tmp_path / "layers-200.json"
    d = json.loads(f.read_text()) | {"smoke": False}
    for c in d["cells"].values():
        for p in c["paired"] + c["timed"]:                                  # what only a card can fill in
            assert p["peak"] == 0
            p["peak"] = 1
    f.write_text(json.dumps(d))
    cells, why = F.load(str(tmp_path), 200)
    assert not why and [c["defects"] for c in cells.values()] == [[], []]
    assert [c["wrong"] for c in cells.values()] == [wrong, wrong]

    rc = F.main(["gate", "--smoke", "--out", str(tmp_path)])
    assert rc == (40 if fault and "forward" in fault else 0)
    g = json.loads((tmp_path / "gate.json").read_text())
    (tmp_path / "gate.json").write_text(json.dumps(g | {"smoke": False, "lengths": {n: g["lengths"]["24"] for n in F.LENGTHS + F.LOOKED}}))
    assert F.read_gate(str(tmp_path)) == ("FALSIFIED" if rc else "HELD")


def test_a_gate_without_a_reference_ends_the_run(tmp_path, monkeypatch):
    """The runner stops on any code but 0 and 40, so no A/B is paid for."""
    torch = pytest.importorskip("torch")
    import nf4_grouped as ng
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)
    for value, launched in ((NAN, None), (0.0, None), (1.0, 32), (1.0, None), ("another one every time", None)):
        def forward(x, *a, block_m, **k):
            h = launched or block_m                                        # a height the card could not hold comes out lower
            ng.PREFILL_BM_STATS[h] = ng.PREFILL_BM_STATS.get(h, 0) + 1
            return torch.rand(len(x), 8) if isinstance(value, str) else torch.ones(len(x), 8) * value
        monkeypatch.setattr(ng, "gemm_4bit_grouped", forward)
        assert F.main(["gate", "--smoke", "--out", str(tmp_path)]) == (0 if (value, launched) == (1.0, None) else 41)


def test_the_gate_sees_a_row_the_kernel_leaves_out(tmp_path, monkeypatch):
    """``out`` is ``torch.empty``: from a caching allocator it can be the memory of the answer just compared and freed. Here it always is."""
    torch = pytest.importorskip("torch")
    import nf4_grouped as ng
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)
    pool, full_like = [], torch.full_like
    monkeypatch.setattr(torch, "full_like", lambda t, v: pool.append(full_like(t, v)) or pool[-1])

    def forward(x, *a, block_m, **k):
        ng.PREFILL_BM_STATS[block_m] = ng.PREFILL_BM_STATS.get(block_m, 0) + 1
        out = pool[-1] if pool else torch.empty(len(x), 8)
        out[: len(x) - (block_m == skips)] = 1
        return out.clone()
    monkeypatch.setattr(ng, "gemm_4bit_grouped", forward)
    for skips, rc in ((None, 0), (64, 40)):
        pool.clear()
        assert F.main(["gate", "--smoke", "--out", str(tmp_path)]) == rc


def test_the_forecast_is_what_its_inputs_say():
    import forecast
    d = json.loads((HERE / "receipts/forecast.json").read_text())
    x, was = d["inputs"], d["forecast"]
    assert x["cards"] == forecast.cards()                                   # July's sweep, as committed here

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(map(same, a, b))
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    assert same(json.loads(json.dumps(forecast.compute(x))), was)
    lane = was["lane"]
    assert [lane[str(n)]["bf16"] < 1 and lane[str(n)]["fp32"] < 1 for n in F.LENGTHS] == [True] * 4
    ratio = was["tile_ratio"]
    assert min(ratio["NVIDIA GeForce RTX 5090"]) == 1.9 and max(ratio["NVIDIA B200"] + ratio["NVIDIA H200"]) == 1.35


def test_the_compiled_forward_multiplies_one_way_on_the_5090():
    rows = [r for r in json.loads((HERE / "receipts/compiled.json").read_text()) if r["arch"] == "sm_120"]
    assert [(r["projection"], r["height"]) for r in rows] == [(p, h) for p in ("gate_up", "down") for h in (32, 64, 128)]
    assert {(r["triton"], *r["multiply"]) for r in rows} == {("3.4.0", "HMMA.1688.F32.TF32")}


def test_the_power_receipt_says_what_the_plan_builds_on():
    pytest.importorskip("torch")
    import numpy as np
    import power
    d = json.loads((HERE / "receipts/power.json").read_text())
    assert d["runs"] == power.N and len(d["outcomes"]) == 5 * 2 * 14
    for name in ("dth-512", "dth-1024", "dth-2048"):
        assert d["sd_pct"][name] == {ad: round(100 * float(power.dth(int(name[4:]), ad).std()), 3) for ad in F.DTYPES}
    p = {(r["noise_of"], r["times"], r["bar"], r["true"]): r for r in d["outcomes"]}
    plan = (HERE / "PREREG-fth.md").read_text()
    rows = [("grt-4096", 1), ("grt-4096", 2), ("dth-2048", 1), ("dth-1024", 1), ("dth-1024", 2), ("dth-512", 1), ("dth-512", 2)]
    table = [line.split(" | ")[2:] for line in plan[plan.index("| noise of |"):].splitlines()[2:9]]
    for (name, times), cells in zip(rows, table, strict=True):
        right = [p[(name, times, *k)][end] for *k, end in ((0.98, 0.97, "HELD"), (0.98, 0.99, "FALSIFIED"), (1.0, 0.98, "HELD"), (1.0, 1.01, "FALSIFIED"))]
        assert [c.strip(" |") for c in cells] == ["> 99.9 %" if v > 0.999 else f"{100 * v:.1f} %" for v in right]
    wrong = [max(r["HELD" if r["true"] > r["bar"] else "FALSIFIED"] for r in d["outcomes"] if r["times"] == t) for t in (1, 2)]
    assert f"in more than {100 * wrong[0]:.1f} % of runs, at twice the noise {100 * wrong[1]:.1f} %" in plan
    old = [100 * p[n, 1, 1.0, 0.98]["UNTESTED_by_dth_rule"] for n in ("dth-1024", "dth-512")]
    assert f"in {old[0]:.0f} and {old[1]:.0f} % of cases" in plan
    flat, rng = {ad: np.ones((20, 10)) for ad in F.DTYPES}, np.random.default_rng(0)
    assert power.outcome(flat, 0.98, 0.979, 1, rng)["HELD"] == 1 and power.outcome(flat, 0.98, 0.981, 1, rng)["FALSIFIED"] == 1


def test_the_plan_quotes_its_receipts():
    plan = (HERE / "PREREG-fth.md").read_text()
    d = json.loads((HERE / "receipts/forecast.json").read_text())
    for n in F.LENGTHS:
        low, tall = d["inputs"]["lane_tiles"][str(n)]
        c = d["forecast"]["lane"][str(n)]
        assert f"| {n:,} | {tall:.0f} to {low:.0f} | {c['forward']:.2f} | {c['bf16']:.3f} | {c['fp32']:.3f} |" in plan
        assert f"| **{n:,} tokens** {'(primary) ' if n == F.DECIDES else ''}| at most **{F.BARS[n]:.2f}** | FALSIFIED |" in plan
    ratio = d["forecast"]["tile_ratio"]
    for cards, text in ((("GeForce RTX 5090",), "**{:.2f} to {:.2f}**"), (("B200", "H200"), "**{:.2f} to {:.2f}**"), (("A100 80GB PCIe",), "{:.2f} to {:.2f}"),
                        (("L40", "RTX 2000 Ada Generation", "RTX 4000 Ada Generation", "RTX PRO 4500 Blackwell", "RTX A4000", "RTX A4500", "L4"), "{:.2f} to {:.2f}")):
        cells = [r for c in cards for r in ratio["NVIDIA " + c]]
        assert f"| {text.format(min(cells), max(cells))} |" in plan, cards
    r = d["forecast"]["recipes"]
    assert r["packed, 1 x 4,096 tokens, 4 micro-batches"]["saved_of_wall_pct"] == [2.7, 3.5] and "**2.7 to 3.5 %**" in plan
    short = [x for name in r if "short" in name for x in r[name]["saved_of_wall_pct"]]
    assert f"{min(short)} to {max(short)} %" in plan
    assert r["layer-major, offloaded experts, 4 micro-batch(es) pooled"]["saved_of_wall_pct"] == [0.6, 0.7] and "0.6 to 0.7 %" in plan
    said = " ".join(plan.split())
    assert "Whatever this box reads, it neither revives nor licenses the backward rule." in said and "(399 of 992)" in said
