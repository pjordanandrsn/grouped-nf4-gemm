"""Lane DTH's receipts: today's reducer still makes its verdict from its records, and RESULTS-dth.md's numbers are what they hold."""
import json
import math
import pathlib
import shutil
import statistics

import nf4_grouped as ng
import pytest
import tiles_ab as T
import torch

HERE = pathlib.Path(__file__).parent / "receipts/dth-5090-1"
CELLS = [(n, ad) for n in T.LENGTHS for ad in T.DTYPES]
EXPERTS, TOP_K = 128, 8


def _json(name):
    return json.loads((HERE / name).read_text())


def _cell(tokens, adapters):
    return _json(f"layers-{tokens}.json")["cells"][adapters]


def _ratios(tokens, adapters, over, under):
    """Block by block, one arm's time over another's."""
    ms = {arm: [sum(p["ms"] for p in _cell(tokens, adapters)["timed"] if p["block"] == b and p["arm"] == arm) for b in range(T.BLOCKS)] for arm in (over, under)}
    return [a / b for a, b in zip(ms[over], ms[under])]


def _leaves(v, at=()):
    """Every value of a nested file by its place."""
    if isinstance(v, (dict, list)):
        return {k: x for key, item in (v.items() if isinstance(v, dict) else enumerate(v)) for k, x in _leaves(item, (*at, key)).items()}
    return {at: v}


def test_the_verdict_is_what_the_records_say(tmp_path):
    for name in ("gate.json", *(f"layers-{n}.json" for n in T.LENGTHS)):
        shutil.copy(HERE / name, tmp_path)
    assert T.main(["reduce", "--out", str(tmp_path)]) == 41                 # a bar without an answer
    v, again = _json("verdict.json"), json.loads((tmp_path / "verdict.json").read_text())
    old, new = _leaves(v), _leaves(again)
    assert old.keys() == new.keys()
    for at, x in old.items():                                               # from Python 3.12 on, sum() of floats rounds otherwise in the last digit
        assert math.isclose(new[at], x, rel_tol=1e-12, abs_tol=1e-12) if isinstance(x, float) else new[at] == x, at
    assert (v["gate"], v["delta"], v["rule_from_tokens"], v["void"]) == ("HELD", "FALSIFIED", None, [])
    assert v["rule"] == {"4096": "FALSIFIED", "2048": "HELD", "1024": "HELD", "512": "UNTESTED"}


@pytest.mark.parametrize("over,under,want", [
    ("reuse_dgrad", "reuse", (0.954, 0.982, 0.970, 0.976, 0.966, 0.979, 1.004, 0.995)),
    ("reuse_tiles", "reuse", (1.022, 0.776, 1.029, 0.995, 0.945, 0.828, 0.925, 0.905)),
    ("reuse_both", "reuse", (0.976, 0.752, 0.998, 0.971, 0.913, 0.806, 0.927, 0.902)),
    ("device_read", "reuse", (0.914, 0.713, 0.956, 0.956, 0.940, 0.859, 0.910, 0.977)),
    ("device_read", "reuse_both", (0.936, 0.951, 0.958, 0.985, 1.030, 1.068, 0.982, 1.078))])
def test_the_table_of_ratios(over, under, want):
    assert [round(statistics.median(_ratios(*c, over, under)), 3) for c in CELLS] == list(want)


def test_the_blocks_behind_the_bars():
    r = {c: _ratios(*c, "reuse_dgrad", "reuse") for c in CELLS}
    assert all(x < 1 for (n, _), v in r.items() if n in (2048, 1024) for x in v)
    span = {c: (round(min(v), 2), round(max(v), 2)) for c, v in r.items()}
    assert (span[4096, "fp32"], span[4096, "bf16"], span[2048, "fp32"]) == ((0.78, 1.15), (0.95, 0.96), (0.97, 0.98))
    cells = _json("verdict.json")["cells"]
    assert round(cells["512"]["fp32"]["self_pair"]["reuse_dgrad"], 3) == 0.988
    assert round(statistics.median(_ratios(4096, "bf16", "reuse_both", "reuse_dgrad")), 3) == 1.023
    assert round(statistics.median(_ratios(4096, "fp32", "reuse_both", "reuse_dgrad")), 3) == 0.763
    assert max(cells[str(n)][ad]["rule"]["peak_rise"] for n, ad in CELLS) < 0.1 * 2 ** 20
    assert round(max(cells[str(n)][ad]["reported"]["worst_diff"]["reuse_dgrad"] for n, ad in CELLS), 4) == 0.0046
    steady = {ad: _ratios(4096, ad, "reuse_both", "reuse_tiles") for ad in T.DTYPES}
    assert {ad: round(statistics.median(v), 3) for ad, v in steady.items()} == {"bf16": 0.955, "fp32": 0.965}
    assert max(x for v in steady.values() for x in v) < 1
    falls = [-cells[str(n)][ad]["reported"]["tiles_alone"]["peak_rise"] / 2 ** 20 for n, ad in CELLS if n < 2048]
    assert (round(min(falls)), round(max(falls))) == (162, 720)


@pytest.mark.parametrize("tokens,first,second,tiled", [(4096, (499, 462, 515), (312, 309, 312), (322, 310)), (2048, (274, 249, 356), (167, 166, 168), (171, 166))])
def test_the_first_step_on_a_routing_pays_with_fp32_adapters(tokens, first, second, tiled):
    ms = {arm: [p["ms"] for p in _cell(tokens, "fp32")["paired"] if p["arm"] == arm] for arm in T.ARMS}
    assert [p["arm"] for p in _cell(tokens, "fp32")["paired"][:len(T.ARMS)]] == list(T.ARMS)       # ``reuse`` first on every routing
    for arm, want in (("reuse", first), ("reuse_dgrad", second)):
        assert tuple(round(f(ms[arm])) for f in (statistics.median, min, max)) == want
    assert tuple(round(statistics.median(ms[arm])) for arm in ("reuse_tiles", "reuse_both")) == tiled


def test_the_count_was_wrong_in_size():
    routing, gate, cost = torch.Generator().manual_seed(595), _json("gate.json")["lengths"], ng._DGRAD_TILE_COST
    per_tile, table = [], []
    for n in T.LENGTHS:
        ms = {tuple(r["config"]): r["ms"] for r in gate[str(n)]["configs"]}
        assert all(r["equal"] for r in gate[str(n)]["configs"])
        sizes = [int(c) for ids in T.G.fresh_routing(torch, routing, EXPERTS, n, TOP_K)[:3] for c in torch.bincount(ids, minlength=EXPERTS)]
        tiles = {h: sum(-(-c // h) for c in sizes) for h in (32, 64)}
        timed = ms[64, *T.BASE[1:]] / ms[T.BASE]
        per_tile.append(timed * tiles[32] / tiles[64])
        table.append((round(tiles[64] * cost[64] / tiles[32] / cost[32], 2), round(timed, 2), round(ms[128, *T.BASE[1:]] / ms[T.BASE], 2)))
    assert (round(min(per_tile), 2), round(max(per_tile), 2)) == (1.52, 1.60)
    assert table == [(0.72, 0.82, 0.78), (0.77, 0.88, 0.81), (0.75, 0.89, 1.04), (1.04, 1.15, 1.67)]


def test_the_forward_is_cut_otherwise_by_the_prototype_only_from_2048_tokens(monkeypatch):
    """What RESULTS-dth.md calls a lead: the shipped forward's height against the prototype's."""
    from nf4_device_routes import DeviceRoutes
    for name in ("GNF4_PREFILL_TILE_RULE", "GNF4_PREFILL_TILE_D"):
        monkeypatch.delenv(name, raising=False)
    routing = torch.Generator().manual_seed(0)
    for n, shipped in ((4096, 128), (2048, 128), (1024, 64), (512, 64)):
        for ids in T.G.fresh_routing(torch, routing, EXPERTS, n, TOP_K):
            sizes = [int(c) for c in torch.bincount(ids, minlength=EXPERTS) if c]
            assert ng._prefill_block_m_cost(sizes) == shipped and DeviceRoutes(ids, EXPERTS).height == 64
