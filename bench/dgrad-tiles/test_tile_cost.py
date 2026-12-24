"""The instruction counts behind ``GNF4_DGRAD_TILE_RULE=cost``: the kernel's table is the receipt's, the receipt says what PREREG-dth.md says
of it, and at the pinned triton a fresh compile gives the same numbers."""
import json
import pathlib
import sys

import pytest
import tile_cost as C

ROWS = json.loads((pathlib.Path(__file__).parent / "receipts/tile-cost.json").read_text())
BY = {(r["arch"], r["shape"], tuple(r["config"])): r for r in ROWS}
LOW, HIGH = C.PAIR


def test_the_kernels_table_is_the_receipts():
    pytest.importorskip("torch")
    from nf4_grouped import _DGRAD_DEFAULT, _DGRAD_TILE_COST
    assert _DGRAD_DEFAULT == LOW and HIGH[1:] == LOW[1:]
    assert _DGRAD_TILE_COST == {c[0]: BY["sm_120", "gate_up", c]["per_tile"] for c in C.PAIR}
    assert {r["triton"] for r in ROWS} == {"3.4.0"} and len(ROWS) == len(BY) == len(C.JOBS)


def test_why_only_these_two_heights():
    grid = [r for (arch, shape, _), r in BY.items() if (arch, shape) == ("sm_120", "gate_up")]
    best = {h: min((r for r in grid if r["config"][0] == h and not r["spills"]), key=lambda r: r["per_tile"]) for h in (32, 64, 128)}
    assert tuple(best[32]["config"]) == LOW and tuple(best[64]["config"]) == HIGH
    assert best[128]["per_tile"] > 2 * best[64]["per_tile"]                 # twice the height at most halves the tiles: never cheaper
    ratio = {at: BY[(*at, LOW)]["per_tile"] / BY[(*at, HIGH)]["per_tile"] for at in (("sm_120", "gate_up"), ("sm_120", "down"), ("sm_86", "gate_up"),
                                                                                  ("sm_90", "gate_up"), ("sm_90", "down"))}
    here = ratio["sm_120", "gate_up"]
    assert here == pytest.approx(0.7327, abs=1e-4) and all(abs(r / here - 1) < 0.03 for r in ratio.values())


def test_the_h100_check_weighs_each_config_by_its_tiles():
    counts = [{"arch": "sm_90", "shape": s, "config": list(c), "per_tile_row": c[0] * (3 if s == "down" else 1)} for s in C.SHAPES for c in C.SWEPT]
    call = {"op": "bwd", "N": 1536, "K": 2048, "sizes": [33, 1], "eids": [0, 1]}
    calls = {"calls": [call, dict(call), call | {"op": "fwd", "sizes": [999]}, call | {"N": 2048, "K": 768, "sizes": [64], "eids": [2]}]}
    sweep = {"dgrad": [{"config": None, "total_ms": 9.0}] + [{"config": list(c), "total_ms": 2.0 * (i + 1)} for i, c in enumerate(C.SWEPT)]}
    got = {tuple(c): (counted, timed) for c, counted, timed in C.check(counts, sweep, calls)}
    assert got[LOW] == (1.0, 1.0)                                           # 3 tiles of 32 at 1, 2 at 3: 288
    assert got[64, 64, 64, 4] == (round((2 * 64 + 1 * 64 * 3) / 288, 3), 2.0)


@pytest.mark.parametrize("job", [(120, "gate_up", LOW), (120, "gate_up", HIGH), (120, "down", HIGH), (90, "gate_up", (64, 128, 64, 4))])
def test_a_fresh_compile_gives_the_receipts_counts(job):
    if sys.platform != "linux":
        pytest.skip("triton compiles on Linux only")
    triton = pytest.importorskip("triton")
    if triton.__version__ != "3.4.0":
        pytest.skip(f"the counts belong to triton 3.4.0, not {triton.__version__}")
    got = C.count(*job)
    assert got | {"config": list(got["config"])} == BY[got["arch"], got["shape"], job[2]]
