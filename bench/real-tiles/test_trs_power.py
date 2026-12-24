"""power.py's fast copy of the verdict rule against trs_box.py's own, and what the plan quotes from its receipt."""
import json
import pathlib

import numpy as np
import power as P
import pytest
import trs_box as T

HERE = pathlib.Path(__file__).parent


@pytest.mark.parametrize("true", [0.978, 0.984, 0.985, 0.987])
def test_the_simulation_judges_as_the_reducer_does(true):
    """Runs drawn by power.py, written out as the reducer's readings and judged by ``bar`` one at a time."""
    n, limit, sides, drawn = 60, 0.985, [], {}
    for ad in T.DTYPES:
        reads, own = P.draw(ad, P.FTH, False, true, 24, 5, np.random.default_rng(3), n)
        own = np.where(np.arange(n) % 7 == 0, 1.006, own)                   # some runs whose shipped arm does not repeat itself
        sides.append(np.stack([P.one_side(r, limit, own) for r in reads.values()]))
        drawn[ad] = reads, own
    want = {"HELD": 0, "FALSIFIED": 0, "UNTESTED": 0}
    for i in range(n):
        reads = {ad: {when: {"median": np.median(r[i]), "halves": [np.median(r[i, :12]), np.median(r[i, 12:])], "self_pair": {"ship": own[i]}}
                      for when, r in reads.items()} for ad, (reads, own) in drawn.items()}
        want[T.bar(reads, limit, "ship")] += 1
    got = P.share(sides)
    assert {k: round(v * n) for k, v in got.items()} == want and want["UNTESTED"] > 0


def test_the_ratio_is_the_reducers():
    """One row's two runs of each arm: the sum over the sum, as ``trs_box.ratio`` reads them."""
    rows, rng = 6, np.random.default_rng(0)
    ms = {(arm, r, way): float(rng.uniform(2900, 3100)) for arm in ("cap", "ship") for r in range(rows) for way in (0, 5)}
    runs = [{"arm": a, "row": r, "pass": way, "time": "new", "ms": v} for (a, r, way), v in ms.items()]
    got = T.ratio(runs, "cap", "ship", "new")
    own = np.array([sum(ms["cap", r, w] for w in (0, 5)) / sum(ms["ship", r, w] for w in (0, 5)) for r in range(rows)])
    assert np.isclose(got["median"], np.median(own)) and np.allclose(got["halves"], [np.median(own[:3]), np.median(own[3:])])
    assert np.isclose(got["self_pair"]["ship"], np.median([ms["ship", r, 0] / ms["ship", r, 5] for r in range(rows)]))


# --------------------------------------------------------------------------------------------- what PREREG-trs.md quotes --

PAGE = (HERE / "PREREG-trs.md").read_text()
FLAT = " ".join(PAGE.split())
R = json.loads((HERE / "receipts/power.json").read_text())
PRICES = ("none", "fth, by row", "fth, by run", "dth, by row", "dth, by run")


def _cells(first):
    return [[c.strip() for c in ln.replace("**", "").strip("|").split("|")] for ln in PAGE.splitlines() if ln.replace("**", "").startswith(f"| {first} |")]


def _got(limit, true, price, times=1):
    return next(r for r in R["outcomes"] if (r["bar"], r["true"], r["price"], r["times"]) == (limit, true, price, times))


def test_the_receipt_is_todays_forecast():
    now = P.forecast()
    assert R["runs"] == P.N == 20000 and all(np.isclose(R["forecast"][ad][k], v) for ad in T.DTYPES for k, v in now[ad].items() if k != "new_row_ms")
    assert all(np.isclose(R["forecast"][ad]["new_row_ms"][k], v, atol=1e-6) for ad in T.DTYPES for k, v in now[ad]["new_row_ms"].items())


def test_the_forecast_table():
    f = [R["forecast"][ad] for ad in T.DTYPES]
    assert _cells("the shipped step") == [["the shipped step", *(f"{x['step_ms']:,.0f} ms" for x in f)]]
    for first, key in (("`cap` over `ship`, a row's repeats", "cap/ship"), ("`both` over `cap`, a row's repeats", "both/cap")):
        assert _cells(first) == [[first, *(f"{x[key]:.3f}" for x in f)]]
    for first, key in (("the same on a new row, if it costs what it cost on FTH's box; on DTH's", "cap/ship"), ("the same on a new row, FTH's box; DTH's", "both/cap")):
        assert _cells(first) == [[first, *("; ".join(f"{x[f'{key}, a new row as on {box}s box']:.3f}" for box in ("fth'", "dth'")) for x in f)]]
    assert "comes to {:.3f} (bf16) and {:.3f} (fp32) here".format(*(x["both/cap, by DTH's own bar"] for x in f)) in FLAT
    assert "would be {:.3f} (bf16) and {:.3f} (fp32)".format(*(x["cap/ship at 2,048, half the step"] for x in f)) in FLAT
    assert "an fp32 step of eight layers {:.0f} and {:.0f} ms (medians)".format(*(f[1]["new_row_ms"][k] / P.STACKS for k in ("fth", "dth"))) in FLAT


def test_the_power_table():
    """Every row, and what is said under it."""
    rows, limit = {}, None
    for ln in PAGE.splitlines():
        c = [x.strip() for x in ln.replace("**", "").strip("|").split("|")]
        if len(c) == 7 and c[1][:2] == "0.":
            limit = {"C4 (0.985)": 0.985, "B4 (0.99)": 0.99}.get(c[0], limit)
            rows[limit, float(c[1].split(",")[0])] = [float(x) for x in c[2:]]
    assert len(rows) == 6 and {bar for bar, _ in rows} == {0.985, 0.99}
    for (bar, true), shown in rows.items():
        got = [_got(bar, true, p) for p in PRICES]
        assert shown == [round(100 * g["HELD"], 1) for g in got], (bar, true)
        assert all(g["FALSIFIED"] == 0 for g in got)
        assert all(abs(_got(bar, true, p, 5)["HELD"] - g["HELD"]) <= 0.05 for p, g in zip(PRICES, got))
    on = max(_got(bar, bar, p)["HELD"] for bar in (0.985, 0.99) for p in PRICES)
    assert f"on a bar reads HELD in at most {100 * on:.1f} % of the runs" in FLAT
    for bar in (0.985, 0.99):
        over = [_got(bar, round(bar + 0.001, 3), p) for p in PRICES]
        assert max(g["HELD"] for g in over) == 0 and min(g["FALSIFIED"] for g in over) >= 0.98
    assert _got(0.985, 0.982, "dth, by row")["UNTESTED"] > 0.99             # "a cap that saves 1.8 % on the repeats reads UNTESTED"


def test_the_plan_names_the_kits_own_numbers():
    run = (HERE / "trs_run.sh").read_text()
    for name, (_, _, _, limit) in T.BARS.items():
        assert any(ln.startswith(f"| **{name}**") and f"at most **{limit:.{3 if limit == 0.985 else 2}f}**" in ln for ln in PAGE.splitlines()), name
    for text in (f"more than **{T.STOP}**", f"at least **{T.COS_BAR}**", f"at most **{T.PEAK_BAR // 2 ** 20} MiB**", f"within {T.SELF_LO} to {T.SELF_HI}",
                 f"at least {T.FLOOR_MHZ:,} MHz", "at least 575 W", "at least 72 GiB", f"uses {T.needed(lambda n: n):,} of them"):
        assert text in FLAT, text
    assert f"MIN_RAM_GIB=72; FLOOR_MHZ={T.FLOOR_MHZ}; STOCK_W=575" in run
    assert T.ARMS == {"ship": {}, "cap": {"GNF4_PREFILL_TILE_MAX": "64"}, "both": {"GNF4_PREFILL_TILE_MAX": "64", "GNF4_DGRAD_TILE_RULE": "cost"}}
    assert "| `cap` | `GNF4_PREFILL_TILE_MAX=64` |" in PAGE and "| `both` | the same, and `GNF4_DGRAD_TILE_RULE=cost` |" in PAGE
    rows = {n: len(T.ORDERS) * per for n, per in T.ROWS.items()}
    assert f"**{rows[4096]} rows of 4,096 tokens in six groups of four, and {rows[2048]} of 2,048 in six groups of two.**" in PAGE


def test_the_plan_says_that_the_backward_rules_bar_failed_where_it_first_names_the_rule():
    at = PAGE.index("GNF4_DGRAD_TILE_RULE")
    assert "Lane DTH's bar for that rule failed, and it stays failed." in " ".join(PAGE[at:at + 120].split())
    assert "backward" not in PAGE[:at - 40]


def test_every_outcome_has_a_licence_row():
    table = [ln for ln in PAGE[PAGE.index("## What follows"):].splitlines() if ln.startswith("|")]
    for word in ("BITS_CHANGED", "STOPPED_EARLY", "C4 FALSIFIED", "C2 or M FALSIFIED", "X FALSIFIED", "B4, or X or M of `both`, FALSIFIED", "UNTESTED", "No verdict"):
        assert any(word in ln.split("|")[1] for ln in table), word
