"""power.py's fast copy of the verdict rule against trs_box.py's own, and what the plan quotes from its receipt."""
import json
import pathlib

import numpy as np
import power as P
import pytest
import trs_box as T

HERE = pathlib.Path(__file__).parent


@pytest.mark.parametrize("how,true", [("run", 0.979), ("run", 0.984), ("half", 0.982), ("row", 0.985), ("run", 0.987)])
def test_the_simulation_judges_as_the_reducer_does(how, true):
    """Runs drawn by power.py, written out as the reducer's readings and judged by ``bar`` one at a time."""
    n, limit, sides, drawn = 60, 0.985, [], {}
    for ad in T.DTYPES:
        reads, own = P.draw(ad, P.FTH, how, true, 4096, 5, np.random.default_rng(3), n)
        assert {k: r.shape for k, r in reads.items()} == dict.fromkeys(T.TIMES, (n, T.rows_of(ad, 4096)))
        own = np.where(np.arange(n) % 7 == 0, 1.006, own)                   # some runs whose shipped arm does not repeat itself
        sides.append(np.stack([P.one_side(r, limit, own) for r in reads.values()]))
        drawn[ad] = reads, own
    want = {"HELD": 0, "FALSIFIED": 0, "UNTESTED": 0}
    for i in range(n):
        reads = {}
        for ad, (got, own) in drawn.items():
            half = T.rows_of(ad, 4096) // 2
            reads[ad] = {when: {"middle": T.middle(list(r[i])), "halves": [T.middle(list(r[i, :half])), T.middle(list(r[i, half:]))], "self_pair": {"ship": own[i]}} for when, r in got.items()}
        want[T.bar(reads, limit)] += 1
    got = P.share(sides)
    assert {k: round(v * n) for k, v in got.items()} == want and want["UNTESTED"] > 0


@pytest.mark.parametrize("ad", T.DTYPES)
def test_the_ratio_is_the_reducers(ad):
    """The registered passes with made-up times: a row's ratio is mean over mean, the trimmed mean is numpy's own sort and mean, a self-pair is first over last."""
    rng, runs = np.random.default_rng(0), []
    for g, i, arm, mine, kinds in T.schedule(ad, 4096):
        runs += [{"arm": arm, "row": r, "pass": i, "time": when, "ms": float(rng.uniform(2900, 3100))} for when in kinds for r in mine]
    rows = T.rows_of(ad, 4096)
    for when, count in (("new", T.PLAN[ad, 4096][1]), ("again", 2)):
        ms = {arm: np.array([[p["ms"] for p in runs if (p["arm"], p["row"], p["time"]) == (arm, r, when)] for r in range(rows)]) for arm in T.ARMS}
        assert ms["cap"].shape == (rows, count)
        own, got = ms["cap"].mean(1) / ms["ship"].mean(1), T.ratio(runs, when)
        cut_ = lambda x: np.sort(x)[len(x) // 5:len(x) - len(x) // 5].mean()                         # noqa: E731
        assert np.isclose(got["middle"], cut_(own)) and np.allclose(got["halves"], [cut_(own[:rows // 2]), cut_(own[rows // 2:])])
        assert np.isclose(got["self_pair"]["ship"], cut_(ms["ship"][:, 0] / ms["ship"][:, -1])) and np.isclose(P.middle(own[None])[0], got["middle"])


def test_a_new_rows_cost_is_shared_or_drawn_as_the_receipt_says(monkeypatch):
    """``row``: the arms' times differ by nothing but the saving. ``run``: they do. ``half``: they do by half as much."""
    monkeypatch.setattr(P, "steps", lambda ad: np.full((8, 4), 3000.0))
    monkeypatch.setattr(P, "savings", lambda ad: np.ones(3))
    spread = {how: P.draw("fp32", P.DTH, how, 1.0, 4096, 1, np.random.default_rng(1), 400)[0] for how in ("row", "run", "half")}
    assert all(np.all(r["again"] == 1) for r in spread.values()) and np.all(spread["row"]["new"] == 1)
    assert spread["run"]["new"].std() > 0.004 and np.isclose(spread["half"]["new"].std() / spread["run"]["new"].std(), 0.5, atol=0.02)


# --------------------------------------------------------------------------------------------- what PREREG-trs.md quotes --

PAGE = (HERE / "PREREG-trs.md").read_text()
FLAT = " ".join(PAGE.split())
R = json.loads((HERE / "receipts/power.json").read_text())
HOW = ("by row", "half", "by run")


def _cells(first):
    return [[c.strip() for c in ln.replace("**", "").strip("|").split("|")] for ln in PAGE.splitlines() if ln.replace("**", "").startswith(f"| {first} |")]


def _got(name, true, price, times=1):
    return next(r for r in R["outcomes"] if (r["bar"], r["true"], r["price"], r["times"]) == (name, true, price, times))


def test_the_receipt_is_todays_forecast():
    now = P.forecast()
    assert R["runs"] == P.N == 20000 and all(np.isclose(R["forecast"][ad][k], v) for ad in T.DTYPES for k, v in now[ad].items() if k != "new_row_ms")
    assert all(np.isclose(R["forecast"][ad]["new_row_ms"][k], v, atol=1e-6) for ad in T.DTYPES for k, v in now[ad]["new_row_ms"].items())


def test_the_forecast_table():
    f = [R["forecast"][ad] for ad in T.DTYPES]
    assert _cells("the shipped step") == [["the shipped step", *(f"{x['step_ms']:,.0f} ms" for x in f)]]
    first = "`cap` over `ship`, a row's repeats"
    assert _cells(first) == [[first, *(f"{x['cap/ship']:.3f}" for x in f)]]
    first = "the same on a new row, if it costs what it cost on FTH's box; on DTH's"
    assert _cells(first) == [[first, *("; ".join(f"{x[f'cap/ship, a new row as on {box}s box']:.3f}" for box in ("fth'", "dth'")) for x in f)]]
    assert "would be {:.3f} (bf16) and {:.3f} (fp32)".format(*(x["cap/ship at 2,048, half the step"] for x in f)) in FLAT
    assert "an fp32 step of eight layers {:.0f} and {:.0f} ms (medians)".format(*(f[1]["new_row_ms"][k] / P.STACKS for k in ("fth", "dth"))) in FLAT


def test_the_power_table():
    """Every row, and what is said about it: the truth on new rows, the chances, and whether a HELD is right."""
    seen, true, limit = [], None, T.BARS["C4"][1]
    for ln in PAGE.splitlines():
        c = [x.strip() for x in ln.replace("**", "").strip("|").split("|")]
        if len(c) != 7 or c[1] not in ("FTH's box", "DTH's box"):
            continue
        true, box = float(c[0].split(",")[0]) if c[0] else true, c[1][:3].lower()
        seen.append((true, box))
        got = [_got("C4", true, f"{box}, {how}") for how in HOW]
        assert c[2:] == [f"{got[0]['new']:.3f}", *(f"{100 * g['HELD']:.1f}" for g in got), "right" if got[0]["new"] <= limit else "wrong"], (true, box)
        assert all(g["FALSIFIED"] == 0 for g in got) and all(abs(_got("C4", true, g["price"], 5)["HELD"] - g["HELD"]) <= 0.01 for g in got)
    assert seen == [(t, b) for t in (0.979, 0.982, 0.984) for b in ("fth", "dth")]
    c4 = [r for r in R["outcomes"] if r["bar"] == "C4"]
    over = [r for r in c4 if r["true"] >= 0.986]
    assert max(r["HELD"] for r in over) == 0 and min(r["FALSIFIED"] for r in over) >= 0.97
    assert {t: max(r["FALSIFIED"] for r in c4 if r["true"] <= 0.984 and r["times"] == t) <= most for t, most in ((1, 0), (5, 1e-4))} == {1: True, 5: True}
    assert min(r["HELD"] for r in R["outcomes"] if (r["bar"], r["true"]) == ("C2", 0.979)) >= 0.9995 and min(r["HELD"] for r in R["outcomes"] if (r["bar"], r["true"]) == ("C2", 0.998)) >= 0.40


def test_how_often_a_pass_is_wrong():
    worst = {over: max(r["HELD"] for r in R["edge"] if r["over"] == over) for over in (0, 0.0005, 0.001, 0.002)}
    assert all(np.isclose(r["new"], T.BARS["C4"][1] + r["over"]) for r in R["edge"]) and len(R["edge"]) == 8
    assert ("with the true ratio on new rows on the bar, a run reads HELD in {:.0f} %; at 0.0005 over the bar in {:.0f} %, at 0.001 over in {:.0f} %, at 0.002 over in {:.0f} %."
            .format(*(100 * v for v in worst.values()))) in FLAT
    assert "**On new rows a HELD can be wrong.**" in PAGE
    wrong = [r["new"] for r in R["outcomes"] + R["edge"] if r.get("bar", "C4") == "C4" and r["new"] > T.BARS["C4"][1] + 1e-9 and r["HELD"] > 0]
    assert f"**A wrong pass is a small one:** in every case above the cap then still saved {100 * (1 - max(wrong)):.1f} % or more" in FLAT
    assert [r["HELD"] for r in R["outcomes"] if r["bar"] == "C4" and r["true"] == 1] == [0] * 14 and "One that saves nothing never read HELD." in FLAT


def test_the_plan_names_the_kits_own_numbers():
    run = (HERE / "trs_run.sh").read_text()
    for name, (_, limit) in T.BARS.items():
        assert any(ln.startswith(f"| **{name}**") and f"at most **{limit:.{3 if limit == 0.985 else 2}f}**" in ln for ln in PAGE.splitlines()), name
    for text in (f"more than **{T.STOP}**", f"at least **{T.COS_BAR}**", f"at most **{T.PEAK_BAR // 2 ** 20} MiB**", f"within {T.SELF_LO} to {T.SELF_HI}",
                 f"at least {T.FLOOR_MHZ:,} MHz", "at least 575 W", "at least 72 GiB", f"uses {T.needed(lambda n: n):,} of them"):
        assert text in FLAT, text
    assert f"MIN_RAM_GIB=72; FLOOR_MHZ={T.FLOOR_MHZ}; STOCK_W=575" in run
    assert T.ARMS == {"ship": {}, "cap": {"GNF4_PREFILL_TILE_MAX": "64"}} and "| `cap` | `GNF4_PREFILL_TILE_MAX=64` |" in PAGE
    rows = [ln for ln in PAGE.splitlines() if ln.startswith(("| bf16 |", "| fp32 |"))]
    assert rows == [f"| {ad} | {n:,} | {T.rows_of(ad, n)} | {times} | 2 |" for (ad, n), (_, times) in T.PLAN.items()]
    assert T.TRIM == 0.2 and "cut a fifth of them from each side, rounded down" in FLAT and "**A pass is one arm on six rows.**" in PAGE and T.PER == 6
    k = {n: (n - len(range(int(T.TRIM * n), n - int(T.TRIM * n)))) // 2 for n in (36, 12, 18, 6)}
    assert "Of {} rows that cuts {} on each side, of {} rows {}.".format(36, k[36], 12, k[12]) in FLAT and "Of {} rows it cuts {} on each side, of {} rows {}.".format(18, k[18], 6, k[6]) in FLAT


def test_the_plan_says_that_the_backward_rules_bar_failed_where_it_first_names_the_rule():
    at = PAGE.index("GNF4_DGRAD_TILE_RULE")
    assert "Lane DTH's bar for that rule failed, and it stays failed." in " ".join(PAGE[at:at + 120].split())
    assert "backward" not in PAGE[:at - 40]
    assert "B4 was never read, so it did not fail" in FLAT and "GNF4_DGRAD_TILE_RULE" not in (HERE / "trs_box.py").read_text()


def test_every_outcome_has_a_licence_row():
    table = [ln for ln in PAGE[PAGE.index("## What follows"):].splitlines() if ln.startswith("|")]
    for word in ("BITS_CHANGED", "STOPPED_EARLY", "C4 FALSIFIED", "C2 or M FALSIFIED", "X FALSIFIED", "C4, C2, X and M HELD", "UNTESTED", "No verdict"):
        assert any(word in ln.split("|")[1] for ln in table), word
