"""power.py's fast copy of the verdict rule against trs_box.py's own, and what the plan quotes from its receipt."""
import json
import pathlib

import numpy as np
import power as P
import pytest
import trs_box as T

HERE = pathlib.Path(__file__).parent


def _runs(t, i, ad, tokens):
    """Run ``i`` of a draw as the model stage would have written it."""
    out, met = [], {}
    for row, todo in T.schedule(ad, tokens):
        for arm, when in todo:
            k = met[row, arm, when] = met.get((row, arm, when), -1) + 1
            out.append({"row": row, "arm": arm, "time": when, "ms": float(t[arm, when][i, row, k])})
    return out


@pytest.mark.parametrize("name,who,true,more,seen", [("C4", "first", 0.9836, 0, "HRU"), ("C4", "half", 0.9834, 0, "HRU"), ("C4", "arm", 0.979, 0, "U"), ("C4", "first", 0.979, 0.01, "RU"),
                                                     ("C4", "run", 0.9855, 0, "FU"), ("C2", "row", 0.979, 0.04, "RU"), ("C2", "first", 0.979, 0.015, "HR")])
def test_the_simulation_judges_as_the_reducer_does(name, who, true, more, seen):
    """Runs drawn by power.py, written out one by one and judged by ``reading``, ``bar`` and ``worst``."""
    n, (tokens, limit, apart), sides, words = 60, T.BARS[name], [], []
    for ad in T.DTYPES:
        t = P.draw(ad, P.FTH, who, true, tokens, 5, np.random.default_rng(3), n, more)
        each = [_runs(t, i, ad, tokens) for i in range(n)]
        assert not any(np.isnan(p["ms"]) for r in each for p in r) and sum((~np.isnan(x[0])).sum() for x in t.values()) == len(each[0])     # one time a run
        r, gap, own = P.readings(t, T.PLAN[ad, tokens][0])
        want = [T.reading(x) for x in each]
        for k in T.READINGS:
            assert np.allclose([w[k]["middle"] for w in want], P.middle(r[k]))
        assert np.allclose([w["new_at_own_prices"] for w in want], P.middle(r["own"]))
        assert np.allclose([w["gap"] for w in want], gap) and np.allclose([w["self_pair"]["ship"] for w in want], own)
        sides.append(P.one_bar(r, gap, own, limit, apart))
        words.append([T.bar(w, limit, apart) for w in want])
    ends = [T.worst(x) for x in zip(*words)]
    got = {k: round(v * n) for k, v in P.share(sides).items()}
    assert got.pop("passes") == got["HELD"] + got["HELD_ON_REPEATS"] and got == {k: ends.count(k) for k in T.WORDS}
    assert {{"HELD_ON_REPEATS": "R"}.get(e, e[0]) for e in ends} == set(seen)


def test_who_pays_for_a_new_row(monkeypatch):
    """The row's first run pays and no other, whichever of the four cases it is; ``half`` with half the scatter. ``arm``: the other arm's first run too."""
    monkeypatch.setattr(P, "steps", lambda ad: np.full((8, 4), 3000.0))
    monkeypatch.setattr(P, "savings", lambda ad: np.ones(3))
    sd = {}
    for who in P.WHO:
        t = P.draw("fp32", P.DTH, who, 1.0, 4096, 1, np.random.default_rng(1), 400)
        first, again = (np.concatenate([t[arm, when].reshape(-1, t[arm, when].shape[-1]) for arm in T.ARMS]) for when in ("first", "again"))
        paid = first[~np.isnan(first)] - 3000
        assert len(paid) == 400 * T.rows_of("fp32", 4096) and paid.min() > 800 and np.isclose(paid.mean(), P.STACKS * P.price(P.DTH, "fp32").mean(), rtol=0.01)
        dear = np.nansum(again > 3000)
        assert dear == (400 * T.PLAN["fp32", 4096][0] if who == "arm" else 0)
        sd[who] = paid.std()
    assert np.isclose(sd["half"] / sd["first"], 0.5, atol=0.03) and all(np.isclose(sd[w], sd["first"], rtol=0.05) for w in ("row", "run"))


def test_only_the_cap_pays_more_when_the_prices_differ(monkeypatch):
    monkeypatch.setattr(P, "steps", lambda ad: np.full((8, 4), 3000.0))
    t = {more: P.draw("fp32", P.FTH, "first", 1.0, 4096, 0, np.random.default_rng(1), 50, more) for more in (0, 0.01)}
    rise = {arm: t[0.01][arm, "first"] - t[0][arm, "first"] for arm in T.ARMS}
    assert np.nanmax(np.abs(rise["ship"])) == 0 and np.allclose(rise["cap"][~np.isnan(rise["cap"])], 0.01 * (3000 + P.STACKS * P.price(P.FTH, "fp32").mean()))
    assert np.isclose(P.on_new_rows(0.979, P.FTH, more=0.01), P.on_new_rows(0.979, P.FTH) + 0.01)


# --------------------------------------------------------------------------------------------- what PREREG-trs.md quotes --

PAGE = (HERE / "PREREG-trs.md").read_text()
FLAT = " ".join(PAGE.split())
R = json.loads((HERE / "receipts/power.json").read_text())
PAYS_ONCE = ("row", "run", "half", "first")                                 # the four cases in which exactly a row's first run pays for it


def _cells(first):
    return [[c.strip() for c in ln.replace("**", "").strip("|").split("|")] for ln in PAGE.splitlines() if ln.replace("**", "").startswith(f"| {first} |")]


def _got(part="outcomes", **where):
    hit = [r for r in R[part] if all(r[k] == v for k, v in where.items())]
    assert hit, where
    return hit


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
    """Every row, and what is said about it: the truth on new rows, the chance, and whether a HELD is right. The four cases agree."""
    seen, true, limit = [], None, T.BARS["C4"][1]
    for ln in PAGE.splitlines():
        c = [x.strip() for x in ln.replace("**", "").strip("|").split("|")]
        if len(c) != 6 or c[1] not in ("FTH's box", "DTH's box"):
            continue
        true, box = float(c[0].split(",")[0]) if c[0] else true, c[1][:3].lower()
        seen.append((true, box))
        r, = _got(bar="C4", box=box, who="first", true=true, times=1)
        assert c[2:] == [f"{r['new']:.3f}", f"{100 * r['passes']:.1f}", f"{100 * r['HELD']:.1f}", "right" if r["new"] <= limit else "wrong"], (true, box)
    assert seen == [(t, b) for t in (0.979, 0.982, 0.984) for b in ("fth", "dth")]
    once = [r for r in _got(bar="C4") if r["who"] in PAYS_ONCE]
    for r in once:
        assert abs(r["passes"] - _got(bar="C4", box=r["box"], who="first", true=r["true"], times=1)[0]["passes"]) <= (0.011 if r["times"] == 1 else 0.09)
        assert r["who"] == "half" or r["times"] > 1 or abs(r["HELD"] - _got(bar="C4", box=r["box"], who="first", true=r["true"], times=1)[0]["HELD"]) <= 0.011      # half the scatter is surer
    over = [r for r in once if r["true"] >= 0.986]
    assert max(r["passes"] for r in over) == 0 and min(r["FALSIFIED"] for r in over) >= 0.98
    assert max(r["passes"] for r in R["outcomes"] if r["who"] == "arm") == 0 and "If a row were new to each arm, `ship` would not repeat itself, and nothing would be read." in FLAT
    chance = [100 * _got(bar=bar, box=box, who="first", true=0.979, times=1)[0]["HELD"] for bar in ("C4", "C2") for box in ("fth", "dth")]
    assert "at the forecast it comes in {:.0f} % or {:.0f} % of the runs,** and C2's in {:.0f} % or {:.0f} %.".format(*chance) in FLAT
    assert [f"{R['forecast']['fp32'][k]:.3f}" for k in ("cap/ship", "cap/ship at 2,048, half the step")] == ["0.979"] * 2
    assert all(r["passes"] >= 0.97 for r in _got(bar="C2", who="first") + _got(bar="C4", who="first", true=0.979) if r["true"] <= 0.99 and r["times"] == 1)       # "nearly every other run"


def test_how_often_a_pass_is_wrong():
    worst = [max(r["HELD"] for r in _got("edge", over=over)) for over in (0, 0.0005, 0.001, 0.002)]
    assert all(np.isclose(r["new"], T.BARS["C4"][1] + r["over"]) for r in R["edge"]) and len(R["edge"]) == 8 and worst[3] == 0
    assert "With the true ratio on new rows on the bar, a run reads HELD in {:.0f} %; at 0.0005 over it in {:.0f} %, at 0.001 over in {:.1f} %.".format(*(100 * w for w in worst)) in FLAT


def test_what_is_said_when_part_of_the_saving_is_lost_on_a_new_row():
    """The card waits for the host there. The strict reading sees it where the readings with one price for both arms do not."""
    head, = _cells("lost on a new row, of what `cap` saves")
    share = [{"none": 0, "all": 1}.get(c) if c in ("none", "all") else float(c.split()[0]) / 100 for c in head[1:]]
    got = [[_got("lost", bar="C4", box=box, lost=x)[0] for box in ("fth", "dth")] for x in share]
    assert share == [0, 0.1, 0.25, 0.5, 1] and {r["lost"] for r in R["lost"]} == set(share)
    for first, key, form in (("true ratio on new rows (FTH's box, DTH's)", "new", "{:.4f}"), ("HELD or HELD_ON_REPEATS, in %", "passes", "{:.0f}"), ("HELD, in %", "HELD", "{:.0f}")):
        row, = _cells(first)
        assert row[1:] == [", ".join(form.format(r[key] * (1 if key == "new" else 100)) for r in pair) for pair in got], first
    for x, pair in zip(share, got):
        for r, box in zip(pair, (P.FTH, P.DTH)):
            step, new = float(np.median(P.steps("fp32"))), P.STACKS * float(P.price(box, "fp32").mean())
            assert np.isclose(r["new"], 1 - (1 - 0.979) * (1 - x) * step / (step + new))                    # the saving that is left, over the step on a new row
    assert max(r["HELD"] for x, pair in zip(share, got) for r in pair if x >= 0.5) <= 0.05                  # "rarely once half of the saving is lost"
    assert max(r["HELD"] for pair in got for r in pair if r["new"] > T.BARS["C4"][1]) > 0.4                 # "can still be wrong"


def test_the_switch_is_read_in_one_function_and_not_by_the_adapters():
    """One way for the arms to pay different prices that the plan rules out."""
    kernel = HERE.parents[1] / "kernel"
    names = {f.name: f.read_text() for f in kernel.glob("*.py") if not f.name.startswith("test_")}
    assert [n for n, s in names.items() if T.SWITCH in s] == ["nf4_grouped.py"]
    functions = names["nf4_grouped.py"].split("\ndef ")
    assert [f.split("(")[0] for f in functions if f'environ.get("{T.SWITCH}"' in f] == ["_prefill_tile_max"]
    assert sorted(f.split("(")[0] for f in functions if "_prefill_tile_max()" in f.split('"""')[-1] or f.startswith("_prefill_tile_max")) == ["_prefill_block_m_cost", "_prefill_tile_max"]


def test_the_plan_names_the_kits_own_numbers():
    run = (HERE / "trs_run.sh").read_text()
    for name, (_, limit, apart) in T.BARS.items():
        assert f"**{apart}** ({name})" in FLAT, name
        assert any(ln.startswith(f"| **{name}**") and f"at most **{limit:.{3 if limit == 0.985 else 2}f}**" in ln for ln in PAGE.splitlines()), name
    for text in (f"more than **{T.STOP}**", f"at least **{T.COS_BAR}**", f"at most **{T.PEAK_BAR // 2 ** 20} MiB**", f"within {T.SELF_LO} to {T.SELF_HI}",
                 f"at least {T.FLOOR_MHZ:,} MHz", "at least 575 W", "at least 72 GiB", f"uses {T.needed(lambda n: n):,} of their 192,652 tokens"):
        assert text in FLAT, text
    assert f"MIN_RAM_GIB=72; FLOOR_MHZ={T.FLOOR_MHZ}; STOCK_W=575" in run
    assert T.ARMS == {"ship": {}, "cap": {"GNF4_PREFILL_TILE_MAX": "64"}} and "| `cap` | `GNF4_PREFILL_TILE_MAX=64` |" in PAGE
    rows = [ln for ln in PAGE.splitlines() if ln.startswith(("| bf16 |", "| fp32 |"))]
    assert rows == [f"| {ad} | {n:,} | {both} | {more} |" for (ad, n), (both, more) in T.PLAN.items()]
    k = {n: sum(T.middle([0.0] * (n - i) + [1.0] * i) == 0 for i in range(1, n)) for n in (32, 24, 12, 6)}        # so many outliers it does not see
    assert "cuts a fifth of the values from each side, rounded down: of 32 rows {}, of 24 rows {}, of 12 rows {}, of 6 rows {}.".format(*k.values()) in FLAT


def test_the_plan_says_that_the_backward_rules_bar_failed_where_it_first_names_the_rule():
    at = PAGE.index("GNF4_DGRAD_TILE_RULE")
    assert "Lane DTH's bar for that rule failed, and it stays failed." in " ".join(PAGE[at:at + 120].split())
    assert "backward" not in PAGE[:at - 40]
    assert "B4 was dropped before any run, so it did not fail" in FLAT and "GNF4_DGRAD_TILE_RULE" not in (HERE / "trs_box.py").read_text()


def test_every_outcome_has_a_licence_row():
    table = [ln for ln in PAGE[PAGE.index("## What follows"):].splitlines() if ln.startswith("|")]
    for word in ("BITS_CHANGED", "STOPPED_EARLY", "C4 FALSIFIED", "C2 or M FALSIFIED", "X FALSIFIED", "C4, C2, X and M HELD", "C4 or C2 HELD_ON_REPEATS", "UNTESTED", "STOPPED_AFTER_BF16", "No verdict"):
        assert any(word in ln.split("|")[1] for ln in table), word


def test_the_time_estimate():
    """BKA's steps and the dearer new rows, 445 s of loading and reading back around them as in that lane, 5 minutes of set-up and checks, and 61 GB over the link."""
    ms = 445e3 + 300e3
    for ad in T.DTYPES:
        step, new = float(np.median(P.steps(ad))), P.STACKS * float(P.price(P.DTH, ad).mean())
        ms += T.CHECKS * len(T.CHECK_ARMS) * 1.5 * step + sum(sum(len(todo) for _, todo in T.schedule(ad, n)) * step * n / 4096 + T.rows_of(ad, n) * new for n in T.LENGTHS)
    minutes = [round(ms / 6e4 + 61e9 * 8 / rate / 60) for rate in (1e9, 5e8)]
    assert "Estimate: {} minutes at 1 Gbit/s, {} at 500 Mbit/s, the slowest link asked for.".format(*minutes) in FLAT
