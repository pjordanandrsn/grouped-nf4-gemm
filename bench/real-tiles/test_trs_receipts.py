"""Lane TRS's receipts: today's reducer still makes both boxes' verdicts from their records, a second way of reading the steps gives the same ratios, and RESULTS-trs.md's tables and
numbers are what the receipts hold."""
import hashlib
import json
import math
import pathlib
import shutil
import statistics

import pytest
import trs_box as T

KIT = pathlib.Path(__file__).parent
READ, SEEN = (KIT / "receipts" / run for run in ("trs-5090-2", "trs-5090-1-r3"))
PAGE = (KIT / "RESULTS-trs.md").read_text()
CELLS = [(n, ad) for n in (4096, 2048) for ad in ("bf16", "fp32")]
BAR = {4096: "C4", 2048: "C2"}


def _json(name, box=READ):
    return json.loads((box / name).read_text())


def _table(head):
    """The rows under the page's table whose header starts so, without bold, each as a list of cells."""
    lines = PAGE[PAGE.index(head):].splitlines()[2:]
    rows = lines[:next(i for i, ln in enumerate(lines) if not ln.startswith("|"))]
    return [[c.strip() for c in ln.replace("**", "").strip("|").split("|")] for ln in rows]


def _leaves(v, at=()):
    if isinstance(v, (dict, list)):
        return {k: x for key, item in (v.items() if isinstance(v, dict) else enumerate(v)) for k, x in _leaves(item, (*at, key)).items()}
    return {at: v}


def _rows(n, ad, box=READ):
    """Each row's five or two runs, in order."""
    rows = {}
    for p in sorted(_json(f"model-{ad}.json", box)["runs"], key=lambda p: p["t"]):
        if p["tokens"] == n:
            rows.setdefault(p["row"], []).append(p)
    return [rows[k] for k in sorted(rows)]


def _repeats(row, arm):
    return statistics.mean(p["ms"] for p in row if (p["arm"], p["time"]) == (arm, "again"))


def _step(n, ad, box=READ):
    """Each arm's median repeat, over the rows that both arms ran. The reducer's reported medians take the extra rows in too, and there the arms ran different ones."""
    return {arm: statistics.median(p["ms"] for r in _rows(n, ad, box) if len(r) == 5 for p in r if (p["arm"], p["time"]) == (arm, "again")) for arm in T.ARMS}


def _trimmed(v):
    v, k = sorted(v), len(v) // 5
    return statistics.mean(v[k:len(v) - k])


@pytest.mark.parametrize("box,stage,code,outcome", [(READ, "reduce", 0, "READ"), (SEEN, "early", 41, "STOPPED_AFTER_BF16")])
def test_the_verdict_is_what_the_records_say(box, stage, code, outcome, tmp_path):
    (tmp_path / "gate").mkdir()
    shutil.copy(box / "gate/gate.json", tmp_path / "gate")
    for f in [box / "clock.json", *box.glob("model-*.json")]:
        shutil.copy(f, tmp_path)
    assert T.main([stage, "--out", str(tmp_path)]) == code
    old, new = (_leaves(json.loads((at / "verdict.json").read_text())) for at in (box, tmp_path))
    assert old.keys() == new.keys()
    for at, x in old.items():                                               # from Python 3.12 on, sum() of floats rounds otherwise in the last digit
        assert math.isclose(new[at], x, rel_tol=1e-9, abs_tol=1e-9) if isinstance(x, float) else new[at] == x, at
    v = _json("verdict.json", box)
    assert (v["outcome"], v["licensed"], set(v["bars"].values())) == (outcome, box is READ, {"HELD"} if box is READ else {"UNTESTED"})


def test_the_registration_is_the_pushed_one():
    for name, digest in (("TRS-PREREG.md", "9e83019caad1611bc8873a92202d510b879770dfd22e79cf93de458b5fc92f22"),
                         ("TRS-PREREG-AMENDMENT-1.md", "0fb24783c635e8a76e13e3aa5f038f64bd952920a29d22fd8c0e40da1e9f0112")):
        assert hashlib.sha256((READ / name).read_bytes()).hexdigest() == digest
    kit = "c2ce39ec22718c77353e89944a9dc14971868ef3"
    assert kit in (READ / name).read_text() and f"`{kit}`" in PAGE and "42 passed" in (READ / "logs/tests.log").read_text()
    head = "601edaf953f6be1c2be0cd9a9ed4489261e5674b"
    assert f"experts4bit-qlora.git@{head}\n" in (READ / "versions.txt").read_text() and PAGE.count(f"/blob/{head}/bench/trs/TRS-PREREG") == 2


def test_the_outcome_table_read_a_second_way():
    """Straight from the steps, without the reducer."""
    table = _table("| tokens | adapters | bar |")
    for (n, ad), got in zip(CELLS, table, strict=True):
        rows = _rows(n, ad)
        first = {arm: [r[0]["ms"] - _repeats(r, arm) for r in rows if r[0]["arm"] == arm] for arm in T.ARMS}
        price, own = _trimmed(first["ship"] + first["cap"]), {arm: _trimmed(v) for arm, v in first.items()}
        both = [{arm: _repeats(r, arm) for arm in T.ARMS} for r in rows if len(r) == 5]
        assert len(both) == 12
        ratios = [_trimmed([(m["cap"] + add["cap"]) / (m["ship"] + add["ship"]) for m in both]) for add in (dict.fromkeys(T.ARMS, 0), dict.fromkeys(T.ARMS, price), own)]
        ms = _step(n, ad)
        want = [f"{T.BARS[BAR[n]][1]:.3f}".replace("1.000", "1.00"), *(f"{x:.3f}" for x in ratios), f"{price:.1f}; {own['ship']:.1f} / {own['cap']:.1f} ms", f"{ms['ship']:,.0f} / {ms['cap']:,.0f} ms"]
        assert got[1:8] == [ad, *want] and got[8] == ("HELD" if ad == "bf16" else ""), (n, ad)
        t = _json("verdict.json")["dtypes"][ad]["times"][BAR[n]]
        assert ratios == pytest.approx([t["again"]["middle"], t["new"]["middle"], t["new_at_own_prices"]], abs=1e-9)


def test_what_is_said_under_it():
    v = _json("verdict.json")["dtypes"]
    assert round(v["fp32"]["times"]["C4"]["gap"], 3) == 0.005 and max(abs(v[ad]["times"][BAR[n]]["gap"]) for n, ad in CELLS if (n, ad) != (4096, "fp32")) < 0.0005
    first = {arm: [r[0]["ms"] - _repeats(r, arm) for r in _rows(4096, "fp32") if r[0]["arm"] == arm] for arm in T.ARMS}
    more = _trimmed(first["cap"]) - _trimmed(first["ship"])
    assert round(more) == 12 and round(more / math.sqrt(sum(statistics.variance(x) / len(x) for x in first.values())), 1) == 1.9
    worst = [_repeats(r, "cap") / _repeats(r, "ship") for n, ad in CELLS for r in _rows(n, ad) if len(r) == 5]
    assert len(worst) == 48 and f"{max(worst):.3f}" == "0.968"
    assert all(len({p["loss"] for p in r}) == 1 for n, ad in CELLS for r in _rows(n, ad))
    cos = [c["cos"] for ad in T.DTYPES for c in _json(f"model-{ad}.json")["checks"] if c["arm"] == "cap"]
    assert len(cos) == 4 and math.floor(min(cos) * 1e5) / 1e5 == 0.99993
    assert max(v[ad]["peak_rise"] for ad in T.DTYPES) == 9 * 1024
    assert {(c["verdict"], c["sm_median"]) for c in _json("clock.json").values()} == {("PASS", 2887)} and "DRIVER 595.91.07" in (READ / "summary.txt").read_text()
    for n, ad in CELLS:                                                     # the calls that took the loop: as many in every run of a row, so in both arms
        rows = [[p["delta"] for p in r] for r in _rows(n, ad)]
        calls = [sum(p.get(k, 0) for r in rows for p in r) for k in ("loop", "padded_bucketed", "padded")]
        assert all(len({p.get("loop", 0) for p in r}) == 1 for r in rows) and f"{calls[0] / sum(calls):.3f}" == ("0.029" if n == 4096 else "0.000"), (n, ad)
        assert n == 4096 or calls[0] == 0
    assert {v[ad]["loop"]["body"] for ad in T.DTYPES} == {"plain autograd, as before #623"}


def test_the_first_box():
    v, clocks = _json("verdict.json", SEEN)["dtypes"]["bf16"], _json("clock.json", SEEN)
    for n, got in zip((4096, 2048), _table("| tokens | a step,"), strict=True):
        r = v["reported"][str(n)]
        ms = _step(n, "bf16", SEEN)
        assert ms == pytest.approx(r["again_ms_median"])                    # with bf16 there are no extra rows
        assert got[1:] == [f"{ms['ship']:,.0f} / {ms['cap']:,.0f} ms", f"{ms['cap'] / ms['ship']:.3f}", f"{r['with_optimizer']['1 step in 1']:.3f}"]
    assert [clocks[f"bf16/{arm}"]["verdict"] for arm in T.ARMS] == ["REFUSE"] * 2 and not (SEEN / "model-fp32.json").exists()


def test_the_forecast_table():
    plan, saved = _json("power.json", KIT / "receipts")["forecast"], {}
    for n, got in zip((4096, 2048), _table("| `cap` over `ship`, repeats |"), strict=True):
        want = [f"{n:,} tokens"]
        for ad in ("bf16", "fp32"):
            want += [f"{plan[ad]['cap/ship' if n == 4096 else 'cap/ship at 2,048, half the step']:.3f}", f"{_json('verdict.json')['dtypes'][ad]['times'][BAR[n]]['again']['middle']:.3f}"]
            ms = _step(n, ad)
            saved[n, ad] = round(ms["ship"] - ms["cap"])
        assert got == want
    assert saved == {(4096, "bf16"): 86, (2048, "bf16"): 83, (4096, "fp32"): 85, (2048, "fp32"): 81} and round(plan["bf16"]["step_ms"]) == 3048
    half = [plan[ad]["step_ms"] / 2 * (1 - plan[ad]["cap/ship at 2,048, half the step"]) / plan[ad]["cap_saves_ms"] for ad in ("bf16", "fp32")]
    assert all(0.45 < x < 0.6 for x in half)


def test_the_claim_and_the_status_page():
    root, v = KIT.parents[1], _json("verdict.json")["dtypes"]
    row, = (c for c in json.loads((root / "docs/claims.json").read_text())["claims"] if c["id"] == "gnf4.kernel.prefill-tile-cap.step.5090.2026-12-24")
    status = next(ln for ln in (root / "docs/STATUS.md").read_text().splitlines() if row["id"] in ln)
    said = {(n, ad): f"{v[ad]['times'][BAR[n]]['new_at_own_prices']:.3f}" for n, ad in CELLS}
    assert row["value"] == float(said[4096, "bf16"]) and [row["claim"].count(x) for x in said.values()] == [1] * 4
    assert row["claim"].index(said[4096, "bf16"]) < row["claim"].index(said[4096, "fp32"]) < row["claim"].index(said[2048, "bf16"]) < row["claim"].index(said[2048, "fp32"])
    assert f"{min(said.values())} to {max(said.values())}" in status
    steps = [[f"{x:,.0f}" for x in (_step(n, ad)["ship"], _step(n, ad)["cap"])] for n, ad in CELLS]
    assert "{} -> {} ms, {} -> {}, {} -> {} and {} -> {})".format(*(x for pair in steps for x in pair)) in row["claim"]
    assert max(v[ad]["peak_rise"] for ad in T.DTYPES) == 9 * 1024 and "9 KiB" in row["claim"]
    assert {said for ad in T.DTYPES for said in v[ad]["says"].values()} == {"HELD"} and "All four registered bars HELD" in row["claim"]
