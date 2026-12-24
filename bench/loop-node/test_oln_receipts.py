"""Lane OLN's receipts: today's reducer still makes the box's verdict from its records, the ratios read a second way are the same, and the tables and
numbers of RESULTS-oln.md, the status page and the claim are what the receipts hold."""
import gzip
import json
import math
import pathlib
import statistics

import oln_box as X
import pytest

KIT = pathlib.Path(__file__).parent
READ = KIT / "receipts" / "oln-5090-1-r1"
PAGE = (KIT / "RESULTS-oln.md").read_text()
MIB = 1 << 20


def _json(name):
    f = READ / f"{name}.json"
    return json.loads(f.read_text() if f.exists() else gzip.decompress((READ / f"{name}.json.gz").read_bytes()))


def _table(head):
    """The rows under the page's table whose header starts so, without bold, each as a list of cells."""
    lines = PAGE[PAGE.index(head):].splitlines()[2:]
    rows = lines[:next(i for i, ln in enumerate(lines) if not ln.startswith("|"))]
    return [[c.strip() for c in ln.replace("**", "").strip("|").split("|")] for ln in rows]


def _leaves(v, at=()):
    if isinstance(v, (dict, list)):
        return {k: x for key, item in (v.items() if isinstance(v, dict) else enumerate(v)) for k, x in _leaves(item, (*at, str(key))).items()}
    return {at: v}


def _steps(t, loop="lm4", arm=None):
    return [r for r in _json("steps")["steps"] if (r["tokens"], r["loop"]) == (t, loop) and arm in (None, r["arm"])]


def _ratios(t):
    """Each block's two new steps over its two old ones, straight from the steps."""
    return [math.fsum(r["wall_s"] for r in _steps(t, arm="new") if r["block"] == b) / math.fsum(r["wall_s"] for r in _steps(t, arm="old") if r["block"] == b)
            for b in range(3)]


def _seconds(t):
    return {arm: statistics.median(r["wall_s"] for r in _steps(t, arm=arm)) for arm in ("old", "new")}


def test_the_verdict_is_what_the_records_say(tmp_path):
    for name in ("calls", "tiny", "strict", "steps"):
        (tmp_path / f"{name}.json").write_text(json.dumps(_json(name)))
    assert X.main(["reduce", "--out", str(tmp_path), "--tests", str(READ / "logs/tests.log"), "--tests-rc", "0"]) == 0
    old, new = _leaves(_json("verdict")), _leaves(json.loads((tmp_path / "verdict.json").read_text()))
    assert old.keys() == new.keys()
    for at, x in old.items():                                               # from Python 3.12 on, sum() of floats rounds otherwise in the last digit
        assert math.isclose(new[at], x, rel_tol=1e-9) if isinstance(x, float) else new[at] == x, at
    v = _json("verdict")
    bars = {k: x for k, x in v.items() if k.isupper()}
    assert len(bars) == 9 and set(bars.values()) == {"HELD"} and v["may_merge"] and "**All nine bars HELD.**" in PAGE


def test_what_ran():
    for name in ("strict", "steps"):
        v = _json(name)["versions"]
        assert f"`{v['gnf4_sha']}`" in PAGE and f"`{v['e4b_sha']}`" in PAGE and v["gpu"] == "NVIDIA GeForce RTX 5090" and v["torch"] == "2.8.0+cu128"
    assert (READ / "logs/tests.log").read_text().splitlines()[-1].startswith("326 passed, 464 deselected in ")
    assert "TESTS rc=0 326 passed" in (READ / "summary.txt").read_text()


def test_the_steps_table():
    for t, got in zip((4096, 2048), _table("| tokens a micro-batch | bar |"), strict=True):
        r, s, calls = _ratios(t), _seconds(t), [x["calls"] for x in _steps(t)]
        assert len(calls) == 12 and all(c == calls[0] and c["loop"] == c["adm_byte_refused"] for c in calls)
        total = sum(n for k, n in calls[0].items() if not k.startswith("adm_"))
        assert got == [f"{t:,}", f"{X.BAR_STEP[t]:.2f}", ", ".join(f"{x:.3f}" for x in r), f"{statistics.median(r):.3f}", f"{s['old']:.2f} → {s['new']:.2f} s", f"{calls[0]['loop']} of {total}"]
        assert all(len(x["grads"]) == 192 for x in _steps(t))              # the kit keeps the gradients of a step only when no update follows
        assert r == pytest.approx(_json("verdict")["steps"][str(t)]["ratios"], rel=1e-12)


def test_the_single_calls():
    cells = _json("calls")["cells"]
    assert len(cells) == 16 and all(c["old_repeats"] == c["same"] == [True] * 4 for c in cells)
    for ad, got in zip(("bf16", "fp32"), _table("| adapters | 65,536 rows |"), strict=True):
        want = [ad]
        for rows in (65536, 131072):
            timed = [r for c in cells if (c["adapters"], c["rows"]) == (ad, rows) for r in c["timed"]]
            ms = [{arm: math.fsum(r["ms"] for r in timed if (r["block"], r["arm"]) == (b, arm)) for arm in ("old", "new")} for b in range(12)]
            want.append(f"{statistics.median(m['new'] / m['old'] for m in ms):.3f}")
        assert got == want
    lower = [max(r["peak_over_start"] for r in c["timed"] if r["arm"] == "old") - max(r["peak_over_start"] for r in c["timed"] if r["arm"] == "new") for c in cells]
    assert round(min(lower) / MIB) == 447 and min(lower) / MIB >= 446.5


def test_the_bits_of_a_step():
    doc = _json("strict")
    assert len(doc["names"]) == 192 and "the loss and all 192 adapter gradients" in PAGE
    for t in (2048, 4096):
        old, again, new = [r for r in doc["steps"] if r["tokens"] == t]
        assert [r["arm"] for r in (old, again, new)] == ["old", "old", "new"] and old["calls"]["loop"] == new["calls"]["loop"] > 0
        assert (old["loss"], old["grads"]) == (again["loss"], again["grads"]) == (new["loss"], new["grads"])
        assert len({tuple(r["grads"]) for r in _steps(t, arm="old")}) > 1             # as shipped the old body does not repeat its own


def test_the_peaks_and_the_steps_without_pooling():
    warm = {(r["tokens"], r["loop"], r["arm"]): r["peak_requested"] for r in _json("steps")["warm"]}
    assert f"{warm[2048, 'lm4', 'new'] / 1e9:.3f} GB (2,048 tokens) and {warm[4096, 'lm4', 'new'] / 1e9:.3f} GB (4,096)" in PAGE
    for t, got in zip((4096, 2048), _table("| tokens | pooled, `old` |"), strict=True):
        s, one, top = _seconds(t), _steps(t, "lm1"), {arm: max(r["peak_requested"] for r in _steps(t, arm=arm)) for arm in ("old", "new")}
        assert len(one) == 2 and abs(top["new"] - top["old"]) < 0.04 * MIB and abs(warm[t, "lm4", "old"] / X.OFP_PEAK[t] - 1) < 1e-4
        assert got == [f"{t:,}", f"{s['old']:.2f} s", f"{s['new']:.2f} s", f"{one[0]['wall_s']:.2f} and {one[1]['wall_s']:.2f} s",
                       f"{top['new'] / 1e9:.2f} / {max(r['peak_requested'] for r in one) / 1e9:.2f} GB"]
        assert max(r["wall_s"] for r in one) < min(r["wall_s"] for r in _steps(t, arm="new"))


def test_the_forecast():
    plan = (KIT / "PREREG-oln.md").read_text()
    assert "| 2,048 | 8,192 | 55 % |" in plan and "| 4,096 | 16,384 | 100 % |" in plan and "STEP_4096 reads about 0.4 and STEP_2048 about 0.6" in plan
    for t, share, ratio, got in zip((4096, 2048), ("100 %", "55 %"), ("about 0.4", "about 0.6"), _table("| tokens | calls past the limit: forecast |"), strict=True):
        calls = _steps(t)[0]["calls"]
        assert got == [f"{t:,}", share, f"{calls['loop'] / 192:.0%}".replace("%", " %"), ratio, f"{statistics.median(_ratios(t)):.3f}"]


def test_the_claim_and_the_status_page():
    root = KIT.parents[1]
    row, = (c for c in json.loads((root / "docs/claims.json").read_text())["claims"] if c["id"] == "gnf4.kernel.loop-one-node.step.5090.2026-12-24")
    status = next(p for p in (root / "docs/STATUS.md").read_text().split("\n- ") if row["id"] in p)
    assert row["value"] == round(statistics.median(_ratios(4096)), 3)
    for t in (4096, 2048):
        s = _seconds(t)
        assert f"{statistics.median(_ratios(t)):.3f}" in row["claim"] and f"{s['old']:.2f} -> {s['new']:.2f} s" in row["claim"]
        assert f"{statistics.median(_ratios(t)):.3f}" in status
        assert all(f"{r['wall_s']:.2f}" in row["claim"] for r in _steps(t, "lm1"))
