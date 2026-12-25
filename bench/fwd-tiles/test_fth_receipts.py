"""Lane FTH's receipts: today's reducer still makes its verdict from its records, and RESULTS-fth.md's tables and numbers are what they hold."""
import hashlib
import json
import math
import pathlib
import shutil
import statistics

import fwd_ab as F
import pytest

KIT = pathlib.Path(__file__).parent
HERE = KIT / "receipts/fth-5090-1-r1"
PAGE = (KIT / "RESULTS-fth.md").read_text()
CELLS = [(n, ad) for n in F.LENGTHS for ad in F.DTYPES]


def _json(name):
    return json.loads((HERE / name).read_text())


def _read(tokens, adapters):
    return _json("verdict.json")["cells"][str(tokens)][adapters]


def _rows(first):
    """The cells of the page's table rows that start with ``first``, without bold."""
    return [[c.strip() for c in line.replace("**", "").strip("|").split("|")] for line in PAGE.splitlines() if line.replace("**", "").startswith(f"| {first} |")]


def _kernel(tokens, height, of="ms"):
    return sum(r[of] for r in _json("gate.json")["lengths"][str(tokens)] if r["height"] == height)


def _leaves(v, at=()):
    """Every value of a nested file by its place."""
    if isinstance(v, (dict, list)):
        return {k: x for key, item in (v.items() if isinstance(v, dict) else enumerate(v)) for k, x in _leaves(item, (*at, key)).items()}
    return {at: v}


def test_the_verdict_is_what_the_records_say(tmp_path):
    for name in ("gate.json", *(f"layers-{n}.json" for n in F.LENGTHS)):
        shutil.copy(HERE / name, tmp_path)
    assert F.main(["reduce", "--out", str(tmp_path)]) == 0
    v, again = _json("verdict.json"), json.loads((tmp_path / "verdict.json").read_text())
    old, new = _leaves(v), _leaves(again)
    assert old.keys() == new.keys()
    for at, x in old.items():                                               # from Python 3.12 on, sum() of floats rounds otherwise in the last digit
        assert math.isclose(new[at], x, rel_tol=1e-9, abs_tol=1e-9) if isinstance(x, float) else new[at] == x, at
    assert (v["gate"], v["cap"], v["cap_tokens"], v["void"]) == ("HELD", {str(n): "HELD" for n in F.LENGTHS}, [1536, 8192], [])


def test_the_registration_is_the_pushed_one():
    text = (HERE / "FTH-PREREG.md").read_bytes()
    assert hashlib.sha256(text).hexdigest() == "a5cddb4923808011962bfc95047531e9787d03f60b4234ddef15659d6d17fbf1"
    assert b"781d686090191b2d27d2cb65744344c838c4f311" in text and "46 passed" in (HERE / "logs/tests.log").read_text()


def test_the_outcome_table():
    for n, label in ((4096, "4,096 (primary)"), (1536, "1,536"), (2048, "2,048"), (8192, "8,192, raised limit")):
        at = next(i for i, line in enumerate(PAGE.splitlines()) if line.replace("**", "").startswith(f"| {label} | bf16 |"))
        for i, ad in enumerate(("bf16", "fp32")):
            got = [c.strip() for c in PAGE.splitlines()[at + i].replace("**", "").strip("|").split("|")]
            c, r = _read(n, ad), _read(n, ad)["reported"]
            want = [ad, f"{F.BARS[n]:.2f}", f"{c['cap']['median']:.3f}", f"{r['cap_with_a_new_routing']:.3f}", f"{r['new_routing_ms']:.1f}".replace("-0.0", "0.0")]
            assert got[1:6] == want, (n, ad)
    assert max(_read(4096, ad)["reported"]["cap_with_a_new_routing"] for ad in F.DTYPES) < 0.98


def test_what_is_said_under_it():
    faster = 0
    for n, ad in CELLS:
        timed = _json(f"layers-{n}.json")["cells"][ad]["timed"]
        ms = {arm: [sum(p["ms"] for p in timed if (p["block"], p["arm"]) == (b, arm)) for b in range(F.BLOCKS)] for arm in ("cap", "reuse")}
        faster += sum(x < y for x, y in zip(ms["cap"], ms["reuse"]))
        assert max(_read(n, ad)["cap"]["again"]) <= F.BARS[n]
        loss = {}
        for p in _json(f"layers-{n}.json")["cells"][ad]["paired"]:
            loss.setdefault(p["draw"], set()).add(p["loss"])
        assert all(len(x) == 1 for x in loss.values())
    assert faster == 192 == len(CELLS) * F.BLOCKS
    assert max(_read(*c)["cap"]["peak_rise"] for c in CELLS) == 12 * 1024
    worst = {arm: max(_read(*c)["reported"]["worst_diff"][arm] for c in CELLS) for arm in ("cap", "again")}
    assert (round(100 * worst["cap"], 2), round(100 * worst["again"], 2)) == (0.41, 0.39)


def test_the_forecast_table():
    lane = json.loads((KIT / "receipts/forecast.json").read_text())["forecast"]["lane"]
    per_tile, saved = [], {}
    for n in F.LENGTHS:
        want = [f"{lane[str(n)]['forward']:.2f}", f"{_kernel(n, 64) / _kernel(n, 128):.2f}"]
        for ad in F.DTYPES:
            want += [f"{lane[str(n)][ad]:.3f}", f"{_read(n, ad)['cap']['median']:.3f}"]
        assert [f"{n:,}", *want] in _rows(f"{n:,}")
        per_tile.append(_kernel(n, 128) / _kernel(n, 128, "tiles") * _kernel(n, 64, "tiles") / _kernel(n, 64))
        ms = {ad: _read(n, ad)["reported"]["ms_median"] for ad in F.DTYPES}     # a layer runs its forward twice, once in the recompute
        saved[n] = (round(2 * F.LAYERS * (_kernel(n, 128) - _kernel(n, 64)), 1), *(round(ms[ad]["reuse"] - ms[ad]["cap"], 1) for ad in F.DTYPES))
    assert (round(min(per_tile), 2), round(max(per_tile), 2)) == (2.08, 2.11)
    assert saved == {1536: (9.1, 8.7, 8.6), 2048: (7.2, 6.7, 6.5), 4096: (15.6, 12.4, 12.9), 8192: (18.7, 10.3, 10.6)}


def test_the_kernel_alone():
    assert all(r["equal"] for rows in _json("gate.json")["lengths"].values() for r in rows)
    for h in (64, 32):
        assert _rows(f"{h} rows") == [[f"{h} rows", *(f"{_kernel(n, h) / _kernel(n, 128):.2f}" for n in (512, 1024, *F.LENGTHS))]]


def test_the_reported_arms():
    for arm in ("dgrad", "both"):
        assert _rows(f"`{arm}`") == [[f"`{arm}`", *(f"{_read(*c)['reported'][arm]['median']:.3f}" for c in CELLS)]]
    for c in CELLS:
        r = _read(*c)
        assert abs(r["cap"]["median"] * r["reported"]["dgrad"]["median"] - r["reported"]["both"]["median"]) < 0.01


@pytest.mark.parametrize("tokens,path", [(1536, "padded"), (2048, "padded_bucketed"), (4096, "padded_bucketed"), (8192, "padded_bucketed")])
def test_who_pays_for_a_new_routing(tokens, path):
    cells = _json(f"layers-{tokens}.json")["cells"]
    assert all(set(p["delta"]) == {path} for c in cells.values() for p in c["timed"] + c["paired"])
    assert _read(tokens, "bf16")["reported"]["new_routing_ms"] < 0.1
    assert (_read(tokens, "fp32")["reported"]["new_routing_ms"] > 40) is (path == "padded_bucketed")


def test_a_step_at_1536_tokens_takes_as_long_as_one_at_2048_with_fp32_adapters():
    ms = [_read(n, "fp32")["reported"]["ms_median"]["reuse"] for n in (1536, 2048)]
    assert round(statistics.mean(ms)) == 157 and max(ms) - min(ms) < 3
