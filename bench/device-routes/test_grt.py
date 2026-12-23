"""layer_ab.py on a CPU: the verdict rule on made-up cells, whole and damaged, and the outcome of a test run (PREREG-grt.md)."""
import ast
import json
import pathlib

import layer_ab as L
import pytest

GB, NAN, INF = 10 ** 9, float("nan"), float("inf")
KERNEL = pathlib.Path(__file__).resolve().parents[2] / "kernel"
MS = {"host": 110.0, "reuse": 100.0, "device": 96.0, "device_read": 99.0}


def _cell(tokens=4096):
    pres = []
    for rnd in range(L.ROUNDS):
        for d in range(L.DRAWS):
            for pos, arm in enumerate(L.order_of(rnd, d)):
                pres.append({"round": rnd, "draw": d, "pos": pos, "arm": arm, "ms": MS[arm], "issued_ms": 50.0, "loss": 0.5, "peak": 3 * GB,
                             "reads": L.READS[arm], "delta": {} if arm.startswith("device") else {L.DELTA_PATH[tokens]: L.DELTA_CALLS}})
    agree = [{"draw": d, "arm": arm, "cos": 0.99999, "worst_tensor_cos": 0.9995} for d in range(L.DRAWS) for arm in L.ARMS if arm != "reuse"]
    return {"agree": agree, "synced": "", "presentations": pres}


def _file(tokens=4096):
    return {"smoke": False, "tokens": tokens, "layers": L.LAYERS, "cells": {ad: _cell(tokens) for ad in L.DTYPES}}


def _reduce(tmp_path, long=None, short=None, **outcomes):
    """verdict.json from the two files as written, NaN and all; ``None`` leaves one out."""
    for tokens, d in ((4096, long), (512, short)):
        if d is not None:
            (tmp_path / f"layers-{tokens}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    for name, outcome in outcomes.items():
        (tmp_path / f"tests-{name[1:]}.json").write_text(json.dumps({"outcome": outcome}))
    assert L.main(["reduce", "--out", str(tmp_path)]) == 0
    return json.loads((tmp_path / "verdict.json").read_text())


def _bars(v):
    return "".join({"HELD": k, "FALSIFIED": k.lower(), "UNTESTED": "-"}[v[k]] for k in "TMA"), v["go_on_to_e4b"], v["offloaded_look_justified"]


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _file(), _file(512), t612="PASSED", t613="PASSED")
    assert _bars(v) == ("TMA", True, False) and v["tests"] == {"612": "PASSED", "613": "PASSED"}
    c = v["cells"]["bf16"]
    assert c["device_over_reuse"] == 0.96 and c["reuse_over_host"] == pytest.approx(100 / 110) and c["self_pair"]["device"] == 1.0
    assert v["reported_512"]["cells"]["fp32"]["device_over_reuse"] == 0.96


def _set(key, value, **where):
    def change(cell):
        hit = [p for p in cell["presentations"] if all(p[k] == v for k, v in where.items())]
        assert hit
        for p in hit:
            p[key] = value
    return change


def _pres(fn):
    def change(cell):
        cell["presentations"] = fn(cell["presentations"])
    return change


def _top(key, value):
    def change(cell):
        cell[key] = value
    return change


ONE = {"round": 2, "draw": 3, "pos": 5}
DAMAGE = [
    ("a round missing", _pres(lambda ps: [p for p in ps if p["round"]])),
    ("a presentation missing", _pres(lambda ps: ps[:-1])),
    ("a presentation twice, another missing", _pres(lambda ps: ps[:-1] + [ps[0]])),
    ("an extra presentation", _pres(lambda ps: ps + [ps[0]])),
    ("two arms swapped", _pres(lambda ps: [p | {"arm": {"reuse": "device", "device": "reuse"}.get(p["arm"], p["arm"])} for p in ps])),
    ("no presentation", _pres(lambda ps: [])),
    ("one time NaN", _set("ms", NAN, **ONE)), ("one time infinite", _set("ms", INF, **ONE)), ("one time 0", _set("ms", 0.0, **ONE)),
    ("one time a string", _set("ms", "96", **ONE)), ("one time missing", _set("ms", None, **ONE)),
    ("all losses NaN", _set("loss", NAN)), ("one loss NaN", _set("loss", NAN, **ONE)),
    ("one peak NaN", _set("peak", NAN, **ONE)), ("one peak 0", _set("peak", 0, **ONE)), ("every peak 0", _set("peak", 0)),
    ("a device step read the counts", _set("reads", 1, arm="device", round=0, draw=0, pos=[p for p, m in enumerate(L.order_of(0, 0)) if m == "device"][0])),
    ("the reuse arm read twice a layer", _set("reads", 2 * L.LAYERS, arm="reuse")),
    ("the reuse arm took the loop", _set("delta", {"loop": 1, "padded_bucketed": L.DELTA_CALLS - 1}, arm="reuse")),
    ("the reuse arm made no delta call", _set("delta", {}, arm="reuse")),
    ("a device step took a host-size delta", _set("delta", {"padded_bucketed": 1}, arm="device")),
    ("the device arm synchronized", _top("synced", "called a synchronizing CUDA operation")),
    ("nobody looked whether it synchronizes", _top("synced", None)),
]


@pytest.mark.parametrize("dtype", L.DTYPES)
@pytest.mark.parametrize("name,change", DAMAGE, ids=[n for n, _ in DAMAGE])
def test_a_damaged_cell_reads_nothing(name, change, dtype, tmp_path):
    d = _file()
    change(d["cells"][dtype])
    assert _bars(_reduce(tmp_path, d, _file(512))) == ("---", False, False)


@pytest.mark.parametrize("d", [
    None, "", "{", "[]", "null", _file() | {"smoke": True}, _file() | {"layers": 2}, _file() | {"tokens": 512}, _file() | {"cells": {"bf16": _cell()}},
    _file() | {"cells": {}}, {k: v for k, v in _file().items() if k != "cells"}, _file() | {"cells": {"bf16": _cell(), "fp32": {}}}])
def test_a_missing_or_damaged_file_reads_nothing(d, tmp_path):
    v = _reduce(tmp_path, d, _file(512))
    assert _bars(v) == ("---", False, False) and v["tests"] == {"612": "UNTESTED", "613": "UNTESTED"}


def _agree(cos, arm, draw=1):
    def change(cell):
        for x in cell["agree"]:
            if x["arm"] == arm and x["draw"] == draw:
                x["cos"] = cos
    return change


@pytest.mark.parametrize("change,bars", [
    (_agree(NAN, "device"), "TM-"), (_agree(NAN, "device_read"), "TM-"), (_agree(NAN, "host"), "TM-"), (_agree(0.9, "host"), "TM-"),
    (_top("agree", []), "TM-"), (lambda c: c["agree"].pop(), "TM-"), (lambda c: c["agree"].append(c["agree"][0]), "TM-"),
    (_agree(0.999, "device"), "TMA"), (_agree(0.9989, "device"), "TMa"), (_agree(-1.0, "device_read"), "TMa")])
def test_gradients(change, bars, tmp_path):
    d = _file()
    change(d["cells"]["fp32"])
    assert _bars(_reduce(tmp_path, d)) == (bars, bars == "TMA", False)


@pytest.mark.parametrize("dtype", L.DTYPES)
@pytest.mark.parametrize("ms,bars,go,look", [
    (97.0, "TMA", True, False), (97.1, "tMA", False, True), (100.0, "tMA", False, True), (100.1, "tMA", False, False)])
def test_the_time_bar_and_what_a_narrow_miss_justifies(ms, bars, go, look, dtype, tmp_path):
    d = _file()
    _set("ms", ms, arm="device")(d["cells"][dtype])
    assert _bars(_reduce(tmp_path, d)) == (bars, go, look)


def test_the_peak_bar_is_read_per_draw(tmp_path):
    d = _file()
    for p in d["cells"]["bf16"]["presentations"]:                           # +900 MiB on five draws stays under the sixth's own peak
        p["peak"] = 5 * GB if p["draw"] == 5 else 3 * GB + (900 * 2 ** 20 if p["arm"] == "device" else 0)
    _set("ms", 98.0, arm="device")(d["cells"]["bf16"])
    assert _bars(_reduce(tmp_path, d)) == ("tmA", False, False)             # and a higher peak justifies no further look
    for rise, bar in ((L.PEAK_BAR, "TMA"), (L.PEAK_BAR + 1, "TmA")):
        d = _file()
        _set("peak", 3 * GB + rise, arm="device", draw=2, round=1)(d["cells"]["fp32"])
        assert _bars(_reduce(tmp_path, d))[0] == bar


@pytest.mark.parametrize("arm,bars", [("reuse", "-MA"), ("device", "-MA"), ("host", "TMA")])
def test_drift_leaves_time_untested(arm, bars, tmp_path):
    d = _file()
    for p in d["cells"]["bf16"]["presentations"]:
        if p["arm"] == arm and p["pos"] < 4:
            p["ms"] *= 1.03
    assert _bars(_reduce(tmp_path, d))[0] == bars


def test_the_short_batch_never_moves_the_verdict(tmp_path):
    bad = _file(512)
    _set("ms", NAN)(bad["cells"]["bf16"])
    for short in (None, "{", bad, _file(4096)):
        assert _bars(_reduce(tmp_path, _file(), short)) == ("TMA", True, False)


def test_the_blocks_take_every_order_once_and_are_mirrored():
    seen = [L.order_of(rnd, d) for rnd in range(L.ROUNDS) for d in range(L.DRAWS)]
    assert len(set(seen)) == 24 and all(s == s[::-1] and set(s[:4]) == set(L.ARMS) for s in seen)


def test_the_must_run_list_is_every_test_that_needs_a_card():
    def needs_card(f):
        return {n.name for n in ast.parse((KERNEL / f).read_text()).body
                if isinstance(n, ast.FunctionDef) and any("cuda" in ast.unparse(d) for d in n.decorator_list)}
    assert set(L.MUST_RUN["612"]) == needs_card("test_mxfp4_qlora.py")
    assert set(L.MUST_RUN["613"]) == needs_card("test_device_routes.py")


def _xml(tmp_path, cases):
    f = tmp_path / "t.xml"
    f.write_text("<testsuites><testsuite>" + "".join(f'<testcase name="{n}">{b}</testcase>' for n, b in cases) + "</testsuite></testsuites>")
    return str(f)


NEED = L.MUST_RUN["613"][0]


@pytest.mark.parametrize("cases,rc,want", [
    ([(NEED + "[dtype0]", ""), (NEED + "[dtype1]", ""), ("test_x", "")], 0, "PASSED"),
    ([(NEED, ""), ("test_x", "<failure/>")], 1, "FAILED"), ([(NEED, "<error/>")], 1, "FAILED"),
    ([(NEED, "<skipped/>")], 0, "UNTESTED"), ([(NEED, ""), ("test_x", "<skipped/>")], 0, "UNTESTED"),      # a skip is not a pass
    ([("test_x", "")], 0, "UNTESTED"), ([], 5, "UNTESTED"),
    ([(NEED, "")], 1, "UNTESTED"), ([(NEED, "")], 124, "UNTESTED"), ([("test_x", "<failure/>")], 134, "UNTESTED"),
    ([("test_x", "<failure/>")], 0, "UNTESTED")])
def test_a_suites_outcome(cases, rc, want, tmp_path):
    got = L.main(["tests", "--out", str(tmp_path), "--name", "613", "--xml", _xml(tmp_path, cases), "--rc", str(rc)])
    assert json.loads((tmp_path / "tests-613.json").read_text())["outcome"] == want
    assert got == {"PASSED": 0, "FAILED": 40, "UNTESTED": 41}[want]


@pytest.mark.parametrize("body", [None, "", "<testsuites><testcase"])
def test_no_report_is_no_answer(body, tmp_path):
    f = tmp_path / "t.xml"
    if body is not None:
        f.write_text(body)
    assert L.main(["tests", "--out", str(tmp_path), "--name", "612", "--xml", str(f), "--rc", "0"]) == 41
