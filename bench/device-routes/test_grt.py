"""layer_ab.py on a CPU: the verdict rule on made-up cells, whole and damaged, and the outcome of a test run (PREREG-grt.md)."""
import ast
import json
import math
import pathlib

import layer_ab as L
import pytest

GB, NAN, INF, HUGE = 10 ** 9, float("nan"), float("inf"), 10 ** 400
KERNEL = pathlib.Path(__file__).resolve().parents[2] / "kernel"
MS = {"host": 110.0, "reuse": 100.0, "device": 96.0, "device_read": 99.0}


def _cell(adapters, tokens=4096):
    def step(arm):
        return {"arm": arm, "ms": MS[arm], "issued_ms": 50.0, "loss": 0.5, "peak": 3 * GB, "reads": L.READS[arm],
                "delta": {} if arm.startswith("device") else {L.DELTA_PATH[tokens]: L.DELTA_CALLS}}
    return {"adapters": adapters, "tokens": tokens, "synced": "",
            "paired": [step(arm) | {"draw": d, "diff": 0.0 if arm == "reuse" else 0.004} for d in range(L.DRAWS) for arm in L.ARMS],
            "timed": [step(arm) | {"block": b, "pos": pos} for b in range(L.BLOCKS) for pos, arm in enumerate(L.order_of(b))]}


def _file(tokens=4096):
    return {"smoke": False, "tokens": tokens, "layers": L.LAYERS, "cells": {ad: _cell(ad, tokens) for ad in L.DTYPES}}


def _reduce(tmp_path, long=None, short=None, **outcomes):
    """verdict.json from the two files as written, NaN and all; ``None`` leaves one out."""
    for tokens, d in ((4096, long), (512, short)):
        if d is not None:
            (tmp_path / f"layers-{tokens}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    for name, outcome in outcomes.items():
        (tmp_path / f"tests-{name[1:]}.json").write_text(json.dumps({"outcome": outcome}))
    rc = L.main(["reduce", "--out", str(tmp_path)])
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert rc == (0 if v["A"] == "FALSIFIED" or "UNTESTED" not in (v["T"], v["M"], v["A"]) else 41)
    return v


def _bars(v):
    return "".join({"HELD": k, "FALSIFIED": k.lower(), "UNTESTED": "-"}[v[k]] for k in "TMA"), v["go_on_to_e4b"], v["offloaded_look_justified"]


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _file(), _file(512), t612="PASSED", t613="PASSED")
    assert _bars(v) == ("TMA", True, False) and v["tests"] == {"612": "PASSED", "613": "PASSED"}
    c = v["cells"]["bf16"]
    assert c["device_over_reuse"] == 0.96 and c["reported"]["reuse_over_host"] == pytest.approx(100 / 110) and c["self_pair"]["device"] == 1.0
    assert v["reported_512"]["cells"]["fp32"]["device_over_reuse"] == 0.96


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


def _top(key, value):
    def change(cell):
        cell[key] = value
    return change


SWAP = {"reuse": "device", "device": "reuse"}
ONE, PAIR = {"block": 14, "pos": 5}, {"draw": 3, "arm": "device"}
DAMAGE = [
    ("a block missing", _rows("timed", lambda ps: [p for p in ps if p["block"]])),
    ("a step missing", _rows("timed", lambda ps: ps[:-1])),
    ("a step twice, another missing", _rows("timed", lambda ps: ps[:-1] + [ps[0]])),
    ("an extra step", _rows("timed", lambda ps: ps + [ps[0]])),
    ("two arms swapped", _rows("timed", lambda ps: [p | {"arm": SWAP.get(p["arm"], p["arm"])} for p in ps])),
    ("an extra paired step", _rows("paired", lambda ps: ps + [ps[0]])),
    ("no timed step", _rows("timed", lambda ps: [])), ("no paired step", _rows("paired", lambda ps: [])),
    ("a paired step missing", _rows("paired", lambda ps: ps[:-1])), ("a paired step twice", _rows("paired", lambda ps: ps[:-1] + [ps[0]])),
    ("another dtype's cell", lambda c: c.update(adapters={"bf16": "fp32", "fp32": "bf16"}[c["adapters"]])),
    ("another length's cell", _top("tokens", 512)),
    *[(f"one {key} {value!r:.9}", _set("timed", key, value, **ONE)) for key in ("ms", "issued_ms", "peak")
      for value in (NAN, INF, 0, -1.0, "96", None, True, HUGE)],
    *[(f"a paired peak {value!r:.9}", _set("paired", "peak", value, **PAIR)) for value in (NAN, 0, "1", None, HUGE)],
    ("every peak 0", lambda c: [_set(part, "peak", 0)(c) for part in ("paired", "timed")]),
    *[(f"the reference's loss {value!r:.9}", _set("paired", "loss", value, draw=1, arm="reuse")) for value in (NAN, INF, 0, -0.5, "0.5", None)],
    ("a timed host loss NaN", _set("timed", "loss", NAN, arm="host", block=2)),
    ("a device loss a string", _set("timed", "loss", "0.5", arm="device", block=2)), ("a difference missing", _set("paired", "diff", None, **PAIR)),
    ("the reference's gradients NaN", _set("paired", "diff", NAN, draw=1, arm="reuse")),
    ("the reference differs from itself", _set("paired", "diff", 0.001, draw=1, arm="reuse")),
    ("the host arm's gradients differ", _set("paired", "diff", 0.031, draw=1, arm="host")),
    ("the host arm's loss differs", _set("paired", "loss", 0.51, draw=1, arm="host")),
    ("a device step read the counts", _set("timed", "reads", 1, arm="device", block=0)),
    ("the reuse arm read twice a layer", _set("timed", "reads", 2 * L.LAYERS, arm="reuse")),
    ("a paired reuse step took the loop", _set("paired", "delta", {"loop": 1, "padded_bucketed": L.DELTA_CALLS - 1}, arm="reuse", draw=0)),
    ("the reuse arm made no delta call", _set("timed", "delta", {}, arm="reuse")),
    ("a device step took a host-size delta", _set("timed", "delta", {"padded_bucketed": 1}, arm="device")),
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
    None, "", "{", "[]", "null", _file() | {"smoke": True}, _file() | {"layers": 2}, _file() | {"tokens": 512}, _file(512) | {"tokens": 4096},
    _file() | {"cells": {"bf16": _cell("bf16")}}, _file() | {"cells": {}}, {k: v for k, v in _file().items() if k != "cells"},
    _file() | {"cells": {"bf16": _cell("bf16"), "fp32": {}}}, _file() | {"cells": {ad: _cell("bf16") for ad in L.DTYPES}},
    _file() | {"cells": {ad: _cell(ad) for ad in (*L.DTYPES, "fp64")}}])
def test_a_missing_or_damaged_file_reads_nothing(d, tmp_path):
    v = _reduce(tmp_path, d, _file(512))
    assert _bars(v) == ("---", False, False) and v["tests"] == {"612": "UNTESTED", "613": "UNTESTED"}


@pytest.mark.parametrize("change,right", [
    (_set("paired", "diff", 0.03, **PAIR), True), (_set("paired", "diff", 0.0301, **PAIR), False),
    (_set("paired", "diff", 0.5, draw=0, arm="device_read"), False), (_set("paired", "diff", -INF, **PAIR), False), (_set("paired", "diff", NAN, **PAIR), False), (_set("paired", "diff", INF, **PAIR), False),
    (_set("paired", "loss", 0.5049, **PAIR), True), (_set("paired", "loss", 0.506, **PAIR), False), (_set("paired", "loss", 0.494, **PAIR), False),
    (_set("paired", "loss", NAN, **PAIR), False), (_set("timed", "loss", NAN, arm="device", block=9), False)])
def test_a_wrong_answer_leaves_nothing_else_to_read(change, right, tmp_path):
    d = _file()
    change(d["cells"]["fp32"])
    assert _bars(_reduce(tmp_path, d)) == (("TMA", True, False) if right else ("--a", False, False))


@pytest.mark.parametrize("dtype", L.DTYPES)
@pytest.mark.parametrize("ms,bars,go,look", [
    (97.0, "TMA", True, False), (97.1, "tMA", False, True), (100.0, "tMA", False, True), (100.1, "tMA", False, False)])
def test_the_time_bar_and_what_a_narrow_miss_justifies(ms, bars, go, look, dtype, tmp_path):
    d = _file()
    _set("timed", "ms", ms, arm="device")(d["cells"][dtype])
    assert _bars(_reduce(tmp_path, d)) == (bars, go, look)


@pytest.mark.parametrize("device,stalled,bars", [(100.0, "reuse", "tMA"), (103.0, "reuse", "tMA"), (96.0, "device", "TMA")])
def test_stalled_steps_do_not_move_the_reading(device, stalled, bars, tmp_path):
    """Two steps of 48 at four times their time, one in each half of its block: sums over all steps would turn each of these readings round."""
    d = _file()
    for cell in d["cells"].values():
        _set("timed", "ms", device, arm="device")(cell)
        rows = [p for p in cell["timed"] if p["arm"] == stalled]
        for p in (next(p for p in rows if p["pos"] < 4 and p["block"] == 5), next(p for p in rows if p["pos"] >= 4 and p["block"] == 17)):
            p["ms"] *= 4.1
    v = _reduce(tmp_path, d)
    assert _bars(v)[0] == bars
    c = v["cells"]["bf16"]
    assert (c["reported"]["device_over_reuse_of_sums"] <= L.TIME_BAR) != (c["device_over_reuse"] <= L.TIME_BAR)


def test_the_peak_bar_is_read_per_draw(tmp_path):
    d = _file()
    for p in d["cells"]["bf16"]["paired"]:                                  # +900 MiB on five draws stays under the sixth's own peak
        p["peak"] = 5 * GB if p["draw"] == 5 else 3 * GB + (900 * 2 ** 20 if p["arm"] == "device" else 0)
    _set("timed", "ms", 98.0, arm="device")(d["cells"]["bf16"])
    assert _bars(_reduce(tmp_path, d)) == ("tmA", False, False)             # and a higher peak justifies no further look
    for rise, bar in ((L.PEAK_BAR, "TMA"), (L.PEAK_BAR + 1, "TmA")):
        d = _file()
        _set("paired", "peak", 3 * GB + rise, arm="device", draw=2)(d["cells"]["fp32"])
        assert _bars(_reduce(tmp_path, d))[0] == bar


@pytest.mark.parametrize("part", ["first", "second"])
def test_one_stalled_step_does_not_leave_time_untested(part, tmp_path):
    d = _file()
    for cell in d["cells"].values():
        rows = [p for p in cell["timed"] if p["arm"] == "reuse" and (p["pos"] < 4) == (part == "first")]
        rows[7]["ms"] *= 4.1
    assert _bars(_reduce(tmp_path, d))[0] == "TMA"


@pytest.mark.parametrize("dtype", L.DTYPES)
@pytest.mark.parametrize("arm,bars", [("reuse", "-MA"), ("device", "-MA"), ("host", "TMA")])
def test_drift_leaves_time_untested(arm, bars, dtype, tmp_path):
    d = _file()
    for p in d["cells"][dtype]["timed"]:
        if p["arm"] == arm and p["pos"] < 4:
            p["ms"] *= 1.03
    assert _bars(_reduce(tmp_path, d))[0] == bars


def test_the_short_batch_never_moves_the_verdict(tmp_path):
    bad = _file(512)
    _set("timed", "ms", NAN)(bad["cells"]["bf16"])
    for short in (None, "{", bad, _file(4096)):
        assert _bars(_reduce(tmp_path, _file(), short)) == ("TMA", True, False)


def test_the_blocks_take_every_order_once_and_are_mirrored():
    seen = [L.order_of(b) for b in range(L.BLOCKS)]
    assert len(set(seen)) == 24 and all(s == s[::-1] and set(s[:4]) == set(L.ARMS) for s in seen)


def test_the_worst_tensor_is_found_wherever_it_is():
    torch = pytest.importorskip("torch")
    ref = [torch.ones(4), torch.ones(9) * 2, torch.ones(4)]
    assert L.worst_diff(ref, ref) == 0
    assert L.worst_diff([ref[0], ref[1] * 1.5, ref[2] * 1.1], ref) == pytest.approx(0.5)
    for i in range(3):                                                      # one that is not a number is never hidden by the others
        assert math.isnan(L.worst_diff([t * float("nan") if i == k else t for k, t in enumerate(ref)], ref))
    assert math.isnan(L.worst_diff([ref[0] * 0] * 3, [ref[0], ref[0] * 0, ref[0]]))      # nothing to compare with


def test_the_registered_routing_never_reaches_the_loop_and_differs_by_dtype():
    torch = pytest.importorskip("torch")
    seen = []
    for seed in (597, 598):
        g = torch.Generator().manual_seed(seed)
        for _ in range(3):
            step = L.fresh_routing(torch, g, 128, 4096, 8)
            seen += step
            for ids in step:
                n = torch.bincount(ids, minlength=128)
                assert len(ids) == 32_768 and int(n.max()) * int((n > 0).sum()) * (2048 + 1536) * 2 < 2 ** 31
    assert len({tuple(torch.bincount(ids, minlength=128).tolist()) for ids in seen}) == len(seen) == 48


def _dense(z, W, sizes, eids, transpose=False):
    """A frozen projection without Triton: any fixed linear map per expert will do, made here from the expert's own bytes."""
    torch = pytest.importorskip("torch")
    out, r = [], 0
    for n, e in zip(sizes, eids):
        w = W[e].float().repeat_interleave(2, dim=1) / 2550 - 0.05
        out.append(z[r:r + n].float() @ (w if transpose else w.T))
        r += n
    return torch.cat(out).to(z.dtype)


@pytest.mark.parametrize("scale,bars", [(1.0, "HELD"), (0.5, "FALSIFIED")])
def test_what_run_writes_is_what_reduce_reads(scale, bars, tmp_path, monkeypatch):
    """The measurement itself on a small stack, every draw and block of it, with stand-ins for the compiled kernels only. ``scale``: a
    fault, the prototype's adapter gradients halved, which leaves their direction and the loss as they were."""
    pytest.importorskip("torch")
    import nf4_device_routes
    import nf4_grouped
    for k, v in (("GNF4_TRAIN_GEMM", "fused"), ("GNF4_DEVICE_ROUTES", "1"), ("TRITON_INTERPRET", "1")):
        monkeypatch.setenv(k, v)
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(nf4_grouped, k, getattr(nf4_grouped, k, False), raising=False)      # ``run`` sets them: put them back after

    def tiles(t):
        rows, n, e = (v.tolist() for v in t)
        live = [(a, b, c) for a, b, c in zip(rows, n, e) if b > 0]
        assert [a for a, _, _ in live] == [sum(b for _, b, _ in live[:i]) for i in range(len(live))]
        return [b for _, b, _ in live], [c for _, _, c in live]
    monkeypatch.setattr(nf4_grouped, "gemm_4bit_grouped", lambda z, W, s, sizes, eids, *a, **k: _dense(z, W, sizes, eids))
    monkeypatch.setattr(nf4_grouped, "dgrad_4bit_grouped", lambda g, W, s, sizes, eids, *a, **k: _dense(g, W, sizes, eids, True))
    monkeypatch.setattr(nf4_device_routes, "gemm_4bit_grouped_captured", lambda z, W, s, *t, block_m: _dense(z, W, *tiles(t)))
    monkeypatch.setattr(nf4_device_routes, "dgrad_4bit_grouped", lambda g, W, s, sizes, eids, config, tiles: _dense(g, W, *unpack(tiles), True))
    unpack = tiles
    for m in (nf4_grouped, nf4_device_routes):
        monkeypatch.setattr(m, "dgrad_eligible", lambda *a, **k: None)
    real = nf4_device_routes._TiledDelta.backward
    monkeypatch.setattr(nf4_device_routes._TiledDelta, "backward",
                        staticmethod(lambda ctx, g: tuple(t * scale if i in (1, 2) else t for i, t in enumerate(real(ctx, g)))))
    monkeypatch.setattr(L, "SMOKE", (L.DRAWS, L.BLOCKS))
    monkeypatch.setitem(L.DELTA_PATH, 24, "padded")
    assert L.main(["run", "--smoke", "--tokens", "24", "--out", str(tmp_path)]) == 0
    f = tmp_path / "layers-24.json"
    d = json.loads(f.read_text()) | {"smoke": False}
    for c in d["cells"].values():                                           # what only a card can fill in
        assert c["synced"] is None and {p["peak"] for p in c["paired"] + c["timed"]} == {0}
        c["synced"] = ""
        for p in c["paired"] + c["timed"]:
            p["peak"] = 1
    f.write_text(json.dumps(d))
    cells, why = L.load(str(tmp_path), 24)
    assert not why and [c["defects"] for c in cells.values()] == [[], []]
    assert L.verdict(cells)["A"] == bars, [c["wrong"][:2] for c in cells.values()]


def _needs_card(name):
    f = KERNEL / name
    return {n.name for n in ast.parse(f.read_text()).body
            if isinstance(n, ast.FunctionDef) and any("cuda" in ast.unparse(d) for d in n.decorator_list)} if f.exists() else set()


def test_the_must_run_list_is_every_test_that_needs_a_card():
    assert set(L.MUST_RUN["613"]) == _needs_card("test_device_routes.py")
    if not (KERNEL / "test_mxfp4_lora_grouped.py").exists():
        pytest.skip("#612 is not merged into this tree")
    assert set(L.MUST_RUN["612"]) == _needs_card("test_mxfp4_qlora.py") | _needs_card("test_mxfp4_lora_grouped.py")


def _xml(tmp_path, cases):
    f = tmp_path / "t.xml"
    f.write_text("<testsuites><testsuite>" + "".join(f'<testcase name="{n}">{b}</testcase>' for n, b in cases) + "</testsuite></testsuites>")
    return str(f)


NEED = L.MUST_RUN["613"][0]


def _fail(message, tag="failure"):
    return f'<{tag} message="{message}">a traceback that names CUDA error and out of memory</{tag}>'




@pytest.mark.parametrize("cases,rc,want", [
    ([(NEED + "[dtype0]", ""), (NEED + "[dtype1]", ""), ("test_x", "")], 0, "PASSED"),
    ([(NEED, ""), ("test_x", _fail("AssertionError: 0.4"))], 1, "FAILED"),
    ([(NEED, _fail("RuntimeError: called a synchronizing CUDA operation"))], 1, "FAILED"),
    ([(NEED, _fail("torch.AcceleratorError: CUDA error: device-side assert triggered"))], 1, "FAILED"),
    ([(NEED, _fail("torch.OutOfMemoryError: CUDA out of memory. Tried"))], 1, "UNTESTED"),
    ([(NEED, _fail("torch.AcceleratorError: CUDA error: unspecified launch failure"))], 1, "FAILED"),
    ([(NEED, _fail("torch.AcceleratorError: CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be asynchronously reported at some other API call"))], 1, "FAILED"),
    ([(NEED, _fail("RuntimeError: Triton Error [CUDA]: misaligned address"))], 1, "FAILED"),
    ([(NEED, _fail("RuntimeError: CUDA error: invalid program counter"))], 1, "FAILED"),
    ([(NEED, _fail("RuntimeError: cuBLAS error: CUBLAS_STATUS_EXECUTION_FAILED"))], 1, "FAILED"),
    ([(NEED, _fail("RuntimeError: cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"))], 1, "UNTESTED"),
    ([(NEED, _fail("RuntimeError: Triton Error [CUDA]: uncorrectable ECC error encountered"))], 1, "UNTESTED"),
    ([(NEED, _fail("RuntimeError: Triton Error [CUDA]: invalid device context"))], 1, "UNTESTED"),
    ([(NEED, _fail("RuntimeError: CUDA driver error: unknown error"))], 1, "UNTESTED"),
    ([(NEED, _fail("RuntimeError: Unexpected error from cudaGetDeviceCount(). Did you run"))], 1, "UNTESTED"),
    ([(NEED, _fail("ModuleNotFoundError: No module named 'transformers'"))], 1, "UNTESTED"),
    ([(NEED, _fail("RuntimeError: No CUDA GPUs are available")), ("test_x", _fail("AssertionError"))], 1, "FAILED"),
    ([(NEED, "<error/>")], 1, "UNTESTED"), ([(NEED, _fail("failed on setup", "error"))], 1, "UNTESTED"),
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
