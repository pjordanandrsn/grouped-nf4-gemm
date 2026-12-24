"""oln_box.py on a CPU: the single-call stage at a small size, and the reducer at and past every bar and with every kind of damage. The step
stage needs experts4bit-qlora and is rehearsed by oln_rehearse.py. No reading comes from here."""
import copy
import json

import pytest

import oln_box as X
import nf4_qlora as Q

NEW = Q._lora_delta_grouped_loop
MIB = X.MIB


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("NF4_QLORA_PAD_BYTES_LIMIT", raising=False)
    yield
    X.put.new = NEW
    X.put("new")


def _calls(ms=0.5, peak=0, old=(True,) * 4, same=(True,) * 4):
    """Sixteen whole cells. ``ms`` is new over old, a number or a function of the block; ``peak`` is new above old, in MiB."""
    f = ms if callable(ms) else lambda i: ms
    return {"smoke": False, "cells": [
        {"adapters": ad, "rows": rows, "hot": hot, "proj": p[0], "old_repeats": list(old), "same": list(same), "timed": [
            {"block": i, "arm": arm, "ms": 100.0 * (f(i) if arm == "new" else 1), "calls": dict(X.LOOPED),
             "peak_over_start": 1000 * MIB + (int(peak * MIB) if arm == "new" else 0)}
            for i in range(X.BLOCKS) for arm in X.ORDERS[i % 2]]}
        for ad in ("bf16", "fp32") for rows in X.ROWS for hot in X.HOT for p in X.PROJ]}


def _steps(ratio=None, loop=48, padded=0, refused=None, peak=0, grads=("g", "g")):
    ratio = {2048: 0.6, 4096: 0.4} | (ratio or {})
    one = {"loss": 1.0, "calls": {"loop": loop, "padded_bucketed": padded, "adm_byte_refused": loop if refused is None else refused}}

    def rec(t, i, arm):
        x = ratio[t][i] if isinstance(ratio[t], (list, tuple)) else ratio[t]
        return one | {"tokens": t, "block": i, "arm": arm, "loop": "lm4", "wall_s": 30.0 * (x if arm == "new" else 1), "grads": grads[arm == "new"],
                      "peak_requested": 9000 * MIB + (int(peak * MIB) if arm == "new" else 0)}
    steps = []
    for t in X.TOKENS:
        steps += [rec(t, i, arm) for i in range(X.STEP_BLOCKS) for arm in X.ORDERS[i % 2]]
        steps += [one | {"tokens": t, "block": None, "arm": "new", "loop": "lm1", "wall_s": 13.0, "grads": "h", "peak_requested": 8000 * MIB}] * 2
    warm = [{"tokens": t, "loop": loop_, "arm": arm, "peak_requested": 1} for t in X.TOKENS for arm, loop_ in (("old", "lm4"), ("new", "lm4"), ("new", "lm1"))]
    return {"smoke": False, "warm": warm, "steps": steps}


def _reduce(tmp_path, calls, steps):
    for name, doc in (("calls", calls), ("steps", steps)):
        if doc is not None:
            (tmp_path / f"{name}.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))
    rc = X.main(["reduce", "--out", str(tmp_path)])
    return rc, json.loads((tmp_path / "verdict.json").read_text())


BARS = ("BITS", "PEAK", "CALLS", "LOOP", "STEP_4096", "STEP_2048", "STEP_PEAK")


def test_a_whole_run_in_which_every_bar_holds(tmp_path):
    rc, v = _reduce(tmp_path, _calls(), _steps())
    assert rc == 0 and v["may_merge"] and {b: v[b] for b in BARS} == dict.fromkeys(BARS, "HELD")
    assert v["steps"]["4096"]["gradients"] == "the same bits" and v["changed"] == []
    assert v["steps"]["2048"]["peak_with_update"] == {"lm4-old": 1, "lm4-new": 1, "lm1-new": 1}


@pytest.mark.parametrize("calls,steps,bar,want", [
    ({"ms": 1.0}, {}, "CALLS", "HELD"), ({"ms": 1.001}, {}, "CALLS", "FALSIFIED"),
    ({"ms": lambda i: 0.99 if i < 6 else 1.2}, {}, "CALLS", "UNTESTED"),
    ({"peak": 32}, {}, "PEAK", "HELD"), ({"peak": 32.01}, {}, "PEAK", "FALSIFIED"),
    ({}, {"peak": 32}, "STEP_PEAK", "HELD"), ({}, {"peak": 32.01}, "STEP_PEAK", "FALSIFIED"),
    ({}, {"ratio": {4096: 0.60}}, "STEP_4096", "HELD"), ({}, {"ratio": {4096: 0.601}}, "STEP_4096", "FALSIFIED"),
    ({}, {"ratio": {4096: [0.59, 0.61, 0.59]}}, "STEP_4096", "UNTESTED"), ({}, {"ratio": {4096: [0.61, 0.59, 0.61]}}, "STEP_4096", "UNTESTED"),
    ({}, {"ratio": {2048: 0.80}}, "STEP_2048", "HELD"), ({}, {"ratio": {2048: 0.801}}, "STEP_2048", "FALSIFIED"),
    ({}, {"loop": 90, "padded": 10}, "LOOP", "HELD"), ({}, {"loop": 89, "padded": 11}, "LOOP", "FALSIFIED"),
    ({}, {"loop": 100, "refused": 89}, "LOOP", "FALSIFIED")])
def test_each_bar_at_its_edge_and_past_it(tmp_path, calls, steps, bar, want):
    rc, v = _reduce(tmp_path, _calls(**calls), _steps(**steps))
    assert v[bar] == want and all(v[b] == "HELD" for b in BARS if b != bar)
    assert rc == (41 if want == "UNTESTED" else 0)
    assert v["may_merge"] == (want == "HELD" or bar in ("LOOP", "STEP_4096", "STEP_2048"))


@pytest.mark.parametrize("which", range(4))
def test_one_changed_bit_falsifies_and_needs_no_steps(tmp_path, which):
    doc = _calls()
    doc["cells"][5]["same"][which] = False
    rc, v = _reduce(tmp_path, doc, None)
    assert rc == 0 and v["BITS"] == "FALSIFIED" and not v["may_merge"] and v["changed"] == [f"bf16 131072 0.7 down: {X.TENSORS[which]}"]


def test_an_old_body_that_does_not_repeat_itself_says_nothing_about_bits(tmp_path):
    doc = _calls()
    doc["cells"][0].update(old_repeats=[True, False, True, True], same=[True, False, True, True])
    rc, v = _reduce(tmp_path, doc, _steps())
    assert rc == 41 and v["BITS"] == "UNTESTED" and not v["may_merge"]


def test_one_slow_length_or_dtype_is_enough(tmp_path):
    doc = _calls()
    for c in doc["cells"]:
        if (c["adapters"], c["rows"]) == ("fp32", X.ROWS[1]):
            for r in c["timed"]:
                r["ms"] = 100.0 if r["arm"] == "old" else 101.0
    assert _reduce(tmp_path, doc, _steps())[1]["CALLS"] == "FALSIFIED"


def test_other_gradient_bits_in_a_whole_step_block_the_merge(tmp_path):
    _, v = _reduce(tmp_path, _calls(), _steps(grads=("g", "h")))
    assert not v["may_merge"] and v["steps"]["2048"]["gradients"] == "other bits"
    doc = _steps(grads=("g", "h"))
    next(r for r in doc["steps"] if r["arm"] == "old")["grads"] = "k"
    assert _reduce(tmp_path, _calls(), doc)[1]["steps"]["2048"]["gradients"] == "the old body does not repeat itself"


def _damage(doc, how):
    doc = copy.deepcopy(doc)
    recs = doc["cells"][3]["timed"] if "cells" in doc else doc["steps"]
    if how == "missing":
        recs.pop(2)
    elif how == "twice":
        recs.append(dict(recs[0]))
    elif how == "order":
        recs[0], recs[1] = recs[1], recs[0]
    elif how == "nan":
        recs[0]["ms" if "cells" in doc else "wall_s"] = float("nan")
    elif how == "zero":
        recs[0]["ms" if "cells" in doc else "wall_s"] = 0.0
    elif how == "peak":
        recs[0]["peak_over_start" if "cells" in doc else "peak_requested"] = 0
    elif how == "loss":
        recs[0]["loss"] = float("inf")
    elif how == "path":
        recs[0]["calls"] = {"loop": 1, "padded": 1, "adm_byte_refused": 1}
    elif how == "reason":
        recs[0]["calls"] = {"loop": 2}
    elif how == "cell":
        doc["cells"].pop()
    elif how == "comparison":
        doc["cells"][0]["same"].pop()
    elif how == "smoke":
        doc["smoke"] = True
    return doc


@pytest.mark.parametrize("how", ["missing", "twice", "order", "nan", "zero", "peak", "path", "reason", "cell", "comparison", "smoke", "file", "text"])
def test_damaged_calls_read_nothing(tmp_path, how):
    doc = {"file": None, "text": "{"}.get(how, _damage(_calls(), how))
    rc, v = _reduce(tmp_path, doc, _steps())
    assert rc == 41 and v["CALLS"] == v["PEAK"] == "UNTESTED" and not v["may_merge"] and v["STEP_4096"] == "HELD"
    assert v["BITS"] == ("UNTESTED" if how in ("cell", "comparison", "smoke", "file", "text") else "HELD")


@pytest.mark.parametrize("how", ["missing", "twice", "order", "nan", "zero", "peak", "loss", "smoke", "file", "text"])
def test_damaged_steps_leave_the_calls_standing(tmp_path, how):
    doc = {"file": None, "text": "{"}.get(how, _damage(_steps(), how))
    rc, v = _reduce(tmp_path, _calls(), doc)
    assert rc == 41 and v["STEP_2048"] == v["STEP_PEAK"] == "UNTESTED" and not v["may_merge"]
    assert v["BITS"] == v["PEAK"] == v["CALLS"] == "HELD"
    assert v["STEP_4096"] == v["LOOP"] == ("UNTESTED" if how in ("smoke", "file", "text") else "HELD")


def test_a_crash_at_the_second_length_keeps_the_first(tmp_path):
    doc = _steps()
    doc["steps"] = [r for r in doc["steps"] if r["tokens"] == 2048]
    _, v = _reduce(tmp_path, _calls(), doc)
    assert v["STEP_2048"] == "HELD" and v["STEP_4096"] == v["LOOP"] == v["STEP_PEAK"] == "UNTESTED"


@pytest.mark.parametrize("fault", [None, "new", "old"])
def test_the_calls_stage_runs_both_bodies_and_sees_a_fault_in_either(tmp_path, monkeypatch, fault):
    """Every timed call takes the loop. An error in one body shows as changed bits, so the two arms really are two bodies."""
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    monkeypatch.setattr(X, "ROWS", (65536,))
    monkeypatch.setattr(X, "HOT", (0.9,))
    real = {"new": NEW, "old": Q._lora_delta_loop_reference}
    X.put.new = NEW
    if fault == "new":
        X.put.new = lambda *a: real["new"](*a) * 1.05
    if fault == "old":
        monkeypatch.setattr(Q, "_lora_delta_loop_reference", lambda *a: real["old"](*a) * 1.05)
    assert X.main(["calls", "--out", str(tmp_path), "--smoke"]) == (40 if fault else 0)
    doc = json.loads((tmp_path / "calls.json").read_text())
    assert len(doc["cells"]) == 4 and all(c["same"][0] == (fault is None) and all(c["old_repeats"]) for c in doc["cells"])
    assert all(r["calls"] == X.LOOPED for c in doc["cells"] for r in c["timed"])
    assert Q._lora_delta_grouped_loop is X.put.new


def test_every_registered_call_is_past_the_shipped_limit():
    """At the defaults these calls take the loop, on both projections. The card's counter has to show it again."""
    for rows in X.ROWS:
        for hot in X.HOT:
            widest = max(X.skewed(int(hot * rows // 8), rows, X.E, rows // 8))
            assert all(X.E * widest * (K + N) * 2 > Q._pad_bytes_limit() for _, K, N in X.PROJ)


def test_a_crash_keeps_the_finished_cells_and_names_what_was_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    monkeypatch.setattr(X, "ROWS", (65536,))
    monkeypatch.setattr(X, "HOT", (0.9,))
    real, seen = X.timed, []

    def timed(fn):
        seen.append(1)
        if len(seen) == 12 + 2:                              # a cell times twelve units here; this is the second of the next cell
            raise RuntimeError("stopped")
        return real(fn)
    monkeypatch.setattr(X, "timed", timed)
    with pytest.raises(RuntimeError, match="stopped"):
        X.main(["calls", "--out", str(tmp_path), "--smoke"])
    cells = json.loads((tmp_path / "calls.json").read_text())["cells"]
    assert [(c["adapters"], c["proj"], len(c["timed"])) for c in cells] == [("bf16", "gate_up", 8)]
    last = [line for line in capsys.readouterr().out.splitlines() if line.startswith("OLN_AT")][-1]
    assert last == f"OLN_AT time bf16 65536 0.9 down block -1 {X.ORDERS[-1][1]}"


def test_without_the_steps_nothing_merges(tmp_path):
    """What the runner leaves when the tests fail on the card: the single calls alone."""
    rc, v = _reduce(tmp_path, _calls(), None)
    assert rc == 41 and v["BITS"] == "HELD" and v["STEP_PEAK"] == "UNTESTED" and not v["may_merge"]
