"""oln_box.py on a CPU: the single-call stage at a small size, both step stages with a recording stand-in for experts4bit-qlora, and the reducer at
and past every bar and with every kind of damage. oln_rehearse.py runs the step stages on the real thing. No reading comes from here."""
import copy
import hashlib
import json
import os
import pathlib
import re
import sys
import types

import pytest
import torch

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


NAMES = ["layer.0.A", "layer.0.B"]


def _strict(new=("g", "h"), again=("g", "h"), loss=1.5, loop=50, third=None):
    """The deterministic mode's file: every adapter's gradient, by name. ``third`` is what ``old`` gives when it runs once more after ``new``."""
    runs = [("old", ("g", "h")), ("old", again), ("new", new)] + ([("old", third)] if third else [])
    return {"smoke": False, "names": NAMES, "steps": [
        {"tokens": t, "arm": arm, "loss": loss if arm == "new" else 1.5, "grads": list(g), "calls": {"loop": loop, "padded_bucketed": 46}}
        for t in X.TOKENS for arm, g in runs]}


def _steps(ratio=None, loop=48, padded=0, refused=None, peak=0, grads=("g", "g")):
    ratio = {2048: 0.6, 4096: 0.4} | (ratio or {})
    one = {"loss": 1.0, "calls": {"loop": loop, "padded_bucketed": padded, "adm_byte_refused": loop if refused is None else refused}}

    def rec(t, i, arm):
        x = ratio[t][i] if isinstance(ratio[t], (list, tuple)) else ratio[t]
        return one | {"tokens": t, "block": i, "arm": arm, "loop": "lm4", "wall_s": 30.0 * (x if arm == "new" else 1), "grads": [grads[arm == "new"]] * 2,
                      "peak_requested": 9000 * MIB + (int(peak * MIB) if arm == "new" else 0)}
    steps = []
    for t in X.TOKENS:
        steps += [rec(t, i, arm) for i in range(X.STEP_BLOCKS) for arm in X.ORDERS[i % 2]]
        steps += [one | {"tokens": t, "block": None, "arm": "new", "loop": "lm1", "wall_s": 13.0, "grads": ["h"] * 2, "peak_requested": 8000 * MIB}] * 2
    warm = [{"tokens": t, "loop": loop_, "arm": arm, "peak_requested": X.OFP_PEAK[t]} for t in X.TOKENS for arm, loop_ in (("old", "lm4"), ("new", "lm4"), ("new", "lm1"))]
    return {"smoke": False, "names": NAMES, "warm": warm, "steps": steps}


def _reduce(tmp_path, calls, steps, strict="whole", tests="450 passed in 60.00s\n", tests_rc=0, tiny=None):
    for name, doc in (("calls", calls), ("steps", steps), ("strict", _strict() if strict == "whole" else strict), ("tiny", tiny)):
        (tmp_path / f"{name}.json").unlink(missing_ok=True)
        if doc is not None:
            (tmp_path / f"{name}.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))
    (tmp_path / "tests.log").write_text(tests)
    rc = X.main(["reduce", "--out", str(tmp_path), "--tests", str(tmp_path / "tests.log"), "--tests-rc", str(tests_rc)])
    return rc, json.loads((tmp_path / "verdict.json").read_text())


BARS = ("BITS", "GRADS", "PEAK", "CALLS", "LOOP", "STEP_4096", "STEP_2048", "STEP_TIME", "STEP_PEAK")


def test_a_whole_run_in_which_every_bar_holds(tmp_path):
    rc, v = _reduce(tmp_path, _calls(), _steps())
    assert rc == 0 and v["may_merge"] and {b: v[b] for b in BARS} == dict.fromkeys(BARS, "HELD")
    assert v["steps"]["4096"]["gradients"] == "the same bits" and v["changed"] == []
    assert v["not_repeated"] == [] and v["changed_in_tests"] == 0 and v["strict"]["4096"] == {
        "tensors": 3, "changed": [], "not_repeated": [], "loop_calls": [50, 50, 50]}
    assert set(v["steps"]["2048"]["peak_with_update"]) == {"lm4-old", "lm4-new", "lm1-new"}
    assert [v["steps"][t]["old_peak_over_ofp"] for t in ("2048", "4096")] == [1.0, 1.0] and v["tests_passed"]
    doc = _steps()
    for r in doc["warm"]:
        r["peak_requested"] *= {("lm4", "old"): 2, ("lm4", "new"): 3}.get((r["loop"], r["arm"]), 1)
    assert [s["old_peak_over_ofp"] for s in _reduce(tmp_path, _calls(), doc)[1]["steps"].values()] == [2.0, 2.0]


def test_the_cards_tests_have_not_passed_unless_the_runner_says_so(tmp_path):
    for name, doc in (("calls", _calls()), ("steps", _steps()), ("strict", _strict())):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    (tmp_path / "tests.log").write_text("450 passed\n")
    assert X.main(["reduce", "--out", str(tmp_path), "--tests", str(tmp_path / "tests.log")]) == 41
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert v["BITS"] == "UNTESTED" and v["GRADS"] == "HELD" and not v["may_merge"]


@pytest.mark.parametrize("calls,steps,bar,want", [
    ({"ms": 1.0}, {}, "CALLS", "HELD"), ({"ms": 1.001}, {}, "CALLS", "FALSIFIED"),
    ({"ms": lambda i: 0.99 if i < 6 else 1.2}, {}, "CALLS", "UNTESTED"), ({"ms": lambda i: 1.0 if i < 6 else 0.9}, {}, "CALLS", "HELD"),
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


@pytest.mark.parametrize("t", X.TOKENS)
@pytest.mark.parametrize("ratio,want", [(1.0, "HELD"), (1.001, "FALSIFIED"), ([0.99, 1.01, 0.99], "UNTESTED"), ([1.01, 0.99, 1.01], "UNTESTED")])
def test_a_slower_whole_step_does_not_merge(tmp_path, t, ratio, want):
    """At either length, and an undecided one does not either. The bar for a gain at that length reads on its own."""
    rc, v = _reduce(tmp_path, _calls(), _steps(ratio={t: ratio}))
    assert v["STEP_TIME"] == want and v[f"STEP_{t}"] == "FALSIFIED" and v["may_merge"] == (want == "HELD") and rc == (41 if want == "UNTESTED" else 0)


@pytest.mark.parametrize("which", range(4))
def test_one_changed_bit_falsifies_and_needs_no_steps(tmp_path, which):
    doc = _calls()
    doc["cells"][5]["same"][which] = False
    rc, v = _reduce(tmp_path, doc, None, strict=None)
    assert rc == 40 and v["BITS"] == "FALSIFIED" and not v["may_merge"] and v["changed"] == [f"bf16 131072 0.7 down: {X.TENSORS[which]}"]


def test_an_old_body_that_does_not_repeat_itself_says_nothing_about_bits(tmp_path):
    doc = _calls()
    doc["cells"][0].update(old_repeats=[True, False, True, True], same=[True, False, True, True])
    rc, v = _reduce(tmp_path, doc, _steps())
    assert rc == 41 and v["BITS"] == "UNTESTED" and not v["may_merge"] and v["changed"] == [] and v["not_repeated"] == ["bf16 65536 0.7 gate_up: a"]


@pytest.mark.parametrize("cell,which", [(0, 2), (9, 0)])
def test_a_changed_tensor_counts_whatever_else_does_not_repeat(tmp_path, cell, which):
    """In the same cell as the tensor that does not repeat, or in another."""
    doc = _calls()
    doc["cells"][0].update(old_repeats=[True, False, True, True], same=[True, False, True, True])
    doc["cells"][cell]["same"][which] = False
    rc, v = _reduce(tmp_path, doc, None, strict=None)
    assert rc == 40 and v["BITS"] == "FALSIFIED" and len(v["changed"]) == 1


@pytest.mark.parametrize("cells", [3, 9, 15])
def test_a_changed_bit_counts_from_a_file_that_a_crash_left(tmp_path, cells):
    """The last cell has its comparisons and no time yet. Without the change the same file says nothing, because cells are missing."""
    for bad in (True, False):
        doc = _calls()
        doc["cells"] = doc["cells"][:cells]
        doc["cells"][-1]["timed"] = []
        doc["cells"][2]["same"][1] = not bad
        rc, v = _reduce(tmp_path, doc, None, strict=None)
        assert (rc, v["BITS"]) == ((40, "FALSIFIED") if bad else (41, "UNTESTED")) and v["CALLS"] == v["PEAK"] == "UNTESTED"


def test_a_seventeenth_cell_reads_nothing(tmp_path):
    doc = _calls()
    doc["cells"].append(copy.deepcopy(doc["cells"][0]))
    rc, v = _reduce(tmp_path, doc, _steps())
    assert rc == 41 and v["BITS"] == v["CALLS"] == v["PEAK"] == "UNTESTED"


@pytest.mark.parametrize("field", ["old_repeats", "timed", "adapters"])
def test_a_changed_bit_counts_whatever_another_cell_lacks(tmp_path, field):
    doc = _calls()
    doc["cells"][3]["same"][0] = False
    del doc["cells"][14][field]
    rc, v = _reduce(tmp_path, doc, None, strict=None)
    assert rc == 40 and v["BITS"] == "FALSIFIED" and v["changed"] == ["bf16 65536 0.9 down: out"] and "calls_defect" in v


@pytest.mark.parametrize("repeats,same,third,want", [
    ([1, 1], [1, 0], [1, 1], [1, 1]), ([1, 1], [1, 0], [1, 0], [1, 0]), ([0, 1], [0, 0], [1, 1], [0, 1]), ([1, 1], [1, 1], None, [1, 1]), ([0, 1], [0, 1], None, [0, 1])])
def test_old_runs_once_more_only_when_a_tensor_changed(repeats, same, third, want):
    """``None``: it must not run then."""
    def again():
        assert third is not None
        return [bool(x) for x in third]
    repeats, same = ([bool(x) for x in v] for v in (repeats, same))
    assert X.confirmed(repeats, same, again) == [bool(x) for x in want]


@pytest.mark.parametrize("repeats,same,want", [
    ([1, 1], [1, 1], "HELD"), ([1, 1], [1, 0], "FALSIFIED"), ([0, 1], [0, 0], "FALSIFIED"), ([0, 1], [0, 1], "UNTESTED"), ([0, 0], [1, 1], "UNTESTED"), ([], [], "UNTESTED")])
def test_the_rule_for_bits(repeats, same, want):
    assert X.bits(repeats, same) == want


def test_a_negative_zero_is_another_bit():
    zero = torch.zeros(3)
    assert X.same_bits(zero, zero.clone()) and torch.equal(zero, -zero) and not X.same_bits(zero, -zero)
    assert not X.same_bits(zero, zero.bfloat16()) and not X.same_bits(zero, zero[None])


LOG = """
..
BITS CHANGED: ['d_a']
F
    def _same(run):
>       assert not changed, f"BITS CHANGED: {changed}"
E       AssertionError: BITS CHANGED: ['d_a']
E       assert not ['d_a']
FAILED test_lora_delta_loop.py::test_x - AssertionError: BITS CHANGED: ['d_a']
1 failed, 449 passed in 60.00s
"""
KILLED = LOG[:LOG.index("F\n")]                                  # pytest reports a failure at the end, which a run out of time never reaches
MEMORY = """
F
>       assert new[0] <= old[0] + room and new[1] <= old[1] and new[2] <= old[2], (old, new)
E       AssertionError: ((1, 2, 3), (9, 2, 3))
E       assert (9 <= (1 + 0))
FAILED test_lora_delta_loop.py::test_no_peak_rises_and_nothing_more_is_held - AssertionError: ((1, 2, 3), (9, 2, 3))
1 failed, 449 passed in 60.00s
"""


@pytest.mark.parametrize("log,count", [
    (LOG, 1), (LOG * 2, 2), (KILLED, 1), (MEMORY, 0), ("..", 0), ("E       Failed: the old body does not repeat its own ['d_a'] here\n1 failed\n", 0), ("449 passed, 1 skipped\n", 0)])
def test_the_cards_tests_are_half_of_the_bar_for_bits(tmp_path, log, count):
    """With the single calls whole, damaged or gone, a changed bit counts wherever it was found. Tests that did not all pass and show none leave the
    bar without an answer, whatever the calls say, and the whole steps are read all the same."""
    for calls in (_calls(), _damage(_calls(), "comparison"), None):
        rc, v = _reduce(tmp_path, calls, _steps(), tests=log, tests_rc=1)
        assert v["changed_in_tests"] == count and not v["tests_passed"] and not v["may_merge"] and v["GRADS"] == v["STEP_4096"] == "HELD"
        assert (v["BITS"], rc) == (("FALSIFIED", 40) if count else ("UNTESTED", 41))


def test_a_change_in_the_calls_stands_beside_tests_that_failed(tmp_path):
    doc = _calls()
    doc["cells"][5]["same"][0] = False
    assert _reduce(tmp_path, doc, None, strict=None, tests=MEMORY, tests_rc=1)[1]["BITS"] == "FALSIFIED"


def test_the_words_the_reducer_counts_are_the_tests_own():
    text = (pathlib.Path(Q.__file__).parent / "test_lora_delta_loop.py").read_text()
    assert text.count('print(f"\\nBITS CHANGED: {changed}", flush=True)') == 1


@pytest.mark.parametrize("tiny,want,rc", [(None, "HELD", 0), ({}, "HELD", 0), ({"new": ("g", "x")}, "FALSIFIED", 40), ({"again": ("x", "x")}, "HELD", 0)])
def test_the_tiny_model_can_falsify_and_never_answers_for_the_registered_one(tmp_path, tiny, want, rc):
    got, v = _reduce(tmp_path, _calls(), _steps(), tiny=None if tiny is None else _strict(**tiny))
    assert v["GRADS"] == want and got == rc and v["may_merge"] == (want == "HELD")
    got, v = _reduce(tmp_path, _calls(), None, strict=None, tiny=None if tiny is None else _strict(**tiny))
    assert v["GRADS"] == ("FALSIFIED" if want == "FALSIFIED" else "UNTESTED") and not v["may_merge"]


@pytest.mark.parametrize("strict,want,rc", [
    ({"new": ("g", "x")}, "FALSIFIED", 40), ({"loss": 1.5000001}, "FALSIFIED", 40), ({"again": ("g", "x"), "new": ("g", "x")}, "UNTESTED", 41),
    ({"new": ("g", "x"), "third": ("g", "h")}, "FALSIFIED", 40), ({"new": ("g", "x"), "third": ("g", "y")}, "UNTESTED", 41),
    ({"new": ("g", "x"), "third": ("y", "h")}, "FALSIFIED", 40), ({"new": ("g", "x"), "third": ("g",)}, "UNTESTED", 41),
    ({"again": ("g", "x"), "new": ("x", "h")}, "FALSIFIED", 40), ({"loop": 0}, "UNTESTED", 41), ({"new": ("g", None)}, "UNTESTED", 41),
    ({"new": ("g",)}, "UNTESTED", 41), ({"loss": float("nan")}, "FALSIFIED", 40), ({"loss": float("inf"), "new": ("x", "x")}, "FALSIFIED", 40),
    ({"loss": float("nan"), "loop": 0}, "UNTESTED", 41)])
def test_the_gradients_of_the_deterministic_mode(tmp_path, strict, want, rc):
    got, v = _reduce(tmp_path, _calls(), _steps(), strict=_strict(**strict))
    assert v["GRADS"] == want and got == rc and not v["may_merge"] and all(v[b] == "HELD" for b in BARS if b != "GRADS")


@pytest.mark.parametrize("which", [0, 1, 3])
@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_a_loss_of_old_that_is_not_finite_says_nothing(tmp_path, which, loss):
    """In any of its runs. The one of ``new`` is a changed value (above)."""
    doc = _strict(new=("g", "x"), third=("g", "h"))
    for r in doc["steps"][which::4]:
        r["loss"] = loss
    assert (rc := _reduce(tmp_path, _calls(), _steps(), strict=doc))[0] == 41 and rc[1]["GRADS"] == "UNTESTED" and "without their gradients" in rc[1]["strict_defect"]


@pytest.mark.parametrize("which", range(3))
def test_one_strict_step_off_the_loop_is_enough_to_say_nothing(tmp_path, which):
    doc = _strict(new=("g", "x"))
    for r in doc["steps"][which::3]:
        r["calls"] = {"padded_bucketed": 96}
    rc, v = _reduce(tmp_path, _calls(), _steps(), strict=doc)
    assert rc == 41 and v["GRADS"] == "UNTESTED" and "no call took the loop" in v["strict_defect"]


@pytest.mark.parametrize("how", ["file", "smoke", "one length", "order", "names"])
def test_a_damaged_strict_file_reads_nothing(tmp_path, how):
    doc = _strict()
    if how == "smoke":
        doc["smoke"] = True
    elif how == "one length":
        doc["steps"] = doc["steps"][:3]
    elif how == "order":
        doc["steps"][0]["arm"], doc["steps"][2]["arm"] = "new", "old"
    elif how == "names":
        del doc["names"]
    rc, v = _reduce(tmp_path, _calls(), _steps(), strict=None if how == "file" else doc)
    assert rc == 41 and v["GRADS"] == "UNTESTED" and not v["may_merge"] and v["STEP_TIME"] == "HELD"


def test_steps_that_all_lack_the_same_gradient_say_nothing(tmp_path):
    rc, v = _reduce(tmp_path, _calls(), _steps(), strict=_strict(new=("g",), again=("g",)) | {"names": NAMES + ["more"]})
    assert rc == 41 and v["GRADS"] == "UNTESTED" and "without their gradients" in v["strict_defect"]


@pytest.mark.parametrize("how", ["missing", "no field"])
def test_a_changed_gradient_at_the_first_length_stands_whatever_the_second_lacks(tmp_path, how):
    doc = _strict(new=("x", "h"))
    if how == "missing":
        doc["steps"] = doc["steps"][:3]
    else:
        del doc["steps"][5]["loss"]
    rc, v = _reduce(tmp_path, _calls(), None, strict=doc)
    assert rc == 40 and v["GRADS"] == "FALSIFIED" and v["strict"]["2048"]["changed"] == ["layer.0.A"]


def test_a_failed_group_counts_beside_an_undecided_one(tmp_path):
    doc = _calls()
    for c in doc["cells"]:
        for r in c["timed"]:
            if r["arm"] == "new" and c["rows"] == X.ROWS[1]:
                r["ms"] = 120.0 if c["adapters"] == "fp32" else 90.0 if r["block"] < 6 else 120.0
    rc, v = _reduce(tmp_path, doc, _steps())
    assert v["CALLS"] == "FALSIFIED" and rc == 0 and not v["may_merge"]


def test_one_high_peak_or_one_step_off_the_loop_is_enough(tmp_path):
    doc = _calls()
    next(r for r in doc["cells"][7]["timed"] if r["arm"] == "new")["peak_over_start"] += 33 * MIB
    assert _reduce(tmp_path, doc, _steps())[1]["PEAK"] == "FALSIFIED"
    for t in X.TOKENS:
        steps = _steps()
        next(r for r in steps["steps"] if r["arm"] == "new" and r["tokens"] == t and r["loop"] == "lm4")["peak_requested"] += 33 * MIB
        assert _reduce(tmp_path, _calls(), steps)[1]["STEP_PEAK"] == "FALSIFIED"
    steps = _steps()
    next(r for r in steps["steps"] if r["tokens"] == 4096)["calls"] = {"loop": 85, "padded_bucketed": 15, "adm_byte_refused": 85}
    assert _reduce(tmp_path, _calls(), steps)[1]["LOOP"] == "FALSIFIED"


def test_one_slow_length_or_dtype_is_enough(tmp_path):
    doc = _calls()
    for c in doc["cells"]:
        if (c["adapters"], c["rows"]) == ("fp32", X.ROWS[1]):
            for r in c["timed"]:
                r["ms"] = 100.0 if r["arm"] == "old" else 101.0
    assert _reduce(tmp_path, doc, _steps())[1]["CALLS"] == "FALSIFIED"


def test_other_gradient_bits_in_a_whole_step_block_the_merge(tmp_path):
    _, v = _reduce(tmp_path, _calls(), _steps(grads=("g", "h")))
    assert not v["may_merge"] and v["steps"]["2048"]["gradients"] == "other bits" and v["GRADS"] == "FALSIFIED"
    doc = _steps(grads=("g", "h"))
    for t in X.TOKENS:
        next(r for r in doc["steps"] if r["arm"] == "old" and r["tokens"] == t)["grads"] = ["k"] * 2
    _, v = _reduce(tmp_path, _calls(), doc)
    assert {s["gradients"] for s in v["steps"].values()} == {"the old body does not repeat itself"} and v["GRADS"] == "HELD" and v["may_merge"]


@pytest.mark.parametrize("t", X.TOKENS)
def test_other_bits_at_one_length_are_enough_and_need_every_new_step_alike(tmp_path, t):
    """``new`` differs at one length only. If one of its six steps there says something else than the others, that is a step that does not repeat."""
    doc = _steps()
    mine = [r for r in doc["steps"] if (r["arm"], r["tokens"], r["loop"]) == ("new", t, "lm4")]
    for n, want in ((1, "HELD"), (5, "HELD"), (6, "FALSIFIED")):
        for r in mine[:n]:
            r["grads"] = ["g", "x"]
        rc, v = _reduce(tmp_path, _calls(), doc)
        assert v["GRADS"] == want and rc == (0 if n < 6 else 40) and v["may_merge"] == (n < 6)
        assert v["steps"][str(t)]["gradients"] == ("other bits" if n == 6 else "the new body does not repeat itself")
        assert v["steps"][str(sum(X.TOKENS) - t)]["gradients"] == "the same bits"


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
    elif how == "extra":
        recs.append(dict(recs[0], block=99))
    elif how == "no grads":
        recs[0]["grads"] = None
    elif how == "a null grad":
        recs[0]["grads"] = ["g", None]
    elif how == "a grad short":
        recs[0]["grads"] = ["g"]
    elif how == "no field":
        del recs[0]["calls"]
    elif how == "no flags":
        del doc["cells"][0]["old_repeats"]
    elif how == "no warm":
        del doc["warm"]
    elif how == "smoke":
        doc["smoke"] = True
    elif how == "no smoke":
        del doc["smoke"]
    return doc


@pytest.mark.parametrize("how", ["missing", "twice", "order", "nan", "zero", "peak", "path", "reason", "cell", "comparison", "extra", "no field", "no flags",
                                 "smoke", "no smoke", "file", "text", "list"])
def test_damaged_calls_read_nothing(tmp_path, how):
    doc = {"file": None, "text": "{", "list": "[]"}.get(how, _damage(_calls(), how))
    rc, v = _reduce(tmp_path, doc, _steps())
    assert rc == 41 and v["CALLS"] == v["PEAK"] == "UNTESTED" and not v["may_merge"] and v["STEP_4096"] == "HELD"
    assert v["BITS"] == ("HELD" if how in ("missing", "twice", "order", "nan", "zero", "peak", "path", "reason", "extra", "no field") else "UNTESTED")


@pytest.mark.parametrize("how", ["missing", "twice", "order", "nan", "zero", "peak", "loss", "extra", "no grads", "a null grad", "a grad short", "no field", "no warm", "smoke",
                                 "no smoke", "file", "text", "list"])
def test_damaged_steps_leave_the_calls_standing(tmp_path, how):
    doc = {"file": None, "text": "{", "list": "[]"}.get(how, _damage(_steps(), how))
    rc, v = _reduce(tmp_path, _calls(), doc)
    assert rc == 41 and v["STEP_2048"] == v["STEP_PEAK"] == v["STEP_TIME"] == "UNTESTED" and not v["may_merge"]
    assert v["BITS"] == v["GRADS"] == v["PEAK"] == v["CALLS"] == "HELD"
    one = ("missing", "twice", "order", "nan", "zero", "peak", "loss", "extra", "no grads", "a null grad", "a grad short")           # these spoil one length only
    assert v["STEP_4096"] == v["LOOP"] == ("HELD" if how in one else "UNTESTED")


def test_a_crash_at_the_second_length_keeps_the_first(tmp_path):
    doc = _steps()
    doc["steps"] = [r for r in doc["steps"] if r["tokens"] == 2048]
    _, v = _reduce(tmp_path, _calls(), doc)
    assert v["STEP_2048"] == "HELD" and v["STEP_4096"] == v["LOOP"] == v["STEP_PEAK"] == v["STEP_TIME"] == "UNTESTED"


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


@pytest.mark.parametrize("wavers", [False, True])
def test_a_change_in_the_calls_is_confirmed_by_a_third_run_of_old(tmp_path, monkeypatch, wavers):
    """``new`` differs in every cell. Where ``old`` then differs from its own first run as well, no bit is known to have changed."""
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    monkeypatch.setattr(X, "ROWS", (65536,))
    monkeypatch.setattr(X, "HOT", (0.9,))
    seen, real, at = [], Q._lora_delta_loop_reference, X.at
    monkeypatch.setattr(X, "at", lambda *a: (seen.append(a), at(*a)))
    monkeypatch.setattr(Q, "_lora_delta_loop_reference", lambda *a: real(*a) * (1.05 if wavers and seen[-1][0] == "bits" and seen.count(seen[-1]) == 3 else 1))
    X.put.new = lambda *a: NEW(*a) * 1.05
    assert X.main(["calls", "--out", str(tmp_path), "--smoke"]) == (0 if wavers else 40)
    cells = json.loads((tmp_path / "calls.json").read_text())["cells"]
    assert len(cells) == 4 and all(c["old_repeats"][0] == (not wavers) and not c["same"][0] for c in cells)
    assert [a[-1] for a in seen if a[0] == "bits"] == ["old", "old", "new", "old"] * 4
    assert [a[0] for a in seen] == ["bits"] * 16 + ["time"] * (len(seen) - 16)                    # every cell's bits before any time


def test_an_old_body_that_changes_from_call_to_call_is_seen_not_to_repeat(tmp_path, monkeypatch):
    """And is no changed bit: the stage goes on."""
    monkeypatch.setattr(X, "ROWS", (65536,))
    monkeypatch.setattr(X, "HOT", (0.9,))
    real, n = Q._lora_delta_loop_reference, [0]

    def other(*a):
        n[0] += 1
        return real(*a) * (1 + n[0] / 64)
    monkeypatch.setattr(Q, "_lora_delta_loop_reference", other)
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    assert X.main(["calls", "--out", str(tmp_path), "--smoke"]) == 0
    assert not any(c["old_repeats"][0] for c in json.loads((tmp_path / "calls.json").read_text())["cells"])


def test_the_calls_stage_writes_what_the_reducer_reads(tmp_path, monkeypatch):
    """All sixteen cells by the real stage, at a 64th of the rows. Dressed only where a CPU cannot do it: two blocks, no peak, no smoke mark. And
    every call has the registered shape, dtype and scaling."""
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    real, seen, inputs = Q.lora_delta_grouped, [], []

    def spy(x, A, B, sizes, ids, scaling):
        inputs.append(tuple(X.digests([types.SimpleNamespace(grad=t) for t in (x, A, B)])))
        seen.append((x.dtype, A.dtype, B.dtype, sum(sizes) * 64, len(sizes), len(ids), A.shape[0], A.shape[1], A.shape[2] * 8, B.shape[1] * 8, scaling))
        return real(x, A, B, sizes, ids, scaling)
    monkeypatch.setattr(Q, "lora_delta_grouped", spy)
    assert X.main(["calls", "--out", str(tmp_path), "--smoke"]) == 0
    monkeypatch.setattr(X, "BLOCKS", 2)
    doc = json.loads((tmp_path / "calls.json").read_text())
    for r in (r for c in doc["cells"] for r in c["timed"]):
        r["peak_over_start"] = 1
    v = X.read_bits(doc) | X.read_calls(doc)
    assert v["BITS"] == v["PEAK"] == "HELD" and "calls_defect" not in v and len(v["call_ratio"]) == 4
    half, whole = torch.bfloat16, torch.float32
    assert list(dict.fromkeys(seen)) == [(half, ad, ad, rows, 128, 128, 128, 16, K, N, 1.0)
                                         for ad in (half, whole) for rows in (65536, 131072) for K, N in ((2048, 1536), (768, 2048))]
    cells = [set(inputs[3 * i:3 * i + 3] + inputs[48 + 24 * i:72 + 24 * i]) for i in range(16)]          # three calls for the bits, then 12 units of two
    assert len(inputs) == 48 + 16 * 24 and all(len(c) == 1 for c in cells) and len(set.union(*cells)) == 16


LOSS = {"chunked_calls": 100}                                     # experts4bit-qlora's running total of losses taken in chunks


class _Lane(types.ModuleType):
    """A stand-in for lane OFP's ofp_common.py that records what the step stages ask of it. A step's gradient is the arm's number and the update
    count, so the arm, the order and the weights all show. ``nudge`` adds to one arm's gradient of one tensor; None makes that one never repeat."""

    def __init__(self, levers=()):
        super().__init__("ofp_common")
        self.log, self.levers, self.updates = [], list(levers), 0
        self.model = torch.nn.ParameterDict({"a": torch.nn.Parameter(torch.zeros(2)), "b": torch.nn.Parameter(torch.zeros(3)),
                                             "frozen": torch.nn.Parameter(torch.zeros(4), requires_grad=False)})
        self.P = types.SimpleNamespace(ACCUM=4, encode=lambda tok, ex: ("enc", ex), pad=lambda mb, pad_id, dev: ("pad", mb, pad_id, dev))
        self.nudge, self.chunked, self.stop_at = {}, 1, None

    def refuse_levers(self):
        return self.levers

    def read_rows(self, path, want):
        self.log.append(("rows", path, want))
        return ["row"], "digest"

    def load_offloaded(self, model, smoke):
        self.log.append(("load", model, smoke))
        self.seen = {k: v for k, v in os.environ.items() if v and k in ("E4B_CHUNKED_LM_LOSS", "NF4_QLORA_PAD_BYTES_LIMIT")}
        return "tok", 7, self.model, ["h0", "h1"]

    def optimizer(self, params, smoke):
        assert [p.shape[0] for p in params] == [2, 3]
        return "opt"

    def packed(self, enc, row_tokens, n):
        return [(row_tokens, i) for i in range(n)]

    def versions(self, revision):
        return {"revision": revision}

    def clean(self, handles):
        self.log.append(("clean", handles))

    def step(self, model, batches, loop, handles, opt, update):
        if batches[0][1][0] * 2 == self.stop_at:
            raise RuntimeError("stopped")
        arm = "new" if Q._lora_delta_grouped_loop is X.put.new else "old"
        self.updates += update
        self.log.append(("step", [b[1] for b in batches], {b[2:] for b in batches}, loop, arm, update, os.environ.get("E4B_TRAIN_DETERMINISTIC")))
        LOSS["chunked_calls"] += self.chunked
        Q.LORA_PATH_STATS["loop"] += 5
        Q.BUCKET_ADMISSION_STATS["byte_refused"] += 5
        for i, p in enumerate(p for p in model.values() if p.requires_grad):
            more = self.nudge.get((arm, i), 0)
            p.grad = torch.full_like(p, self.updates + (len(self.log) if more is None else more))
        return {"wall_s": 1.0, "loss": 1.5, "peak_requested": 1, "arm": loop}


def _lane(monkeypatch, tmp_path, stage, lane, *more):
    monkeypatch.setitem(sys.modules, "ofp_common", lane)
    det = types.ModuleType("experts4bit_qlora.engines.train_determinism")
    det.enable_training_determinism = lambda: lane.log.append(("strict",))
    for name in ("experts4bit_qlora", "experts4bit_qlora.engines"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    loss = types.ModuleType("experts4bit_qlora.engines.chunked_lm_loss")
    loss.CHUNKED_LM_LOSS_STATS = LOSS
    for mod in (det, loss):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setenv("E4B_TRAIN_DETERMINISTIC", "")                      # so that monkeypatch takes away what the stage sets
    monkeypatch.setattr(sys, "path", list(sys.path))
    X.put("new")
    return X.main([stage, "--out", str(tmp_path), "--model", "M", "--data", "D", "--data-sha", "S", "--revision", "V", "--e4b", "/e4b", *more])


def _mbs(t):
    return [(t // 2, i) for i in range(4)]


def test_the_timed_steps_are_the_registered_ones(monkeypatch, tmp_path):
    lane = _Lane()
    assert _lane(monkeypatch, tmp_path, "step", lane) == 0
    assert lane.log[:2] == [("rows", "D", "S"), ("load", "M", False)]
    want = [(2048, "lm4", "new", True)]                                      # the optimizer's state, before any peak that is kept
    want += [(t, loop, arm, True) for t in (2048, 4096) for arm, loop in (("old", "lm4"), ("new", "lm4"), ("new", "lm1"))]
    for t in (2048, 4096):
        want += [(t, "lm4", arm, False) for i in range(3) for arm in X.ORDERS[i % 2]] + [(t, "lm1", "new", False)] * 2
    got = lane.log[2:]
    assert got[::2] == [("clean", ["h0", "h1"])] * len(want)                 # before every step
    assert got[1::2] == [("step", _mbs(t), {(7, "cuda")}, loop, arm, update, "") for t, loop, arm, update in want]
    doc = json.loads((tmp_path / "steps.json").read_text())
    assert len(doc["warm"]) == 6 and all("grads" not in r for r in doc["warm"]) and doc["names"] == ["a", "b"] and doc["versions"] == {"revision": "V"}
    assert all(r["calls"] == {"loop": 5, "adm_byte_refused": 5} for r in doc["warm"] + doc["steps"])         # a step's own, not the running total
    each = [hashlib.sha256(torch.full((n,), 7.0).numpy().tobytes()).hexdigest()[:32] for n in (2, 3)]
    assert all(r["grads"] == each for r in doc["steps"])                      # every adapter's gradient, and no update after the warm-up
    v = X.read_steps(doc)
    assert "steps_defect" not in v and v["STEP_PEAK"] == v["LOOP"] == v["STEP_TIME"] == "HELD"


@pytest.mark.parametrize("nudge,code,verdict", [({}, 0, "HELD"), ({("new", 1): 1}, 40, "FALSIFIED")])
def test_the_strict_steps_compare_from_the_same_weights(monkeypatch, tmp_path, nudge, code, verdict):
    lane = _Lane()
    lane.nudge = nudge
    assert _lane(monkeypatch, tmp_path, "strict", lane) == code
    kinds = [x[0] for x in lane.log if x[0] != "clean"]
    lengths = (2048,) if nudge else (2048, 4096)                             # it ends at the first length with a change, after old has run once more
    want = [(t, arm) for t in lengths for arm in ("old", "old", "new", *(["old"] if nudge else []))]
    assert kinds == ["rows", "load", "strict"] + ["step"] * (1 + len(want))  # the mode comes on before any step
    steps = [x for x in lane.log if x[0] == "step"]
    assert [(x[1], x[3], x[4], x[5]) for x in steps] == [(_mbs(2048), "lm4", "new", True)] + [
        (_mbs(t), "lm4", arm, False) for t, arm in want]
    assert all(x[6] == "1" for x in steps)
    doc = json.loads((tmp_path / "strict.json").read_text())
    assert [(r["tokens"], r["arm"]) for r in doc["steps"]] == want           # the last one too: the reducer reads this file and not the stage's exit
    assert not any(lane.seen.values())                                       # what the tiny model needs is not set here
    v = X.read_strict(doc)
    assert v["GRADS"] == verdict and all(s["changed"] == (["b"] if nudge else []) for s in v["strict"].values())


def test_strict_steps_that_do_not_repeat_are_no_crash(monkeypatch, tmp_path):
    """The runner reads any code but 0 and 40 as one. The reducer says UNTESTED."""
    lane = _Lane()
    lane.nudge = {("old", 0): None}
    assert _lane(monkeypatch, tmp_path, "strict", lane) == 0
    assert X.read_strict(json.loads((tmp_path / "strict.json").read_text()))["GRADS"] == "UNTESTED"


def test_a_crash_at_the_second_length_keeps_the_strict_steps_of_the_first(monkeypatch, tmp_path):
    lane = _Lane()
    lane.stop_at = 4096
    with pytest.raises(RuntimeError, match="stopped"):
        _lane(monkeypatch, tmp_path, "strict", lane)
    assert [r["tokens"] for r in json.loads((tmp_path / "strict.json").read_text())["steps"]] == [2048] * 3


def _tiny(monkeypatch, tmp_path):
    """The folder of the tiny model, and the list of those that were made."""
    made, rehearse = [], types.ModuleType("bka_rehearse")
    rehearse.tiny_checkpoint = made.append
    monkeypatch.setitem(sys.modules, "bka_rehearse", rehearse)
    for name in ("E4B_CHUNKED_LM_LOSS", "NF4_QLORA_PAD_BYTES_LIMIT"):
        monkeypatch.setenv(name, "")
    return str(tmp_path / "tiny"), made


def test_the_trial_takes_every_kind_of_step_and_compares_and_keeps_nothing(monkeypatch, tmp_path, capsys):
    """``new`` differs here, and from itself too. Neither that nor a time or a peak is told: a trial must not answer the lane's question."""
    lane = _Lane()
    lane.nudge = {("new", 1): None}
    model, made = _tiny(monkeypatch, tmp_path)
    assert _lane(monkeypatch, tmp_path, "trial", lane, "--model", model) == 0
    assert made == [model] and lane.seen == {"E4B_CHUNKED_LM_LOSS": "1", "NF4_QLORA_PAD_BYTES_LIMIT": "1"}
    steps = [(x[1], x[3], x[4], x[5], x[6]) for x in lane.log if x[0] == "step"]
    assert steps == [(_mbs(2048), "lm4", "new", True, "")] + [
        (_mbs(t), loop, arm, False, "") for t in (2048, 4096) for arm, loop in (("old", "lm4"), ("new", "lm4"), ("new", "lm1"))] + [
        (_mbs(t), "lm4", arm, False, "1") for t in (2048, 4096) for arm in X.STRICT]
    assert [x[0] for x in lane.log if x[0] in ("step", "strict")] == ["step"] * 7 + ["strict"] + ["step"] * 6
    assert not list(tmp_path.glob("*.json")) and [line for line in capsys.readouterr().out.splitlines() if not line.startswith("OLN_AT ")] == [
        "OLN_TRIAL the tiny model's steps passed"]
    assert Q._lora_delta_grouped_loop is NEW


def test_the_trials_single_calls_are_the_old_bodys_alone(monkeypatch, tmp_path, capsys):
    """Both dtypes and both projections, bits and time. The new body must not be called once: whether it raises is for the card's tests, and its bits for nobody."""
    lane, during, real = _Lane(), [], X.calls_stage
    model, _ = _tiny(monkeypatch, tmp_path)

    def calls(a, **k):
        put = X.put
        with monkeypatch.context() as m:
            m.setattr(X, "put", lambda arm: (during.append(arm), put(arm)))
            code = real(a, **k)
        doc = json.loads(pathlib.Path(a.out, "calls.json").read_text())
        during.append((a.smoke, k, code, [(c["adapters"], c["proj"], len(c["timed"])) for c in doc["cells"]]))
        return code
    monkeypatch.setattr(X, "calls_stage", calls)
    assert _lane(monkeypatch, tmp_path, "trial", lane, "--model", model) == 0
    assert during.pop() == (True, {"trial": True}, 0, [("bf16", "gate_up", 8), ("fp32", "down", 8)]) and during.pop() == "new"                  # which it puts back at the end
    assert set(during) == {"old"} and len(during) == 2 * (3 + 3 * 4)
    said = capsys.readouterr().out
    assert "OLN_CALL" not in said and said.count("OLN_AT bits") == 2 * 3 and not re.search(r"OLN_AT (bits|time)\b.*\bnew", said)


@pytest.mark.parametrize("at", [(2048, 0), (4096, 1)])
def test_an_old_body_that_does_not_repeat_itself_ends_the_trial(monkeypatch, tmp_path, at):
    """At either length, in any tensor, and only in the deterministic mode: as shipped it need not. The words say which body."""
    lane = _Lane()
    model, _ = _tiny(monkeypatch, tmp_path)
    real = lane.step

    def step(*a, **k):
        lane.nudge = {("old", at[1]): None} if a[1][0][1][0] * 2 == at[0] and strict == (os.environ["E4B_TRAIN_DETERMINISTIC"] == "1") else {}
        return real(*a, **k)
    lane.step, strict = step, False
    assert _lane(monkeypatch, tmp_path, "trial", lane, "--model", model) == 0
    strict = True
    with pytest.raises(SystemExit, match=f"the old body does not repeat itself in the deterministic mode, {at[0]} tokens"):
        _lane(monkeypatch, tmp_path, "trial", lane, "--model", model)


@pytest.mark.parametrize("how", ["raises", "loss whole", "no loop"])
def test_a_trial_that_does_not_run_as_registered_fails(monkeypatch, tmp_path, how):
    lane = _Lane()
    model, _ = _tiny(monkeypatch, tmp_path)
    if how == "raises":
        lane.stop_at = 4096
    elif how == "loss whole":
        lane.chunked = 0
    else:
        monkeypatch.setattr(X, "counters", dict)
    with pytest.raises((RuntimeError, SystemExit), match="stopped" if how == "raises" else "OLN TRIAL FAILED"):
        _lane(monkeypatch, tmp_path, "trial", lane, "--model", model)


@pytest.mark.parametrize("stage,step", [("tiny", 2), ("tiny", 7), ("trial", 1), ("trial", 7), ("trial", 13)])
def test_one_loss_that_is_taken_whole_is_enough(monkeypatch, tmp_path, stage, step):
    """Any step of these, except the update that the tiny stage does not keep."""
    lane, n = _Lane(), [0]
    model, _ = _tiny(monkeypatch, tmp_path)
    real = lane.step

    def taken(*a, **k):
        n[0] += 1
        lane.chunked = n[0] != step
        return real(*a, **k)
    lane.step = taken
    if stage == "tiny":
        assert _lane(monkeypatch, tmp_path, stage, lane, "--model", model) == 41
    else:
        with pytest.raises(SystemExit, match="OLN TRIAL FAILED"):
            _lane(monkeypatch, tmp_path, stage, lane, "--model", model)
    assert n[0] == (7 if stage == "tiny" else 13)


def test_a_change_at_the_tiny_models_first_length_is_its_exit(monkeypatch, tmp_path):
    """The second length must not be able to hide it."""
    lane = _Lane()
    model, _ = _tiny(monkeypatch, tmp_path)
    real = lane.step

    def step(*a, **k):
        lane.nudge = {("new", 1): 1} if a[1][0][1][0] * 2 == 2048 else {}
        return real(*a, **k)
    lane.step = step
    assert _lane(monkeypatch, tmp_path, "tiny", lane, "--model", model) == 40


@pytest.mark.parametrize("nudge,chunked,code", [({}, 1, 0), ({("new", 1): 1}, 1, 40), ({("old", 0): None}, 1, 41), ({}, 0, 41)])
def test_the_tiny_stage_takes_the_registered_path_and_says_whether_to_fetch(monkeypatch, tmp_path, nudge, chunked, code):
    """The loss in chunks and the loop, which the registered lengths take by their size. 41 when the mode, or the path, says nothing about bits."""
    lane = _Lane()
    lane.nudge, lane.chunked = nudge, chunked
    model, made = _tiny(monkeypatch, tmp_path)
    assert _lane(monkeypatch, tmp_path, "tiny", lane, "--model", model) == code
    assert made == [model] and lane.log[1] == ("load", model, False) and lane.seen == {"E4B_CHUNKED_LM_LOSS": "1", "NF4_QLORA_PAD_BYTES_LIMIT": "1"}
    assert (tmp_path / "tiny.json").exists() and not (tmp_path / "strict.json").exists()


@pytest.mark.parametrize("stage", ["trial", "tiny"])
def test_the_tiny_models_own_settings_are_no_levers(monkeypatch, tmp_path, stage):
    """The refusal comes before the stage sets them, or it would refuse itself."""
    lane = _Lane()
    model, _ = _tiny(monkeypatch, tmp_path)
    lane.refuse_levers = lambda: [k for k in ("E4B_CHUNKED_LM_LOSS", "NF4_QLORA_PAD_BYTES_LIMIT") if os.environ.get(k)]
    assert _lane(monkeypatch, tmp_path, stage, lane, "--model", model) == 0


@pytest.mark.parametrize("stage", ["step", "strict", "tiny", "trial"])
def test_the_step_stages_refuse_a_lever(monkeypatch, tmp_path, stage):
    lane = _Lane(levers=["E4B_FUSED_ROPE"])
    with pytest.raises(SystemExit, match="E4B_FUSED_ROPE"):
        _lane(monkeypatch, tmp_path, stage, lane)
    assert lane.log == []


def test_the_plan_names_the_constants():
    plan = re.sub(r"\s+", " ", (pathlib.Path(__file__).parent / "PREREG-oln.md").read_text())
    for text in ("128 experts, rank 16", "(2,048 to 1,536 and 768 to 2,048)", "65,536 and 131,072 routed rows", "takes 70 % or 90 % of the tokens", "Twelve blocks of four units",
                 "`old`, `old` again, `new`", "at most **1.00** in all four groups", "at least **90 %**", "at most **0.60**", "at most **0.80**", "at most 32 MiB above `old`",
                 "at most **1.00** at both lengths", "**Three blocks** of four steps at 2,048 and at 4,096 tokens"):
        assert text in plan, text
    assert (X.E, X.R, X.ROWS, X.HOT, X.BLOCKS, X.PROJ) == (128, 16, (65536, 131072), (0.7, 0.9), 12, (("gate_up", 2048, 1536), ("down", 768, 2048)))
    assert X.OFP_PEAK == {2048: 9.968e9, 4096: 13.567e9} and "OFP read 9.968 GB at 2,048 tokens and 13.567 GB at 4,096" in plan
    assert (X.TOKENS, X.STEP_BLOCKS, X.STRICT) == ((2048, 4096), 3, ("old", "old", "new"))
    assert (X.BAR_CALLS, X.BAR_STEP, X.BAR_TIME, X.BAR_LOOP, X.BAR_PEAK) == (1.0, {4096: 0.6, 2048: 0.8}, 1.0, 0.9, 32 * 2 ** 20)
    row = next(line for line in (pathlib.Path(__file__).parent / "PREREG-oln.md").read_text().splitlines() if "may merge as it is" in line)
    assert set(re.findall(r"[A-Z]+(?:_[A-Z]+)?", row.split("|")[1])) - {"HELD"} == set(X.MERGE)


def test_every_registered_call_is_past_the_shipped_limit():
    """At the defaults these calls take the loop, on both projections. The card's counter has to show it again."""
    for rows in X.ROWS:
        for hot in X.HOT:
            widest = max(X.skewed(int(hot * rows // 8), rows, X.E, rows // 8))
            assert all(X.E * widest * (K + N) * 2 > Q._pad_bytes_limit() for _, K, N in X.PROJ)


@pytest.mark.parametrize("fault", [None, "new", "first cell"])
def test_a_crash_in_the_timing_loses_no_bit_and_names_what_was_running(tmp_path, monkeypatch, capsys, fault):
    """Every cell's comparisons are on the disk before the first timed call. A change in the first cell alone still ends the stage 40."""
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    monkeypatch.setattr(X, "ROWS", (65536,))
    monkeypatch.setattr(X, "HOT", (0.9,))
    real, seen, crash = X.timed, [], fault != "first cell"
    if fault:
        X.put.new = lambda *a: NEW(*a) * (1.05 if fault == "new" or a[1].dtype == torch.bfloat16 and a[2].shape[1] == 1536 // 8 else 1)

    def timed(fn):
        seen.append(1)
        if crash and len(seen) == 12 + 2:                    # a cell times twelve units here; this is the second of the next cell
            raise RuntimeError("stopped")
        return real(fn)
    monkeypatch.setattr(X, "timed", timed)
    args = ["calls", "--out", str(tmp_path), "--smoke"]
    if not crash:
        assert X.main(args) == 40
        cells = json.loads((tmp_path / "calls.json").read_text())["cells"]
        assert [c["same"][0] for c in cells] == [False, True, True, True]
        return
    with pytest.raises(RuntimeError, match="stopped"):
        X.main(args)
    cells = json.loads((tmp_path / "calls.json").read_text())["cells"]
    assert [(c["adapters"], c["proj"], len(c["timed"]), c["same"][0]) for c in cells] == [
        (ad, proj, 8 if (ad, proj) == ("bf16", "gate_up") else 0, not fault) for ad in ("bf16", "fp32") for proj in ("gate_up", "down")]
    last = [line for line in capsys.readouterr().out.splitlines() if line.startswith("OLN_AT")][-1]
    assert last == f"OLN_AT time bf16 65536 0.9 down block -1 {X.ORDERS[-1][1]}"


def test_a_stage_stopped_while_it_writes_keeps_the_last_file(tmp_path, monkeypatch):
    X.dump(str(tmp_path), "x.json", {"kept": 1})

    def stopped(out, name, doc):
        (pathlib.Path(out) / name).write_text("{")
        raise KeyboardInterrupt
    real = X.bka_box.dump
    monkeypatch.setattr(X.bka_box, "dump", stopped)
    with pytest.raises(KeyboardInterrupt):
        X.dump(str(tmp_path), "x.json", {"kept": 2})
    assert json.loads((tmp_path / "x.json").read_text()) == {"kept": 1}
    monkeypatch.setattr(X.bka_box, "dump", real)
    X.dump(str(tmp_path), "x.json", {"kept": 2})
    assert json.loads((tmp_path / "x.json").read_text()) == {"kept": 2} and [f.name for f in tmp_path.iterdir()] == ["x.json"]


def test_without_the_steps_nothing_merges(tmp_path):
    rc, v = _reduce(tmp_path, _calls(), None, strict=None)
    assert rc == 41 and v["BITS"] == "HELD" and v["GRADS"] == v["STEP_PEAK"] == "UNTESTED" and not v["may_merge"]
