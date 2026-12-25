"""trs_box.py on a CPU: the verdict rule on made-up files, whole and damaged, the order of the runs, the model stage's own steps on a toy model, the clock's
stamps, and the ends at the gate and after bf16 (PREREG-trs.md). The model stage with a real loader and a tiny real model runs in trs_rehearse.py."""
import json
import os
import pathlib
import sys
import types

import pytest
import torch
import trs_box as T

for kit in ("fwd-tiles", "dgrad-tiles"):
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / kit))

GB, NAN, PRICE = 10 ** 9, float("nan"), 100.0
MS = {4096: {"ship": 3000.0, "cap": 2925.0}, 2048: {"ship": 1500.0, "cap": 1480.0}}
FWD = {"ship": {"128": 190, "64": 2}, "cap": {"64": 190, "32": 2}}


def _calls(arm):
    return {"forward": dict(FWD[arm]), "backward": {"32": 96}, "delta": {"padded_bucketed": 184, "loop": 8, "adm_byte_refused": 8}}


def _model(ad):
    """One dtype's file as the model stage writes it: a row's very first run costs 100 ms more, whichever arm leads."""
    runs, t = [], 1000.0
    for n in T.LENGTHS:
        for r, todo in T.schedule(ad, n):
            for arm, when in todo:
                ms = MS[n][arm] + PRICE * (when == "first")
                runs.append({"arm": arm, "t": t, "ms": ms, "peak": 20 * GB, "loss": 2.0 + r / 100, **_calls(arm), "tokens": n, "row": r, "time": when})
                t += ms / 1e3
    checks = [{"arm": arm, "ms": 1.0, "peak": GB, "loss": 1.5 + i, "t": 1.0, "row": i, **_calls(arm), **({"cos": 0.99995} if k else {})}
              for i in range(T.CHECKS) for k, arm in enumerate(T.CHECK_ARMS)]
    return {"smoke": False, "adapters": ad, "adapter_dtypes": [str(T.DTYPE[ad])], "smallest_lora_B": 0.004, "layers": T.LAYERS, "arms": T.ARMS, "loop": {"body": "x"},
            "checks": checks, "runs": runs, "optimizer_ms": [40.0] * 5}


def _files():
    return {ad: _model(ad) for ad in T.DTYPES}


CLOCK = {f"{ad}/{arm}": {"verdict": "PASS"} for ad in T.DTYPES for arm in T.ARMS}


def _gate(a=1.0, b=0.85):
    return {"lengths": {"4096": [{"projection": p, "height": h, "ms": ms} for p in ("gate_up", "down") for h, ms in ((128, a), (64, b))]}}


def _reduce(tmp_path, files, clock=CLOCK):
    (tmp_path / "gate").mkdir(exist_ok=True)
    (tmp_path / "gate/gate.json").write_text(json.dumps(_gate()))
    for name, d in [("clock", clock)] + [(f"model-{ad}", d) for ad, d in files.items()]:
        if d is not None:
            (tmp_path / f"{name}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    rc = T.main(["reduce", "--out", str(tmp_path)])
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert rc == (41 if "UNTESTED" in v["bars"].values() else 0) and v["outcome"] == "READ"
    assert v["licensed"] == (list(v["bars"].values()) == ["HELD"] * 4)
    return v


def _short(v):
    """C4, C2, X and M, one letter each."""
    return "".join({"HELD": "H", "HELD_ON_REPEATS": "r", "FALSIFIED": "f", "UNTESTED": "-"}[v["bars"][k]] for k in ("C4", "C2", "X", "M"))


def _set(key, value, **where):
    """Change ``key`` in every run that matches; ``value`` may be a function of the old one."""
    def change(d):
        hit = [p for p in d["runs"] if all(p[k] in v if isinstance(v, (tuple, range)) else p[k] == v for k, v in where.items())]
        assert hit
        for p in hit:
            p[key] = value(p[key]) if callable(value) else value
    return change


def _check(key, value, **where):
    def change(d):
        hit = [p for p in d["checks"] if all(p.get(k) == v for k, v in where.items())]
        assert hit
        for p in hit:
            p[key] = value
    return change


def _changed(*changes, dtypes=("fp32",)):
    files = _files()
    for ad in dtypes:
        for c in changes:
            c(files[ad])
    return files


def _nth(k, change, **where):
    """``change`` on the ``k``-th (0 or -1) of an arm's repeats of each row."""
    def do(d):
        rows = {}
        for p in d["runs"]:
            if p["time"] == "again" and all(p[a] in v if isinstance(v, (tuple, range)) else p[a] == v for a, v in where.items()):
                rows.setdefault((p["tokens"], p["row"], p["arm"]), []).append(p)
        assert rows
        for v in rows.values():
            v[k]["ms"] = change(v[k]["ms"])
    return do


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _files())
    assert _short(v) == "HHHH" and v["why"] == [] and v["kernel_ratio"] == 0.85 and v["dtypes"]["fp32"]["loop"] == {"body": "x"}
    for ad in T.DTYPES:
        r = v["dtypes"][ad]["times"]["C4"]
        assert r["again"]["middle"] == pytest.approx(2925 / 3000) and r["new"]["middle"] == r["new_at_own_prices"] == pytest.approx(3025 / 3100)
        assert r["again"]["halves"] == pytest.approx([r["again"]["middle"]] * 2) and (r["price_ms"], r["own_price_ms"], r["gap"]) == (100, {"ship": 100, "cap": 100}, 0)
        said = v["dtypes"][ad]["reported"]["4096"]
        assert said["price"] == {"rows": T.rows_of(ad, 4096), "sd": 0, "halves": [100, 100], "gap_standard_error": 0} and said["loop_share"] == 8 / 192
        assert said["with_optimizer"]["1 step in 4"] == (4 * 3025 + 40) / (4 * 3100 + 40) and said["again_ms_median"] == MS[4096]


def _times(tokens, new):
    """``cap``'s runs at the length so that its ratio on a new row is exactly ``new``, the price included."""
    def change(d):
        for p in d["runs"]:
            if p["arm"] == "cap" and p["tokens"] == tokens:
                p["ms"] = (MS[tokens]["ship"] + PRICE) * new - PRICE * (p["time"] == "again")
    return change


@pytest.mark.parametrize("change,want", [(_times(4096, 0.98499), "HHHH"), (_times(4096, 0.98501), "-HHH"), (_times(4096, 0.9856), "fHHH"),
                                         (_times(2048, 0.99999), "HHHH"), (_times(2048, 1.00001), "HfHH")])
@pytest.mark.parametrize("dtype", T.DTYPES)
def test_each_bar_at_its_edge_and_past_it(change, want, dtype, tmp_path):
    """One dtype past a bar in both readings fails it. Between the two edges the repeats hold and the new rows do not: no answer."""
    assert _short(_reduce(tmp_path, _changed(change, dtypes=(dtype,)))) == want


def _read(**more):
    at = lambda v: {"middle": v, "halves": [v, v]}                                                   # noqa: E731
    return {"again": at(0.5), "new": at(0.5), "new_at_own_prices": 0.5, "self_pair": {"ship": 1.0}, "gap": 0.0} | {k: at(v) if k in T.READINGS else v for k, v in more.items()}


def test_exactly_on_a_limit_is_inside_it():
    for _, limit, apart in T.BARS.values():
        assert T.bar(_read(again=limit, new=limit), limit, apart) == "HELD"
        assert T.bar(_read(again=limit + 1e-9, new=limit + 1e-9), limit, apart) == "FALSIFIED"          # the strict reading, far under the bar here, saves nothing
        assert T.bar(_read(new_at_own_prices=limit), limit, apart) == "HELD"
        assert T.bar(_read(new_at_own_prices=limit + 1e-9), limit, apart) == T.bar(_read(new_at_own_prices=NAN), limit, apart) == "HELD_ON_REPEATS"
        assert T.bar(_read(new=limit + 1e-9, new_at_own_prices=limit + 1e-9), limit, apart) == "UNTESTED"
        assert T.bar(_read(again=limit, new=limit + 1e-9), limit, apart) == T.bar(_read(again=limit + 1e-9, new=limit), limit, apart) == "UNTESTED"
        for sign in (1, -1):
            assert T.bar(_read(gap=sign * apart), limit, apart) == "HELD" and T.bar(_read(gap=sign * (apart + 1e-9)), limit, apart) == "UNTESTED"
        for own in (T.SELF_LO, T.SELF_HI):
            assert T.bar(_read(self_pair={"ship": own}), limit, apart) == "HELD"
        for own in (T.SELF_LO - 1e-9, T.SELF_HI + 1e-9):
            assert T.bar(_read(self_pair={"ship": own}), limit, apart) == "UNTESTED"


def test_which_verdict_wins():
    assert T.WORDS == ("FALSIFIED", "UNTESTED", "HELD_ON_REPEATS", "HELD")
    for i, a in enumerate(T.WORDS):
        for b in T.WORDS[i:]:
            assert T.worst((a, b)) == T.worst((b, a)) == T.worst(w for w in (b, a)) == a


@pytest.mark.parametrize("change,want", [(_times(4096, 0.99), "f---"), (_times(2048, 1.01), "-f--"), (_set("loss", 9.0, arm="cap", row=3), "--f-"),
                                         (_set("peak", 21 * GB, arm="cap", row=3), "---f")])
def test_a_clear_fail_in_one_dtype_wins_over_a_dtype_that_cannot_be_read(change, want, tmp_path):
    assert _short(_reduce(tmp_path, _changed(change, dtypes=("bf16",)) | {"fp32": None})) == want


def test_the_registered_mean_cuts_a_fifth_of_the_rows_rounded_down_from_each_side():
    for rows, k in ((32, 6), (24, 4), (16, 3), (12, 2), (6, 1)):
        x = [float(i * i) for i in range(rows)]
        assert T.middle(x[::-1]) == pytest.approx(sum(x[k:rows - k]) / (rows - 2 * k))
        assert T.middle([1e9] * k + [2.0] * (rows - 2 * k) + [-1e9] * k) == 2.0 and T.middle([1e9] * (k + 1) + [2.0] * (rows - k - 1)) > 2.0


def test_the_price_is_a_rows_very_first_run_less_the_same_arms_repeats(tmp_path):
    """One price from all rows, and one from the rows each arm led. ``cap`` is 75 ms faster in its first runs too, and that is not part of the price."""
    v = _reduce(tmp_path, _changed(_set("ms", lambda x: x + 20, tokens=4096, time="first", arm="cap")))["dtypes"]["fp32"]
    r = v["times"]["C4"]
    assert r["own_price_ms"] == {"ship": 100, "cap": 120} and r["price_ms"] == pytest.approx((100 * 10 + 120 * 10) / 20)      # 32 rows, 6 cut from each side
    assert r["new"]["middle"] == pytest.approx(3035 / 3110) and r["new_at_own_prices"] == pytest.approx(3045 / 3100) and r["gap"] == pytest.approx(20 / 3110)
    assert v["reported"]["4096"]["price"]["halves"] == pytest.approx([110, 110]) and v["reported"]["4096"]["price"]["gap_standard_error"] == 0
    d = _model("fp32")
    _nth(0, lambda x: x + 9, arm="ship", tokens=4096)(d)                    # the repeats' mean: a row that ship led has two of them, an extra row one
    own = {i: c for i, (_, c) in T.prices([p for p in d["runs"] if p["tokens"] == 4096]).items()}
    assert [own[i] for i in (0, 1, 12, 13)] == [95.5, 100, 91, 100]


@pytest.mark.parametrize("dtype", T.DTYPES)
def test_an_arm_that_pays_more_for_a_new_row_loses_the_bar_and_then_the_answer(dtype, tmp_path):
    """At 4,096 tokens (2925 + 100 + 28.5) / 3100 is the bar, at 2,048 (1480 + 120) / 1600. Past it the bar holds on repeats only, and nothing is licensed. Farther
    apart than the price check allows there is no answer."""
    for n, dear, want in ((4096, 28.0, "HHHH"), (4096, 29.0, "rHHH"), (4096, 31.0, "rHHH"), (4096, 32.0, "-HHH"), (4096, -31.5, "-HHH"),
                          (2048, 20.0, "HHHH"), (2048, 20.1, "HrHH"), (2048, 64.0, "HrHH"), (2048, 68.0, "H-HH")):
        assert _short(_reduce(tmp_path, _changed(_set("ms", lambda x, dear=dear: x + dear, tokens=n, time="first", arm="cap"), dtypes=(dtype,)))) == want, (n, dear)


@pytest.mark.parametrize("change", [
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(6)),                                       # the first half of the rows only
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(6, 12)),
    _nth(0, lambda x: x * 1.006, arm="ship", tokens=4096), _nth(0, lambda x: x * 0.994, arm="ship", tokens=4096),         # ship does not repeat itself
    _nth(0, lambda x: x + PRICE, arm="ship", tokens=4096, row=(1, 2, 5, 6, 9, 10))])                            # a row is new to each arm, not to the process
def test_a_reading_that_does_not_repeat_is_untested(change, tmp_path):
    assert _short(_reduce(tmp_path, _changed(change))) == "-HHH"


def test_a_stalled_row_moves_nothing_that_counts(tmp_path):
    v = _reduce(tmp_path, _changed(_set("ms", 60_000.0, arm="cap", tokens=4096, row=(5, 9), time="again"), _set("ms", 60_000.0, tokens=4096, row=(20, 30), time="first")))
    r = v["dtypes"]["fp32"]["times"]["C4"]
    assert _short(v) == "HHHH" and r["again"]["middle"] == pytest.approx(2925 / 3000) and r["price_ms"] == pytest.approx(100)


@pytest.mark.parametrize("change,want", [
    (_set("loss", 2.5, arm="cap", tokens=4096, row=3), "f"), (_set("loss", 2.5, arm="cap", tokens=2048, row=3, time="again"), "f"),
    (_check("loss", 9.0, arm="cap", row=1), "f"), (_check("cos", 0.9989, arm="cap", row=1), "f"), (_check("cos", T.COS_BAR, arm="cap"), "H"),
    (_set("loss", 2.5, arm="cap", tokens=4096, row=13, time="again"), "f"),                                    # a row that only cap ran, twice
    (_set("loss", 2.5, arm="ship", tokens=4096, row=3, time="first"), "-"), (_set("loss", 2.5, arm="ship", tokens=4096, row=12, time="first"), "-"),
    (_check("forward", {"128": 192}, arm="cap", row=1), "-"), (_check("forward", {"64": 192}, arm="ship", row=0), "-"), (_check("loss", NAN), "-"),
    (_check("loss", 0.0), "-"), (_check("backward", {}, arm="cap", row=0), "-"),                               # the check ran without the switch, or no backward
    (_check("cos", 0.9989, arm="ship", row=0, cos=0.99995), "-"), (_check("cos", NAN, arm="cap"), "-"), (lambda d: d["checks"].pop(), "-"),
    (lambda d: d["checks"].pop(1), "-"), (lambda d: d.pop("checks"), "-"), (lambda d: d["checks"].pop(0), "-"), (lambda d: d["checks"].pop(3), "-"),     # ship's first
    (lambda d: d["checks"].insert(0, d["checks"][0]), "-"), (lambda d: d["checks"].append(d["checks"][5]), "-"), (_check("row", 0), "-"),              # one too many; one row
    (lambda d: d["checks"].insert(1, d["checks"].pop(2)), "-"), (_check("cos", 0.99995), "-"), (lambda d: d["checks"][4].pop("row"), "-"),             # out of order
    (lambda d: [c.update(row=1 - c["row"]) for c in d["checks"]], "-")])                                                                              # the two rows swapped
def test_the_same_answer(change, want, tmp_path):
    assert _short(_reduce(tmp_path, _changed(change)))[:3] == "HH" + want


def test_the_peak(tmp_path):
    """One run of ``cap`` is enough, its first or its last on that row."""
    for which in (0, -1):
        for more, want in ((T.PEAK_BAR, "HHHH"), (T.PEAK_BAR + 1, "HHHf")):
            def change(d):
                [p for p in d["runs"] if (p["arm"], p["tokens"], p["row"]) == ("cap", 2048, 7)][which]["peak"] += more
            assert _short(_reduce(tmp_path, _changed(change))) == want, (which, more)


def _drop(k):
    def change(d):
        for p in d["runs"]:
            p.pop(k)
    return change


@pytest.mark.parametrize("name,change", [
    ("a run missing", lambda d: d["runs"].pop(7)), ("a run twice", lambda d: d["runs"].insert(7, d["runs"][7])), ("two runs swapped", lambda d: d["runs"].insert(3, d["runs"].pop(4))),
    ("a time of nought", _set("ms", 0, arm="cap", tokens=4096, row=1)), ("a time that is no number", _set("ms", NAN, arm="ship", tokens=4096, row=1)),
    ("a time that is text", _set("ms", "1", arm="ship", tokens=4096, row=1)), ("no loss", _set("loss", NAN, arm="cap", tokens=4096, row=1)),
    ("ship never at 128", _set("forward", {"64": 192}, arm="ship", tokens=4096, row=2)), ("cap at 128 once", _set("forward", {"64": 191, "128": 1}, arm="cap", tokens=4096, row=2)),
    ("cap with the backward rule", _set("backward", {"64": 90, "32": 6}, arm="cap", tokens=4096, row=2)), ("ship with it", _set("backward", {"64": 96}, arm="ship", tokens=4096, row=2)),
    ("a forward call missing", _set("forward", {"128": 191}, arm="ship", tokens=4096, row=2)), ("a backward call missing", _set("backward", {"32": 95}, arm="cap", tokens=4096, row=2)),
    ("a delta call missing", _set("delta", {"padded_bucketed": 191}, arm="cap", tokens=4096, row=2)), ("an unknown path", _set("delta", {"padded_bucketed": 184, "x": 8}, tokens=4096, row=2)),
    ("a path nobody set", _set("delta", {"grouped_mm": 192}, tokens=4096, row=2)), ("an unknown height", _set("forward", {"64": 190, "256": 2}, arm="cap", tokens=4096, row=2)),
    ("a height that is no number", _set("forward", {"128": 190, "None": 2}, arm="ship", tokens=4096, row=2)), ("no peaks", _drop("peak")), ("no arms", _drop("arm")),
    ("runs is no list", lambda d: d.update(runs=3))])
def test_a_damaged_run_reads_nothing_of_its_length(name, change, tmp_path):
    v = _reduce(tmp_path, _changed(change))
    assert v["bars"]["C4"] == v["bars"]["X"] == v["bars"]["M"] == "UNTESTED" and v["why"]
    assert v["bars"]["C2"] == ("UNTESTED" if name in ("no peaks", "no arms", "runs is no list") else "HELD")


def _half(d):
    """A model of 24 layers, whose every call is there."""
    for p in d["runs"] + d["checks"]:
        for k in ("forward", "backward", "delta"):
            p[k] = {h: n // 2 for h, n in p[k].items()}
    return d | {"layers": T.LAYERS // 2}


@pytest.mark.parametrize("d", [None, "", "{", "[]", "null", "{}", json.dumps(_half(_model("fp32"))), json.dumps(_model("bf16")), json.dumps(_model("fp32") | {"smoke": True}),
                               json.dumps(_model("fp32") | {"layers": 2}), json.dumps(_model("fp32") | {"arms": {"ship": {}}}),
                               json.dumps(_model("fp32") | {"adapter_dtypes": ["torch.bfloat16"]}), json.dumps(_model("fp32") | {"adapter_dtypes": ["torch.bfloat16", "torch.float32"]}),
                               json.dumps(_model("fp32") | {"smallest_lora_B": 0.0}), json.dumps(_model("fp32") | {"smallest_lora_B": NAN})])
def test_a_damaged_file_reads_nothing(d, tmp_path):
    v = _reduce(tmp_path, _files() | {"fp32": d})
    assert set(v["bars"].values()) == {"UNTESTED"} and v["why"]


@pytest.mark.parametrize("clock", [None, "{", "{}", CLOCK | {"fp32/ship": {"verdict": "REFUSE"}}, CLOCK | {"bf16/cap": {"verdict": "UNREAD"}}])
def test_no_time_is_read_without_the_clock(clock, tmp_path):
    assert _short(_reduce(tmp_path, _files(), clock)) == "--HH"


def test_a_damaged_gate_file_is_named_and_nothing_is_licensed(tmp_path):
    for i, g in enumerate((None, "{", "{}", '{"lengths": {"4096": []}}')):
        d = tmp_path / str(i)
        d.mkdir()
        _reduce(d, _files())
        (d / "gate/gate.json").write_text(g) if g else (d / "gate/gate.json").unlink()
        assert T.main(["reduce", "--out", str(d)]) == 0
        v = json.loads((d / "verdict.json").read_text())
        assert _short(v) == "HHHH" and v["licensed"] is False and v["kernel_ratio"] is None and v["why"][0].startswith("gate.json cannot be read")


@pytest.mark.parametrize("change,rc,want", [
    (None, 0, None), (_set("ms", lambda x: x + 29, tokens=4096, time="first", arm="cap"), 0, None), (_times(4096, 0.99), 40, "f---"), (_times(2048, 1.01), 40, "-f--"), (_set("loss", 9.0, arm="cap", row=3), 40, "--f-"),
    (_times(4096, 0.98501), 41, "----"), (_set("ms", NAN, row=3), 41, "----")])
def test_the_run_ends_after_bf16_when_fp32_could_not_license_it(change, rc, want, tmp_path):
    """A bar that bf16 fails has failed, one that bf16 alone holds has no answer, and nothing is licensed. One that holds on repeats goes on."""
    d = _model("bf16")
    if change:
        change(d)
    (tmp_path / "model-bf16.json").write_text(json.dumps(d))
    (tmp_path / "clock.json").write_text(json.dumps({k: v if "bf16" in k else {"verdict": "UNREAD"} for k, v in CLOCK.items()}))
    assert T.main(["early", "--out", str(tmp_path)]) == rc and (tmp_path / "verdict.json").exists() == bool(rc)
    if rc:
        v = json.loads((tmp_path / "verdict.json").read_text())
        assert (_short(v), v["outcome"], v["licensed"]) == (want, "STOPPED_AFTER_BF16", False)


def test_a_bar_that_held_on_repeats_with_bf16_alone_has_no_answer(tmp_path):
    d = _changed(_set("ms", lambda x: x + 29, tokens=4096, time="first", arm="cap"), _times(2048, 1.01), dtypes=("bf16",))["bf16"]
    (tmp_path / "model-bf16.json").write_text(json.dumps(d))
    (tmp_path / "clock.json").write_text(json.dumps(CLOCK))
    assert T.main(["early", "--out", str(tmp_path)]) == 40 and _short(json.loads((tmp_path / "verdict.json").read_text())) == "-f--"


def test_the_kernel_counts_under_the_names_that_a_run_may_have():
    """``grouped_mm`` runs only when it is asked for by name. The names come from the kernel's own tables, so a renamed path fails here and not on the box."""
    import nf4_grouped
    import nf4_qlora
    assert set(nf4_qlora.LORA_PATH_STATS) == T.PATHS | {"grouped_mm"} and {str(h) for h in nf4_grouped.PREFILL_BM_STATS} == T.HEIGHTS
    assert {str(h) for h in nf4_grouped.DGRAD_BM_STATS} <= T.HEIGHTS


def test_the_run_ends_after_bf16_when_its_clock_is_refused(tmp_path):
    (tmp_path / "model-bf16.json").write_text(json.dumps(_model("bf16")))
    (tmp_path / "clock.json").write_text(json.dumps(CLOCK | {"bf16/cap": {"verdict": "REFUSE"}}))
    assert T.main(["early", "--out", str(tmp_path)]) == 41 and _short(json.loads((tmp_path / "verdict.json").read_text())) == "----"


@pytest.mark.parametrize("ad,n", list(T.PLAN))
def test_the_process_meets_each_row_once_and_the_arms_take_turns(ad, n):
    plan, (both, more) = list(T.schedule(ad, n)), T.PLAN[ad, n]
    assert [r for r, _ in plan] == list(range(both + more))
    for r, todo in plan:
        lead = todo[0][0]
        assert [when for _, when in todo] == ["first"] + ["again"] * (4 if r < both else 1)
        assert [arm == lead for arm, _ in todo] == ([True, True, False, False, True] if r < both else [True, True])
    leads = [todo[0][0] for _, todo in plan]
    assert leads == ["ship", "cap", "cap", "ship"] * (len(leads) // 4)
    for part in (leads[:both], leads[:both // 2], leads[both // 2:both], leads):
        assert part.count("ship") == part.count("cap")


def test_the_registered_numbers_of_rows():
    assert T.PLAN == {("bf16", 4096): (12, 0), ("fp32", 4096): (12, 20), ("bf16", 2048): (12, 0), ("fp32", 2048): (12, 12)}


def test_the_receipt_names_the_loop_that_ran(monkeypatch):
    """The per-expert loop's body changes with grouped-nf4-gemm#623. Whichever this tree holds, the receipt says so."""
    import nf4_qlora
    new, got = hasattr(nf4_qlora, "_LoopDelta"), T.loop_body()
    assert ("#623" in got["body"] and "before" not in got["body"]) == new and len(got["sha256"]) == 64
    monkeypatch.setattr(nf4_qlora, "_LoopDelta", object, raising=False)
    assert T.loop_body()["body"] == "one autograd node a call (#623)"


def test_no_text_is_used_twice():
    width = lambda n: n                                                                              # noqa: E731
    rows = T.cut(torch.arange(T.needed(width)), width)
    assert {k: tuple(v.shape) for k, v in rows.items()} == {"check": (2, 4096), 4096: (32, 4096), 2048: (24, 2048)}
    seen = torch.cat([v.reshape(-1) for v in rows.values()])
    assert len(seen.unique()) == len(seen) == T.needed(width) == 188_416


def test_the_stamps_are_what_the_clock_rule_reads(tmp_path):
    """One stamp before each of an arm's runs and one after the last, in order: the other arm's runs are gaps between them."""
    d = _model("fp32")
    for arm in T.ARMS:
        s = T.stamps(d["runs"], arm)
        edges = s["arm_hook"]["record"]["edges"]
        assert len(edges) == len(s["step_ms"]) + 1 == 24 * 2.5 + 32 + 1 and [e["i"] for e in edges] == list(range(len(edges)))
        assert all(a["t"] + ms / 1e3 <= b["t"] + 1e-6 for a, b, ms in zip(edges, edges[1:], s["step_ms"]))
    assert T.stamps([], "ship")["arm_hook"]["record"]["edges"] == []
    rule = os.environ.get("TRS_CARD_CLOCK")                                 # experts4bit-qlora's file, when a rehearsal gives it
    if not rule:
        return
    for ad in T.DTYPES:
        d = _model(ad)
        (tmp_path / f"model-{ad}.json").write_text(json.dumps(d))
        end = int(d["runs"][-1]["t"]) + 5
        slow = {r for p in d["runs"] if p["arm"] == "cap" for r in range(int(p["t"]), int(p["t"] + p["ms"] / 1e3) + 1)} if ad == "fp32" else ()
        (tmp_path / f"gpuclk-{ad}.txt").write_text("".join(f"{s} {2100 if s in slow else 2850}, 14001, 60, 0x4 | |\n" for s in range(990, end)))
    assert T.main(["clock", "--out", str(tmp_path), "--rule", rule]) == 0
    got = {k: v["verdict"] for k, v in json.loads((tmp_path / "clock.json").read_text()).items()}
    assert got == {k: "REFUSE" if k == "fp32/cap" else "PASS" for k in CLOCK}


def _whole_gate(tmp_path, ms64=0.85, equal=True, **more):
    import fwd_ab as F
    (tmp_path / "gate").mkdir(exist_ok=True)
    f = {"smoke": False, "whole": True, "lengths": {n: [{"projection": p, "height": h, "equal": equal or h != 64, "tiles": 9, "ms": ms64 if h == 64 else 1.0}
                                                        for p in ("gate_up", "down") for h in F.HEIGHTS] for n in F.LENGTHS + F.LOOKED}}
    (tmp_path / "gate/gate.json").write_text(json.dumps(f | more))


@pytest.mark.parametrize("gate,outcome", [({}, "READ"), ({"ms64": 0.92}, "READ"), ({"ms64": 0.921}, "STOPPED_EARLY"), ({"equal": False}, "BITS_CHANGED"),
                                          ({"equal": False, "ms64": 0.99}, "BITS_CHANGED")])
def test_the_gates_three_ends(gate, outcome, tmp_path):
    _whole_gate(tmp_path, **gate)
    assert T.main(["gate", "--out", str(tmp_path)]) == (0 if outcome == "READ" else 40)
    f = tmp_path / "verdict.json"
    assert f.exists() == (outcome != "READ")
    if f.exists():
        v = json.loads(f.read_text())
        assert v["outcome"] == outcome and v["bars"] == {} and v["licensed"] is False


def test_a_gate_that_is_not_whole_is_refused(tmp_path):
    for bad in ({"smoke": True}, {"ms64": NAN}, {"ms64": 0.0}):
        _whole_gate(tmp_path, **bad)
        with pytest.raises(SystemExit):
            T.main(["gate", "--out", str(tmp_path)])
    (tmp_path / "gate/gate.json").unlink()
    with pytest.raises(SystemExit):
        T.main(["gate", "--out", str(tmp_path)])
    assert not (tmp_path / "verdict.json").exists()


# ------------------------------------------------------------------------------------------ the model stage on a toy model --

class Toy(torch.nn.Module):
    """One frozen matrix and one adapter. It counts tiles as the kernels do, notes what state each step started from, and its loss says which row it saw.
    ``tilt`` gives ``cap`` another gradient at the same loss."""
    tilt = 0.0

    def __init__(self, dtype, log):
        super().__init__()
        self.base = torch.nn.Parameter(torch.randn(16, 16, dtype=dtype), requires_grad=False)
        self.lora_A, self.lora_B = torch.nn.Parameter(torch.randn(4, 16, dtype=dtype)), torch.nn.Parameter(torch.zeros(16, 4, dtype=dtype))
        self.other_lora_B = torch.nn.Parameter(torch.zeros(2, 2, dtype=dtype))                      # no step uses it
        self.config, self.log = types.SimpleNamespace(), log

    def gradient_checkpointing_enable(self, **_):
        pass

    def forward(self, input_ids, labels):
        import nf4_grouped as ng
        self.log.append(("step", max(float(p.grad.abs().max()) for p in (self.lora_A, self.lora_B)), os.environ.get(T.SWITCH), len(input_ids[0])))
        ng.PREFILL_BM_STATS[64 if os.environ.get(T.SWITCH) else 128] += 4
        x = torch.nn.functional.one_hot(input_ids[0] % 16, 16).to(self.base.dtype)
        x = x @ self.base + ((x.to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T).to(x.dtype)
        if x.requires_grad:
            def count(_):
                self.log.append(("backward",))
                ng.DGRAD_BM_STATS[32] += 2
            x.register_hook(count)
        tilt = self.tilt * self.lora_A.float().sum() * (T.SWITCH in os.environ)
        return types.SimpleNamespace(loss=x.float().pow(2).mean() + tilt - tilt.detach())


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """``stage(dtype)`` runs the whole model stage on ``Toy`` with lane BKA's timer watched, and gives its file and the log."""
    def go(ad, fast=lambda m, dgrad: 1):
        log = []

        def load(*_, **__):
            go.model = Toy(torch.bfloat16 if ad == "fp32" else torch.float32, log)                   # the other dtype than the stage has to end with
            return go.model, None
        stand_ins = {"experts4bit_qlora": {}, "experts4bit_qlora.engines": {}, "experts4bit_qlora.engines.fast": {"enable_fast_train": fast},
                     "experts4bit_qlora.loader": {"load_moe_4bit_streaming": load},
                     "transformers": {"AutoTokenizer": types.SimpleNamespace(from_pretrained=lambda _: Words())}}
        for name, has in stand_ins.items():
            m = types.ModuleType(name)
            m.__dict__.update(has)
            monkeypatch.setitem(sys.modules, name, m)
        now, timed = [0.0], T.K.timed

        def clock():
            now[0] += 1
            return now[0]

        def watched(fn):
            log.append(("in", clock()))
            rec, out = timed(fn)
            log.append(("out", clock()))
            return rec | {"calls": {"padded": 4}}, out
        monkeypatch.setattr(T, "time", types.SimpleNamespace(time=clock))
        monkeypatch.setattr(T.K, "timed", watched)
        data = tmp_path / "data.json"
        data.write_text(json.dumps({"train": [{"instruction": str(i), "input": "", "output": "x" * 40} for i in range(800)]}))
        assert T.main(["model", "--out", str(tmp_path), "--model", "m", "--data", str(data), "--adapters", ad, "--smoke"]) == 0
        return json.loads((tmp_path / f"model-{ad}.json").read_text()), log
    return go


class Words:
    eos_token_id = 15

    def __call__(self, text):
        return {"input_ids": [(len(text) * 7 + ord(c)) % 15 for c in text]}


@pytest.mark.parametrize("ad", T.DTYPES)
def test_what_each_step_starts_from_and_leaves(ad, stage, tmp_path):
    d, log = stage(ad)
    runs = d["checks"] + d["runs"]
    steps, ins, outs = ([e for e in log if e[0] == k] for k in ("step", "in", "out"))
    assert len(steps) == len(runs) + len(d["checks"]) and [e[1] for e in steps] == [0.0] * len(steps)          # every step finds its gradients zeroed
    assert len([e for e in log if e[0] == "backward"]) == len(steps)                                           # and has a backward pass
    assert [e[2] for e in steps[2 * len(d["checks"]):]] == ["64" if p["arm"] == "cap" else None for p in d["runs"]] and T.SWITCH not in os.environ
    counted = [1 + 2 * k for k in range(len(d["checks"]))] + list(range(2 * len(d["checks"]), len(steps)))
    for p, k in zip(runs, counted):                                                                            # the stamp: after the last step, before this one
        assert (outs[k - 1][1] if k else 0) < p["t"] < ins[k][1], k
    assert d["adapter_dtypes"] == [str(T.DTYPE[ad])]
    assert 0 < d["smallest_lora_B"] == min(float(p.detach().abs().max()) for p in (stage.model.lora_B, stage.model.other_lora_B))
    assert all(T.took(p, 1, p["arm"]) for p in runs)


def test_the_cosine_is_between_gradients(stage, monkeypatch):
    for tilt in (0.0, 0.05):
        monkeypatch.setattr(Toy, "tilt", tilt)
        d, _ = stage("fp32")
        assert ["cos" in c for c in d["checks"]] == [False, True, True] * T.CHECKS
        for c in d["checks"]:
            if "cos" in c:
                assert (c["cos"] > 1 - 1e-9) == (c["arm"] == "ship" or not tilt), (tilt, c["arm"], c["cos"])


def test_the_file_says_what_dtypes_the_adapters_really_had(stage):
    def fast(m, dgrad):
        p = m.other_lora_B
        p.data = p.data.to(torch.bfloat16)
        p.grad = torch.zeros_like(p)
        return 1
    assert stage("fp32", fast)[0]["adapter_dtypes"] == ["torch.bfloat16", "torch.float32"]


def test_a_run_that_is_cut_short_leaves_its_rows_under_another_name(stage, tmp_path, monkeypatch):
    d, _ = stage("bf16")
    assert not (tmp_path / "partial-bf16.json").exists() and len(d["runs"]) == 2 * 12 * 5
    (tmp_path / "model-bf16.json").unlink()
    calls, dump = [], T.K.dump

    def cut(out, name, obj):
        calls.append(name)
        if len(calls) == 6:
            raise KeyboardInterrupt
        dump(out, name, obj)
    monkeypatch.setattr(T.K, "dump", cut)
    with pytest.raises(KeyboardInterrupt):
        stage("bf16")
    assert len(json.loads((tmp_path / "partial-bf16.json").read_text())["runs"]) == 5 * 5 and not (tmp_path / "model-bf16.json").exists()


# --------------------------------------------------------------------------------------------- the one-minute check on the card --

def test_the_cache_is_emptied_between_the_repeat_and_the_third_step(tmp_path, monkeypatch):
    import fwd_ab as F
    log, took = [], {"reuse": 160.0, "again": 100.0, "emptied": 130.0, "last": 101.0}
    for name in ("ARMS", "PAIRED", "BLOCKS", "SMOKE"):
        monkeypatch.setattr(F, name, getattr(F, name))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("EMPTIED THE CACHE"))

    def run(a):
        assert (a.tokens, a.smoke, F.BLOCKS, F.ARMS) == (4096, False, 0, ("reuse",))
        paired = []
        for d in range(2):
            for arm in F.PAIRED:
                log.append(arm)
                paired.append({"draw": d, "arm": arm, "ms": took[arm] + d})
        (pathlib.Path(a.out) / "layers-4096.json").write_text(json.dumps({"cells": {ad: {"paired": paired} for ad in T.DTYPES}}))
    monkeypatch.setattr(F, "run", run)
    assert T.main(["cause", "--out", str(tmp_path)]) == 0
    assert log == ["reuse", "again", "EMPTIED THE CACHE", "emptied", "last"] * 2
    got = json.loads((tmp_path / "cause.json").read_text())
    assert got == {"smoke": False, "layers": 8, "tokens": 4096, **{ad: {"new_ms": [60, 60], "emptied_ms": [29, 29]} for ad in T.DTYPES}}


def test_the_one_minute_check_runs_lane_fths_own_step(tmp_path, monkeypatch):
    """Its real layers and its real step at a small size, with that lane's dense stand-in for the frozen kernels."""
    import fwd_ab as F
    import nf4_grouped as ng
    from test_dth import _dense
    for name in ("ARMS", "PAIRED", "BLOCKS", "SMOKE"):
        monkeypatch.setattr(F, name, getattr(F, name))
    for k in ("TRITON_INTERPRET", T.SWITCH, "GNF4_DGRAD_TILE_RULE", "GNF4_PREFILL_TILE_D", "NF4_QLORA_PAD_BYTES_LIMIT"):
        monkeypatch.setenv(k, "1")                                          # ``run`` sets them: put them back after
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    for k in ("HAS_TL_GATHER", "_ALLOW_UNVERIFIED_V5"):
        monkeypatch.setattr(ng, k, getattr(ng, k, False), raising=False)
    caps = []
    monkeypatch.setattr(ng, "gemm_4bit_grouped", lambda z, W, s, sizes, eids, *a, **k: (caps.append(os.environ[T.SWITCH]), _dense(z, W, sizes, eids))[1])
    monkeypatch.setattr(ng, "dgrad_4bit_grouped", lambda g, W, s, sizes, eids, *a, **k: _dense(g, W, sizes, eids, True))
    monkeypatch.setattr(ng, "dgrad_eligible", lambda *a, **k: None)
    assert T.main(["cause", "--out", str(tmp_path), "--smoke"]) == 0
    got = json.loads((tmp_path / "cause.json").read_text())
    assert got["smoke"] is True and all(len(got[ad][k]) == 1 for ad in T.DTYPES for k in ("new_ms", "emptied_ms"))
    assert set(caps) == {"128"} and len(caps) == 2 * 5 * F.FORWARD_CALLS       # two dtypes, one step that compiles and four that count
