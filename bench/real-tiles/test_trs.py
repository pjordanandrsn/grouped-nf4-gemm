"""trs_box.py on a CPU: the verdict rule on made-up files, whole and damaged, the order of the runs, the clock's stamps, and the gates' three ends
(PREREG-trs.md). The model stage itself runs in trs_rehearse.py."""
import json
import os
import pathlib
import sys

import pytest
import trs_box as T

sys.path += [str(pathlib.Path(__file__).resolve().parents[1] / lane) for lane in ("fwd-tiles", "dgrad-tiles")]

GB, NAN = 10 ** 9, float("nan")
MS = {4096: {"ship": 3000.0, "cap": 2925.0, "both": 2880.0}, 2048: {"ship": 1500.0, "cap": 1480.0, "both": 1470.0}}
FWD, BWD = {"ship": {"128": 190, "64": 2}, "cap": {"64": 190, "32": 2}, "both": {"64": 190, "32": 2}}, {"ship": {"32": 96}, "cap": {"32": 96}, "both": {"64": 90, "32": 6}}


def _calls(arm):
    return {"forward": dict(FWD[arm]), "backward": dict(BWD[arm]), "delta": {"padded_bucketed": 184, "loop": 8, "adm_byte_refused": 8}}


def _model(ad):
    """One dtype's file as the model stage writes it: a new row costs 100 ms more in every arm."""
    runs, t = [], 1000.0
    for n in T.ROWS:
        for g, i, arm, mine in T.schedule(n):
            for when in T.TIMES:
                for r in mine:
                    ms = MS[n][arm] + 100.0 * (when == "new")
                    runs.append({"arm": arm, "t": t, "ms": ms, "peak": 20 * GB, "loss": 2.0 + r / 100, **_calls(arm), "tokens": n, "group": g, "pass": i,
                                 "row": r, "time": when})
                    t += ms / 1e3
    checks = [{"arm": arm, "ms": 1.0, "peak": GB, "loss": 1.5 + i, "t": 1.0, "row": i, **_calls(arm), **({"cos": 0.99995} if k else {})}
              for i in range(T.CHECKS) for k, arm in enumerate(T.CHECK_ARMS)]
    return {"smoke": False, "adapters": ad, "layers": T.LAYERS, "arms": T.ARMS, "loop": {"body": "x"}, "checks": checks, "runs": runs, "optimizer_ms": [40.0] * 5}


def _files():
    return {ad: _model(ad) for ad in T.DTYPES}


CLOCK = {f"{ad}/{arm}": {"verdict": "PASS"} for ad in T.DTYPES for arm in T.ARMS}


def _gate(a=1.0, b=0.85):
    return {"lengths": {"4096": [{"projection": p, "height": h, "ms": ms} for p in ("gate_up", "down") for h, ms in ((128, a), (64, b))]}}


def _reduce(tmp_path, files, clock=CLOCK):
    (tmp_path / "gate-forward").mkdir(exist_ok=True)
    (tmp_path / "gate-forward/gate.json").write_text(json.dumps(_gate()))
    for name, d in [("clock", clock)] + [(f"model-{ad}", d) for ad, d in files.items()]:
        if d is not None:
            (tmp_path / f"{name}.json").write_text(d if isinstance(d, str) else json.dumps(d))
    rc = T.main(["reduce", "--out", str(tmp_path)])
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert rc == (41 if "UNTESTED" in v["bars"].values() else 0) and v["outcome"] == "READ"
    return v


def _short(v):
    """C4 C2 B4, X and M of ``cap``, X and M of ``both``; then what is licensed."""
    return "".join({"HELD": "H", "FALSIFIED": "f", "UNTESTED": "-"}[v["bars"][k]] for k in ("C4", "C2", "B4", "X_cap", "M_cap", "X_both", "M_both")), \
        "".join(k[0] for k, ok in v["licences"].items() if ok)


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


def test_whole_files_hold(tmp_path):
    v = _reduce(tmp_path, _files())
    assert _short(v) == ("HHHHHHH", "cr") and v["why"] == [] and v["kernel_ratio"] == 0.85 and v["dtypes"]["fp32"]["loop"] == {"body": "x"}
    again, new = (v["dtypes"]["bf16"]["bars"]["C4"][k] for k in ("again", "new"))
    assert again["median"] == 2925 / 3000 and new["median"] == 3025 / 3100 and again["halves"] == [again["median"]] * 2
    said = v["dtypes"]["bf16"]["reported"]["4096"]
    assert said["new_row_ms"] == {arm: 100.0 for arm in T.ARMS} and said["loop_share"] == 8 / 192
    assert said["with_optimizer"]["1 step in 4"]["cap"] == (4 * 3025 + 40) / (4 * 3100 + 40)


def _times(arm, tokens, ratio, over="ship"):
    """``arm``'s runs at one length at exactly ``ratio`` of ``over``'s, the price of a new row included."""
    def change(d):
        for p in d["runs"]:
            if p["arm"] == arm and p["tokens"] == tokens:
                p["ms"] = (MS[tokens][over] + 100.0 * (p["time"] == "new")) * ratio
    return change


@pytest.mark.parametrize("change,want", [
    (_times("cap", 4096, 0.985), ("HHHHHHH", "cr")), (_times("cap", 4096, 0.9851), ("fHHHHHH", "")),
    (_times("cap", 2048, 1.0), ("HHHHHHH", "cr")), (_times("cap", 2048, 1.0001), ("HfHHHHH", "")),
    (_times("both", 4096, 0.99, "cap"), ("HHHHHHH", "cr")), (_times("both", 4096, 0.9901, "cap"), ("HHfHHHH", "c"))])
@pytest.mark.parametrize("dtype", T.DTYPES)
def test_each_bar_at_its_edge_and_past_it(change, want, dtype, tmp_path):
    """One dtype past a bar fails it. B4 has no part in the cap's licence, and there is no rule without the cap."""
    files = _changed(change, dtypes=(dtype,))
    if want[0][0] == "f":                                                   # ``cap`` moved, so B4 is read against another number
        for p in files[dtype]["runs"]:
            if p["arm"] == "both" and p["tokens"] == 4096:
                p["ms"] *= 0.98
    assert _short(_reduce(tmp_path, files)) == want


def test_a_new_rows_price_counts_and_a_split_is_untested(tmp_path):
    """The repeats say 0.975. If the arm pays 50 ms more for a new row, its new runs say 0.992: no answer, and no licence."""
    v = _reduce(tmp_path, _changed(_set("ms", lambda x: x + 50, arm="cap", tokens=4096, time="new")))
    assert _short(v)[0][0] == "-" and _short(v)[1] == ""


@pytest.mark.parametrize("change", [
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(12)),                                      # the first half of the rows only
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(12, 24)),
    _set("ms", lambda x: x * 1.006, arm="ship", tokens=4096, time="again", **{"pass": range(3)})])              # ship is slower on the way there
def test_a_reading_that_does_not_repeat_is_untested(change, tmp_path):
    bars, licence = _short(_reduce(tmp_path, _changed(change)))
    assert bars[0] == "-" and bars[1] == "H" and "c" not in licence


def test_only_the_repeats_of_the_arm_read_against_have_to_repeat(tmp_path):
    """A new row's price may differ from one pass to the next: the halves judge that. ``ship`` in C4 and C2, ``cap`` in B4."""
    drift = lambda arm, when, by: _set("ms", lambda x: x * by, arm=arm, tokens=4096, time=when, **{"pass": range(3)})      # noqa: E731
    assert _short(_reduce(tmp_path, _changed(drift("ship", "new", 1.008), drift("cap", "new", 1.008), drift("both", "again", 1.006)))) == ("HHHHHHH", "cr")
    assert _short(_reduce(tmp_path, _changed(drift("cap", "again", 1.006)))) == ("HH-HHHH", "c")


def test_one_stalled_run_moves_nothing(tmp_path):
    assert _short(_reduce(tmp_path, _changed(_set("ms", 60_000.0, arm="cap", tokens=4096, row=5, time="new", **{"pass": range(3)})))) == ("HHHHHHH", "cr")


def test_the_caps_answer_does_not_read_both(tmp_path):
    """C4 is decided without B4: every fault of ``both`` leaves the cap's bars and licence alone."""
    for change in (_set("ms", NAN, arm="both"), _set("backward", {"32": 96}, arm="both"), _set("loss", 9.0, arm="both"), _set("peak", 30 * GB, arm="both"),
                   _check("cos", 0.5, arm="both")):
        bars, licence = _short(_reduce(tmp_path, _changed(change, dtypes=T.DTYPES)))
        assert (bars[:2], bars[3:5], licence) == ("HH", "HH", "c") and bars[2] + bars[5:] != "HHH"
    clock = CLOCK | {f"{ad}/both": {"verdict": "REFUSE"} for ad in T.DTYPES}
    assert _short(_reduce(tmp_path, _files(), clock)) == ("HH-HHHH", "c")


@pytest.mark.parametrize("change,want", [
    (_set("loss", 2.5, arm="cap", tokens=4096, row=3), "f"), (_set("loss", 2.5, arm="cap", tokens=2048, row=3, time="new", **{"pass": range(3)}), "f"),
    (_check("loss", 9.0, arm="cap", row=1), "f"), (_check("cos", 0.9989, arm="cap", row=1), "f"), (_check("cos", T.COS_BAR, arm="cap"), "H"),
    (_set("loss", 2.5, arm="ship", tokens=4096, row=3, time="new", **{"pass": range(3)}), "-"),                       # ship does not repeat itself
    (_check("cos", 0.9989, arm="ship", row=0, cos=0.99995), "-"), (_check("cos", NAN, arm="cap"), "-"), (lambda d: d["checks"].pop(), "H"),
    (lambda d: d["checks"].pop(2), "-")])
def test_the_same_answer(change, want, tmp_path):
    bars, licence = _short(_reduce(tmp_path, _changed(change)))
    assert bars[3] == want and ("c" in licence) == (want == "H")


def test_the_peak(tmp_path):
    for more, want in ((T.PEAK_BAR, "H"), (T.PEAK_BAR + 1, "f")):
        bars, licence = _short(_reduce(tmp_path, _changed(_set("peak", 20 * GB + more, arm="cap", tokens=2048, row=7, time="new", **{"pass": range(3)}))))
        assert bars[4] == want and ("c" in licence) == (want == "H")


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
    ("cap with the rule", _set("backward", {"64": 96}, arm="cap", tokens=4096, row=2)), ("ship with the rule", _set("backward", {"64": 90, "32": 6}, arm="ship", tokens=4096, row=2)),
    ("a forward call missing", _set("forward", {"128": 191}, arm="ship", tokens=4096, row=2)), ("a backward call missing", _set("backward", {"32": 95}, arm="cap", tokens=4096, row=2)),
    ("a delta call missing", _set("delta", {"padded_bucketed": 191}, arm="cap", tokens=4096, row=2)), ("no peaks", _drop("peak")), ("no arms", _drop("arm")),
    ("runs is no list", lambda d: d.update(runs=3))])
def test_a_damaged_run_reads_nothing_of_its_length(name, change, tmp_path):
    v = _reduce(tmp_path, _changed(change))
    assert v["bars"]["C4"] == v["bars"]["X_cap"] == v["bars"]["M_cap"] == "UNTESTED" and v["why"] and v["licences"] == {"cap": False, "rule": False}


@pytest.mark.parametrize("d", [None, "", "{", "[]", "null", "{}", json.dumps(_model("bf16")), json.dumps(_model("fp32") | {"smoke": True}),
                               json.dumps(_model("fp32") | {"layers": 2}), json.dumps(_model("fp32") | {"arms": {"ship": {}}})])
def test_a_damaged_file_reads_nothing(d, tmp_path):
    v = _reduce(tmp_path, _files() | {"fp32": d})
    assert set(v["bars"].values()) == {"UNTESTED"} and v["why"] and v["licences"] == {"cap": False, "rule": False}


@pytest.mark.parametrize("clock", [None, "{", "{}", CLOCK | {"fp32/ship": {"verdict": "REFUSE"}}, CLOCK | {"bf16/cap": {"verdict": "UNREAD"}}])
def test_no_time_is_read_without_the_clock(clock, tmp_path):
    bars, licence = _short(_reduce(tmp_path, _files(), clock))
    assert bars[:2] == "--" and bars[3:] == "HHHH" and licence == ""


def test_every_arm_takes_every_place_and_meets_every_row_the_same_way():
    for n, per in T.ROWS.items():
        plan = list(T.schedule(n))
        assert len(plan) == 36 and sorted({r for *_, mine in plan for r in mine}) == list(range(6 * per))
        for g in range(6):
            arms = [arm for g_, _, arm, _ in plan if g_ == g]
            assert arms == arms[::-1] and set(arms[:3]) == set(T.ARMS) and {tuple(mine) for g_, *_, mine in plan if g_ == g} == {tuple(range(g * per, g * per + per))}
        place = {(arm, i): sum(a == arm and i_ == i for _, i_, a, _ in plan) for arm in T.ARMS for i in range(6)}
        assert set(place.values()) == {2}


def test_the_receipt_names_the_loop_that_ran(monkeypatch):
    """The per-expert loop's body changes with grouped-nf4-gemm#623. Whichever this tree holds, the receipt says so."""
    import nf4_qlora
    new, got = hasattr(nf4_qlora, "_LoopDelta"), T.loop_body()
    assert ("#623" in got["body"] and "before" not in got["body"]) == new and len(got["sha256"]) == 64
    monkeypatch.setattr(nf4_qlora, "_LoopDelta", object, raising=False)
    assert T.loop_body()["body"] == "one autograd node a call (#623)"


def test_no_text_is_used_twice():
    torch = pytest.importorskip("torch")
    width = lambda n: n                                                                              # noqa: E731
    rows = T.cut(torch.arange(T.needed(width)), width)
    assert {k: tuple(v.shape) for k, v in rows.items()} == {"check": (2, 4096), "first": (1, 4096), 4096: (24, 4096), 2048: (12, 2048)}
    seen = torch.cat([v.reshape(-1) for v in rows.values()])
    assert len(seen.unique()) == len(seen) == T.needed(width) == 135_168


def test_the_stamps_are_what_the_clock_rule_reads(tmp_path):
    """One stamp before each of an arm's runs and one after the last, in order: the other arms' runs are gaps between them."""
    d = _model("bf16")
    for arm in T.ARMS:
        s = T.stamps(d["runs"], arm)
        edges = s["arm_hook"]["record"]["edges"]
        assert len(edges) == len(s["step_ms"]) + 1 == 6 * 2 * 2 * (4 + 2) + 1 and [e["i"] for e in edges] == list(range(len(edges)))
        assert all(a["t"] + ms / 1e3 <= b["t"] + 1e-6 for a, b, ms in zip(edges, edges[1:], s["step_ms"]))
    assert T.stamps([], "ship")["arm_hook"]["record"]["edges"] == []
    rule = os.environ.get("TRS_CARD_CLOCK")                                 # experts4bit-qlora's file, when a rehearsal gives it
    if not rule:
        return
    for ad in T.DTYPES:
        (tmp_path / f"model-{ad}.json").write_text(json.dumps(_model(ad)))
        end = int(d["runs"][-1]["t"]) + 5
        slow = {r for p in d["runs"] if p["arm"] == "cap" for r in range(int(p["t"]), int(p["t"] + p["ms"] / 1e3) + 1)} if ad == "fp32" else ()
        (tmp_path / f"gpuclk-{ad}.txt").write_text("".join(f"{s} {2100 if s in slow else 2850}, 14001, 60, 0x4 | |\n" for s in range(990, end)))
    assert T.main(["clock", "--out", str(tmp_path), "--rule", rule]) == 0
    got = {k: v["verdict"] for k, v in json.loads((tmp_path / "clock.json").read_text()).items()}
    assert got == {k: "REFUSE" if k == "fp32/cap" else "PASS" for k in CLOCK}


def _whole_gates(tmp_path, ms64=0.85, forward=True, backward=True, **more):
    import fwd_ab as F
    import tiles_ab as D
    for side in ("forward", "backward"):
        (tmp_path / f"gate-{side}").mkdir(exist_ok=True)
    f = {"smoke": False, "whole": True, "lengths": {n: [{"projection": p, "height": h, "equal": forward or h != 64, "tiles": 9, "ms": ms64 if h == 64 else 1.0}
                                                        for p in ("gate_up", "down") for h in F.HEIGHTS] for n in F.LENGTHS + F.LOOKED}}
    b = {"smoke": False, "lengths": {n: {"finite": True, "configs": [{"config": list(c), "equal": backward or c != D.GATED[0], "ms": 1.0} for c in D.GATED]} for n in D.LENGTHS}}
    (tmp_path / "gate-forward/gate.json").write_text(json.dumps(f | more))
    (tmp_path / "gate-backward/gate.json").write_text(json.dumps(b | more))


@pytest.mark.parametrize("gates,outcome", [
    ({}, "READ"), ({"ms64": 0.92}, "READ"), ({"ms64": 0.921}, "STOPPED_EARLY"), ({"forward": False}, "BITS_CHANGED"),
    ({"backward": False}, "BITS_CHANGED"), ({"backward": False, "ms64": 0.99}, "BITS_CHANGED")])
def test_the_gates_three_ends(gates, outcome, tmp_path):
    _whole_gates(tmp_path, **gates)
    assert T.main(["gates", "--out", str(tmp_path)]) == (0 if outcome == "READ" else 40)
    f = tmp_path / "verdict.json"
    assert f.exists() == (outcome != "READ")
    if f.exists():
        v = json.loads(f.read_text())
        assert v["outcome"] == outcome and v["bars"] == {} and v["licences"] == {"cap": False, "rule": False}


def test_a_gate_that_is_not_whole_is_refused(tmp_path):
    for bad in ({"smoke": True}, {"ms64": NAN}, {"ms64": 0.0}):
        _whole_gates(tmp_path, **bad)
        with pytest.raises(SystemExit):
            T.main(["gates", "--out", str(tmp_path)])
    for side in ("forward", "backward"):
        _whole_gates(tmp_path)
        (tmp_path / f"gate-{side}/gate.json").unlink()
        with pytest.raises(SystemExit):
            T.main(["gates", "--out", str(tmp_path)])
    assert not (tmp_path / "verdict.json").exists()
