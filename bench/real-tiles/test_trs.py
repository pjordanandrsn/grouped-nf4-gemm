"""trs_box.py on a CPU: the verdict rule on made-up files, whole and damaged, the order of the runs, the clock's stamps, and the gate's three ends
(PREREG-trs.md). The model stage itself runs in trs_rehearse.py."""
import json
import os
import pathlib
import sys

import pytest
import trs_box as T

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "fwd-tiles"))

GB, NAN = 10 ** 9, float("nan")
MS = {4096: {"ship": 3000.0, "cap": 2925.0}, 2048: {"ship": 1500.0, "cap": 1480.0}}
FWD = {"ship": {"128": 190, "64": 2}, "cap": {"64": 190, "32": 2}}
EARLY = {"pass": range(2)}                                                  # each arm's first pass over a group


def _calls(arm):
    return {"forward": dict(FWD[arm]), "backward": {"32": 96}, "delta": {"padded_bucketed": 184, "loop": 8, "adm_byte_refused": 8}}


def _model(ad):
    """One dtype's file as the model stage writes it: a new row costs 100 ms more in both arms."""
    runs, t = [], 1000.0
    for n in T.LENGTHS:
        for g, i, arm, mine, kinds in T.schedule(ad, n):
            for when in kinds:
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
    return "".join({"HELD": "H", "FALSIFIED": "f", "UNTESTED": "-"}[v["bars"][k]] for k in ("C4", "C2", "X", "M"))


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
    assert _short(v) == "HHHH" and v["why"] == [] and v["kernel_ratio"] == 0.85 and v["dtypes"]["fp32"]["loop"] == {"body": "x"}
    again, new = (v["dtypes"]["bf16"]["bars"]["C4"][k] for k in ("again", "new"))
    assert again["middle"] == pytest.approx(2925 / 3000) and new["middle"] == pytest.approx(3025 / 3100) and again["halves"] == pytest.approx([again["middle"]] * 2)
    said = v["dtypes"]["fp32"]["reported"]["4096"]
    assert said["new_row"]["cap"] == {"ms": 100.0, "sd_run_to_run": 0.0, "sd_row_to_row": 0.0, "by_place": [100.0] * 6} and said["loop_share"] == 8 / 192
    assert said["with_optimizer"]["1 step in 4"] == (4 * 3025 + 40) / (4 * 3100 + 40)


def _times(arm, tokens, ratio):
    """``arm``'s runs at one length at exactly ``ratio`` of ``ship``'s, the cost of a new row included."""
    def change(d):
        for p in d["runs"]:
            if p["arm"] == arm and p["tokens"] == tokens:
                p["ms"] = (MS[tokens]["ship"] + 100.0 * (p["time"] == "new")) * ratio
    return change


@pytest.mark.parametrize("change,want", [(_times("cap", 4096, 0.98499), "HHHH"), (_times("cap", 4096, 0.98501), "fHHH"), (_times("cap", 2048, 0.99999), "HHHH"), (_times("cap", 2048, 1.00001), "HfHH")])
@pytest.mark.parametrize("dtype", T.DTYPES)
def test_each_bar_at_its_edge_and_past_it(change, want, dtype, tmp_path):
    """One dtype past a bar fails it."""
    assert _short(_reduce(tmp_path, _changed(change, dtypes=(dtype,)))) == want


def test_exactly_on_a_bar_holds():
    at = lambda v: {"middle": v, "halves": [v, v], "self_pair": {"ship": T.SELF_HI}}                 # noqa: E731
    for _, limit in T.BARS.values():
        assert T.bar({ad: {w: at(limit) for w in T.TIMES} for ad in T.DTYPES}, limit) == "HELD"
        assert T.bar({ad: {w: at(limit + 1e-9) for w in T.TIMES} for ad in T.DTYPES}, limit) == "FALSIFIED"


def test_the_registered_mean_cuts_a_fifth_of_the_rows_rounded_down_from_each_side():
    for rows, k in ((36, 7), (18, 3), (12, 2), (6, 1)):
        x = [float(i * i) for i in range(rows)]
        assert T.middle(x[::-1]) == pytest.approx(sum(x[k:rows - k]) / (rows - 2 * k))
        assert T.middle([1e9] * k + [2.0] * (rows - 2 * k) + [-1e9] * k) == 2.0 and T.middle([1e9] * (k + 1) + [2.0] * (rows - k - 1)) > 2.0


def test_a_row_is_the_mean_of_its_runs(tmp_path):
    """Each arm's mean of a row's five new runs, one over the other. A median would not see one run of the five."""
    v = _reduce(tmp_path, _changed(_set("ms", lambda x: x + 50, arm="cap", tokens=4096, time="new", **EARLY)))
    assert v["dtypes"]["fp32"]["bars"]["C4"]["new"]["middle"] == pytest.approx((3025 + 50 / 5) / 3100)


def test_a_new_rows_cost_counts_and_a_split_is_untested(tmp_path):
    """The repeats say 0.975. If ``cap`` pays 50 ms more for a new row, its new runs say 0.992: no answer, and no licence."""
    assert _short(_reduce(tmp_path, _changed(_set("ms", lambda x: x + 50, arm="cap", tokens=4096, time="new")))) == "-HHH"
    assert _short(_reduce(tmp_path, _changed(_set("ms", lambda x: x + 50, arm="cap", tokens=4096, time="again")))) == "-HHH"


@pytest.mark.parametrize("change", [
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(18)),                                      # the first half of the rows only
    _set("ms", lambda x: x * 1.02, arm="cap", tokens=4096, row=range(18, 36)),
    _set("ms", lambda x: x * 1.006, arm="ship", tokens=4096, time="again", **EARLY),                           # ship is slower in its first repeats
    _set("ms", lambda x: x * 0.994, arm="ship", tokens=4096, time="again", **EARLY)])
def test_a_reading_that_does_not_repeat_is_untested(change, tmp_path):
    assert _short(_reduce(tmp_path, _changed(change))) == "-HHH"


def test_only_ships_repeats_have_to_repeat(tmp_path):
    """A new row's cost may differ from one pass to the next: the halves judge that."""
    drift = lambda arm, when: _set("ms", lambda x: x * 1.008, arm=arm, tokens=4096, time=when, **EARLY)          # noqa: E731
    assert _short(_reduce(tmp_path, _changed(drift("ship", "new"), drift("cap", "new"), drift("cap", "again")))) == "HHHH"


def test_a_stalled_row_moves_nothing_that_counts(tmp_path):
    v = _reduce(tmp_path, _changed(_set("ms", 60_000.0, arm="cap", tokens=4096, row=(5, 30), time="new", **EARLY)))
    assert _short(v) == "HHHH" and v["dtypes"]["fp32"]["bars"]["C4"]["new"]["middle"] == pytest.approx(3025 / 3100)


@pytest.mark.parametrize("change,want", [
    (_set("loss", 2.5, arm="cap", tokens=4096, row=3), "f"), (_set("loss", 2.5, arm="cap", tokens=2048, row=3, time="new", **EARLY), "f"),
    (_check("loss", 9.0, arm="cap", row=1), "f"), (_check("cos", 0.9989, arm="cap", row=1), "f"), (_check("cos", T.COS_BAR, arm="cap"), "H"),
    (_set("loss", 2.5, arm="ship", tokens=4096, row=3, time="new", **EARLY), "-"),                             # ship does not repeat itself
    (_check("cos", 0.9989, arm="ship", row=0, cos=0.99995), "-"), (_check("cos", NAN, arm="cap"), "-"), (lambda d: d["checks"].pop(), "-"),
    (lambda d: d["checks"].pop(1), "-"), (lambda d: d.pop("checks"), "-")])
def test_the_same_answer(change, want, tmp_path):
    assert _short(_reduce(tmp_path, _changed(change)))[:3] == "HH" + want


def test_the_peak(tmp_path):
    for more, want in ((T.PEAK_BAR, "HHHH"), (T.PEAK_BAR + 1, "HHHf")):
        assert _short(_reduce(tmp_path, _changed(_set("peak", 20 * GB + more, arm="cap", tokens=2048, row=7, time="new", **EARLY)))) == want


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
    ("a delta call missing", _set("delta", {"padded_bucketed": 191}, arm="cap", tokens=4096, row=2)), ("no peaks", _drop("peak")), ("no arms", _drop("arm")),
    ("runs is no list", lambda d: d.update(runs=3))])
def test_a_damaged_run_reads_nothing_of_its_length(name, change, tmp_path):
    v = _reduce(tmp_path, _changed(change))
    assert v["bars"]["C4"] == v["bars"]["X"] == v["bars"]["M"] == "UNTESTED" and v["why"]
    assert v["bars"]["C2"] == ("UNTESTED" if name in ("no peaks", "no arms", "runs is no list") else "HELD")


@pytest.mark.parametrize("d", [None, "", "{", "[]", "null", "{}", json.dumps(_model("bf16")), json.dumps(_model("fp32") | {"smoke": True}),
                               json.dumps(_model("fp32") | {"layers": 2}), json.dumps(_model("fp32") | {"arms": {"ship": {}}})])
def test_a_damaged_file_reads_nothing(d, tmp_path):
    v = _reduce(tmp_path, _files() | {"fp32": d})
    assert set(v["bars"].values()) == {"UNTESTED"} and v["why"]


@pytest.mark.parametrize("clock", [None, "{", "{}", CLOCK | {"fp32/ship": {"verdict": "REFUSE"}}, CLOCK | {"bf16/cap": {"verdict": "UNREAD"}}])
def test_no_time_is_read_without_the_clock(clock, tmp_path):
    assert _short(_reduce(tmp_path, _files(), clock)) == "--HH"


@pytest.mark.parametrize("ad,n", list(T.PLAN))
def test_both_arms_meet_every_row_the_same_way_and_take_every_place_equally_often(ad, n):
    plan, (groups, times) = list(T.schedule(ad, n)), T.PLAN[ad, n]
    assert len(plan) == 2 * groups * times and sorted({r for *_, mine, _ in plan for r in mine}) == list(range(T.rows_of(ad, n)))
    for arm in T.ARMS:
        runs = [(r, when) for _, _, a, mine, kinds in plan if a == arm for when in kinds for r in mine]
        assert {r: (runs.count((r, "new")), runs.count((r, "again"))) for r in range(T.rows_of(ad, n))} == dict.fromkeys(range(T.rows_of(ad, n)), (times, 2))
        assert [sum(a == arm and i == place for _, i, a, _, _ in plan) for place in range(2 * times)] == [groups / 2] * (2 * times)
    for g in range(groups):
        arms = [a for g_, _, a, _, _ in plan if g_ == g]
        assert all(set(arms[k:k + 2]) == set(T.ARMS) for k in range(0, len(arms), 2)) and all(arms[k] == arms[k + 1] for k in range(1, len(arms) - 1, 2))


def test_the_registered_numbers_of_rows_and_runs():
    assert {k: (T.rows_of(*k), v[1]) for k, v in T.PLAN.items()} == {("bf16", 4096): (12, 2), ("fp32", 4096): (36, 5), ("bf16", 2048): (12, 2), ("fp32", 2048): (12, 2)}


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
    assert {k: tuple(v.shape) for k, v in rows.items()} == {"check": (2, 4096), "first": (1, 4096), 4096: (36, 4096), 2048: (12, 2048)}
    seen = torch.cat([v.reshape(-1) for v in rows.values()])
    assert len(seen.unique()) == len(seen) == T.needed(width) == 184_320


def test_the_stamps_are_what_the_clock_rule_reads(tmp_path):
    """One stamp before each of an arm's runs and one after the last, in order: the other arm's runs are gaps between them."""
    d = _model("fp32")
    for arm in T.ARMS:
        s = T.stamps(d["runs"], arm)
        edges = s["arm_hook"]["record"]["edges"]
        assert len(edges) == len(s["step_ms"]) + 1 == 36 * 7 + 12 * 4 + 1 and [e["i"] for e in edges] == list(range(len(edges)))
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
