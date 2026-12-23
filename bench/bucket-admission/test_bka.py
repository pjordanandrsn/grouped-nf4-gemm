"""bka_box.py on a CPU: the replay stage at a small size, and the verdict rule on made-up cells (PREREG-bka.md)."""
import json
import pathlib
import shutil

import bka_box as B
import pytest


GB, NAN = 10 ** 9, float("nan")


def _pres(ms_on=96.0, ms_off=100.0):
    """One whole cell as the model stage writes it: 200 delta calls a presentation, 2 refused, both admitted when the flag is on."""
    out = []
    for rnd in range(B.ROUNDS):
        for i in range(B.ROWS):
            for pos, arm in enumerate(B.ORDERS[(rnd + i) % 2]):
                calls = ({"loop": 2, "padded_bucketed": 198, "adm_byte_refused": 2} if arm == "off" else
                         {"padded_bucketed": 200, "adm_byte_refused": 2, "adm_admitted": 2})
                p = {"row": i, "round": rnd, "pos": pos, "arm": arm, "ms": ms_on if arm == "on" else ms_off, "loss": 1.5, "peak": 20 * GB,
                     "calls": calls}
                if rnd == 0 and i < B.COS_ROWS and pos:
                    p["cos"] = 0.9999
                out.append(p)
    return out


def _verdict(change=None, cell=("bf16", "packed")):
    """The verdict on four whole cells, one of them changed by ``change(presentations)``, which may return a new list."""
    pres = {(ad, s): _pres() for ad in ("bf16", "fp32") for s in B.SHAPES}
    if change:
        pres[cell] = change(pres[cell]) or pres[cell]
    return B.verdict({k: B.read_cell(json.loads(json.dumps(v))) for k, v in pres.items()})


def _all(v, want):
    assert v == {"T": want, "M": want, "G": want, "default_on_licensed": want == "HELD"}


def test_four_whole_cells_hold():
    _all(_verdict(), "HELD")


def _set(key, value, **where):
    def change(pres):
        hit = [p for p in pres if all(p[k] == v for k, v in where.items())]
        assert hit
        for p in hit:
            p[key] = value
    return change


def _calls(arm, row=None, **new):
    def change(pres):
        for p in pres:
            if p["arm"] == arm and row in (None, p["row"]):
                p["calls"] = {k: v for k, v in (p["calls"] | new).items() if v}
    return change


@pytest.mark.parametrize("cell", [(ad, s) for ad in ("bf16", "fp32") for s in B.SHAPES])
@pytest.mark.parametrize("name,change", [
    ("round 2 missing", lambda ps: [p for p in ps if p["round"] == 0]),
    ("one on presentation missing", lambda ps: [p for p in ps if (p["row"], p["round"], p["pos"]) != (3, 1, 1)]),
    ("one presentation twice, another missing", lambda ps: ps[:-1] + [ps[0]]),
    ("arms swapped in one row", lambda ps: [p | {"arm": {"on": "off", "off": "on"}[p["arm"]]} if p["row"] == 5 else p for p in ps]),
    ("all losses NaN", _set("loss", NAN)),
    ("one loss NaN", _set("loss", NAN, row=2, round=1, pos=0)),
    ("one time NaN", _set("ms", NAN, row=2, round=1, pos=0)),
    ("one time infinite", _set("ms", float("inf"), row=2, round=1, pos=0)),
    ("one peak NaN", _set("peak", NAN, row=2, round=1, pos=0)),
    ("every peak 0", _set("peak", 0)),
    ("one peak 0", _set("peak", 0, row=2, round=1, pos=0)),
    ("off loops are not the refusals", _calls("off", loop=1, padded_bucketed=199)),
    ("an off presentation admitted", _calls("off", row=1, adm_admitted=1)),
    ("on loops are not refused less admitted", _calls("on", loop=1, padded_bucketed=199)),
    ("the arms made different numbers of calls", _calls("on", padded_bucketed=190)),
    ("no call refused or admitted", lambda ps: [p | {"calls": {"padded_bucketed": 200}} for p in ps]),
])
def test_a_cell_that_is_not_whole_reads_nothing(name, change, cell):
    _all(_verdict(change, cell), "UNTESTED")


@pytest.mark.parametrize("name,change", [
    ("a NaN cosine after a finite one", _set("cos", NAN, row=1, round=0, pos=3)),
    ("one cosine missing", lambda ps: [{k: v for k, v in p.items() if k != "cos" or p["row"]} if p["pos"] == 2 else p for p in ps]),
    ("one cosine row only", lambda ps: [{k: v for k, v in p.items() if k != "cos" or p["row"]} for p in ps]),
    ("a cosine row that admitted nothing", _calls("on", row=1, loop=2, padded_bucketed=198, adm_admitted=0)),
])
@pytest.mark.parametrize("cell", [("bf16", "short"), ("fp32", "packed")])
def test_cosines_that_say_nothing_leave_the_gradient_bar_untested(name, change, cell):
    v = _verdict(change, cell)
    assert (v["T"], v["M"], v["G"], v["default_on_licensed"]) == ("HELD", "HELD", "UNTESTED", False)


@pytest.mark.parametrize("change,want", [
    (_set("ms", 98.5, arm="on"), "THG"), (_set("ms", 98.6, arm="on"), "tHG"),
    (_set("peak", 20 * GB + B.PEAK_BAR, arm="on"), "THG"),
    (_set("peak", 20 * GB + B.PEAK_BAR + 1, arm="on", row=6, round=1), "ThG"),            # one presentation of one row
    (_set("cos", 0.999, row=1, pos=1, round=0), "THG"), (_set("cos", 0.998, row=1, pos=1, round=0), "THg"),
])
def test_the_bars(change, want):
    """T, H (memory) and G in capitals HELD, in lower case FALSIFIED."""
    v = _verdict(change)
    assert [v[k] for k in "TMG"] == ["HELD" if c.isupper() else "FALSIFIED" for c in want]
    assert v["default_on_licensed"] == want.isupper()


def test_a_rise_hidden_under_another_rows_peak_is_seen():
    """The rows' own peaks differ: +900 MiB on seven rows stays under the eighth's."""
    def change(ps):
        for p in ps:
            p["peak"] = 20 * GB if p["row"] == 7 else 18 * GB + (900 * 2 ** 20 if p["arm"] == "on" else 0)
    assert _verdict(change)["M"] == "FALSIFIED"


def test_drift_or_too_few_admitted_calls_leave_time_untested():
    def drift(ps):
        for p in ps:
            p["ms"] *= 1.02 if p["pos"] < 2 else 1.0
    assert _verdict(drift)["T"] == "UNTESTED"

    def few(ps):                                                            # 4 admitted calls in the cell, all in row 0
        for p in ps:
            if p["row"]:
                p["calls"] = {"padded_bucketed": 200}
            elif p["arm"] == "on":
                p["calls"] = {"loop": 1, "padded_bucketed": 199, "adm_byte_refused": 2, "adm_admitted": 1}
    v = _verdict(few)
    assert (v["T"], v["M"], v["default_on_licensed"]) == ("UNTESTED", "HELD", False)


def test_a_missing_cell_or_file_reads_nothing(tmp_path):
    cells = {(ad, s): B.read_cell(_pres()) for ad in ("bf16", "fp32") for s in B.SHAPES}
    del cells["bf16", "short"]
    _all(B.verdict(cells), "UNTESTED")
    whole = {"smoke": False, "presentations": [p | {"shape": s} for s in B.SHAPES for p in _pres()]}

    def read():
        assert B.main(["reduce", "--out", str(tmp_path)]) == 0
        v = json.loads((tmp_path / "verdict.json").read_text())
        return {k: v[k] for k in ("T", "M", "G", "default_on_licensed")}
    (tmp_path / "model-bf16.json").write_text(json.dumps(whole))
    _all(read(), "UNTESTED")                                                # no fp32 file
    (tmp_path / "model-fp32.json").write_text(json.dumps(whole | {"smoke": True}))
    _all(read(), "UNTESTED")
    (tmp_path / "model-fp32.json").write_text(json.dumps(whole))
    _all(read(), "HELD")


def test_the_committed_receipts_read_as_the_results_file_says(tmp_path):
    got = pathlib.Path(__file__).parent / "receipts" / "bka-5090-1"
    for ad in ("bf16", "fp32"):
        shutil.copy(got / f"model-{ad}.json", tmp_path)
    assert B.main(["reduce", "--out", str(tmp_path)]) == 0
    v, box = (json.loads((d / "verdict.json").read_text()) for d in (tmp_path, got))
    assert [v[k] for k in ("T", "M", "G", "default_on_licensed", "void")] == ["HELD", "HELD", "FALSIFIED", False, []]
    assert all(v[k] == box[k] for k in box if k != "cells") and all(v["cells"][c].items() >= box["cells"][c].items() for c in box["cells"])


def test_the_numbers_of_a_cell():
    c = B.read_cell(_pres(ms_on=80.0))
    assert c["on_over_off"] == 0.8 and c["off_self_pair"] == 1.0 and c["loop_share_of_calls"] == 0.01
    assert c["admitted"] == 2 * 32 and c["saved_ms_per_admitted_call"] == 10.0
    ps = _pres(ms_on=100.0)                                                 # equally fast, but two off steps of the cell stall
    for pos in (0, 1), (2, 3):
        next(p for p in ps if p["arm"] == "off" and p["pos"] in pos and p["row"] == 1 + pos[0])["ms"] *= 4
    c = B.read_cell(ps)
    assert c["on_over_off"] < 0.95 and c["reported_medians"] == {"on_over_off": 1.0, "off_self_pair": 1.0}


@pytest.mark.parametrize("bf16,fp32,stop", [(10.0, 10.0, False), (12.0, 9.9, True), (9.9, 12.0, True), (NAN, 12.0, True), (12.0, NAN, True)])
def test_the_replay_stops_when_either_dtype_saves_too_little(bf16, fp32, stop):
    assert B.saves_too_little({"bf16": bf16, "fp32": fp32}) == stop


def test_skewed_sizes_cover_the_rows():
    for hot in (3072, 3600, 4000):
        s = B.skewed(hot, 32768, 128, 4096)
        assert sum(s) == 32768 and max(s) == hot and min(s) >= 1 and len(s) == 128
        assert 128 * hot * (768 + 2048) * 2 > 2 * 2 ** 30                   # over the byte limit even at the narrower projection


def test_the_replay_takes_the_paths_it_means_to(tmp_path, monkeypatch):
    for v in ("NF4_QLORA_PAD_BYTES_LIMIT", "NF4_QLORA_PAD_BUCKETS_MIN_ROWS", B.FLAG):
        monkeypatch.setenv(v, "")                                           # restored afterwards: the smoke run sets them
    assert B.main(["replay", "--out", str(tmp_path), "--smoke"]) == 0
    out = json.loads((tmp_path / "replay.json").read_text())
    assert out["routed_as_meant"] and out["smoke"] and len(out["cells"]) == 12
