"""bka_box.py on a CPU: the replay stage at a small size, and the verdict rule on made-up cells (PREREG-bka.md)."""
import json

import bka_box as B
import pytest


def _cell(**kw):
    c = {"on_over_off": 0.96, "off_self_pair": 1.0, "admitted": 40, "peak_off": 20_000_000_000, "peak_on": 20_000_000_000, "cos_min": 0.9999,
         "off_admitted_none": True, "on_loop_is_refused_only": True}
    return c | kw


def _cells(**packed_fp32):
    cells = {(ad, s): _cell() for ad in ("bf16", "fp32") for s in ("packed", "short")}
    cells["fp32", "packed"] = _cell(**packed_fp32)
    return cells


@pytest.mark.parametrize("change,want", [
    ({}, ("HELD", "HELD", "HELD", True)),
    ({"on_over_off": 0.985}, ("HELD", "HELD", "HELD", True)),
    ({"on_over_off": 0.986}, ("FALSIFIED", "HELD", "HELD", False)),
    ({"off_self_pair": 1.011}, ("UNTESTED", "HELD", "HELD", False)),
    ({"admitted": 9}, ("UNTESTED", "HELD", "HELD", False)),
    ({"peak_on": 20_000_000_000 + B.PEAK_BAR}, ("HELD", "HELD", "HELD", True)),
    ({"peak_on": 20_000_000_001 + B.PEAK_BAR}, ("HELD", "FALSIFIED", "HELD", False)),
    ({"cos_min": 0.99}, ("HELD", "HELD", "FALSIFIED", False)),
    ({"cos_min": None}, ("HELD", "HELD", "UNTESTED", False)),
    ({"off_admitted_none": False}, ("UNTESTED", "UNTESTED", "UNTESTED", False)),
])
def test_the_rule(change, want):
    v = B.verdict(_cells(**change))
    assert (v["T"], v["M"], v["G"], v["default_on_licensed"]) == want


def test_a_missing_cell_reads_nothing():
    cells = _cells()
    del cells["bf16", "short"]
    assert B.verdict(cells) == {"T": "UNTESTED", "M": "UNTESTED", "G": "UNTESTED", "default_on_licensed": False}


def test_read_cell_pairs_the_rows():
    def p(arm, pos, ms, **calls):
        return {"arm": arm, "pos": pos, "ms": ms, "row": 0, "loss": 1.0, "peak": 5, "calls": calls}
    c = B.read_cell([p("off", 0, 102.0, loop=2, padded_bucketed=6, adm_byte_refused=2), p("off", 3, 98.0, loop=2, padded_bucketed=6, adm_byte_refused=2),
                     p("on", 1, 80.0, loop=1, padded_bucketed=7, adm_byte_refused=2, adm_admitted=1, adm_too_big=1),
                     p("on", 2, 80.0, loop=1, padded_bucketed=7, adm_byte_refused=2, adm_admitted=1, adm_too_big=1)])
    assert c["on_over_off"] == 0.8 and c["admitted"] == 2 and c["saved_ms_per_admitted_call"] == 20.0 and c["loop_share_of_calls"] == 0.25
    assert c["off_self_pair"] == 102 / 98 and c["off_admitted_none"] and c["on_loop_is_refused_only"]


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
