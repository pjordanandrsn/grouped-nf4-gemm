"""acc.py: the float64 reference, the error measure, the outcome rule, and faults put into each path (PREREG-acc.md)."""
import copy
import json
import math

import acc as A
import pytest


def _rows(loop=1e-7, buckets=1e-7, planted=1.0):
    e = {"loop": loop, "buckets": buckets, "planted": planted}
    return [{"smoke": False, "cell": list(c), "path": p, "torch": "2.8.0+cpu", "calls": dict(A.TOOK[p]), "err": {k: {"all": e[p], "worst_expert": e[p]} for k in A.PARTS}}
            for c in A.CELLS for p in A.PATHS]


def _reduce(tmp_path, rows):
    (tmp_path / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return A.main(["reduce", "--out", str(tmp_path)]), json.loads((tmp_path / "verdict.json").read_text())


def test_the_size_of_the_run():
    assert len(A.CELLS) == 24 and len(_rows()) == 72


@pytest.mark.parametrize("path,part,adapters,over", [(p, k, ad, o) for p in ("loop", "buckets") for k in A.PARTS for ad in A.ADAPTERS for o in (0.99, 1.01)])
def test_one_expert_over_the_bar_names_its_path(path, part, adapters, over, tmp_path):
    rows = _rows()
    next(r for r in rows if r["path"] == path and r["cell"][0] == adapters)["err"][part]["worst_expert"] = over * A.bar(adapters, part)
    rc, v = _reduce(tmp_path, rows)
    assert rc == 0 and v["outcome"] == ("NO ERROR FOUND" if over < 1 else f"ERROR IN {path.upper()}")
    assert [(o["path"], o["part"]) for o in v["over"]] == ([] if over < 1 else [(path, part)])


def test_both_over_blames_neither(tmp_path):
    assert _reduce(tmp_path, _rows(0.5, 0.5))[1]["outcome"] == "BOTH OVER"


def test_the_bars_follow_the_dtype_a_part_is_stored_in():
    assert [A.bar("fp32", p) for p in A.PARTS] == [1e-5, 1e-2, 1e-5, 1e-5] and {A.bar("bf16", p) for p in A.PARTS} == {1e-2}


DAMAGE = {
    "a call missing": lambda r: r.pop(),
    "a call twice": lambda r: r.append(r[0]),
    "two calls exchanged": lambda r: r.insert(0, r.pop(1)),
    "no calls": lambda r: r.clear(),
    "a smoke call": lambda r: r[5].update(smoke=True),
    "an error that is not a number": lambda r: r[0]["err"]["A"].update(worst_expert=math.nan),
    "an endless error": lambda r: r[1]["err"]["out"].update(all=math.inf),
    "another torch": lambda r: r[7].update(torch="2.14.1+cpu"),
    "no torch version": lambda r: r[7].update(torch=None),
    "no error for a part": lambda r: r[0]["err"].pop("B"),
    "the loop call was bucketed": lambda r: r[0].update(calls=dict(A.TOOK["buckets"])),
    "the bucketed call took the loop": lambda r: r[1].update(calls=dict(A.TOOK["loop"])),
    "a planted error unseen in one part": lambda r: r[2]["err"]["x"].update(worst_expert=0.009),
}


@pytest.mark.parametrize("how", DAMAGE)
def test_a_damaged_file_reads_nothing(how, tmp_path):
    rows = copy.deepcopy(_rows())
    DAMAGE[how](rows)
    rc, v = _reduce(tmp_path, rows)
    assert rc == 41 and v["outcome"] == "UNREAD" and v["defects"] and not v["over"]


def test_no_file_and_a_cut_file_read_nothing(tmp_path):
    assert A.main(["reduce", "--out", str(tmp_path)]) == 41
    (tmp_path / "calls.jsonl").write_text(json.dumps(_rows()[0])[:-9])
    assert A.main(["reduce", "--out", str(tmp_path)]) == 41


def test_the_reference_is_the_loops_own_autograd_in_float64():
    torch = pytest.importorskip("torch")
    import nf4_qlora as Q
    g, sizes = torch.Generator().manual_seed(0), [3, 0, 7, 1]
    x, a, b, go = (torch.randn(*s, generator=g, dtype=torch.float64) for s in ((11, 6), (4, 2, 6), (4, 5, 2), (11, 5)))
    leaf = [t.clone().requires_grad_(True) for t in (x, a, b)]
    out = Q._lora_delta_grouped_loop(*leaf, sizes, list(range(4)), 1.0)
    out.backward(go)
    for u, v in zip((out, *(t.grad for t in leaf)), A.exact(x, a, b, go, sizes)):
        assert torch.allclose(u, v, rtol=1e-12, atol=1e-12)


def test_the_worst_expert_is_found_however_small():
    torch = pytest.importorskip("torch")
    sizes = [50, 1, 49]
    want = [torch.ones(100, 3).double(), torch.ones(100, 2).double(), torch.ones(3, 2, 2).double(), torch.ones(3, 3, 2).double()]
    got = [t.clone() for t in want]
    got[0][50] *= 1.5
    got[2][1] *= 0.5
    e = A.errors(got, want, sizes)
    assert e["out"]["worst_expert"] == pytest.approx(0.5) and e["out"]["all"] == pytest.approx(0.05)
    assert e["A"]["worst_expert"] == pytest.approx(0.5) and e["x"]["worst_expert"] == e["B"]["worst_expert"] == 0
    got[3][2] *= math.nan
    assert math.isnan(A.errors(got, want, sizes)["B"]["worst_expert"])


def _smoke(tmp_path, monkeypatch):
    for k in ("NF4_QLORA_PAD_BYTES_LIMIT", "NF4_QLORA_PAD_BUCKETS_MIN_ROWS", "NF4_QLORA_BUCKET_ADMISSION"):
        monkeypatch.setenv(k, "0")                                          # so that what the smoke run sets is put back
    monkeypatch.setattr(A, "CELLS", tuple(c for c in A.CELLS if c[2] == 3600 and c[3] == 0))
    assert A.main(["run", "--smoke", "--out", str(tmp_path)]) == 0
    assert A.main(["reduce", "--out", str(tmp_path)]) == 41                 # never a reading
    rows = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    return _reduce(tmp_path, [{**r, "smoke": False, "torch": A.TORCH} for r in rows])     # CI runs the newest torch


def test_the_whole_check_at_a_small_size(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rc, v = _smoke(tmp_path, monkeypatch)
    assert (rc, v["defects"], v["outcome"]) == (0, [], "NO ERROR FOUND")


@pytest.mark.parametrize("path,name", [("loop", "_lora_delta_grouped_loop"), ("buckets", "_lora_delta_grouped_bucketed")])
@pytest.mark.parametrize("fault", ["one row's output", "a gradient 3 % short"])
def test_a_fault_in_one_path_is_named(path, name, fault, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import nf4_qlora as Q
    real = getattr(Q, name)

    def broken(a, lA, lB, *rest):
        if fault == "a gradient 3 % short":
            lB = lB * 0.97 + lB.detach() * 0.03
        out = real(a, lA, lB, *rest).clone()
        if fault == "one row's output":
            out[-1] = out[-1] * 1.5
        return out
    monkeypatch.setattr(Q, name, broken)
    rc, v = _smoke(tmp_path, monkeypatch)
    assert rc == 0 and v["outcome"] == f"ERROR IN {path.upper()}"
