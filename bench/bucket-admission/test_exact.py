"""exact_box.py without a model: what each arm runs in place of a refused call, and the reducer's rule. No reading comes from here."""
import copy
import json
import math
import types

import pytest
import torch

import bka_box as K
import exact_box as X
import nf4_qlora as Q

SIZES = [5, 1, 9, 2]
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()                   # exact_run.sh runs this file on the card before the fetch


def _call(dtype, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    x, A, B = torch.randn(sum(SIZES), 12, generator=g), torch.randn(4, 3, 12, generator=g), torch.randn(4, 7, 3, generator=g)
    return x.to(dev, torch.bfloat16).requires_grad_(True), A.to(dev, dtype).requires_grad_(True), B.to(dev, dtype).requires_grad_(True)


def _run(arm, dtype, seen=None, dev="cpu"):
    x, A, B = _call(dtype, dev)
    fn = X.refused_call(arm, X.loop_body(Q), [] if seen is None else seen)
    out = fn(x, A, B, SIZES, [0, 1, 2, 3], 1.0)
    out.backward(torch.ones_like(out))
    return out.detach(), x.grad, A.grad, B.grad


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_exact_is_the_float64_delta_rounded_once(dtype, dev):
    x, A, B = (t.detach().double() for t in _call(dtype))
    owner = torch.repeat_interleave(torch.arange(4), torch.tensor(SIZES))
    z = torch.einsum("nk,nrk->nr", x, A[owner])
    gz = B[owner].sum(1)                                                    # every output's gradient is 1
    want = [torch.einsum("nr,ncr->nc", z, B[owner]), torch.einsum("nr,nrk->nk", gz, A[owner]),
            torch.zeros_like(A).index_add_(0, owner, gz[:, :, None] * x[:, None]), torch.zeros_like(B).index_add_(0, owner, z[:, None].expand(-1, 7, -1))]
    got = [t.cpu() for t in _run("exact", dtype, dev=dev)]
    for g, w, t in zip(got, want, (dtype, torch.bfloat16, dtype, dtype)):
        assert g.dtype == t and float((g.double() - w).abs().max()) <= float(w.abs().max()) * torch.finfo(t).eps
    assert any(not torch.equal(g, o) for g, o in zip(got, (t.cpu() for t in _run("loop", dtype, dev=dev))))    # else the arms would be the same


@pytest.mark.parametrize("dtype,whole", [(torch.bfloat16, torch.int16), (torch.float32, torch.int32)])
@pytest.mark.parametrize("dev", DEVICES)
def test_jitter_moves_every_value_one_place_and_leaves_the_gradient_rule(dtype, whole, dev):
    loop, jit = _run("loop", dtype, dev=dev), _run("jitter", dtype, dev=dev)
    step = jit[0].view(whole).long() - loop[0].view(whole).long()
    assert set(step.unique().tolist()) == {-1, 1}
    assert all(torch.equal(a, b) for a, b in zip(loop[1:], jit[1:]))        # the output's gradient is given, so only later layers can differ
    fn = X.refused_call("jitter", X.loop_body(Q), [])
    x, A, B = _call(dtype, dev)
    assert torch.equal(fn(x, A, B, SIZES, [0, 1, 2, 3]), fn(x, A, B, SIZES, [0, 1, 2, 3]))   # the recompute moves them the same way
    zero = X._Nudge.apply(torch.zeros(2, dtype=dtype), torch.tensor([-1, 1], dtype=torch.int8))
    assert zero.tolist() == [0.0, 0.0]


def test_the_loop_arm_is_the_plain_autograd_body():
    """Not the node that #623 put under the shipped name, or a later run would compare the buckets with another loop."""
    assert X.loop_body(Q) is Q._lora_delta_loop_reference is not Q._lora_delta_grouped_loop
    before = types.SimpleNamespace(_lora_delta_grouped_loop=print)
    assert X.loop_body(before) is print


def test_the_calls_are_kept_with_their_sizes():
    seen = []
    _run("loop", torch.float32, seen)
    assert seen == [[None, 7, SIZES]]


@pytest.mark.parametrize("arm,flag,calls", [("exact", "0", 1), ("buckets", "1", 0)])
def test_a_refused_call_reaches_the_arm_and_the_buckets_do_not(arm, flag, calls, monkeypatch):
    x, A, B = (t.detach() for t in _call(torch.bfloat16))
    seen = []
    monkeypatch.setattr(Q, "_lora_delta_grouped_loop", X.refused_call(arm, X.loop_body(Q), seen))
    for k, v in {K.FLAG: flag, "NF4_QLORA_PAD_BYTES_LIMIT": str(4 * 9 * (12 + 7) * 2 - 1), "NF4_QLORA_PAD_BUCKETS_MIN_ROWS": "1"}.items():
        monkeypatch.setenv(k, v)
    assert Q.lora_delta_grouped(x, A, B, SIZES, [0, 1, 2, 3], 1.0).shape == (17, 7) and len(seen) == calls


def _every(x):
    return [[x] * X.TENSORS for _ in range(X.LAYERS)]


def _file(ad, ratios):
    """A whole file whose loop is 1 % from exact on every row and whose buckets are ``ratios`` times that."""
    pres = []
    for k, (s, i) in enumerate((s, i) for s in K.SHAPES for i in range(K.ROWS)):
        for arm in X.ARMS:
            b = arm == "buckets"
            p = {"shape": s, "row": i, "arm": arm, "loss": 1.501 if arm == "exact" else 1.5, "replaced": 0 if b else 8, "peak": 1,
                 "calls": {"padded_bucketed": 192 if b else 184, "adm_byte_refused": 8, **({"adm_admitted": 8} if b else {"loop": 8})}}
            if arm == "exact":
                p["norm2"] = _every(1.0)
            else:
                p["to_exact"] = _every((0.01 * (ratios[k] if b else 1)) ** 2)
                p["routed_unlike_exact"] = [0] * 5 + [3] * (X.LAYERS - 5)
            if arm in X.ARMS[2:]:
                p["to_loop"], p["routed_unlike_loop"] = _every(1e-4), [0] * X.LAYERS
            pres.append(p)
    return {"smoke": False, "adapters": ad, "stored_in": [str(X.DTYPE[ad])], "layers": X.LAYERS, "tensors": ["a", "b", "c", "d"],
            "presentations": pres}


def _reduce(tmp_path, **files):
    for ad, d in files.items():
        (tmp_path / f"exact-{ad}.json").write_text(json.dumps(d))
    rc = X.main(["reduce", "--out", str(tmp_path)])
    return rc, json.loads((tmp_path / "verdict.json").read_text())


@pytest.mark.parametrize("bf16,fp32,want", [
    ([1.0] * 16, [1.0] * 16, "HELD"), ([1.2499] * 12 + [0.5] * 4, [1.0] * 16, "HELD"), ([1.2499] * 13 + [0.5] * 3, [1.0] * 16, "FALSIFIED"),
    ([1.0] * 16, [1.0501] * 13 + [0.5] * 3, "FALSIFIED"), ([1.0499] * 16, [1.0499] * 16, "HELD"), ([1.2501] * 9 + [0.5] * 7, [1.0] * 16, "FALSIFIED"),
    ([9.0] * 7 + [0.9] * 9, [1.0] * 16, "HELD"), ([0.1] * 16, [3.0] * 16, "FALSIFIED")])
def test_the_bar(bf16, fp32, want, tmp_path):
    rc, v = _reduce(tmp_path, bf16=_file("bf16", bf16), fp32=_file("fp32", fp32))
    assert rc == 0 and v["N"] == want and v["defects"] == []
    row = v["read"]["bf16"]["rows"][0]
    assert math.isclose(row["ratio"], bf16[0], rel_tol=1e-9) and math.isclose(row["to_exact"]["loop"], 0.01, rel_tol=1e-9)
    assert row["routing_parts_at"]["buckets"] == 5 and row["loop_repeats_its_loss"]
    assert math.isclose(row["to_exact_by_tensor"]["c"]["buckets"], 0.01 * bf16[0], rel_tol=1e-9)


def _p(d, k, **over):
    d["presentations"][k].update(over)


DAMAGE = {
    "smoke": lambda d: d.update(smoke=True), "layers": lambda d: d.update(layers=47), "dtype": lambda d: d.update(adapters="fp32"),
    "stored wrong": lambda d: d.update(stored_in=["torch.float32"]), "a row gone": lambda d: d["presentations"].pop(), "two swapped": lambda d: d["presentations"].insert(0, d["presentations"].pop(1)),
    "loss nan": lambda d: _p(d, 3, loss=math.nan), "a gradient nan": lambda d: d["presentations"][2]["to_exact"][7].__setitem__(1, math.nan),
    "a layer gone": lambda d: d["presentations"][1]["to_exact"].pop(), "a tensor gone": lambda d: d["presentations"][1]["to_exact"][3].pop(),
    "other tensors in one layer": lambda d: d.update(tensors=[["a", "b", "c", "d"], ["a", "b", "c", "e"]]), "three tensors": lambda d: d.update(tensors=["a", "b", "c"]),
    "to_loop nan": lambda d: d["presentations"][3]["to_loop"][0].__setitem__(0, math.inf),
    "exact of nothing": lambda d: _p(d, 0, norm2=_every(0.0)), "exact did not run": lambda d: _p(d, 1, to_exact=_every(0.0)),
    "exact not in place": lambda d: _p(d, 5, replaced=7), "buckets refused one": lambda d: d["presentations"][2]["calls"].update(adm_admitted=7, loop=1),
    "a loop admitted": lambda d: d["presentations"][4]["calls"].update(adm_admitted=1),
    "nothing refused": lambda d: d["presentations"][1].update(replaced=0, calls={"padded_bucketed": 192}),
    "other calls": lambda d: d["presentations"][1]["calls"].update(padded_bucketed=185), "a field gone": lambda d: d["presentations"][6].pop("calls"),
    # the reference itself: exact ran the loop, exact is too small, every arm is far from it, the loop does not repeat
    "exact has the loop's losses": lambda d: [p.update(loss=1.5) for p in d["presentations"]],
    "exact far too small": lambda d: [p.update(norm2=_every(1e-6)) for p in d["presentations"] if p["arm"] == "exact"],
    "all far from exact": lambda d: [p.update(to_exact=_every(0.1501 ** 2)) for p in d["presentations"] if p["arm"] != "exact"],
    "the loop does not repeat": lambda d: _p(d, 9, loss=1.5 * 1.0011)}


@pytest.mark.parametrize("what", DAMAGE)
def test_a_damaged_file_leaves_the_bar_untested(what, tmp_path):
    good = _file("fp32", [1.0] * 16)
    bad = copy.deepcopy(_file("bf16", [1.0] * 16))
    DAMAGE[what](bad)
    rc, v = _reduce(tmp_path, bf16=bad, fp32=good)
    assert rc == 41 and v["N"] == "UNTESTED" and v["defects"] and all(x.startswith("bf16: ") for x in v["defects"])


def test_a_sound_run_is_not_refused(tmp_path):
    """Exact may share the loop's loss on some rows, the loop's repeat may differ in its last digits, and the loop may be 14.9 % from exact."""
    d = _file("bf16", [1.0] * 16)
    for k, p in enumerate(d["presentations"]):
        if p["arm"] == "exact" and k >= 5:
            p["loss"] = 1.5
        elif p["arm"] == "loop2":
            p["loss"] = 1.5 * 1.0009
        if p["arm"] != "exact":
            p["to_exact"] = _every(0.149 ** 2)
    rc, v = _reduce(tmp_path, bf16=d, fp32=_file("fp32", [1.0] * 16))
    assert rc == 0 and v["N"] == "HELD" and not v["read"]["bf16"]["rows"][0]["loop_repeats_its_loss"]


def test_a_missing_file_leaves_the_bar_untested(tmp_path):
    rc, v = _reduce(tmp_path, bf16=_file("bf16", [1.0] * 16))
    assert rc == 41 and v["N"] == "UNTESTED" and "fp32: unreadable: FileNotFoundError" in v["defects"]
