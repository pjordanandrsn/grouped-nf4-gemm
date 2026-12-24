"""NF4_QLORA_BUCKET_ADMISSION=1: a call the byte limit refuses as a single padded block is sized as the buckets it would use.

The limit is set per test, so small tensors sit on either side of it. The admitted path is the shipped bucketed delta, held to
``torch.equal`` against the same call with buckets forced; against the loop the bar is the existing tests' (``rtol=1e-4,
atol=1e-5``, fp32). Nothing here reads a time or a device peak: those need a GPU.
"""
import pytest
import torch

import nf4_qlora
from nf4_qlora import _lora_delta_loop_reference, lora_delta_grouped
from test_lora_delta_pad_buckets import CASES, DEVICES, _fresh, _inputs, _rule, _run

NAMES = ("out", "d_a", "d_A", "d_B")
K, N = 128, 96
HOT = ([60, 2, 2, 2, 2, 2, 2, 2], [0, 1, 2, 3, 4, 5, 6, 7])    # single block 480 rows, buckets 74


@pytest.fixture(autouse=True)
def _auto(monkeypatch):
    for v in ("LORA_PATH", "PAD_WASTE_LIMIT", "LEAN_DELTA", "PAD_BUCKETS_LADDER", "BUCKET_ADMISSION", "COMPACT_BUCKETS"):
        monkeypatch.delenv("NF4_QLORA_" + v, raising=False)
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "auto")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS_MIN_ROWS", "1")
    monkeypatch.setattr(nf4_qlora, "BUCKET_ADMISSION_STATS", {"byte_refused": 0, "admitted": 0, "too_big": 0})


def _limit(monkeypatch, rows, itemsize):
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", str(rows * (K + N) * itemsize))


def _took(fn):
    before = dict(nf4_qlora.LORA_PATH_STATS)
    out = fn()
    return out, [k for k, v in nf4_qlora.LORA_PATH_STATS.items() for _ in range(v - before[k])]


@pytest.mark.parametrize("flag", [None, "0", ""])
def test_off_keeps_the_loop_and_counts_the_refusal(monkeypatch, flag):
    if flag is not None:
        monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", flag)
    sizes, eids = HOT
    inputs = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    _limit(monkeypatch, 479, 4)
    got, path = _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 2.0))
    assert path == ["loop"]
    assert nf4_qlora.BUCKET_ADMISSION_STATS == {"byte_refused": 1, "admitted": 0, "too_big": 0}
    for n, x, y in zip(NAMES, got, _run(_lora_delta_loop_reference, inputs, sizes, eids, 2.0)):
        assert torch.equal(x, y), n


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sizes,eids", [c for c in CASES if len(_rule([s for s in c[0] if s])) > 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_admitted_call_is_the_bucketed_delta(monkeypatch, dev, sizes, eids, dtype):
    rows = [s for s in sizes if s]
    single, bucketed = len(rows) * max(rows), sum(g * w for g, w in _rule(rows))
    assert bucketed < single
    inputs = _inputs(dev, sizes, eids, dtype, dtype, K=K, N=N)
    _limit(monkeypatch, bucketed, dtype.itemsize)                  # exactly the bucketed block: at the limit is inside it
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "1")
    _fresh()
    got, path = _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 2.0))
    assert path == ["padded_bucketed"]
    assert nf4_qlora.BUCKET_ADMISSION_STATS == {"byte_refused": 1, "admitted": 1, "too_big": 0}
    assert nf4_qlora.LORA_PAD_WASTE["last_bytes_bucketed"] == bucketed * (K + N) * dtype.itemsize
    assert nf4_qlora.LORA_PAD_WASTE["last_rows_bucketed"] == bucketed
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    _fresh()
    for n, x, y in zip(NAMES, got, _run(lora_delta_grouped, inputs, sizes, eids, 2.0)):
        assert torch.equal(x, y), n
    if dtype == torch.float32:
        for n, x, y in zip(NAMES, got, _run(_lora_delta_loop_reference, inputs, sizes, eids, 2.0)):
            assert torch.allclose(x, y, rtol=1e-4, atol=1e-5), n


def test_a_bucketed_block_over_the_limit_keeps_the_loop(monkeypatch):
    sizes, eids = HOT
    inputs = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    _limit(monkeypatch, 73, 4)
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "1")
    _, path = _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 1.0))
    assert path == ["loop"]
    assert nf4_qlora.BUCKET_ADMISSION_STATS == {"byte_refused": 1, "admitted": 0, "too_big": 1}


def test_fp32_adapters_are_sized_at_what_they_allocate(monkeypatch):
    """bf16 activations with fp32 adapters: the buffers are fp32. A limit of 74 rows at bf16 is 37 rows at fp32: refused."""
    sizes, eids = HOT
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "1")
    inputs = _inputs("cpu", sizes, eids, torch.bfloat16, torch.float32)
    _limit(monkeypatch, 74, 2)
    assert _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 1.0))[1] == ["loop"]
    assert nf4_qlora.LORA_PAD_WASTE["last_bytes_bucketed"] == 74 * (K + N) * 4
    _limit(monkeypatch, 74, 4)
    assert _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 1.0))[1] == ["padded_bucketed"]


def test_the_ladder_is_sized_with_its_rounding(monkeypatch):
    sizes, eids = [57] + [9] * 9, list(range(10))                  # nine groups of nine: both round up, to ten
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "1")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS_LADDER", "1")
    inputs = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    laddered = 10 * 10 + 64
    _limit(monkeypatch, laddered - 1, 4)
    assert _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 1.0))[1] == ["loop"]
    _limit(monkeypatch, laddered, 4)
    assert _took(lambda: _run(lora_delta_grouped, inputs, sizes, eids, 1.0))[1] == ["padded_bucketed"]
    assert nf4_qlora.LORA_PAD_WASTE["last_rows_bucketed"] == laddered


@pytest.mark.parametrize("env,path", [
    ({"PAD_BUCKETS_MIN_ROWS": "75"}, "loop"),           # 74 routed rows: under the row gate, so not a call that buckets
    ({"PAD_BUCKETS": "0"}, "loop"),
    ({"LEAN_DELTA": "0"}, "loop"),
    ({"LORA_PATH": "loop"}, "loop"),
    ({"PAD_WASTE_LIMIT": "4"}, "loop"),                 # the opt-in flop-waste guard still wins
    ({"PAD_BYTES_LIMIT": str(10 ** 9)}, "padded_bucketed"),     # under the limit: nothing to admit
])
def test_what_admission_leaves_alone(monkeypatch, env, path):
    sizes, eids = HOT
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "1")
    _limit(monkeypatch, 100, 4)
    for k, v in env.items():
        monkeypatch.setenv("NF4_QLORA_" + k, v)
    inputs = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    a, A, B, _ = inputs
    assert _took(lambda: lora_delta_grouped(a, A, B, sizes, eids, 1.0))[1] == [path]
    assert nf4_qlora.BUCKET_ADMISSION_STATS["admitted"] == 0
