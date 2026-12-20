"""`build_group_tiles` must not mutate its `sizes` argument.

Found by the first caller that ran two GEMMs off one sizes tensor (gate/up/down
in one MoE layer): the second call asserted `sum(sizes) == T` with sizes zeroed.
Cause was aliasing, not arithmetic — `enumerate` over a tensor yields 0-dim
views, so `left = m; left -= take` subtracted in place. A list caller never saw
it because `-=` on an int rebinds.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))


def _build():
    # import lazily: nf4_grouped imports triton, absent on the control box
    triton = pytest.importorskip("triton")  # noqa: F841
    from nf4_grouped import build_group_tiles
    return build_group_tiles


@pytest.mark.parametrize("sizes", [[4, 4], [1, 1, 1], [7, 2], [16]])
def test_tensor_sizes_survive_the_call(sizes):
    build_group_tiles = _build()
    t = torch.tensor(sizes, dtype=torch.int32)
    before = t.clone()
    build_group_tiles(t, 16, "cpu")
    assert torch.equal(t, before), f"sizes mutated: {before.tolist()} -> {t.tolist()}"


def test_two_calls_off_one_tensor_agree():
    """The actual failure shape: reuse must be idempotent."""
    build_group_tiles = _build()
    t = torch.tensor([4, 4], dtype=torch.int32)
    a = build_group_tiles(t, 16, "cpu")
    b = build_group_tiles(t, 16, "cpu")
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_list_and_tensor_sizes_give_identical_tiles():
    """A tensor caller and a list caller must get the same tiling."""
    build_group_tiles = _build()
    for x, y in zip(build_group_tiles([5, 3], 2, "cpu"),
                    build_group_tiles(torch.tensor([5, 3], dtype=torch.int32), 2, "cpu")):
        assert torch.equal(x, y)


# --- the twin-build memo (one entry, list callers only) ----------------------

def test_list_twin_call_is_a_cache_hit():
    """gate_up and down run off the same grouping: the second build must
    return the SAME tensors, not equal copies."""
    build_group_tiles = _build()
    a = build_group_tiles([5, 3], 16, "cpu")
    b = build_group_tiles([5, 3], 16, "cpu")
    for x, y in zip(a, b):
        assert x is y


def test_memo_key_snapshots_the_sizes():
    """Mutating the caller's list after a build must not corrupt a later
    call: the key is a tuple snapshot, so the mutated list misses and
    rebuilds correctly."""
    build_group_tiles = _build()
    sizes = [5, 3]
    a = build_group_tiles(sizes, 16, "cpu")
    sizes[0] = 7
    b = build_group_tiles(sizes, 16, "cpu")
    ref = _build()([7, 3], 16, "cpu")
    for x, y in zip(b, ref):
        assert torch.equal(x, y)
    # and the original values still build the original tiles
    c = build_group_tiles([5, 3], 16, "cpu")
    for x, y in zip(a, c):
        assert torch.equal(x, y)


def test_memo_misses_on_block_m():
    build_group_tiles = _build()
    a = build_group_tiles([5, 3], 16, "cpu")
    b = build_group_tiles([5, 3], 4, "cpu")
    assert a[0].numel() != b[0].numel() or not torch.equal(a[0], b[0])


def test_tensor_sizes_bypass_the_memo():
    """Tensor callers keep pre-memo behavior: 0-dim views are
    identity-hashed, so a value key would need a hidden D2H."""
    build_group_tiles = _build()
    t = torch.tensor([5, 3], dtype=torch.int32)
    a = build_group_tiles(t, 16, "cpu")
    b = build_group_tiles(t, 16, "cpu")
    for x, y in zip(a, b):
        assert torch.equal(x, y)
        assert x is not y


# --- on CUDA the memo is per stream, and never used under capture -------------
#
# A memoized tile table is the result of an upload queued on the stream that
# built it. The memo used to key on (sizes, block_m, device) only, so a second
# stream got those tensors back with no dependency on that copy, and could read
# the table before it landed (a private reproduction on one RTX 5090: a delayed
# producer on one stream, the same sizes on another, and the consumer's
# snapshot was wrong in 49 of 50 rounds). The key now carries the device index and the current
# stream, as `to_device_i32`'s upload memo already did, and a capture neither
# reads nor fills it. These tests drive the key on a CPU runner: the CUDA
# queries are stubbed, and so is the upload, which counts its calls and returns
# host tensors. The CUDA run of the same contract is
# test_host_reuse.py::test_tile_memo_is_per_stream_and_capture_safe.

_WANT = [[0, 16, 17, 22], [16, 1, 5, 12], [0, 0, 1, 2]]     # [17, 5, 12] at block_m 16


class _FakeCuda:
    def __init__(self):
        self.stream = 101
        self.capturing = False
        self.uploads = 0


def _fake_cuda(monkeypatch):
    _build()
    import nf4_grouped as NG
    fc = _FakeCuda()
    # Both the torch.cuda wrappers and the torch._C bindings under them are stubbed, so the key may use either.
    monkeypatch.setattr(NG, "_CUDA_COMPILED", True, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch._C, "_cuda_getDevice", lambda: 0, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: fc.capturing)
    monkeypatch.setattr(torch._C, "_cuda_isCurrentStreamCapturing", lambda: fc.capturing, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda idx: fc.stream, raising=False)

    def upload(seqs, device):
        fc.uploads += 1
        return [torch.tensor(s, dtype=torch.int32) for s in seqs]

    monkeypatch.setattr(NG, "to_device_i32", upload)
    NG._TILE_MEMO.clear()
    return NG, fc


def _tiles(NG, device=None):
    out = NG.build_group_tiles([17, 5, 12], 16, device or torch.device("cuda", 0))
    assert [t.tolist() for t in out] == _WANT
    return out


def test_cuda_twin_on_one_stream_is_still_a_hit(monkeypatch):
    NG, fc = _fake_cuda(monkeypatch)
    a = _tiles(NG)
    b = _tiles(NG)
    assert fc.uploads == 1 and all(x is y for x, y in zip(a, b))


def test_cuda_memo_misses_on_another_stream(monkeypatch):
    """The hazard itself: the second stream must build its own table."""
    NG, fc = _fake_cuda(monkeypatch)
    a = _tiles(NG)
    fc.stream = 202
    b = _tiles(NG)
    assert fc.uploads == 2
    assert all(x is not y for x, y in zip(a, b))


def test_cuda_memo_resolves_the_device_index(monkeypatch):
    """'cuda' and cuda:<current> name one device: the twin still hits."""
    NG, fc = _fake_cuda(monkeypatch)
    a = _tiles(NG, "cuda")
    b = _tiles(NG, torch.device("cuda", 0))
    assert fc.uploads == 1 and all(x is y for x, y in zip(a, b))


def test_torch_without_cuda_never_queries_a_stream(monkeypatch):
    """On a torch build without CUDA, a "cuda" key stays the string key: no CUDA binding is called."""
    NG, fc = _fake_cuda(monkeypatch)

    def refuse(*a):
        raise AssertionError("a CUDA query on a build without CUDA")

    monkeypatch.setattr(NG, "_CUDA_COMPILED", False, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("is_current_stream_capturing", "current_device"):
        monkeypatch.setattr(torch.cuda, name, refuse)
    for name in ("_cuda_isCurrentStreamCapturing", "_cuda_getCurrentRawStream", "_cuda_getDevice"):
        monkeypatch.setattr(torch._C, name, refuse, raising=False)
    a = _tiles(NG, "cuda:0")
    b = _tiles(NG, "cuda:0")
    assert fc.uploads == 1 and all(x is y for x, y in zip(a, b))


def test_cuda_capture_neither_reads_nor_fills_the_memo(monkeypatch):
    NG, fc = _fake_cuda(monkeypatch)
    warm = _tiles(NG)                       # eager, memoized
    fc.capturing = True
    cap = _tiles(NG)                        # must stage its own copy
    assert fc.uploads == 2 and all(x is not y for x, y in zip(cap, warm))
    fc.capturing = False
    again = _tiles(NG)                      # the capture did not replace the eager entry
    assert fc.uploads == 2 and all(x is y for x, y in zip(again, warm))

    NG._TILE_MEMO.clear()
    fc.capturing = True
    cap = _tiles(NG)
    fc.capturing = False
    eager = _tiles(NG)                      # nothing captured is served to an eager caller
    assert fc.uploads == 4 and all(x is not y for x, y in zip(eager, cap))
