# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""`preadv` scatter: the row lands in per-segment staging by DMA, no host copy.

Why this file has its OWN fixture. The shared toy arena in
`test_arena_experts.py` has 1024- and 64-byte segments, so the scatter layout is
REFUSED there and every test in that file exercises the copy fallback. Running
the existing suite against the scatter code proves nothing about it — the shapes
below are chosen so every segment length is a multiple of 4096 and the path is
actually taken. `test_scatter_is_the_path_taken` asserts that, so this cannot
quietly rot back into testing the fallback.

What the scatter is for: a CPU write to pinned memory makes the FOLLOWING H2D
~6x slower (70.5 ms vs 11.65 ms for the same 281 MB), so a host copy is charged
twice — once to make it, once as a penalty on the transfer. Letting the kernel
DMA each row straight into its segment slots removes both (#73).
"""
import json
import os
import struct
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(__file__))

from arena_experts import ArenaExpertSource, K3_KINDS, K3_TEMPLATE  # noqa: E402
from nvme_arena import bake_expert_tensors  # noqa: E402

# Chosen so EVERY segment length is a multiple of 4096 and the row needs no
# padding — the conditions the scatter requires. 128*2048/2 = 131,072 and
# 128*2048/32 = 8,192, both exact multiples of 4096.
E, L_ROUTED = 4, (1, 2)
N, K = 128, 2048
SHAPES = {"w1.weight_packed": [N, K // 2], "w1.weight_scale": [N, K // 32],
          "w3.weight_packed": [N, K // 2], "w3.weight_scale": [N, K // 32],
          "w2.weight_packed": [K, N // 2], "w2.weight_scale": [K, N // 32]}


def _st_bytes(tensors):
    hdr, blobs, off = {}, [], 0
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.uint8).numpy().tobytes()
        hdr[name] = {"dtype": "U8", "shape": list(t.shape),
                     "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(hdr).encode()
    return struct.pack("<Q", len(hj)) + hj + b"".join(blobs)


@pytest.fixture()
def aligned_arena(tmp_path):
    g = torch.Generator().manual_seed(5)
    tensors, ground = {}, {}
    for lay in L_ROUTED:
        for e in range(E):
            for kind in K3_KINDS:
                t = torch.randint(0, 255, SHAPES[kind], generator=g,
                                  dtype=torch.uint8)
                name = K3_TEMPLATE.format(layer=lay, expert=e, kind=kind)
                tensors[name] = t
                ground[name] = t
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(_st_bytes(tensors))
    arena = str(tmp_path / "s.arena")
    bake_expert_tensors(str(snap), arena, name_template=K3_TEMPLATE,
                        kinds=K3_KINDS, align=4096, log=lambda *a: None)
    return arena, ground


def test_scatter_is_the_path_taken(aligned_arena):
    """Without this the whole file could be testing the copy fallback — which
    is exactly what the shared fixture does."""
    arena, _ = aligned_arena
    with ArenaExpertSource(arena) as src:
        assert src._scatter_layout() is not None, "layout refused on aligned segments"
        src.fetch_raw(1, [0, 2])
        assert src.last_fetch_path == "scatter"


def test_scatter_bytes_are_identical_to_the_release(aligned_arena):
    """Provenance, through the DMA path: what the caller gets is what shipped."""
    arena, ground = aligned_arena
    ids = [2, 0, 3]
    with ArenaExpertSource(arena) as src:
        raw = src.fetch_raw(1, ids)
        assert src.last_fetch_path == "scatter"
    for kind in K3_KINDS:
        got = raw[kind]
        assert tuple(got.shape) == (len(ids), *SHAPES[kind])
        for i, e in enumerate(ids):
            want = ground[K3_TEMPLATE.format(layer=1, expert=e, kind=kind)]
            assert torch.equal(got[i], want), (kind, e)


def test_scatter_and_copy_agree_bitwise(aligned_arena, monkeypatch):
    """The two paths must be indistinguishable. This is the gate that matters:
    scatter reorders WHERE the kernel writes, and an off-by-one in the iovec
    would produce a plausible tensor made of the wrong segment's bytes."""
    arena, _ = aligned_arena
    ids = [1, 3, 0]
    with ArenaExpertSource(arena) as src:
        a = {k: v.clone() for k, v in src.fetch_raw(2, ids).items()}
        assert src.last_fetch_path == "scatter"
    with ArenaExpertSource(arena) as src:
        monkeypatch.setattr(src, "_scatter_layout", lambda: None)  # force fallback
        b = src.fetch_raw(2, ids)
        assert src.last_fetch_path == "copy"
    assert set(a) == set(b)
    for k in a:
        assert torch.equal(a[k], b[k]), f"{k}: scatter and copy disagree"


def test_unaligned_segments_refuse_the_scatter(tmp_path):
    """The shared toy arena has 1024/64-byte segments. O_DIRECT would EINVAL on
    those, so the layout must REFUSE rather than try — and a refusal has to be
    visible, because a silent fallback here is a silent ~6x regression."""
    import test_arena_experts as T
    snap = tmp_path / "snap"
    T.make_snapshot(str(snap))
    arena = str(tmp_path / "u.arena")
    bake_expert_tensors(str(snap), arena, name_template=T.K3_TEMPLATE,
                        kinds=T.K3_KINDS, align=4096, log=lambda *a: None)
    with ArenaExpertSource(arena) as src:
        assert any(g["length"] % 4096 for g in src.segments.values()), \
            "fixture is aligned after all — this test proves nothing"
        assert src._scatter_layout() is None
        src.fetch_raw(1, [0])
        assert src.last_fetch_path == "copy"


def test_advance_resumes_inside_the_buffer_it_stopped_in():
    """A short `preadv` must resume mid-buffer. Resuming at the next buffer
    instead would drop or duplicate bytes and produce a plausible tensor."""
    from nvme_reader import ArenaReader
    bufs = [memoryview(bytearray(10)), memoryview(bytearray(6)),
            memoryview(bytearray(4))]
    assert [len(v) for v in ArenaReader._advance(bufs, 0)] == [10, 6, 4]
    assert [len(v) for v in ArenaReader._advance(bufs, 4)] == [6, 6, 4]   # mid first
    assert [len(v) for v in ArenaReader._advance(bufs, 10)] == [6, 4]     # exact edge
    assert [len(v) for v in ArenaReader._advance(bufs, 13)] == [3, 4]     # mid second
    assert [len(v) for v in ArenaReader._advance(bufs, 20)] == []         # all done


def test_scatter_views_must_cover_the_whole_row(aligned_arena):
    """Under-covering would leave the tail of the row unread and silently keep
    whatever was in staging from the previous fetch."""
    arena, _ = aligned_arena
    with ArenaExpertSource(arena) as src:
        short = [memoryview(bytearray(4096))]
        with pytest.raises(ValueError, match="cover"):
            src.reader.read_row_scatter(1, 0, short)


def test_every_staging_row_is_page_aligned(aligned_arena):
    """The scatter DMAs O_DIRECT bytes into these rows, so each row's ADDRESS
    must be align-aligned — not just its length.

    `torch.empty(...).pin_memory()` does NOT guarantee this: the caching host
    allocator suballocates and has been measured 1024 B off (see
    `nvme_reader.alloc_landing`). So staging over-allocates and hands back an
    aligned sub-view. CI caught the unaligned version on Linux while it passed
    locally, which is exactly why this asserts addresses rather than trusting
    the allocator.
    """
    arena, _ = aligned_arena
    with ArenaExpertSource(arena) as src:
        align = src.index["align"]
        n = 3
        stage = src._staging(n)
        for s, g in src.segments.items():
            t = stage[s]
            assert t.data_ptr() % align == 0, f"{s}: base {t.data_ptr():#x} unaligned"
            for r in range(n):
                assert t[r].data_ptr() % align == 0, f"{s} row {r} unaligned"
        assert src._scatter_ok(stage, n), "aligned staging still refused the scatter"


def test_unaligned_staging_falls_back_instead_of_raising(aligned_arena, monkeypatch):
    """An allocator that hands back an unaligned block must cost the fast path,
    not the fetch. Raising here would turn a performance concern into an
    outage."""
    arena, _ = aligned_arena
    with ArenaExpertSource(arena) as src:
        monkeypatch.setattr(src, "_scatter_ok", lambda *a, **k: False)
        out = src.fetch_raw(1, [0, 1])
        assert src.last_fetch_path == "copy"
        assert out["w1.weight_packed"].shape[0] == 2


# --------------------------------------------------- a failed fetch, drained --
#
# The landing buffers and the staging are REUSED by every fetch. A read that is
# still running when its fetch raises keeps writing, into the row the caller's
# next fetch is filling: the retry then returns another expert's bytes under the
# requested expert's name. `fetch_raw` therefore waits for every read it
# submitted before it raises, on the scatter path and on the copy path.

import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from nvme_arena import row_offset  # noqa: E402

LAYER = L_ROUTED[0]
PATHS = ("scatter", "copy")


def _source(arena, path, monkeypatch):
    src = ArenaExpertSource(arena, qd=4)
    if path == "copy":
        monkeypatch.setattr(src, "_scatter_layout", lambda: None)   # force the fallback
    return src


def _rig(src, *, fail=None, slow=None):
    """Make chosen experts' reads fail or run late, through the reader's own two
    read functions. ``fail`` maps expert -> the exception its read raises;
    ``slow`` maps expert -> seconds its read sleeps before it really reads.
    Returns ``(started, landed)``: per slow expert, an event set when its read
    began and one set when its bytes are in the destination."""
    fail, slow = dict(fail or {}), dict(slow or {})
    if not hasattr(src, "_real_reads"):
        src._real_reads = (src.reader._readv, src.reader._read)
    expert_at = {row_offset(src.index, LAYER, e): e for e in range(E)}
    started = {e: threading.Event() for e in slow}
    landed = {e: threading.Event() for e in slow}

    def wrap(real):
        def read(offset, dst):
            e = expert_at.get(offset)
            if e in fail:
                raise fail[e]
            if e in slow:
                started[e].set()
                time.sleep(slow[e])
                out = real(offset, dst)
                landed[e].set()
                return out
            return real(offset, dst)
        return read

    src.reader._readv, src.reader._read = (wrap(r) for r in src._real_reads)
    return started, landed


def _assert_rows(raw, ground, ids):
    for kind in K3_KINDS:
        for i, e in enumerate(ids):
            want = ground[K3_TEMPLATE.format(layer=LAYER, expert=e, kind=kind)]
            assert torch.equal(raw[kind][i], want), f"{kind} row {i} does not hold the bytes of expert {e}"


@pytest.mark.parametrize("path", PATHS)
def test_a_failed_fetch_leaves_no_read_in_flight_and_the_retry_gets_its_own_rows(aligned_arena, monkeypatch, path):
    """The read of expert 1 fails at once while the read of expert 2 is still
    running. Without the drain the fetch raised there and then, the bytes of
    expert 2 landed in row 1 DURING the retry, and the retry returned them as
    expert 3."""
    arena, ground = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        _, landed = _rig(src, fail={1: OSError("injected read failure")}, slow={2: 0.3})
        with pytest.raises(OSError, match="injected read failure"):
            src.fetch_raw(LAYER, [1, 2])
        assert landed[2].is_set(), "fetch_raw raised while another of its reads was still writing a reused buffer"
        # The first row of the retry is slow, so a read left over from the
        # failed call would have time to land in row 1 before the retry returns.
        _rig(src, slow={0: 0.6})
        raw = src.fetch_raw(LAYER, [0, 3])
        assert src.last_fetch_path == path
        _assert_rows(raw, ground, [0, 3])


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("ids,first", [([0, 1, 3], OSError), ([3, 1, 0], ValueError)])
def test_two_failed_reads_raise_the_first_submitted_after_every_read_has_finished(aligned_arena, monkeypatch, path,
                                                                                  ids, first):
    arena, ground = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        _, landed = _rig(src, fail={0: OSError("first kind"), 3: ValueError("second kind")}, slow={1: 0.3})
        with pytest.raises(first):
            src.fetch_raw(LAYER, ids)
        assert landed[1].is_set()
        _rig(src)
        _assert_rows(src.fetch_raw(LAYER, [2, 1, 0]), ground, [2, 1, 0])


@pytest.mark.parametrize("path", PATHS)
def test_an_interrupt_does_not_skip_the_drain(aligned_arena, monkeypatch, path):
    """A KeyboardInterrupt is not an Exception, so a drain written as a loop that
    collects ordinary failures would let it straight through."""
    arena, _ = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        _, landed = _rig(src, fail={1: KeyboardInterrupt()}, slow={2: 0.3})
        with pytest.raises(KeyboardInterrupt):
            src.fetch_raw(LAYER, [1, 2])
        assert landed[2].is_set()


@pytest.mark.parametrize("path", PATHS)
def test_a_read_that_cannot_be_submitted_does_not_strand_the_ones_before_it(aligned_arena, monkeypatch, path):
    """An expert the arena does not hold fails at SUBMISSION, after the reads
    before it have started."""
    arena, ground = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        _, landed = _rig(src, slow={2: 0.3})
        with pytest.raises(KeyError):
            src.fetch_raw(LAYER, [2, E + 95])
        assert landed[2].is_set()
        _rig(src)
        _assert_rows(src.fetch_raw(LAYER, [3, 1]), ground, [3, 1])


@pytest.mark.parametrize("path", PATHS)
def test_a_second_fetch_while_one_is_running_is_refused_by_name(aligned_arena, monkeypatch, path):
    """One caller at a time: the buffers belong to the object. The running fetch
    is unharmed, and the source serves again once it has returned."""
    arena, ground = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        started, _ = _rig(src, slow={2: 0.5})
        out = {}
        worker = threading.Thread(target=lambda: out.update(raw=src.fetch_raw(LAYER, [2, 0])))
        worker.start()
        assert started[2].wait(timeout=30), "the first fetch never started its read"
        with pytest.raises(RuntimeError, match="already running on another thread"):
            src.fetch_raw(LAYER, [1, 3])
        worker.join(timeout=30)
        assert not worker.is_alive()
        _assert_rows(out["raw"], ground, [2, 0])
        _rig(src)
        _assert_rows(src.fetch_raw(LAYER, [1, 3]), ground, [1, 3])


@pytest.mark.parametrize("path", PATHS)
def test_a_failed_read_is_raised_before_a_later_one_that_could_not_be_submitted(aligned_arena, monkeypatch, path):
    """Submission order decides, also when the later failure was known first."""
    arena, _ = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        _rig(src, fail={1: OSError("the read failed")})
        with pytest.raises(OSError, match="the read failed"):
            src.fetch_raw(LAYER, [1, E + 95])


@pytest.mark.skipif(threading.current_thread() is not threading.main_thread() or not hasattr(signal, "pthread_kill"),
                    reason="signals reach the main thread only")
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("interrupts", [1, 2])
def test_interrupts_of_the_calling_thread_never_leave_a_read_for_the_retry(aligned_arena, monkeypatch, path, interrupts):
    """One interrupt: the fetch still waits for its read. Two: it leaves at once, and the retry waits instead. Either way no
    late read lands in a row the retry returns."""
    arena, ground = aligned_arena
    with _source(arena, path, monkeypatch) as src:
        started, landed = _rig(src, slow={2: 0.5 if interrupts == 1 else 1.5})

        def interrupt():
            assert started[2].wait(timeout=30)
            for _ in range(interrupts):
                time.sleep(0.2)
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        before = signal.signal(signal.SIGINT, signal.default_int_handler)   # a shell's background job starts with it ignored
        try:
            sender = threading.Thread(target=interrupt)
            sender.start()
            with pytest.raises(KeyboardInterrupt):
                src.fetch_raw(LAYER, [1, 2])
            assert landed[2].is_set() is (interrupts == 1)
            sender.join(timeout=30)
        finally:
            signal.signal(signal.SIGINT, before)
        _rig(src)
        raw = src.fetch_raw(LAYER, [0, 3])
        assert landed[2].is_set(), "the retry returned while the interrupted fetch's read was still writing a reused buffer"
        _assert_rows(raw, ground, [0, 3])
