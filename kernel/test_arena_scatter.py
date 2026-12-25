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


# ------------------------------------------- a fetch that did not finish --
#
# The landing buffers and the staging are reused by every fetch. A read still
# running when its fetch ends goes on writing, so a retry that reused them
# returned another expert's bytes under the requested expert's name. Each test
# ends a fetch with the read of expert 2 still held, and lets it land in the
# middle of the retry, after the row it used to overwrite was read.

import signal  # noqa: E402
import threading  # noqa: E402

from nvme_arena import row_offset  # noqa: E402

LAYER = L_ROUTED[0]
PATHS = ("scatter", "copy")
WAIT = 30                  # a held read gives up after this many seconds, so a broken build fails instead of hanging


@pytest.fixture(params=PATHS)
def rig(aligned_arena, monkeypatch, request):
    arena, ground = aligned_arena
    with ArenaExpertSource(arena, qd=4) as src:
        if request.param == "copy":
            monkeypatch.setattr(src, "_scatter_layout", lambda: None)   # force the fallback
        r = _Rig(src, ground, request.param)
        yield r
        r.release.set()


class _Rig:
    """The reader's own read functions, with a hook on chosen experts."""

    def __init__(self, src, ground, path):
        self.src, self.ground, self.path = src, ground, path
        self.started, self.landed = ({e: threading.Event() for e in range(E)} for _ in range(2))
        self.release = threading.Event()
        self.before = {2: lambda: self.release.wait(WAIT)}
        expert_at = {row_offset(src.index, LAYER, e): e for e in range(E)}

        def wrap(real):
            def read(offset, dst):
                e = expert_at[offset]
                self.started[e].set()
                self.before.get(e, lambda: None)()
                out = real(offset, dst)
                self.landed[e].set()
                return out
            return read
        src.reader._readv, src.reader._read = wrap(src.reader._readv), wrap(src.reader._read)

    def fail(self, exc):
        def raises():
            raise exc
        return raises

    def check(self, raw, ids):
        assert self.src.last_fetch_path == self.path
        for kind in K3_KINDS:
            for i, e in enumerate(ids):
                want = self.ground[K3_TEMPLATE.format(layer=LAYER, expert=e, kind=kind)]
                assert torch.equal(raw[kind][i], want), f"{kind} row {i} does not hold the bytes of expert {e}"

    def retry(self, ids):
        """Fetch ``ids``, expert 0 first and 3 last. The held read lands once 3 is in, and before 0 is."""
        assert not self.landed[2].is_set(), "the fetch waited for the held read"

        def late():
            assert self.landed[3].wait(WAIT)
            self.release.set()
            assert self.landed[2].wait(WAIT)
        self.landed[3].clear()
        self.before[0] = late
        self.check(self.src.fetch_raw(LAYER, ids), ids)
        self.before.clear()
        self.check(self.src.fetch_raw(LAYER, [2, 1]), [2, 1])           # and the source serves on


@pytest.mark.parametrize("exc", [OSError("injected"), KeyboardInterrupt()])
def test_the_retry_after_a_failed_read_gets_its_own_rows(rig, exc):
    rig.before[1] = rig.fail(exc)
    with pytest.raises(type(exc)):
        rig.src.fetch_raw(LAYER, [1, 2])
    rig.retry([0, 3])


def test_the_retry_after_a_read_that_could_not_be_submitted_gets_its_own_rows(rig):
    with pytest.raises(KeyError):
        rig.src.fetch_raw(LAYER, [1, 2, E + 95])
    rig.retry([0, 1, 3])


def test_the_retry_after_a_queued_read_nobody_holds_a_future_for(rig, monkeypatch):
    """``ThreadPoolExecutor.submit`` queues the work, then starts a thread, and that can raise: the read runs, its Future is lost."""
    pool, n = rig.src.reader._pool, [0]
    real = pool._adjust_thread_count

    def third_fails():
        n[0] += 1
        if n[0] == 3:
            raise RuntimeError("can't start new thread")
        real()
    monkeypatch.setattr(pool, "_adjust_thread_count", third_fails)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        rig.src.fetch_raw(LAYER, [0, 1, 2])
    assert rig.started[2].wait(WAIT)
    rig.retry([0, 1, 3])


@pytest.mark.skipif(threading.current_thread() is not threading.main_thread() or not hasattr(signal, "pthread_kill"),
                    reason="signals reach the main thread only")
def test_the_retry_after_an_interrupt_gets_its_own_rows(rig):
    def interrupt():
        rig.started[2].wait(WAIT)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)   # a shell's background job starts with it ignored
    try:
        sender = threading.Thread(target=interrupt)
        with pytest.raises(KeyboardInterrupt):
            sender.start()
            rig.src.fetch_raw(LAYER, [1, 2])
        sender.join(WAIT)
    finally:
        signal.signal(signal.SIGINT, before)
    rig.retry([0, 3])


def test_two_callers_take_turns_and_each_gets_its_own_rows(rig):
    out = {}
    first, second = (threading.Thread(target=lambda ids=ids: out.update({ids: rig.src.fetch_raw(LAYER, ids)}))
                     for ids in ((2, 0), (1, 3)))
    first.start()
    assert rig.started[2].wait(WAIT)
    second.start()
    second.join(0.2)                 # time enough to spoil the first one's rows if it did not wait
    rig.release.set()
    for t in (first, second):
        t.join(WAIT)
    for ids, raw in out.items():
        rig.check(raw, ids)
    assert len(out) == 2


def test_a_fetch_that_finished_keeps_its_buffers(rig):
    rig.before.clear()
    rig.check(rig.src.fetch_raw(LAYER, [0, 3]), [0, 3])
    landing, stage = rig.src._landing, rig.src._stage[2]
    rig.check(rig.src.fetch_raw(LAYER, [2, 1]), [2, 1])
    assert rig.src._landing is landing and rig.src._stage[2] is stage
