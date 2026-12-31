# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Direct-scatter mode: the kernel DMAs each segment straight into the stack
row the CPU kernels index, with no arena-row stop and no `segment_into`
memcpy.

The whole claim is "same bytes, one fewer copy", so the load-bearing test is
byte equality against the copy path. The rest pin the refusals — a geometry
that cannot scatter, and a tier whose own buffer is now never filled.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from nvme_arena import load_index  # noqa: E402
from nvme_residency import ColdTier  # noqa: E402

torch = pytest.importorskip("torch")

from cold_cpu_view import ColdCpuView, scatter_layout  # noqa: E402


# An ALIGNED fixture of our own, following the precedent that scatter tests
# cannot use the shared toy arena: its segment lengths are not multiples of
# 4096, so a scattering read there is illegal by construction and every
# interesting assertion would skip. N=256, K=512 makes packed 256*256=65536 B
# and scale 256*16=4096 B — both whole multiples of the 4096 align.
AN, AK = 256, 512
AKINDS = ("w.weight_packed", "w.weight_scale")
ASHAPES = {"w.weight_packed": (AN, AK // 2), "w.weight_scale": (AN, AK // 32)}
ATEMPLATE = "model.layers.{layer}.experts.{expert}.{kind}"
AL, AE = 2, 3


def _st_bytes(tensors):
    import json
    import struct
    hdr, blobs, off = {}, [], 0
    for name, (data, shape) in tensors.items():
        hdr[name] = {"dtype": "U8", "shape": list(shape),
                     "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hj = json.dumps(hdr).encode()
    return struct.pack("<Q", len(hj)) + hj + b"".join(blobs)


@pytest.fixture()
def arena(tmp_path):
    import json

    from nvme_arena import bake_expert_tensors
    g = torch.Generator().manual_seed(7)
    shard, wm, ground = {}, {}, {}
    for lay in range(AL):
        for e in range(AE):
            for kind in AKINDS:
                t = torch.randint(0, 256, ASHAPES[kind], generator=g,
                                  dtype=torch.uint8)
                name = ATEMPLATE.format(layer=lay, expert=e, kind=kind)
                ground[name] = t
                shard[name] = (t.numpy().tobytes(), ASHAPES[kind])
                wm[name] = "a.safetensors"
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "a.safetensors").write_bytes(_st_bytes(shard))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm}))
    path = str(tmp_path / "aligned.arena")
    bake_expert_tensors(str(snap), path, name_template=ATEMPLATE,
                        kinds=AKINDS, align=4096, log=lambda *a: None)
    return path, load_index(path)


def _sufs(index, n=2):
    return [g["suffix"] for g in index["segments"]][:n]


def _copy_view(path, index, sufs, rows=AL * AE):
    t = ColdTier(path, hot_rows=rows, pinned=False, index=index)
    return t, ColdCpuView(t, index, sufs)


def _direct_view(path, index, sufs, rows=AL * AE):
    holder = {}

    def landing(layer, expert, slot):
        return holder["v"].landing(layer, expert, slot)

    t = ColdTier(path, hot_rows=rows, pinned=False, index=index,
                 landing=landing)
    holder["v"] = ColdCpuView(t, index, sufs, direct=True)
    return t, holder["v"]


def _scatterable(index):
    return scatter_layout(index, [g["suffix"] for g in index["segments"]]) is not None


# ------------------------------------------------------------ the claim --

def test_direct_scatter_bytes_equal_the_copy_path(arena):
    """Same bytes, one fewer copy. If this ever needs a tolerance, the
    scatter is landing segments in the wrong places."""
    path, index = arena
    if not _scatterable(index):
        pytest.skip("toy arena geometry is not scatterable (by design)")
    sufs = _sufs(index)
    tc, vc = _copy_view(path, index, sufs)
    td, vd = _direct_view(path, index, sufs)
    try:
        for lay in range(AL):
            sc = vc.ensure(lay, range(AE))
            sd = vd.ensure(lay, range(AE))
            assert sc == sd, "residency decisions must not depend on landing"
            for s in sufs:
                assert torch.equal(vc.stack(s)[list(sc)], vd.stack(s)[list(sd)]), (
                    f"layer {lay} segment {s}: direct scatter differs from copy")
    finally:
        tc.close()
        td.close()


def test_direct_does_one_read_and_no_relayout(arena):
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    td, vd = _direct_view(path, index, _sufs(index), rows=4)
    try:
        vd.ensure(0, [0, 1])
        r1 = td.reader.traffic()["reads"]
        vd.ensure(0, [0, 1])                     # pure hit
        assert td.reader.traffic()["reads"] == r1
        assert vd.stats()["materializations"] == 2
        assert vd.stats()["view_hits"] == 2
    finally:
        td.close()


# --------------------------------------------------------- the refusals --

def test_external_landing_tier_refuses_to_serve_its_own_bytes(arena):
    """Its buffer is never filled, so row()/pinned_tensor()/buffer_ptr must
    refuse rather than hand back uninitialized memory."""
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    td, vd = _direct_view(path, index, _sufs(index), rows=4)
    try:
        vd.ensure(0, [0])
        with pytest.raises(RuntimeError, match="EXTERNAL landing|external-landing"):
            td.row(0, 0)
        with pytest.raises(RuntimeError, match="external-landing"):
            td.buffer_ptr
    finally:
        td.close()


def test_landing_requires_direct(arena):
    path, index = arena
    t = ColdTier(path, hot_rows=4, pinned=False, index=index)
    try:
        v = ColdCpuView(t, index, _sufs(index))
        with pytest.raises(RuntimeError, match="requires direct=True"):
            v.landing(0, 0, 0)
    finally:
        t.close()


def test_direct_refuses_a_cast(arena):
    """The kernel DMAs the segment's own bytes; a widening conversion has
    nowhere to happen."""
    path, index = arena
    sufs = _sufs(index, 1)
    t = ColdTier(path, hot_rows=4, pinned=False, index=index)
    try:
        with pytest.raises(ValueError, match="cannot cast"):
            ColdCpuView(t, index, sufs, direct=True,
                        casts={sufs[0]: torch.float32})
    finally:
        t.close()


def test_unscatterable_geometry_is_a_named_refusal(arena):
    """A silent fallback to the copy path would hide a lost optimization;
    a silent scatter on bad geometry would EINVAL far from its cause."""
    path, index = arena
    bad = dict(index)
    bad["segments"] = [dict(g) for g in index["segments"]]
    bad["segments"][0] = dict(bad["segments"][0],
                              length=bad["segments"][0]["length"] + 1)
    assert scatter_layout(bad, [g["suffix"] for g in bad["segments"]]) is None
    t = ColdTier(path, hot_rows=4, pinned=False, index=index)
    try:
        with pytest.raises(ValueError, match="cannot scatter"):
            ColdCpuView(t, bad, _sufs(bad), direct=True)
    finally:
        t.close()


def test_layout_covers_exactly_one_row(arena):
    path, index = arena
    plan = scatter_layout(index, [g["suffix"] for g in index["segments"]])
    if plan is None:
        pytest.skip("geometry not scatterable")
    assert sum(ln for _, ln in plan) == index["row_stride"]


def test_unmaterialized_segments_become_scratch(arena):
    """A view holding only some segments still reads a whole row, so the
    others must be absorbed rather than leaving a hole."""
    path, index = arena
    allsuf = [g["suffix"] for g in index["segments"]]
    if scatter_layout(index, allsuf) is None:
        pytest.skip("geometry not scatterable")
    one = allsuf[:1]
    plan = scatter_layout(index, one)
    assert sum(ln for _, ln in plan) == index["row_stride"]
    assert {s for s, _ in plan if s is not None} == set(one)


# ----------------------------------------------------- late attachment --

def test_attach_landing_closes_the_mutual_reference(arena):
    """The tier needs the view's callback and the view needs the tier, so
    one is built first and the loop closes here."""
    path, index = arena
    t = ColdTier(path, hot_rows=AL * AE, pinned=False, index=index)
    v = ColdCpuView(t, index, _sufs(index), direct=True)
    t.attach_landing(v.landing)
    try:
        slots = v.ensure(0, range(AE))
        assert len(slots) == AE
        ref_t, ref_v = _copy_view(path, index, _sufs(index))
        try:
            rs = ref_v.ensure(0, range(AE))
            for s in _sufs(index):
                assert torch.equal(v.stack(s)[list(slots)],
                                   ref_v.stack(s)[list(rs)])
        finally:
            ref_t.close()
    finally:
        t.close()


def test_attach_landing_after_a_fill_is_refused(arena):
    """Rows already in the tier's own buffer would become unreachable the
    moment the landing redirects — two meanings of 'resident'."""
    path, index = arena
    t = ColdTier(path, hot_rows=4, pinned=False, index=index)
    v = ColdCpuView(t, index, _sufs(index), direct=True)
    try:
        t.ensure(0, [0])
        with pytest.raises(RuntimeError, match="after 1 request"):
            t.attach_landing(v.landing)
    finally:
        t.close()


def test_prior_tier_residency_is_refilled_not_stamped(arena):
    """The bug this guards: a row resident BEFORE the landing was attached
    was never scattered into the view's stacks, so a tier hit must force a
    refill. Stamping it would mark uninitialized bytes valid.

    The rows are taken out of the demand window first, because `invalidate`
    refuses a protected row — see the KNOWN LIMITATION test below, which is
    the reason this landing cannot simply be bolted onto an engine's
    already-used serving tier.
    """
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    t = ColdTier(path, hot_rows=AL * AE, pinned=False, index=index)
    t.ensure(0, range(AE))                    # residency with NO landing
    t.ensure(1, range(AE))                    # rotate the demand window off it
    v = ColdCpuView(t, index, sufs, direct=True)
    t._landing = v.landing
    try:
        slots = v.ensure(0, range(AE))
        assert v.stats()["unlanded_refills"] == AE, (
            "every pre-existing row must be dropped and re-landed")
        tc, vc = _copy_view(path, index, sufs)
        try:
            sc = vc.ensure(0, range(AE))
            for s in sufs:
                assert torch.equal(v.stack(s)[list(slots)],
                                   vc.stack(s)[list(sc)]), (
                    "self-healed rows must equal the copy path's bytes")
        finally:
            tc.close()
    finally:
        t.close()


def test_KNOWN_LIMITATION_protected_rows_cannot_self_heal(arena):
    """A row in the CURRENT demand window cannot be invalidated, so if the
    tier's last demand ensure covered exactly the rows the view now wants,
    the self-heal cannot run and those stacks would be stamped unlanded.

    This is why an external landing must be attached to a tier BEFORE it
    serves anyone — `attach_landing` refuses a used tier for exactly this
    reason. Recorded as a test so the boundary is visible rather than
    folklore.
    """
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    t = ColdTier(path, hot_rows=AL * AE, pinned=False, index=index)
    t.ensure(0, range(AE))                    # window still holds these
    v = ColdCpuView(t, index, _sufs(index), direct=True)
    t._landing = v.landing
    try:
        v.ensure(0, range(AE))
        assert v.stats()["unlanded_refills"] == 0, (
            "protected rows are refused by invalidate — that is the guard "
            "working, and the reason this configuration is unsupported")
    finally:
        t.close()


def test_invalidate_refuses_a_row_in_the_demand_window(arena):
    """A caller between its ensure and its reads must not have the row
    dropped underneath it."""
    path, index = arena
    t = ColdTier(path, hot_rows=4, pinned=False, index=index)
    try:
        t.ensure(0, [0])
        assert t.invalidate(0, 0) is False     # 0 is the demand window
        t.ensure(0, [1])                       # window rotates
        assert t.invalidate(0, 0) is True
        assert not t.resident(0, 0)
    finally:
        t.close()


# ------------------------------------------- a prefetched row, then demanded --
#
# A speculative ensure fills a row through this view's landing, so its bytes are
# in the stacks, but only a demand ``ColdCpuView.ensure`` stamps a slot. The
# view used to treat such a row like one filled before the landing existed:
# drop it and read it again. Every correctly predicted row was read from disk
# twice, which made a prefetch under the direct landing a pure cost.


def _ground(path, index, sufs):
    """``{suffix: {(layer, expert): bytes}}`` through the copy path, every row resident."""
    t, v = _copy_view(path, index, sufs)
    try:
        out = {s: {} for s in sufs}
        for lay in range(AL):
            slots = v.ensure(lay, range(AE))
            for e, sl in zip(range(AE), slots):
                for s in sufs:
                    out[s][(lay, e)] = v.stack(s)[sl].clone()
        return out
    finally:
        t.close()


def _assert_bytes(v, ground, layer, experts, slots, sufs):
    for e, sl in zip(experts, slots):
        for s in sufs:
            assert torch.equal(v.stack(s)[sl], ground[s][(layer, e)]), f"{s}: slot {sl} is not (layer {layer}, expert {e})"


@pytest.mark.parametrize("prefetched,demanded,reads", [([0, 1], [0, 1], 2), ([0], [0, 1], 2), ([0, 1, 2], [2, 0], 3)])
def test_a_prefetched_row_that_is_then_demanded_is_read_exactly_once(arena, prefetched, demanded, reads):
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    ground = _ground(path, index, sufs)
    td, vd = _direct_view(path, index, sufs, rows=4)
    try:
        td.ensure(0, prefetched, speculative=True)
        assert td.reader.traffic()["reads"] == len(prefetched)
        slots = vd.ensure(0, demanded)
        st = vd.stats()
        hit = [e for e in demanded if e in prefetched]
        assert td.reader.traffic()["reads"] == reads, "a row the prefetch had landed was read from disk again"
        assert st["unlanded_refills"] == 0 and st["adopted_fills"] == len(hit)
        assert td.stats()["demand_misses"] == len(demanded) - len(hit)
        _assert_bytes(vd, ground, 0, demanded, slots, sufs)
        again = vd.ensure(0, demanded)                      # now an ordinary view hit
        assert list(again) == list(slots) and td.reader.traffic()["reads"] == reads
        assert vd.stats()["adopted_fills"] == len(hit)
    finally:
        td.close()


def test_a_prefetch_evicted_before_its_demand_is_read_again_and_is_right(arena):
    """Adoption is for a row STILL published where the landing put it. Two rows
    of capacity: layer 0 is prefetched, layer 1's demand evicts it, and layer
    0's demand is then a miss like any other."""
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    ground = _ground(path, index, sufs)
    td, vd = _direct_view(path, index, sufs, rows=2)
    try:
        td.ensure(0, [0, 1], speculative=True)
        _assert_bytes(vd, ground, 1, [0, 1], vd.ensure(1, [0, 1]), sufs)
        slots = vd.ensure(0, [0, 1])
        assert td.reader.traffic()["reads"] == 6 and vd.stats().get("adopted_fills", 0) == 0
        _assert_bytes(vd, ground, 0, [0, 1], slots, sufs)
    finally:
        td.close()


def test_a_prefetch_whose_read_failed_is_never_adopted(arena):
    """The landing is recorded when a fill is SUBMITTED. A fill that wrote the
    stack rows and then failed leaves that record behind and the row
    unpublished, and the demand must read it properly."""
    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    ground = _ground(path, index, sufs)
    td, vd = _direct_view(path, index, sufs, rows=4)
    real = td.reader._readv
    state = {"fail": True}

    def scribble_then_fail(offset, views):
        if state["fail"]:
            for v in views:
                v[:] = b"\xa5" * len(v)
            raise OSError("injected read failure")
        return real(offset, views)

    td.reader._readv = scribble_then_fail
    try:
        with pytest.raises(OSError, match="injected read failure"):
            td.ensure(0, [1], speculative=True)
        assert not td.resident(0, 1)
        state["fail"] = False
        slots = vd.ensure(0, [1])
        assert vd.stats().get("adopted_fills", 0) == 0 and td.stats()["demand_misses"] == 1
        _assert_bytes(vd, ground, 0, [1], slots, sufs)
    finally:
        td.close()


def test_speculative_fills_from_another_thread_never_change_what_a_demand_reads(arena):
    """The serving shape: one demand thread, one thread warming rows. Whatever
    the interleaving, a demanded row holds its own bytes, whether it was adopted,
    hit, or read."""
    import threading

    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    ground = _ground(path, index, sufs)
    td, vd = _direct_view(path, index, sufs, rows=AE + 1)
    stop, errors = threading.Event(), []

    def warm():
        g = torch.Generator().manual_seed(3)
        while not stop.is_set():
            lay = int(torch.randint(0, AL, (1,), generator=g))
            ids = torch.randperm(AE, generator=g)[:2].tolist()
            try:
                td.ensure(lay, ids, speculative=True)
            except Exception as exc:                 # noqa: BLE001 - reported below
                errors.append(repr(exc))
                return

    worker = threading.Thread(target=warm, daemon=True)
    worker.start()
    try:
        g = torch.Generator().manual_seed(4)
        for _ in range(300):
            lay = int(torch.randint(0, AL, (1,), generator=g))
            ids = torch.randperm(AE, generator=g)[:int(torch.randint(1, AE + 1, (1,), generator=g))].tolist()
            _assert_bytes(vd, ground, lay, ids, vd.ensure(lay, ids), sufs)
    finally:
        stop.set()
        worker.join(timeout=30)
        td.close()
    assert not worker.is_alive() and not errors, errors
    assert td.stats()["spec_misses"] > 0, "the second thread did fill rows"


def test_a_record_for_another_expert_never_vouches_for_a_row(arena):
    """Adoption needs THIS row's own record. Two slots are landed for layer 0,
    freed, and refilled with layer 1 through a landing that is not this view's,
    so the stacks still hold layer 0 and the slots still carry layer 0's
    records. A demand for layer 1 must drop and re-land those rows, exactly as
    it does a row with no record at all."""
    from nvme_reader import alloc_landing

    path, index = arena
    if not _scatterable(index):
        pytest.skip("geometry not scatterable")
    sufs = _sufs(index)
    ground = _ground(path, index, sufs)
    td, vd = _direct_view(path, index, sufs, rows=4)
    keep = []

    def elsewhere(layer, expert, slot):
        views = []
        for _suffix, ln in vd._layout:
            mv, k = alloc_landing(ln)
            keep.append(k)
            views.append(mv)
        return views

    try:
        first = vd.ensure(0, [0, 1])
        vd.ensure(0, [2])                          # rotate the demand window off them
        assert td.invalidate(0, 0) and td.invalidate(0, 1)
        own, td._landing = td._landing, elsewhere
        foreign = td.ensure(1, [0, 1])             # published, but never scattered into the stacks
        td._landing = own
        assert sorted(foreign) == sorted(first), "the fixture did not reuse the two recorded slots"
        vd.ensure(0, [2])                          # rotate the window again
        slots = vd.ensure(1, [0, 1])
        st = vd.stats()
        assert st["unlanded_refills"] == 2 and st.get("adopted_fills", 0) == 0
        _assert_bytes(vd, ground, 1, [0, 1], slots, sufs)
    finally:
        td.close()
