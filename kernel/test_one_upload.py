"""GNF4_ONE_UPLOAD=1: one grouping's tile tables, expert ids, row counts and starts, built with array operations and sent once.

The bar: every launch of the frozen projection gets the same arguments as without the switch, value by value, forward and backward, and
output and gradients have the same bytes; a grouping's tables never serve another one. The two kernels are replaced here by a reference
that reads its rows through the tables it is handed, so a wrong table gives a wrong result. No time is read."""
import inspect
import random
import re
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton", reason="gemm_4bit_grouped needs triton (Linux-only dependency)")

import nf4_grouped as G
import nf4_qlora
from nf4_grouped import ONE_UPLOAD_STATS, build_group_tiles, dequant_ref, grouping_found, grouping_tables
from nf4_pack_ref import quantize_pack_nf4
from nf4_qlora import fused_grouped_lora

CPU, CUDA0 = torch.device("cpu"), torch.device("cuda", 0)
E, K, N1, N2, R = 8, 128, 192, 128, 4
GROUPINGS = [([3, 1, 40, 2, 70, 129], [5, 0, 7, 2, 1, 3]), ([33, 64, 65], [6, 6, 2]), ([5], [4]), ([1, 2, 1], [0, 1, 2]), ([0, 9, 0, 31], [1, 2, 3, 4])]
needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA stream and allocator")


class _Reference:
    """Stands in for a kernel: records what a launch gets, and computes each tile's rows from the tables it gets."""

    def __init__(self, backward):
        self.backward, self.calls = backward, []

    def __getitem__(self, grid):
        def launch(x, packed, absmax, out, lut, row0, rows, group, ids, K, N, *strides, **config):
            self.calls.append((grid, [(t.dtype, t.tolist()) for t in (row0, rows, group, ids)], K, N, strides, config))
            out.fill_(float("nan"))
            for t in range(grid[0]):
                r, n, e = int(row0[t]), int(rows[t]), int(ids[int(group[t])])
                w = dequant_ref(packed[e], absmax[e], N, K)
                out[r:r + n] = (x[r:r + n].float() @ (w if self.backward else w.t())).to(out.dtype)
        return launch


@pytest.fixture(autouse=True)
def _launches(monkeypatch):
    for k, v in (("TRITON_INTERPRET", "1"), ("NF4_QLORA_LORA_PATH", "padded"), ("NF4_QLORA_SINGLE_LADDER", "0"), ("NF4_QLORA_PAD_BUCKETS", "0")):
        monkeypatch.setenv(k, v)
    for k in ("GNF4_ONE_UPLOAD", "NF4_QLORA_ONE_WRITE", "NF4_QLORA_COMPACT_DELTA", "GNF4_DGRAD_TILE_RULE"):
        monkeypatch.delenv(k, raising=False)
    forward, backward = _Reference(False), _Reference(True)
    monkeypatch.setattr(G, "_gemm_nf4_grouped_launch", forward)
    monkeypatch.setattr(G, "_dgrad_nf4_grouped_launch", backward)
    _fresh()
    return forward, backward


def _fresh():
    G._GROUPING[0] = None
    for memo in (G._TILE_MEMO, G._UPLOAD_MEMO, G._UPLOAD_FAST.entries, G._BLOCK_M_FAST.entries, nf4_qlora._PLAN_MEMO):
        memo.clear()


def _stack(N, seed):
    g = torch.Generator().manual_seed(seed)
    packed, absmax = zip(*(quantize_pack_nf4(torch.randn(N, K, generator=g)) for _ in range(E)))
    return torch.stack(packed), torch.stack(absmax)


STACKS = _stack(N1, 1), _stack(N2, 2)


def _bits(t):
    return t.detach().contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32).clone()


def _pass(monkeypatch, launches, groupings, forward="1", backward=None):
    """gate_up and down of every grouping, then their backwards in reverse, as layers run. ``forward`` / ``backward``: the switch."""
    _fresh()
    for ref in launches:
        ref.calls = []
    g = torch.Generator().manual_seed(9)
    grads, tape = [], []
    monkeypatch.setenv("GNF4_ONE_UPLOAD", forward)
    for sizes, ids in groupings:
        a = torch.randn(sum(sizes), K, generator=g).to(torch.bfloat16).requires_grad_(True)
        outs = [a]
        for (packed, absmax), N in zip(STACKS, (N1, N2)):
            A, B = (torch.randn(*s, generator=g).to(torch.bfloat16).requires_grad_(True) for s in ((E, R, K), (E, N, R)))
            outs += [A, B, fused_grouped_lora(a, packed, absmax, sizes, ids, A, B)]
        tape.append(outs)
    monkeypatch.setenv("GNF4_ONE_UPLOAD", forward if backward is None else backward)
    for a, A1, B1, up, A2, B2, down in reversed(tape):
        for y in (down, up):
            y.backward(torch.randn(y.shape, generator=g).to(y.dtype))
        grads += [_bits(t) for t in (up, down, a.grad, A1.grad, B1.grad, A2.grad, B2.grad)]
    return grads, launches[0].calls, launches[1].calls


def _same(p, q):
    assert all(torch.equal(x, y) for x, y in zip(p[0], q[0])) and len(p[0]) == len(q[0]), "output or gradient bytes"
    assert p[1] == q[1], "a forward launch got other arguments"
    assert p[2] == q[2], "a backward launch got other arguments"


@pytest.mark.parametrize("env", [{}, {"NF4_QLORA_COMPACT_DELTA": "1"}, {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_ONE_WRITE": "1"},
                                 {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_ONE_WRITE": "2"}, {"GNF4_DGRAD_TILE_RULE": "cost"}])
@pytest.mark.parametrize("forward,backward", [("1", "1"), ("1", "0"), ("0", "1")])
def test_every_launch_gets_the_same_and_so_do_the_adapters(monkeypatch, _launches, env, forward, backward):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    old = _pass(monkeypatch, _launches, GROUPINGS, "0")
    built = dict(ONE_UPLOAD_STATS)
    new = _pass(monkeypatch, _launches, GROUPINGS, forward, backward)
    _same(old, new)
    assert not any(torch.isnan(t.view(torch.bfloat16)).any() for t in new[0] if t.dtype == torch.int16), "a row no tile covered"
    n = sum(min(sizes) > 0 for sizes, _ in GROUPINGS) if forward == "1" else 0
    assert (ONE_UPLOAD_STATS["built"] - built["built"], ONE_UPLOAD_STATS["found"] - built["found"]) == (n, n), "one build a grouping"
    assert ONE_UPLOAD_STATS["backward"] - built["backward"] == 2 * n, "every backward reads what its own forward left, whatever the switch says by then"


@pytest.mark.parametrize("one_write", ["0", "2"])
@pytest.mark.parametrize("reentrant", [False, True])
@pytest.mark.parametrize("first,again", [("0", "1"), ("1", "0"), ("1", "1")])
def test_a_flip_between_a_checkpoint_and_its_recompute(monkeypatch, _launches, one_write, reentrant, first, again):
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", one_write)
    sizes, ids = GROUPINGS[0]

    def run(p, q):
        _fresh()
        g = torch.Generator().manual_seed(2)
        a, A, B = (torch.randn(*s, generator=g).to(torch.bfloat16).requires_grad_(True) for s in ((sum(sizes), K), (E, R, K), (E, N1, R)))
        monkeypatch.setenv("GNF4_ONE_UPLOAD", p)
        y = checkpoint(lambda x: fused_grouped_lora(x, *STACKS[0], sizes, ids, A, B), a, use_reentrant=reentrant)
        monkeypatch.setenv("GNF4_ONE_UPLOAD", q)
        y.backward(torch.ones_like(y))
        return [_bits(t) for t in (y, a.grad, A.grad, B.grad)]
    assert all(torch.equal(p, q) for p, q in zip(run("0", "0"), run(first, again)))


def test_the_tables_equal_todays_value_by_value():
    rng, tried = random.Random(5), 0
    cases = [s for s, _ in GROUPINGS if min(s) > 0] + [[rng.choice((1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, rng.randint(1, 900)))
                                                        for _ in range(rng.randint(1, 128))] for _ in range(400)]
    for sizes in cases:
        for block_m in (16, 32, 64, 128):
            G._TILE_MEMO.clear()
            t = G._tile_table(G.np.array(sizes, dtype=G.np.int64), block_m)
            assert [c.tolist() for c in t] == [c.tolist() for c in build_group_tiles(sizes, block_m, "cpu")], (sizes, block_m)
            assert G._block_m_cost(sizes, 96.0, block_m) == G._block_m_cost(sizes, 96.0, block_m, G.np.array(sizes)), "the height rule"
            tried += 1
    assert tried == 4 * len(cases)


@pytest.mark.parametrize("env", [{}, {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_ONE_WRITE": "2"}])
def test_nothing_else_is_built_or_sent(monkeypatch, _launches, env):
    """Forward and backward, gate_up and down, with the adapters: no other tile table; no other upload where the adapters write once."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    def refuse(first, *rest, **k):
        if type(first) is tuple and torch.is_tensor(first[0]):       # the ids of the one upload: a card's go through as they are
            return first
        raise AssertionError("built or sent beside the one upload")
    monkeypatch.setattr(G, "build_group_tiles", refuse)
    if env:
        monkeypatch.setattr(G, "to_device_i32", refuse)
    _pass(monkeypatch, _launches, [s for s in GROUPINGS if min(s[0]) > 0])


def test_a_backward_run_with_a_context_of_its_own(monkeypatch, _launches):
    """experts4bit-qlora's ``engines/down_skip.py`` leaves down's forward out of a checkpoint's recompute and runs this backward on a context
    it fills itself. It refuses a node with a field beyond these, and what it fills in are the caller's plain lists."""
    known = {"needs_input_grad", "dgrad_kernel", "route", "weights_fn", "packed", "absmax", "wshape", "sizes", "expert_ids"}
    node, (sizes, ids), (packed, absmax) = nf4_qlora.FusedGroupedNf4, GROUPINGS[0], STACKS[1]
    assert set(re.findall(r"\bctx\.(\w+)", inspect.getsource(node.forward) + inspect.getsource(node.backward))) <= known
    grad_out, got = torch.randn(sum(sizes), N2, generator=torch.Generator().manual_seed(6)).to(torch.bfloat16), []
    build, send = G.build_group_tiles, G.to_device_i32
    for v in "01":
        monkeypatch.setenv("GNF4_ONE_UPLOAD", v)
        _fresh()
        nf4_qlora.gemm_4bit_grouped_train(torch.zeros(sum(sizes), K, dtype=torch.bfloat16), *STACKS[0], sizes, ids)      # gate_up's recompute
        if v == "1":                                         # neither tables nor ids are made or sent again
            monkeypatch.setattr(G, "build_group_tiles", None)
            monkeypatch.setattr(G, "to_device_i32", lambda seqs, dev: seqs if torch.is_tensor(seqs[0]) else None)
        for e in (ids, torch.tensor(ids, dtype=torch.int32), G.np.array(ids)):
            if v == "1" and e is not ids:                    # ids that are no list find nothing and take today's path
                monkeypatch.setattr(G, "build_group_tiles", build)
                monkeypatch.setattr(G, "to_device_i32", send)
            ctx = SimpleNamespace(needs_input_grad=(True,) + (False,) * 6, dgrad_kernel=True, route="fused", weights_fn=None, packed=packed, absmax=absmax,
                                  sizes=list(sizes), expert_ids=e)
            got.append(_bits(node.backward(ctx, grad_out)[0]))
    assert all(torch.equal(got[0], x) for x in got[1:]) and all(c == _launches[1].calls[0] for c in _launches[1].calls)


def test_the_list_that_carries_the_tables(monkeypatch, _launches):
    """One carrier shared by two calls, the same values in new lists, the caller's sizes changed after the forward, and carriers alive long
    after another grouping took the memo: each backward still reads its own forward's tables."""
    (packed, absmax), (s0, e0), (s1, e1) = STACKS[0], GROUPINGS[0], ([129, 70, 2, 40, 1, 3], [5, 0, 7, 2, 1, 3])      # the rows cut elsewhere

    def run(v, change):
        monkeypatch.setenv("GNF4_ONE_UPLOAD", v)
        _fresh()
        _launches[1].calls = []
        g, tape = torch.Generator().manual_seed(5), []
        for sizes, ids in ((s0, e0), (s0, e0), (s1, e1), (s0, e0), (s1, e1[::-1]), (s1, e1)):
            mine, a = list(sizes), torch.randn(sum(sizes), K, generator=g).to(torch.bfloat16).requires_grad_(True)
            tape.append((nf4_qlora.gemm_4bit_grouped_train(a, packed, absmax, mine, list(ids)), a))
            if change:
                mine[0], mine[2] = mine[2], mine[0]
        for i in (2, 0, 5, 3, 1, 4):
            tape[i][0].backward(torch.randn(tape[i][0].shape, generator=g).to(torch.bfloat16))
        return [_bits(t) for y, a in tape for t in (y, a.grad)], _launches[1].calls
    (want, calls), (got, got_calls) = run("0", False), run("1", True)
    assert all(torch.equal(p, q) for p, q in zip(want, got)) and calls == got_calls
    # a carrier beside other ids, on another stream, under capture, or handed to a new call as its sizes gives nothing away
    t = grouping_tables(s0, e0, N1, K, sum(s0), CPU)
    assert grouping_found(t, e0, CPU) is t and grouping_found(t, e0[::-1], CPU) is None and grouping_found(t, torch.tensor(e0), CPU) is None
    assert grouping_tables(t, e0[::-1], N1, K, sum(s0), CPU) is None is grouping_tables(t, e0, N1, K, sum(s0), CPU)
    assert type(t) is not list and t == s0
    assert grouping_found(list(s0), list(e0), CPU) is t
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "0")
    assert grouping_found(s0, e0, CPU) is None and grouping_found(t, e0, CPU) is t        # off: only what a call's own forward left
    for context in ("another stream", None):
        monkeypatch.setattr(G, "_grouping_context", lambda device, context=context: context)
        assert grouping_found(t, e0, CPU) is None


def test_the_height_is_asked_for_the_projection_at_hand(monkeypatch, _launches):
    """The tile height may depend on the projection's rows, columns and expert rows (N) and on the card: gate_up and down can differ."""
    asked = []

    def cap(N, K_, rows, device):
        asked.append((N, K_, rows, device))
        return 128 if N == N1 else 32
    monkeypatch.setattr(G, "_prefill_tile_auto", cap)
    monkeypatch.setenv("GNF4_PREFILL_TILE_RULE", "cost")
    old, want = _pass(monkeypatch, _launches, GROUPINGS, "0"), asked[:]
    asked.clear()
    _same(old, _pass(monkeypatch, _launches, GROUPINGS, "1"))
    assert asked == want and {config["BLOCK_M"] for *_, config in old[1]} > {32}, "the two projections took different heights"


def test_past_16_bits(monkeypatch):
    """More rows than a 16-bit integer counts, through the block that is sent."""
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    sizes, ids = [40000, 3, 70001], [2, 1, 70000]
    t = grouping_tables(sizes, ids, N1, K, sum(sizes), CPU)
    for got, block_m in ((t.forward, t.block_m), (t.backward, t.config[0])):
        assert [c.tolist() for c in got] == [c.tolist() for c in build_group_tiles(sizes, block_m, "cpu")]
    assert t.starts.tolist() == [0, 40000, 40003, 110004] and t.ids.tolist() == t.ids64.tolist() == ids and t.sizes64.tolist() == sizes


@pytest.mark.parametrize("one_write", ["0", "1", "2"])
def test_a_repeated_id_keeps_both_gradients(monkeypatch, _launches, one_write):
    """Two groups of one expert: its adapter's gradient is the sum of both, also when the plan comes from the tables."""
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    groupings, seen = [([33, 64, 65], [6, 6, 2])], []
    old = _pass(monkeypatch, _launches, groupings, "0")
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", one_write)
    node = nf4_qlora._CompactPaddedDelta
    monkeypatch.setattr(nf4_qlora, "_CompactPaddedDelta", SimpleNamespace(apply=lambda *a: (seen.append(a[-1]), node.apply(*a))[1]))
    _same(old, _pass(monkeypatch, _launches, groupings, "1"))
    assert seen == [False, False]


@pytest.mark.parametrize("level", [1, 2])
def test_the_plan_from_the_tables_is_the_plan_without(monkeypatch, level):
    """Value by value, and whether the ids are distinct: only a card's call acts on that (it takes a gradient that keeps ONE of two equal ids)."""
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    for (rows, ids), distinct in zip(GROUPINGS[:4], (True, False, True, True)):
        t, ask = grouping_tables(rows, ids, N1, K, sum(rows), CPU), (rows, list(range(len(rows))), ids, ids, max(rows), level, CPU)
        (e0, s0, d0), (e1, s1, d1) = nf4_qlora._one_write_plan(*ask), nf4_qlora._one_write_plan(*ask, t)
        assert d0 is d1 is distinct and e0.dtype == e1.dtype and e0.tolist() == e1.tolist() == ids
        assert s0.starts.dtype == s1.starts.dtype and s0.starts.tolist() == s1.starts.tolist()
        assert (s0.flat is None and s1.flat is None) if level == 2 else (s0.flat.dtype == s1.flat.dtype and s0.flat.tolist() == s1.flat.tolist())


def test_ids_counts_and_starts_and_what_is_kept(monkeypatch):
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    for sizes, ids in GROUPINGS[:4]:
        t = grouping_tables(sizes, ids, N1, K, sum(sizes), CPU)
        assert t.ids.tolist() == t.ids64.tolist() == ids and t.sizes64.tolist() == sizes
        assert t.starts.tolist() == [sum(sizes[:i]) for i in range(len(sizes) + 1)]
        assert (t.ids.dtype, t.starts.dtype, t.ids64.dtype, t.sizes64.dtype) == (torch.int32,) * 2 + (torch.int64,) * 2
        parts = [t.ids64, t.sizes64, t.ids, t.starts, *t.forward, *t.backward]
        base = t.ids64.untyped_storage()
        assert all(p.untyped_storage().data_ptr() == base.data_ptr() for p in parts), "one upload"
        assert all(p.storage_offset() * p.element_size() % 16 == 0 for p in parts), "one pattern of aligned pointers, so one compiled kernel"
        kept = 4 * (6 * len(sizes) + 1 + 3 * (len(t.forward[0]) + (0 if t.backward[0].data_ptr() == t.forward[0].data_ptr() else len(t.backward[0]))))
        assert kept <= base.nbytes() <= kept + 10 * 12, "nothing else is sent or kept"


def test_a_table_never_serves_another_grouping(monkeypatch, _launches):
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    sizes, ids = [3, 40, 2], [5, 0, 7]
    first = grouping_tables(sizes, ids, N1, K, 45, CPU)
    assert grouping_tables(list(sizes), list(ids), N2, K, 45, CPU) is first is grouping_found(sizes, ids, CPU)
    for s, e in (([3, 40, 2], [5, 7, 0]), ([40, 3, 2], [5, 0, 7]), ([3, 40, 2, 1], [5, 0, 7, 1]), ([3, 42], [5, 0])):
        G._GROUPING[0] = first
        assert grouping_found(s, e, CPU) is None
        t = grouping_tables(s, e, N1, K, sum(s), CPU)
        assert t is not first and t.ids.tolist() == e and t.sizes64.tolist() == s
    G._GROUPING[0] = first
    sizes[0], ids[0] = 4, 6                              # the caller's own lists change after the call
    assert grouping_found(sizes, ids, CPU) is None and first == [3, 40, 2] and first.expert_ids == [5, 0, 7] and first.ids.tolist() == [5, 0, 7]
    monkeypatch.setattr(G, "_grouping_context", lambda device: "another stream")
    assert grouping_found([3, 40, 2], [5, 0, 7], CPU) is None
    assert grouping_tables([3, 40, 2], [5, 0, 7], N1, K, 45, CPU) is not first
    # the same grouping at another tile height, or another backward height
    monkeypatch.undo()
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    for k, v in (("GNF4_PREFILL_TILE_MAX", "16"), ("GNF4_DGRAD_TILE_RULE", "cost")):
        s = [64, 64]
        a = grouping_tables(s, [0, 1], N1, K, 128, CPU)
        monkeypatch.setenv(k, v)
        b = grouping_tables(s, [0, 1], N1, K, 128, CPU)
        assert b is not a and (b.block_m, b.config) != (a.block_m, a.config)
        assert [c.tolist() for c in b.backward] == [c.tolist() for c in build_group_tiles(s, b.config[0], "cpu")]
        monkeypatch.delenv(k)


def test_frozen_slots_other_than_the_adapters_ids(monkeypatch, _launches):
    """The packed base may live in other slots than the adapters': then the adapters find no tables under their ids and send their own."""
    (packed, absmax), a = STACKS[0], torch.randn(9, K, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    A, B = (torch.randn(*s, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16) for s in ((E, R, K), (E, N1, R)))
    got = []
    for v in ("0", "1"):
        monkeypatch.setenv("GNF4_ONE_UPLOAD", v)
        _fresh()
        got.append(_bits(fused_grouped_lora(a, packed, absmax, [4, 5], [2, 6], A, B, frozen_expert_ids=[1, 3])))
    assert torch.equal(*got)


def test_on_a_card_it_goes_through_the_ring_once_or_not_at_all(monkeypatch):
    """The ring writes a slot again only after that slot's copy has completed (``_PinnedRing.stage``), so nothing else may stage this."""
    sent = []

    class Ring:
        full = False

        def stage(self, block, n):
            sent.append(n)
            return None if self.full else torch.from_numpy(block[:n].copy())
    ring = Ring()
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    monkeypatch.setattr(G, "_ring", lambda device: ring)
    monkeypatch.setattr(G, "_raw_stream_key", lambda device: (device, 7))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def ask():
        return grouping_tables([3, 40], [1, 0], N1, K, 43, CUDA0)
    assert ask() is ask() and len(sent) == 1
    for k in ("GNF4_PINNED_RING", "GNF4_HOST_REUSE"):
        monkeypatch.setenv(k, "0")
        assert ask() is None
        monkeypatch.delenv(k)
    G._GROUPING[0], ring.full = None, True               # more integers than a slot holds
    assert ask() is None and G._GROUPING[0] is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ask() is None and len(sent) == 2


def test_off_by_default_on_a_cpu_and_what_it_does_not_serve(monkeypatch):
    before = dict(ONE_UPLOAD_STATS)
    assert grouping_tables([3, 4], [0, 1], N1, K, 7, CPU) is None and ONE_UPLOAD_STATS == before
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    for sizes, ids in (((3, 4), [0, 1]), ([3, 4], torch.tensor([0, 1])), ([3.0, 4], [0, 1]), ([3, 4], [torch.tensor(0), 1]), ([1, 1], [0, 1]),
                       ([3, 4], [0]), ([], []), ([0, 0], [0, 1]), ([0, 4], [0, 1]), ([-1, 4], [0, 1])):
        assert grouping_tables(sizes, ids, N1, K, 7, CPU) is None
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "")                 # empty is auto: off on a CPU
    before = dict(ONE_UPLOAD_STATS)
    assert grouping_tables([3, 4], [0, 1], N1, K, 7, CPU) is None and ONE_UPLOAD_STATS == before
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "yes")
    with pytest.raises(ValueError, match=r"expected auto \| 0 \| 1"):
        grouping_tables([3, 4], [0, 1], N1, K, 7, CPU)


@pytest.mark.parametrize("env", [None, "auto", ""])
def test_the_default_on_the_card_it_was_timed_on(monkeypatch, _launches, env):
    """``auto``: on for an RTX 5090, counted as the default's; off while the upload memo is wider than it ships, which is how a step says
    that it keeps its uploads (experts4bit-qlora's index cache), and on again after it."""
    if env is not None:
        monkeypatch.setenv("GNF4_ONE_UPLOAD", env)
    ask, five = ([3, 4], [0, 1], N1, K, 7, CPU), {"built": 0, "found": 0, "not_served": 0, "backward": 0, "auto": 0}

    def counts(call):
        before = dict(ONE_UPLOAD_STATS)
        got = call()
        return got, {k: v - before[k] for k, v in ONE_UPLOAD_STATS.items()}
    assert counts(lambda: grouping_tables(*ask)) == (None, five), "not on a CPU"
    monkeypatch.setattr(G, "_is_rtx_5090", lambda device: True)
    t, n = counts(lambda: grouping_tables(*ask))
    assert t.ids.tolist() == [0, 1] and n == {**five, "built": 1, "auto": 1} and grouping_found([3, 4], [0, 1], CPU) is t
    monkeypatch.setattr(G, "_UPLOAD_MEMO_SIZE", 9)
    assert counts(lambda: grouping_tables(*ask)) == (None, five) and grouping_found([3, 4], [0, 1], CPU) is None
    assert grouping_found(t, [0, 1], CPU) is t, "a backward still reads what its own forward left"
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    assert counts(lambda: grouping_tables(*ask)) == (t, {**five, "found": 1}), "a setting is not asked about the memo, nor counted as the default"
    monkeypatch.setattr(G, "_UPLOAD_MEMO_SIZE", 8)
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "0")
    assert counts(lambda: grouping_tables(*ask)) == (None, five), "0 is the way back"
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "auto")
    monkeypatch.setattr(G, "_ONE_UPLOAD_AUTO", False)
    assert counts(lambda: grouping_tables(*ask)) == (None, five)


def test_both_defaults_together_give_todays_bytes(monkeypatch, _launches):
    """Nothing set but the compact node, on what the kernels take for an RTX 5090: the same launches and bytes, and both counters move."""
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    old = _pass(monkeypatch, _launches, GROUPINGS, "0")
    monkeypatch.setattr(G, "_is_rtx_5090", lambda device: True)
    before = dict(ONE_UPLOAD_STATS), dict(nf4_qlora.ONE_WRITE_STATS)
    _same(old, _pass(monkeypatch, _launches, GROUPINGS, "auto"))
    upload, write = ({k: v - was[k] for k, v in now.items()} for now, was in zip((ONE_UPLOAD_STATS, nf4_qlora.ONE_WRITE_STATS), before))
    assert upload["auto"] == upload["built"] + upload["found"] + upload["not_served"] > upload["built"] > 0
    assert write["auto"] == write["2"] > 0 == write["1"]


def test_a_table_needs_its_height_and_a_lower_tile_builds_its_own(monkeypatch, _launches):
    (packed, absmax), a = STACKS[0], torch.randn(130, K).to(torch.bfloat16)
    t = build_group_tiles([130], 128, CPU)
    with pytest.raises(ValueError, match="needs the block_m"):
        G.gemm_4bit_grouped(a, packed, absmax, [130], [0], tiles=t)
    want = G.gemm_4bit_grouped(a, packed, absmax, [130], [0], block_m=64)
    monkeypatch.setattr(G, "prefill_fit", lambda block_m, *rest: (64, rest[2]))      # a card with little shared memory
    got = G.gemm_4bit_grouped(a, packed, absmax, [130], [0], block_m=128, tiles=t)
    assert torch.equal(_bits(want), _bits(got)) and _launches[0].calls[-1][1] == _launches[0].calls[-2][1]


@needs_card
@pytest.mark.parametrize("one_write", ["0", "1", "2"])
def test_on_a_card(monkeypatch, one_write):
    """The compiled kernels, with the adapters' blocks written either way and an id that repeats: same bytes as with both switches off, one
    upload a grouping where there were five, no synchronisation."""
    monkeypatch.undo()
    for k, v in (("NF4_QLORA_LORA_PATH", "padded"), ("NF4_QLORA_COMPACT_DELTA", "1"), ("NF4_QLORA_SINGLE_LADDER", "0"), ("GNF4_TRAIN_GEMM", "fused")):
        monkeypatch.setenv(k, v)
    stacks = [tuple(t.cuda() for t in s) for s in STACKS]
    groupings = [s for s in GROUPINGS if min(s[0]) > 0]

    def run(level, sync="default"):
        monkeypatch.setenv("GNF4_ONE_UPLOAD", level)
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", one_write if level == "1" else "0")
        _fresh()
        g, tape = torch.Generator().manual_seed(9), []
        tensors = [[torch.randn(*s, generator=g).to(torch.bfloat16).cuda() for s in ((sum(sizes), K), (E, R, K), (E, N1, R), (E, R, K), (E, N2, R),
                                                                                     (sum(sizes), N1), (sum(sizes), N2))] for sizes, _ in groupings]
        torch.cuda.synchronize()
        staged = G._ring(CUDA0).staged

        def watch(ids):                                   # a repeated id adds its adapters' gradients up in index_put_: not what is asked here
            torch.cuda.set_sync_debug_mode(sync if len(set(ids)) == len(ids) else "default")
        try:
            for (sizes, ids), (*w, g1, g2) in zip(groupings, tensors):
                watch(ids)
                a, A1, B1, A2, B2 = (t.requires_grad_(True) for t in w)
                up, down = fused_grouped_lora(a, *stacks[0], sizes, ids, A1, B1), fused_grouped_lora(a, *stacks[1], sizes, ids, A2, B2)
                tape.append(((up, g1), (down, g2), (a, A1, B1, A2, B2)))
            for (up, down, _), (_, ids) in zip(reversed(tape), reversed(groupings)):
                watch(ids)
                down[0].backward(down[1])
                up[0].backward(up[1])
        finally:
            torch.cuda.set_sync_debug_mode("default")
        return [_bits(t).cpu() for up, down, w in tape for t in (up[0], down[0], *(x.grad for x in w))], G._ring(CUDA0).staged - staged
    (old, sent_old), before = run("0"), ONE_UPLOAD_STATS["backward"]
    run("1")                                              # compile, and warm the allocator
    new, sent_new = run("1", "error")
    assert all(torch.equal(p, q) for p, q in zip(old, new))
    assert sent_new == len(groupings) < sent_old
    assert ONE_UPLOAD_STATS["backward"] - before == 2 * 2 * len(groupings), "both passes at 1, gate_up and down"


@needs_card
def test_on_an_rtx_5090_both_defaults_engage(monkeypatch):
    """Neither switch set, the compiled kernels: the bytes of both switches off, and the counters say that the default did it."""
    if not G._is_rtx_5090(CUDA0):
        pytest.skip("not an RTX 5090: both defaults are off here")
    monkeypatch.undo()
    for k, v in (("NF4_QLORA_LORA_PATH", "padded"), ("NF4_QLORA_COMPACT_DELTA", "1"), ("GNF4_TRAIN_GEMM", "fused")):
        monkeypatch.setenv(k, v)
    stack, (sizes, ids) = tuple(t.cuda() for t in STACKS[0]), GROUPINGS[0]

    def run():
        _fresh()
        g = torch.Generator().manual_seed(9)
        a, A, B, out = (torch.randn(*s, generator=g).to(torch.bfloat16).cuda() for s in ((sum(sizes), K), (E, R, K), (E, N1, R), (sum(sizes), N1)))
        leaves = [t.requires_grad_(True) for t in (a, A, B)]
        before = dict(ONE_UPLOAD_STATS), nf4_qlora.ONE_WRITE_STATS["auto"]
        y = fused_grouped_lora(a, *stack, sizes, ids, A, B)
        y.backward(out)
        counted = {k: v - before[0][k] for k, v in ONE_UPLOAD_STATS.items() if v != before[0][k]}
        return [_bits(t).cpu() for t in (y, *(t.grad for t in leaves))], counted, nf4_qlora.ONE_WRITE_STATS["auto"] - before[1]
    for k in ("GNF4_ONE_UPLOAD", "NF4_QLORA_ONE_WRITE"):
        monkeypatch.delenv(k, raising=False)
    got, counted, written = run()                       # built and read by the backward, not only asked for: a quiet fallback counts as not_served
    assert counted == ({"built": 1, "backward": 1, "auto": 1} if G._ONE_UPLOAD_AUTO else {}) and written == int(nf4_qlora._ONE_WRITE_AUTO != "0")
    for k in ("GNF4_ONE_UPLOAD", "NF4_QLORA_ONE_WRITE"):
        monkeypatch.setenv(k, "0")
    want, counted, written = run()
    assert counted == {} and written == 0 and all(torch.equal(p, q) for p, q in zip(want, got))
