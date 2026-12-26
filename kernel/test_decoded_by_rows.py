# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``GNF4_DECODED_FROM_ROWS`` (long training calls on the decoded route) and the decoded route's tile tables.

The bar: off is today's path, launch for launch; on, the sizes alone choose the route, and forward, recompute and backward agree; one grouping
sends its table once, however many layers a model has, and a table never serves another grouping. The kernels are replaced here by references
that read their rows through the tables they are handed, so a wrong table gives a wrong result. The shipped kernel in the interpreter is
test_nf4_decoded_interp.py's. No time is read."""
import random
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton", reason="the routes need triton (Linux-only dependency)")

import nf4_grouped as G
import nf4_qlora
import nf4_route as R
from nf4_grouped import ONE_UPLOAD_STATS, build_group_tiles, dequant_ref
from nf4_pack_ref import make_stack
from nf4_qlora import FusedGroupedNf4, fused_grouped_lora

CPU = torch.device("cpu")
E, K, N1, N2, RANK = 32, 128, 192, 128, 4
STACKS = make_stack(E, N1, K, seed=1), make_stack(E, N2, K, seed=2)
LONG, SHORT = [130, 1, 300, 90, 260, 7, 129, 128] * 3, [4, 1, 9, 2, 5, 7, 12, 3] * 3          # 24 groups: above the dense route's 16
IDS = random.Random(3).sample(range(E), 24)
needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _fused(backward):
    def launch(calls, grid, x, packed, absmax, out, lut, row0, rows, group, ids, K, N, *_, **config):
        calls.append(("fused", backward, grid, [t.tolist() for t in (row0, rows, group, ids)], config))
        for r, n, g in zip(row0.tolist(), rows.tolist(), group.tolist()):
            w = dequant_ref(packed[int(ids[g])], absmax[int(ids[g])], N, K)
            out[r:r + n] = (x[r:r + n].float() @ (w if backward else w.t())).to(out.dtype)
    return launch


def _decoded(calls, grid, x, W, out, row0, rows, group, first, n_out, inner, s_x, s_g, s_r, s_j, s_out, **config):
    calls.append(("decoded", s_j == 1, grid, [t.tolist() for t in (row0, rows, group)] + [first], config))
    assert len(row0) == len(rows) == len(group) == grid[0] and (s_x, s_out) == (x.stride(0), out.stride(0))
    w = W.as_strided((W.shape[0], inner, n_out), (s_g, s_r, s_j)).float()
    for r, n, g in zip(row0.tolist(), rows.tolist(), group.tolist()):
        assert 0 <= g - first < W.shape[0], "a tile of another chunk"
        out[r:r + n] = (x[r:r + n].float() @ w[g - first]).to(out.dtype)


class _Launch:
    def __init__(self, calls, body):
        self.calls, self.body = calls, body

    def __getitem__(self, grid):
        return lambda *a, **k: self.body(self.calls, grid, *a, **k)


@pytest.fixture(autouse=True)
def calls(monkeypatch):
    for k in ("GNF4_TRAIN_GEMM", "GNF4_DECODED_FROM_ROWS", "GNF4_DECODED_MAX_BYTES", "GNF4_ONE_UPLOAD", "GNF4_HOST_REUSE", "GNF4_DGRAD_TILE_RULE",
              "NF4_QLORA_ONE_WRITE", "NF4_QLORA_COMPACT_DELTA"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    made = []
    monkeypatch.setattr(G, "_gemm_nf4_grouped_launch", _Launch(made, _fused(False)))
    monkeypatch.setattr(G, "_dgrad_nf4_grouped_launch", _Launch(made, _fused(True)))
    monkeypatch.setattr(R, "_grouped_bf16_gemm_launch", _Launch(made, _decoded))
    monkeypatch.setattr(R, "dequant_groups", lambda B, A, ids, N, K: torch.stack([dequant_ref(B[e], A[e], N, K).to(torch.bfloat16) for e in ids.tolist()]))
    _fresh()
    return made


def _fresh():
    G._GROUPING[0] = None
    for memo in (R._DEC_TABLES, G._TILE_MEMO, G._UPLOAD_MEMO, G._UPLOAD_FAST.entries, nf4_qlora._PLAN_MEMO):
        memo.clear()
    R.DEC_TABLE_STATS.update(built=0, found=0)


def _bits(t):
    return t.detach().contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32).clone()


def _layer(a, w, sizes, ids):
    """gate_up and down of one layer on the same rows, as one tensor."""
    return torch.cat([fused_grouped_lora(a, *stack, sizes, ids, A, B) for stack, (A, B) in zip(STACKS, w)], 1)


def _model(groupings, keep=0, seed=9):
    """Every layer forward, then backward in reverse; all but the first ``keep`` layers under a checkpoint, which runs them again there."""
    from torch.utils.checkpoint import checkpoint
    g, tape = torch.Generator().manual_seed(seed), []
    for i, (sizes, ids) in enumerate(groupings):
        a, *w = (torch.randn(*s, generator=g).to(torch.bfloat16).requires_grad_(True)
                 for s in ((sum(sizes), K), (E, RANK, K), (E, N1, RANK), (E, RANK, K), (E, N2, RANK)))
        w = w[:2], w[2:]
        y = _layer(a, w, sizes, ids) if i < keep else checkpoint(_layer, a, w, sizes, ids, use_reentrant=False)
        tape.append((y, a, w))
    out = []
    for y, a, w in reversed(tape):
        y.backward(torch.randn(y.shape, generator=g).to(y.dtype))
        out += [_bits(t) for t in (y, a.grad, *(t.grad for p in w for t in p))]
    return out


def _same(p, q):
    return len(p) == len(q) and all(torch.equal(x, y) for x, y in zip(p, q))


# ------------------------------------------------------------------------------------------------ the choice
def test_off_is_todays_path(monkeypatch, calls):
    want = _model([(LONG, IDS), (SHORT, IDS)])
    old = calls[:]
    assert {c[0] for c in old} == {"fused"}
    for v in ("off", "0", "", " OFF "):
        monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", v)
        del calls[:]
        _fresh()
        assert _same(want, _model([(LONG, IDS), (SHORT, IDS)])) and calls == old and R.DEC_TABLE_STATS == {"built": 0, "found": 0}


@pytest.mark.parametrize("keep", [0, 2])
def test_on_the_long_calls_decode_first_and_every_pass_agrees(monkeypatch, calls, keep):
    monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", "on")
    assert sum(LONG) >= R.DECODED_FROM_ROWS * len(LONG) and sum(SHORT) < len(SHORT) * 8
    for sizes, route in ((LONG, "decoded"), (SHORT, "fused")):
        del calls[:]
        _fresh()
        _model([(sizes, IDS)], keep)
        assert [c[0] for c in calls] == [route] * len(calls)
        assert [c[1] for c in calls] == [False] * (2 if keep else 4) + [True] * 2             # forward, recompute if any, backward


def test_the_rows_that_decide():
    ask = R.route_by_rows
    for least, value in ((128, "on"), (50, "50")):
        with pytest.MonkeyPatch.context() as m:
            m.setenv("GNF4_DECODED_FROM_ROWS", value)
            m.delenv("GNF4_TRAIN_GEMM", raising=False)
            assert R.decoded_from_rows() == least
            assert (ask("fused", 100, least * 100 - 1), ask("fused", 100, least * 100)) == ("fused", "decoded")
            assert ask("fused", 0, 0) == "fused"
            for route in ("dense", "grouped_mm", "decoded"):                              # what auto chose for another reason stands
                assert ask(route, 100, 10**6) == route
            m.setenv("GNF4_TRAIN_GEMM", "fused")                                          # and so does an explicit route
            assert ask("fused", 100, 10**6) == "fused"
            m.setenv("GNF4_TRAIN_GEMM", " Auto ")
            assert ask("fused", 100, 10**6) == "decoded"


@pytest.mark.parametrize("value", ["1", "yes", "-5", "12.5", "auto", "²"])
def test_a_value_it_does_not_know_raises(monkeypatch, value):
    monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", value)
    with pytest.raises(ValueError, match="GNF4_DECODED_FROM_ROWS"):
        R.route_by_rows("fused", 4, 4)


@pytest.mark.parametrize("sizes,route", [(LONG, "decoded"), (SHORT, "fused")])
def test_a_backward_whose_caller_set_the_route(monkeypatch, calls, sizes, route):
    """experts4bit-qlora's ``engines/down_skip.py`` runs the backward with a context of its own and ``train_gemm_route``'s answer in it."""
    monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", "on")
    packed, absmax = STACKS[0]
    a, g = (torch.randn(sum(sizes), n).to(torch.bfloat16) for n in (K, N1))
    a.requires_grad_(True)
    FusedGroupedNf4.apply(a, packed, absmax, sizes, IDS).backward(g)
    ctx = SimpleNamespace(needs_input_grad=(True,) + (False,) * 6, dgrad_kernel=True, weights_fn=None, packed=packed, absmax=absmax,
                          sizes=sizes, expert_ids=IDS, route=R.train_gemm_route(CPU, len(sizes)))
    assert ctx.route == "fused" and torch.equal(FusedGroupedNf4.backward(ctx, g)[0], a.grad)
    assert {c[0] for c in calls} == {route}


# ------------------------------------------------------------------------------------------------ the tables
def _groupings(n, seed=0):
    rng = random.Random(seed)
    return [([rng.randint(1, 40) for _ in range(20)], rng.sample(range(E), 20)) for _ in range(n)]


@pytest.mark.parametrize("keep", [0, 16, 48])
def test_a_models_layers_send_one_table_each(monkeypatch, keep):
    """48 layers of two projections, today's Qwen3-30B-A3B: with 64 plans kept, one per projection, every backward built most of them again."""
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "decoded")
    sent = []
    real = R.to_device_i32
    monkeypatch.setattr(R, "to_device_i32", lambda seqs, dev: (sent.append(len(seqs)), real(seqs, dev))[1])
    _model(_groupings(48), keep)
    calls = 2 * (2 * 48 + 48 - keep)
    assert sent == [4] * 48 and R.DEC_TABLE_STATS == {"built": 48, "found": calls - 48}


@pytest.mark.parametrize("env", [{}, {"NF4_QLORA_COMPACT_DELTA": "1"}, {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_ONE_WRITE": "2"}])
@pytest.mark.parametrize("cap", [None, 3 * N1 * K * 2])
def test_one_upload_serves_this_route_and_the_adapters(monkeypatch, calls, env, cap):
    for k, v in dict(env, GNF4_TRAIN_GEMM="decoded").items():
        monkeypatch.setenv(k, v)
    if cap:
        monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", str(cap))
    groupings = [(LONG, IDS), (SHORT, IDS)] + _groupings(4)
    want, old = _model(groupings, 3), calls[:]
    del calls[:]
    _fresh()
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    before = dict(ONE_UPLOAD_STATS)

    def refuse(*_):
        raise AssertionError("a table sent beside the one upload")
    monkeypatch.setattr(R, "to_device_i32", refuse)
    assert _same(want, _model(groupings, 3)) and calls == old
    made = {k: ONE_UPLOAD_STATS[k] - before[k] for k in ("built", "found", "not_served")}
    assert made == {"built": 6 + 2, "found": 6 + 4, "not_served": 0}, "one a layer pass; the last layer's recompute finds its forward's"
    assert R.DEC_TABLE_STATS == {"built": 0, "found": 0}


def test_the_chunks_share_the_table_and_move_no_bit(monkeypatch, calls):
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "decoded")
    want = _model([(LONG, IDS)], 1)
    assert [c[3][-1] for c in calls] == [0] * 4 and R.DEC_TABLE_STATS["built"] == 1
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", str(7 * N1 * K * 2))                      # 7 groups a chunk in one projection, 10 in the other
    del calls[:]
    _fresh()
    assert _same(want, _model([(LONG, IDS)], 1)) and R.DEC_TABLE_STATS["built"] == 1
    up, down = [0, 7, 14, 21], [0, 10, 20]
    assert [c[3][-1] for c in calls] == up + down + down + up


@pytest.mark.parametrize("sizes", [LONG, SHORT, [0, 5, 0, 0, 33], [40, 0], [1], [64, 65, 63]])
def test_the_table_and_the_spans(sizes):
    present = [i for i, n in enumerate(sizes) if n]
    for bm in (32, 64):
        row0, rows, group = R._m_tiles(sizes, bm)
        want = [c.tolist() for c in build_group_tiles([sizes[i] for i in present], bm, "cpu")]
        assert [row0, rows, group] == want[:2] + [[present[g] for g in want[2]]]
        for per_chunk in (1, 2, 3, 100):
            spans = R.decoded_spans(sizes, 8, 64, bm, per_chunk * 8 * 64 * 2)
            assert [t for _, _, t0, t1 in spans for t in range(t0, t1)] == list(range(len(group))), "every tile once, in order"
            assert all(t1 > t0 and all(g0 <= g < g1 for g in group[t0:t1]) for g0, g1, t0, t1 in spans)


def _sent():
    return R.DEC_TABLE_STATS["built"]


def test_a_table_serves_its_own_grouping_only(monkeypatch):
    def ask(sizes, ids, bm=32):
        t, e = R._decoded_table(sizes, ids, [int(n) for n in sizes], bm, CPU)
        assert [c.tolist() for c in t] == [c for c in R._m_tiles([int(n) for n in sizes], bm)] and e.tolist() == [int(i) for i in ids]
        return t
    first = ask([40, 3], [1, 0])
    assert ask([40, 3], [1, 0]) == first and ask(torch.tensor([40, 3]), torch.tensor([1, 0])) == first and _sent() == 1
    ask([40, 3], [0, 1])
    ask([3, 40], [1, 0])
    ask([40, 3], [1, 0], 64)
    assert _sent() == 4
    key = R._tile_memo_key
    monkeypatch.setattr(R, "_tile_memo_key", lambda *a: (*key(*a), "another stream"))
    ask([40, 3], [1, 0])
    ask([40, 3], [1, 0])
    assert _sent() == 5 and len(R._DEC_TABLES) == 5
    monkeypatch.setattr(R, "_tile_memo_key", lambda *a: None)                              # under capture: neither read nor kept
    ask([40, 3], [1, 0])
    ask([40, 3], [1, 0])
    assert _sent() == 7 and len(R._DEC_TABLES) == 5
    monkeypatch.setattr(R, "_tile_memo_key", key)
    monkeypatch.setenv("GNF4_HOST_REUSE", "0")
    ask([40, 3], [1, 0])
    assert _sent() == 8 and len(R._DEC_TABLES) == 5


def test_the_oldest_table_goes_first(monkeypatch):
    monkeypatch.setattr(R, "_DEC_TABLES_MAX", 3)

    def ask(n):
        R._decoded_table([n], [0], [n], 32, CPU)
    for n in (1, 2, 3, 1, 4):                                                              # 1 was asked for again, so 2 goes
        ask(n)
    assert _sent() == 4 and [k[0][0] for k in R._DEC_TABLES] == [(3,), (1,), (4,)]
    ask(1)
    assert _sent() == 4
    ask(2)
    assert _sent() == 5 and len(R._DEC_TABLES) == 3


@pytest.mark.parametrize("bm", [16, 32, 64, 128])
def test_the_one_upload_is_read_at_its_own_height_only(monkeypatch, bm):
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    t = G.grouping_tables(LONG, IDS, N1, K, sum(LONG), CPU)
    got, ids = R._decoded_table(LONG, IDS, LONG, bm, CPU)
    assert tuple(c.tolist() for c in got) == R._m_tiles(LONG, bm) and ids.tolist() == IDS
    assert R.DEC_TABLE_STATS["built"] == int(bm != t.block_m)


def test_a_table_of_the_other_route_is_not_taken(monkeypatch, calls):
    """The route changes between two calls of one grouping: each builds the table it needs, and a fused backward that is handed the decoded
    route's upload takes the ids from it and builds its own tiles."""
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "1")
    a, g = torch.randn(sum(LONG), K).to(torch.bfloat16), torch.randn(sum(LONG), N1).to(torch.bfloat16)
    for order in (("fused", "decoded", "fused"), ("decoded", "fused", "decoded")):
        _fresh()
        for route in order:
            monkeypatch.setenv("GNF4_TRAIN_GEMM", route)
            x = a.clone().requires_grad_(True)
            y = FusedGroupedNf4.apply(x, *STACKS[0], LONG, IDS)
            t = G._GROUPING[0]
            assert (t.config is None, t.backward is None) == (route == "decoded",) * 2
            y.backward(g)
            assert {c[0] for c in calls} == {route}
            del calls[:]
    ctx = SimpleNamespace(needs_input_grad=(True,) + (False,) * 6, dgrad_kernel=True, weights_fn=None, packed=STACKS[0][0], absmax=STACKS[0][1],
                          sizes=G._GROUPING[0], expert_ids=IDS, route="fused")
    got = FusedGroupedNf4.backward(ctx, g)[0]
    ctx.sizes = LONG
    monkeypatch.setenv("GNF4_ONE_UPLOAD", "0")
    assert torch.equal(got, FusedGroupedNf4.backward(ctx, g)[0]) and calls[0] == calls[1] and calls[0][0] == "fused"


# ------------------------------------------------------------------------------------------------ on a card
@needs_card
@pytest.mark.parametrize("sizes", [LONG, SHORT])
def test_on_a_card(monkeypatch, sizes):
    """The compiled kernels: short calls keep the fused route's bytes; long ones the decoded route's, whichever way the table is sent and
    however the call is cut."""
    monkeypatch.undo()
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    if R.train_gemm_route(torch.device("cuda", 0), len(sizes)) != "fused":
        pytest.skip("auto does not take the fused kernels on this card")
    stacks = [tuple(t.cuda() for t in s) for s in STACKS]
    g = torch.Generator().manual_seed(4)
    a, g1, g2 = (torch.randn(sum(sizes), n, generator=g).to(torch.bfloat16).cuda() for n in (K, N1, N2))

    def run(**env):
        for k in ("GNF4_TRAIN_GEMM", "GNF4_DECODED_FROM_ROWS", "GNF4_DECODED_MAX_BYTES", "GNF4_ONE_UPLOAD"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        _fresh()
        out = []
        for stack, grad in zip(stacks, (g1, g2)):
            x = a.clone().requires_grad_(True)
            y = FusedGroupedNf4.apply(x, *stack, sizes, IDS)
            y.backward(grad)
            out += [_bits(y).cpu(), _bits(x.grad).cpu()]
        return out
    want = run(GNF4_TRAIN_GEMM="decoded" if sizes is LONG else "fused")
    before = dict(R.ROUTE_STATS)
    for extra in ({}, {"GNF4_ONE_UPLOAD": "1"}, {"GNF4_DECODED_MAX_BYTES": str(7 * N1 * K * 2)}):
        assert _same(want, run(GNF4_DECODED_FROM_ROWS="on", **extra)), extra
    took = R.ROUTE_STATS["decoded_fwd"] - before["decoded_fwd"], R.ROUTE_STATS["decoded_dgrad"] - before["decoded_dgrad"]
    assert took == ((6, 6) if sizes is LONG else (0, 0))
