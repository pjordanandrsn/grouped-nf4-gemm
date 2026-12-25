"""NF4_QLORA_ONE_WRITE: the compact node's padded blocks written once per slot (1), and no row index either (2).

The bar is the same BYTES (the sign of a zero included) as without the switch, for the output, every gradient and every operand
the products read, with the same strides; and fewer launches, which are counted here by operation. No time is read."""
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import nf4_grouped
import nf4_qlora
from nf4_qlora import ONE_WRITE_STATS, lora_delta_grouped
from test_compact_delta import CASES, DEVICES, _NEW_ORDER, _block_and_delta_together, _fresh, _most_blocks_live

LEVELS = ["1", "2"]
E, K, N, R = 8, 128, 96, 8
# One launch each on CUDA (read in torch 2.8.0 and 2.15.0). repeat_interleave(sizes) is a cumsum and a kernel.
LAUNCHES = {"zeros": 1, "new_zeros": 1, "zeros_like": 1, "index_copy_": 1, "index_put_": 1, "index": 1, "index_select": 1, "_to_copy": 1,
            "bmm": 1, "arange": 1, "mul": 1, "sub": 1, "add": 1, "cumsum": 1, "repeat_interleave": 2,
            "_jagged_to_padded_dense_forward": 1, "_padded_dense_to_jagged_forward": 1}
NONE = {"view", "transpose", "detach", "slice", "_unsafe_view", "alias", "lift_fresh", "expand", "empty", "tensor", "unbind", "reshape", "t"}


@pytest.fixture(autouse=True)
def _compact(monkeypatch):
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    monkeypatch.setenv("NF4_QLORA_SINGLE_LADDER", "0")
    monkeypatch.delenv("NF4_QLORA_ONE_WRITE", raising=False)
    _fresh()


def _bits(t):
    return t.detach().contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32).cpu()


class _Log(TorchDispatchMode):
    """Every operation's name, and every operand of a product with its bytes and layout."""

    def __init__(self):
        super().__init__()
        self.ops, self.products = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        self.ops.append(name)
        if name == "bmm":
            self.products.append([(tuple(t.shape), t.stride(), t.dtype, _bits(t.clone())) for t in args])
        return func(*args, **(kwargs or {}))

    @property
    def launches(self):
        unknown = set(self.ops) - set(LAUNCHES) - NONE
        assert not unknown, f"say how many launches these take: {unknown}"
        return sum(LAUNCHES.get(o, 0) for o in self.ops)


def _run(level, monkeypatch, sizes, eids, dev="cpu", ad_dtype=torch.bfloat16, scaling=1.0, zero_b=False, tensor_ids=False):
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
    _fresh()
    g = torch.Generator().manual_seed(11)
    a = torch.randn(sum(sizes), K, generator=g).to(torch.bfloat16)
    a[:, ::7] = -0.0                                      # zeros of both signs reach the products
    a = a.to(dev).requires_grad_(True)
    A = (torch.randn(E, R, K, generator=g) * 0.05).to(ad_dtype).to(dev).requires_grad_(True)
    B = (torch.randn(E, N, R, generator=g) * (0.0 if zero_b else 0.05)).to(ad_dtype).to(dev).requires_grad_(True)
    ids = torch.tensor(eids, device=dev) if tensor_ids else eids
    gout = torch.randn(sum(sizes), N, generator=g).to(ad_dtype).to(dev)
    log = _Log()
    with log:
        out = lora_delta_grouped(a, A, B, sizes, ids, scaling)
        out.backward(gout)
    return (out, a.grad, A.grad, B.grad), log


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sizes,eids", CASES + [([40, 1, 1, 0, 2], [6, 0, 3, 1, 2])])
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("how", [{}, {"scaling": 2.0}, {"zero_b": True}, {"tensor_ids": True}])
def test_the_same_bytes_and_the_same_products(monkeypatch, level, dev, sizes, eids, ad_dtype, how):
    old, log0 = _run("0", monkeypatch, sizes, eids, dev, ad_dtype, **how)
    before = dict(ONE_WRITE_STATS)
    new, log1 = _run(level, monkeypatch, sizes, eids, dev, ad_dtype, **how)
    assert ONE_WRITE_STATS[level] == before[level] + 1, "the switch did not reach this call"
    for name, o, n in zip(("out", "d_a", "d_A", "d_B"), old, new):
        assert o.dtype == n.dtype and o.shape == n.shape and o.stride() == n.stride(), name
        assert torch.equal(_bits(o), _bits(n)), name
    assert len(log0.products) == len(log1.products) == 6
    for i, (p, q) in enumerate(zip(log0.products, log1.products)):
        for x, y in zip(p, q):
            assert x[:3] == y[:3] and torch.equal(x[3], y[3]), f"product {i} reads other bytes or another layout"


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("order", [("0", "1", "0", "2"), ("2", "1", "2", "0"), ("1", "0", "2", "1")])
def test_the_switch_may_change_between_any_two_calls(monkeypatch, dev, order):
    """Read at every call. Two deltas of one grouping (they share a plan on CUDA) and their backwards, the switch set anew before each of
    the four: the bytes are those of a run without it. A backward pads as its own forward did."""
    sizes, eids, g = [5, 2, 0, 7], [2, 0, 1, 3], torch.Generator().manual_seed(3)
    x = torch.randn(14, K, generator=g).to(torch.bfloat16).to(dev)
    ad = [torch.randn(*shape, generator=g).to(torch.bfloat16).to(dev) for shape in ((E, R, K), (E, N, R), (E, R, K), (E, N, R))]
    gout = torch.randn(14, N, generator=g).to(torch.bfloat16).to(dev)

    def step(levels):
        _fresh()
        a, *w = (t.clone().requires_grad_(True) for t in (x, *ad))
        outs = []
        for level, pair in zip(levels[:2], (w[:2], w[2:])):
            monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
            outs.append(lora_delta_grouped(a, *pair, sizes, eids))
        for level, out in zip(levels[2:], reversed(outs)):
            monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
            out.backward(gout)
        return [_bits(t) for t in (*outs, a.grad, *(t.grad for t in w))]
    want = step(("0",) * 4)
    before = ONE_WRITE_STATS["1"] + ONE_WRITE_STATS["2"]
    for got in (step(order), step(order)):
        assert all(torch.equal(p, q) for p, q in zip(want, got))
    assert ONE_WRITE_STATS["1"] + ONE_WRITE_STATS["2"] - before == 2 * sum(level != "0" for level in order[:2])


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs a CUDA allocator and stream")
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_on_a_card_no_sync_and_no_higher_peak(monkeypatch, level, ad_dtype):
    """Level 1 may add the groups' starts to the peak; level 2 also torch's unused buffer of the real rows."""
    def peak(v):
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", v)
        for _ in range(2):                             # the second pass is the one read: the pinned ring exists by then
            _fresh()
            a = torch.randn(74, 512, device="cuda").to(torch.bfloat16).requires_grad_(True)
            A, B = (torch.randn(*s, device="cuda", dtype=ad_dtype, requires_grad=True) for s in ((16, 16, 512), (16, 512, 16)))
            gout = torch.randn(74, 512, device="cuda", dtype=ad_dtype)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.set_sync_debug_mode("error")
            try:
                lora_delta_grouped(a, A, B, [60] + [2] * 7, list(range(8))).backward(gout)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            top = torch.cuda.max_memory_allocated() - base
        return top
    room = 1024 + (0 if level == "1" else 74 * 512 * torch.empty(0, dtype=ad_dtype).element_size())
    assert peak(level) <= peak("0") + room


def test_launches_saved():
    """Three a forward and backward at level 1 (three padded blocks); at level 2 also the eleven that build the row index."""
    with pytest.MonkeyPatch.context() as mp:
        for k, v in (("NF4_QLORA_LORA_PATH", "padded"), ("NF4_QLORA_COMPACT_DELTA", "1"), ("NF4_QLORA_SINGLE_LADDER", "0")):
            mp.setenv(k, v)
        for ad_dtype in (torch.bfloat16, torch.float32):
            logs = [_run(level, mp, [5, 2, 1, 7], [2, 0, 3, 1], ad_dtype=ad_dtype)[1] for level in ("0", *LEVELS)]
            n0, n1, n2 = (log.launches for log in logs)
            assert (n0 - n1, n1 - n2) == (3, 11), (n0, n1, n2)
            assert [log.ops.count("_jagged_to_padded_dense_forward") for log in logs] == [0, 3, 3]
            assert [log.ops.count("_padded_dense_to_jagged_forward") for log in logs] == [0, 0, 2]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_no_second_block(monkeypatch, level, ad_dtype):
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
    assert _most_blocks_live(_NEW_ORDER, ad_dtype, monkeypatch) == 1
    assert _block_and_delta_together(_NEW_ORDER, ad_dtype, monkeypatch) is False


def test_what_stays_for_the_backward(monkeypatch):
    """Level 1 adds the groups' starts; level 2 has them instead of the row index."""
    def saved(level):
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
        got = []
        a, A, B = (torch.randn(*s, requires_grad=True) for s in ((15, K), (E, R, K), (E, N, R)))
        with torch.autograd.graph.saved_tensors_hooks(lambda t: got.append((tuple(t.shape), t.dtype)) or t, lambda t: t):
            lora_delta_grouped(a, A, B, [5, 2, 1, 7], [2, 0, 3, 1])
        return got
    s0, s1, s2 = (saved(v) for v in ("0", *LEVELS))
    starts, flat = ((5,), torch.int32), ((15,), torch.int64)
    assert flat in s0 and s1 == s0 + [starts] and s2 == [t for t in s0 if t != flat] + [starts]


def test_off_by_default_on_a_cpu_and_only_the_compact_node_reads_it(monkeypatch):
    before = dict(ONE_WRITE_STATS)
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "0")
    a, A, B = torch.randn(3, K), torch.randn(E, R, K), torch.randn(E, N, R)
    lora_delta_grouped(a, A, B, [1, 2], [0, 1])
    monkeypatch.delenv("NF4_QLORA_ONE_WRITE")
    lora_delta_grouped(a, A, B, [1, 2], [0, 1])
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "2")
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "0")
    lora_delta_grouped(a, A, B, [1, 2], [0, 1])
    assert ONE_WRITE_STATS == before


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_each_padded_block_is_the_zero_filled_one(monkeypatch, level, ad_dtype):
    """The operation itself against a zero fill and a copy, bit by bit, outside any dispatch mode (one drops a -0.0 padding value)."""
    op, seen = nf4_qlora._JAGGED_TO_PADDED, []

    def checked(rows, starts, widest, *pad):
        got, at = op(rows, starts, widest, *pad), starts[0].tolist()
        want = torch.zeros(len(at) - 1, widest[0], rows.shape[1], dtype=rows.dtype)
        for i, (p, q) in enumerate(zip(at, at[1:])):
            want[i, :q - p] = rows[p:q]
        assert torch.equal(_bits(got), _bits(want))
        seen.append(tuple(got.shape))
        return got
    monkeypatch.setattr(nf4_qlora, "_JAGGED_TO_PADDED", checked)
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
    a, A, B = (torch.randn(*s).to(d).requires_grad_(True) for s, d in (((15, K), torch.bfloat16), ((E, R, K), ad_dtype), ((E, N, R), ad_dtype)))
    lora_delta_grouped(a, A, B, [5, 2, 1, 7], [2, 0, 3, 1]).sum().backward()
    assert seen == [(4, 7, K), (4, 7, N), (4, 7, K)]


@pytest.mark.parametrize("dev", DEVICES)
def test_groupings_and_levels_that_look_alike(monkeypatch, dev):
    """As many groups and rows, the same ids, the rows cut elsewhere; and the levels in turn. Nothing is cleared between the calls."""
    x = torch.randn(15, K, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16).to(dev)
    A, B = (torch.randn(*s, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16).to(dev) for s in ((E, R, K), (E, N, R)))
    ask = [(sizes, level) for level in ("0", "1", "2", "1", "0", "2", "0") for sizes in ([5, 2, 1, 7], [7, 5, 2, 1], [7, 1, 5, 2])]
    got = []
    for sizes, level in ask:
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
        got.append(_bits(lora_delta_grouped(x, A, B, sizes, [2, 0, 3, 1])))
    for i, (sizes, _) in enumerate(ask):
        assert torch.equal(got[i], got[i % 3]), ask[i]
    keys = [nf4_qlora._single_plan_key([5, 2], [0, 1], "stream", ladder, once) for ladder, once in ((False, 0), (True, 0), (False, 1), (False, 2))]
    assert len(set(keys)) == 4


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("level", ["0", *LEVELS])
@pytest.mark.parametrize("eids", [[2, 0, 1, 3], [2, 0, 2, 3]])
def test_a_second_gradient_is_the_plain_bodys(monkeypatch, dev, level, eids):
    """``create_graph=True``: the first gradients keep their bytes and the second ones are those of autograd's own body. The node saves a
    product that autograd takes for a constant; until this test, second gradients missed what runs through it, in silence."""
    def grads(compact, level):
        monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", compact)
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
        _fresh()
        g = torch.Generator().manual_seed(5)
        leaves = [torch.randn(*s, generator=g, dtype=torch.float64).to(dev).requires_grad_(True) for s in ((14, K), (E, R, K), (E, N, R))]
        out = lora_delta_grouped(*leaves, [5, 2, 0, 7], eids)
        plain = torch.autograd.grad((out ** 2).sum(), leaves, retain_graph=True)
        first = torch.autograd.grad((out ** 2).sum(), leaves, create_graph=True)
        assert all(torch.equal(p, q) for p, q in zip(plain, first))
        return first, torch.autograd.grad(sum((t ** 2).sum() for t in first), leaves)
    want, got = grads("0", "0"), grads("1", level)
    for p, q in zip((*want[0], *want[1]), (*got[0], *got[1])):
        assert torch.allclose(p, q, rtol=1e-10, atol=0)


def test_the_plan_for_ids_that_live_on_the_device():
    """No host ids: the non-empty groups' ids are taken on the device. On a CPU ``lora_delta_grouped`` never asks for this."""
    ids = torch.tensor([6, 0, 3, 1, 2])
    for level in (1, 2):
        eid, starts, distinct = nf4_qlora._one_write_plan([40, 1, 2], [0, 2, 4], None, ids, 40, level, torch.device("cpu"))
        assert eid.tolist() == [6, 3, 2] and starts.starts.tolist() == [0, 40, 41, 43] and distinct is False
        assert (starts.flat is None) == (level == 2)
        assert level == 2 or starts.flat.tolist() == [*range(40), 40, 80, 81]


def test_what_it_refuses(monkeypatch):
    a, A, B = torch.randn(4, K), torch.randn(E, R, K), torch.randn(E, N, R)
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "yes")
    with pytest.raises(ValueError, match=r"expected auto \| 0 \| 1 \| 2"):
        lora_delta_grouped(a, A, B, [2, 2], [0, 1])
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "0")         # nobody reads it
    lora_delta_grouped(a, A, B, [2, 2], [0, 1])
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "")              # empty is auto: off on a CPU
    before = dict(ONE_WRITE_STATS)
    lora_delta_grouped(a, A, B, [2, 2], [0, 1])
    assert ONE_WRITE_STATS == before
    for level in LEVELS:
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", level)
        for rows in (3, 5):               # fewer or more rows than the groups hold
            with pytest.raises(ValueError, match="the groups hold 4 rows"):
                lora_delta_grouped(torch.randn(rows, K), A, B, [2, 2], [0, 1])
    monkeypatch.setattr(nf4_qlora, "_one_write_ops", lambda device_type: False)      # an older torch, or a build without the kernels
    with pytest.raises(RuntimeError, match="unset it"):
        lora_delta_grouped(a, A, B, [2, 2], [0, 1])


@pytest.mark.parametrize("env", [None, "auto", ""])
def test_the_default_on_the_card_it_was_timed_on(monkeypatch, env):
    """``auto``: the constant's level on an RTX 5090, counted as the default's; the plain body on any other card, with a torch that lacks
    the operation, and under ``0``. The bytes are the same in every case."""
    if env is not None:
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", env)
    leaves = [torch.randn(*s, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16) for s in ((14, K), (E, R, K), (E, N, R))]

    def run():
        a, A, B = (t.clone().requires_grad_(True) for t in leaves)
        before = dict(ONE_WRITE_STATS)
        out = lora_delta_grouped(a, A, B, [5, 2, 7], [2, 0, 3])
        out.float().pow(2).sum().backward()
        return [_bits(t) for t in (out, a.grad, A.grad, B.grad)], {k: v - before[k] for k, v in ONE_WRITE_STATS.items()}
    want, counts = run()
    assert set(counts.values()) == {0}, "not on a CPU"
    monkeypatch.setattr(nf4_grouped, "_is_rtx_5090", lambda device: True)
    for level in ("2", "1", "0"):
        monkeypatch.setattr(nf4_qlora, "_ONE_WRITE_AUTO", level)
        got, counts = run()
        assert all(torch.equal(p, q) for p, q in zip(want, got))
        assert counts == {"1": int(level == "1"), "2": int(level == "2"), "auto": int(level != "0")}
    monkeypatch.setattr(nf4_qlora, "_ONE_WRITE_AUTO", "2")
    monkeypatch.setattr(nf4_qlora, "_one_write_ops", lambda device_type: False)
    assert set(run()[1].values()) == {0}, "a torch without the operation: in silence"
    monkeypatch.undo()
    monkeypatch.setattr(nf4_grouped, "_is_rtx_5090", lambda device: True)
    for k, v in (("NF4_QLORA_LORA_PATH", "padded"), ("NF4_QLORA_COMPACT_DELTA", "1"), ("NF4_QLORA_ONE_WRITE", "0")):
        monkeypatch.setenv(k, v)
    assert set(run()[1].values()) == {0}, "0 is the way back"
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "2")
    assert run()[1] == {"1": 0, "2": 1, "auto": 0}, "a setting is not counted as the default"


def test_a_block_past_32_bit_indexing_keeps_todays_body(monkeypatch):
    monkeypatch.setenv("NF4_QLORA_ONE_WRITE", "1")
    shape = torch.empty(2048, 1).expand(2048, 2 ** 20)          # 2 x 1024 x 2**20 = 2**31 elements, none allocated
    assert nf4_qlora._one_write_level(shape, torch.empty(1, 1, 1), [1024, 1024], 1024) == 0
    assert nf4_qlora._one_write_level(shape[:, :2 ** 20 - 1], torch.empty(1, 1, 1), [1024, 1024], 1024) == 1
    assert nf4_qlora._one_write_level(shape[:, :1], torch.empty(1, 1, 1).expand(1, 2 ** 20, 1), [1024, 1024], 1024) == 0   # the delta's side
