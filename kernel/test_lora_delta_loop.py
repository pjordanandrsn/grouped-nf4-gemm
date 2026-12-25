"""The per-expert loop of the LoRA delta as one autograd node (``_LoopDelta``), against the plain autograd loop it replaced.

The bar is the BITS, not ``torch.equal``: a negative zero counts as different. The old body stays in the module as
``_lora_delta_loop_reference``. What the node is for is tested too: its backward writes a whole block a fixed number of times,
where the old one did so once per expert, and it holds no more between forward and backward and peaks no higher. Times need a GPU and are
not read here. A changed bit prints a line that starts with ``BITS CHANGED``, which ``bench/loop-node/oln_box.py`` counts in this file's log.
"""
import re

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import checkpoint

import nf4_qlora
from nf4_qlora import _lora_delta_grouped_loop, _lora_delta_loop_reference, lora_delta_grouped
from test_lora_delta_pad_buckets import CASES, DEVICES, DTYPES, _inputs, _run

CUDA = torch.cuda.is_available()
NAMES = ("out", "d_a", "d_A", "d_B")
ALL = CASES + [
    ([0, 0, 40, 0], [0, 1, 2, 3]),                       # one expert only, among empty ones
    ([0, 1, 0], [2, 0, 1]),                              # one row in all
    ([1] * 9, [8, 0, 7, 1, 6, 2, 5, 3, 4]),              # one row each, in no order
    ([7, 3, 5, 2, 9], [2, 0, 2, 1, 2]),                  # an id three times: the order of the sum shows
    ([57], [0]),                                         # one group: autograd keeps a negative zero that a sum would lose
]

WANTS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]                  # which of the rows and the two adapters train


def _bits(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _equal(x, y):
    return x is y is None or None not in (x, y) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(_bits(x), _bits(y))


def _same(run):
    """``run(body)`` gives the output and the gradients. The node's are the old body's, bit for bit. When they are not, the old body runs again:
    only a tensor that it repeats says something about the node."""
    got, want = run(_lora_delta_grouped_loop), run(_lora_delta_loop_reference)
    other = [i for i, (x, y) in enumerate(zip(got, want, strict=True)) if not _equal(x, y)]
    if other:
        again = run(_lora_delta_loop_reference)
        changed = [NAMES[i] for i in other if _equal(again[i], want[i])]
        if changed:
            print(f"\nBITS CHANGED: {changed}", flush=True)      # now, because pytest reports failures at the end, and a run may be stopped before it
        assert not changed, f"BITS CHANGED: {changed}"
        pytest.fail(f"the old body does not repeat its own {[NAMES[i] for i in other]} here")
    return got


@pytest.mark.parametrize("new,again,says", [
    ("same", None, None), ("one bit", "same", "BITS CHANGED: ['d_A']"), ("sign of zero", "same", "BITS CHANGED: ['d_A']"), ("other dtype", "same", "BITS CHANGED: ['d_A']"),
    ("none", "same", "BITS CHANGED: ['d_A']"), ("one bit", "one bit", "the old body does not repeat its own ['d_A']")])
def test_the_comparison_itself(new, again, says, capsys):
    """Half of a registered bar rests on it. ``again`` is what the old body gives when it runs once more, which it must do only after a difference:
    a tensor that it does not repeat says nothing about the node, and prints nothing that the lane would count."""
    want = [torch.tensor([1.0, 0.0]) for _ in range(4)]
    other = {"same": want[2], "one bit": torch.nextafter(want[2], torch.tensor(2.0)), "sign of zero": torch.tensor([1.0, -0.0]), "other dtype": want[2].double(), "none": None}
    runs = []

    def run(body):
        runs.append("new" if body is _lora_delta_grouped_loop else "old" if body is _lora_delta_loop_reference else "?")
        return *want[:2], other[new if runs[-1] == "new" else "same" if len(runs) == 2 else again], want[3]
    if says is None:
        assert _same(run)[2] is want[2] and runs == ["new", "old"]
    else:
        with pytest.raises((AssertionError, pytest.fail.Exception), match=re.escape(says)):
            _same(run)
        assert runs == ["new", "old", "old"]
    assert capsys.readouterr().out == (f"\n{says}\n" if says and says.startswith("BITS") else "")


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sizes,eids", ALL)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("scaling", [1.0, 2.0])
@pytest.mark.parametrize("tail", [0, 3])
def test_output_and_gradients_are_the_old_loops_bits(dev, sizes, eids, act_dtype, ad_dtype, scaling, tail):
    """Rows past the last group (``tail``) come out as zeros, and a fifth of the output's gradient is exactly zero, which gives
    products of both signs of zero."""
    a, A, B, gout = _inputs(dev, sizes, eids, act_dtype, ad_dtype)
    a, gout = torch.cat([a, a[:1].expand(tail, -1)]), torch.cat([gout, gout[:1].expand(tail, -1)])
    gout[::5] = 0
    got = _same(lambda body: _run(body, (a, A, B, gout), sizes, eids, scaling))
    assert got[0].dtype == ad_dtype and not got[0][sum(sizes):].any()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("rank", [1, 2, 3, 4, 16, 32])
def test_the_same_bits_at_every_rank(dev, act_dtype, ad_dtype, rank):
    """Rank 1 with a group of one row is the corner: autograd takes one product with its operands swapped there."""
    for seed, (sizes, eids) in enumerate([([1, 5, 1], [1, 0, 2]), ([1, 1, 1], [0, 0, 0]), ([1], [0]), ([4, 1], [0, 1])] * 3):
        inputs = _inputs(dev, sizes, eids, act_dtype, ad_dtype, R=rank, seed=seed)
        _same(lambda body: _run(body, inputs, sizes, eids, 1.0))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("sizes", [[1, 2], [5, 33, 1], [2, 2], [3], [1]])
@pytest.mark.parametrize("tail", [0, 2])
@pytest.mark.parametrize("rank", [1, 2, 16])
def test_the_same_bits_when_the_incoming_gradient_is_not_row_major(dev, act_dtype, ad_dtype, sizes, tail, rank):
    """Autograd's slice assignment copied the gradient row by row, and a product of it can round differently. One group that covers the whole
    block is the exception: there autograd passes the gradient on as it arrives."""
    for seed in range(8):
        a, A, B, gout = _inputs(dev, sizes, list(range(len(sizes))), act_dtype, ad_dtype, R=rank, seed=seed, K=100)
        a, gout = torch.cat([a, a[:1].expand(tail, -1)]), torch.cat([gout, gout[:1].expand(tail, -1)])
        turned = gout.t().contiguous().t()
        assert torch.equal(turned, gout) and (len(gout) == 1 or turned.stride() != gout.stride())

        def run(body):
            leaves = [t.detach().clone().requires_grad_(True) for t in (a, A, B)]
            out = body(*leaves, sizes, list(range(len(sizes))), 1.0)
            return out.detach(), *torch.autograd.grad(out, leaves, turned)
        _same(run)


@pytest.mark.parametrize("dev", DEVICES)
def test_the_ids_may_be_a_tensor(dev):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    _same(lambda body: _run(body, inputs, sizes, torch.tensor(eids, device=dev), 1.0))


@pytest.mark.parametrize("sizes", [[], [0, 0, 0]])
def test_no_rows_is_no_tensor(sizes):
    a, A, B, _ = _inputs("cpu", [1, 1, 1], [0, 1, 2], torch.float32, torch.float32)
    assert _lora_delta_grouped_loop(a[:0], A, B, sizes, list(range(len(sizes))), 1.0) is None


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("wants", WANTS)
def test_only_the_gradients_asked_for(dev, wants):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    *leaves, gout = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)

    def run(body):
        xs = [t.clone().requires_grad_(bool(w)) for t, w in zip(leaves, wants)]
        out = body(*xs, sizes, eids, 1.5)
        out.backward(gout)
        return out.detach(), *(x.grad for x in xs)
    assert [t is not None for t in _same(run)[1:]] == [bool(w) for w in wants]


@pytest.mark.parametrize("asked", [(0,), (1,), (2,), (0, 2)])
def test_a_backward_may_ask_for_fewer_gradients_than_can_be_had(asked):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    *leaves, gout = _inputs("cpu", sizes, eids, torch.bfloat16, torch.float32)

    def run(body):
        xs = [t.clone().requires_grad_(True) for t in leaves]
        out = body(*xs, sizes, eids, 1.0)
        got = dict(zip(asked, torch.autograd.grad(out, [xs[i] for i in asked], gout)))
        return out.detach(), *(got.get(i) for i in range(3))
    _same(run)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_under_autocast(dev, ad_dtype):
    """Autocast runs the products in bf16 whatever the adapters are, so the delta comes out in bf16."""
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, ad_dtype)

    def run(body):
        a, A, B = (t.clone().requires_grad_(True) for t in inputs[:3])
        with torch.autocast(dev, dtype=torch.bfloat16):
            out = body(a, A, B, sizes, eids, 2.0)
        assert out.dtype == torch.bfloat16
        out.backward(inputs[3].bfloat16())
        return out.detach(), a.grad, A.grad, B.grad
    _same(run)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("rows,grad,read", [(1e-6, 1e3, 1), (1.0, 1e-5, 0)], ids=["rows", "gradient"])
def test_under_autocast_with_three_dtypes(dev, rows, grad, read):
    """Small rows, or a small gradient of them, pass through ``lora_A``'s dtype on the way: fp16 keeps a few bits of what the others hold whole."""
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    a, A, B, gout = _inputs(dev, sizes, eids, torch.float32, torch.float32)
    inputs = a * rows, A.half(), B, (gout * grad).bfloat16()

    def run(body):
        xs = [t.clone().requires_grad_(True) for t in inputs[:3]]
        with torch.autocast(dev, dtype=torch.bfloat16):
            out = body(*xs, sizes, eids, 2.0)
        assert out.dtype == torch.bfloat16
        out.backward(inputs[3])
        assert xs[read].grad.any()
        return out.detach(), *(x.grad for x in xs)
    _same(run)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("reentrant", [True, False])
def test_under_checkpointing(dev, reentrant):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    _same(lambda body: _run(lambda *x: checkpoint(body, *x, use_reentrant=reentrant), inputs, sizes, eids, 1.0))


@pytest.mark.parametrize("value", [1.7, -1.0, float("inf")])
def test_a_tensor_scaling_runs_the_old_body(value):
    """It may want a gradient of its own, and nothing on the training path passes one. The rows past the last group stay a positive zero."""
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    a, A, B, gout = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    a, gout, own = torch.cat([a, a[:2]]), torch.cat([gout, gout[:2]]), []

    def run(body):
        s = torch.tensor(value, requires_grad=True)
        res = _run(body, (a, A, B, gout), sizes, eids, s)
        own.append(s.grad)
        return res
    out = _same(run)[0]
    assert _equal(*own[:2]) and _equal(out[-2:], torch.zeros(2, out.shape[1]))


def test_the_dispatcher_takes_the_node_past_the_byte_limit(monkeypatch):
    sizes, eids = [60, 2, 2, 2, 2, 2, 2, 2], list(range(8))
    a, A, B, _ = _inputs("cpu", sizes, eids, torch.bfloat16, torch.bfloat16)
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "auto")
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")
    monkeypatch.delenv("NF4_QLORA_BUCKET_ADMISSION", raising=False)
    before = nf4_qlora.LORA_PATH_STATS["loop"]
    out = lora_delta_grouped(a, A.requires_grad_(True), B, sizes, eids, 1.0)
    assert nf4_qlora.LORA_PATH_STATS["loop"] == before + 1 and "_LoopDelta" in type(out.grad_fn).__name__


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("loss", [lambda o: o.sum(), lambda o: o.square().sum()], ids=["linear", "square"])
@pytest.mark.parametrize("asked", [0, 1, 2])
def test_a_graph_of_the_backward_is_refused(dev, act_dtype, ad_dtype, loss, asked):
    """A second gradient would miss what runs through the saved products. torch's own ``once_differentiable`` is not enough: it raises for
    ``backward()`` of a loss that is not linear in the output, and lets a wrong number through for a linear one and for ``autograd.grad``."""
    sizes, eids = [5, 1, 7], [2, 0, 1]
    leaves = [t.detach().clone().requires_grad_(True) for t in _inputs(dev, sizes, eids, act_dtype, ad_dtype)[:3]]
    with pytest.raises(RuntimeError, match="create_graph=True is not supported by the per-expert loop.*PAD_BYTES_LIMIT.*depends on the batch.*"
                       "NF4_QLORA_COMPACT_BUCKETS=0 and either raise NF4_QLORA_PAD_BYTES_LIMIT or set NF4_QLORA_BUCKET_ADMISSION=1"):
        torch.autograd.grad(loss(_lora_delta_grouped_loop(*leaves, sizes, eids, 1.0)), leaves[asked], create_graph=True)
    first, = torch.autograd.grad(loss(_lora_delta_loop_reference(*leaves, sizes, eids, 1.0)), leaves[asked], create_graph=True)
    assert torch.autograd.grad(first.float().square().sum(), leaves[(asked + 1) % 3])[0].any()       # the old body has one


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("way", [{"NF4_QLORA_PAD_BYTES_LIMIT": "1e12"}, {"NF4_QLORA_BUCKET_ADMISSION": "1"}], ids=["limit", "admission"])
def test_the_ways_out_that_the_message_names(monkeypatch, dev, act_dtype, ad_dtype, way):
    """Each gives the second gradient the old loop had, through the dispatcher. Without ``COMPACT_BUCKETS=0`` neither does: such a call is
    long enough to be bucketed, and the compact bucketed node refuses a graph of its backward too."""
    sizes, eids = [40, 1, 2, 3, 5, 1, 2, 3], [3, 0, 1, 2, 4, 5, 6, 7]
    a, A, B, gout = _inputs(dev, sizes, eids, act_dtype, ad_dtype)
    leaves = [t.detach().clone().requires_grad_(True) for t in (a, A, B)]

    def second(fn):
        out = fn(*leaves, sizes, eids, 1.0)
        first = torch.autograd.grad((out * gout).sum(), leaves, create_graph=True)
        return torch.autograd.grad(sum(g.float().square().sum() for g in first), leaves)
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "100000")                  # past it as one block of 8 x 40 rows, within it in buckets
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS_MIN_ROWS", "1")                  # a real call past the limit has over 16,384 rows
    with pytest.raises(RuntimeError, match="per-expert loop"):
        second(lora_delta_grouped)
    for k, v in way.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError):
        second(lora_delta_grouped)
    monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", "0")
    n = dict(nf4_qlora.LORA_PATH_STATS)
    got = second(lora_delta_grouped)
    assert nf4_qlora.LORA_PATH_STATS["padded_bucketed"] == n["padded_bucketed"] + 1
    for x, y in zip(got, second(_lora_delta_loop_reference)):
        assert (x.double() - y.double()).norm() < 0.03 * y.double().norm()


def test_a_batch_of_incoming_gradients():
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    *leaves, gout = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    leaves, many = [t.requires_grad_(True) for t in leaves], torch.stack([gout, gout.flip(0), -2 * gout])
    got = torch.autograd.grad(_lora_delta_grouped_loop(*leaves, sizes, eids, 1.5), leaves, many, is_grads_batched=True)
    for i, g in enumerate(many):
        for x, y in zip(got, torch.autograd.grad(_lora_delta_loop_reference(*leaves, sizes, eids, 1.5), leaves, g)):
            assert (x[i] - y).abs().max() <= 1e-5 * y.abs().max()


@pytest.mark.parametrize("how", ["func.grad", "func.vjp", "forward mode"])
def test_what_else_the_node_refuses(how):
    """The old body allowed these. The node's documentation and the changelog name them."""
    sizes, eids = [5, 1, 7], [2, 0, 1]
    *leaves, gout = _inputs("cpu", sizes, eids, torch.float32, torch.float32)

    def use(body):
        def f(a):
            return body(a, *leaves[1:], sizes, eids, 1.0)
        if how == "func.grad":
            return torch.func.grad(lambda a: f(a).sum())(leaves[0])
        if how == "func.vjp":
            return torch.func.vjp(f, leaves[0])[1](gout)
        with torch.autograd.forward_ad.dual_level():
            return torch.autograd.forward_ad.unpack_dual(f(torch.autograd.forward_ad.make_dual(leaves[0], leaves[0]))).tangent + 0
    assert use(_lora_delta_loop_reference) is not None
    with pytest.raises(RuntimeError):
        use(_lora_delta_grouped_loop)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("which", [0, 1, 2])
def test_an_input_changed_before_the_backward_raises(dev, act_dtype, ad_dtype, which):
    """The node saves its inputs, not copies of them. The old body had a copy of the rows where the dtypes differ, and went on."""
    sizes, eids = [5, 1, 7], [2, 0, 1]
    a, A, B, gout = _inputs(dev, sizes, eids, act_dtype, ad_dtype)
    for fn in (_lora_delta_grouped_loop, _lora_delta_loop_reference):
        leaves = [t.detach().clone().requires_grad_(True) for t in (a, A, B)]
        out = fn(*leaves, sizes, eids, 1.0)
        with torch.no_grad():
            leaves[which].add_(1)
        if fn is _lora_delta_loop_reference and which == 0 and act_dtype != ad_dtype:
            out.backward(gout)
        else:
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                out.backward(gout)


class _Products(TorchDispatchMode):
    """Every ``mm``: each operand's shape, strides, dtype and sum."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.name() == "aten::mm":
            self.seen.append(tuple((tuple(t.shape), t.stride(), t.dtype, float(t.double().sum())) for t in args))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("sizes,eids", ALL)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("rank", [1, 2, 16])
def test_the_same_products_in_the_same_layouts(sizes, eids, act_dtype, ad_dtype, rank):
    """Which bits a device gives for a product follows from its operands, their order and their strides. So equal products are the reason to
    expect equal bits where this file cannot look: another device, another library, another size."""
    inputs, seen = _inputs("cpu", sizes, eids, act_dtype, ad_dtype, R=rank), []
    for fn in (_lora_delta_grouped_loop, _lora_delta_loop_reference):
        with _Products() as mode:
            _run(fn, inputs, sizes, eids, 2.0)
        seen.append(sorted(mode.seen, key=str))
    assert seen[0] == seen[1] and len(seen[0]) == 6 * sum(n > 0 for n in sizes)         # two forward, four backward, for each group


class _WholeBlocks(TorchDispatchMode):
    """How often an op writes a tensor of at least ``numel`` elements. Views and bare allocations write nothing."""

    def __init__(self, numel):
        super().__init__()
        self.numel, self.n = numel, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        writes = not func.is_view and "empty" not in func.name() and func.name() != "aten::detach"
        self.n += writes and any(isinstance(t, torch.Tensor) and t.numel() >= self.numel for t in tree_leaves(out))
        return out


def _block_writes(fn, experts, rows=512, K=64, N=48):
    a, A, B, gout = _inputs("cpu", [rows // experts] * experts, list(range(experts)), torch.bfloat16, torch.bfloat16, K=K, N=N, R=2)
    out = fn(*(t.requires_grad_(True) for t in (a, A, B)), [rows // experts] * experts, list(range(experts)), 1.0)
    with _WholeBlocks(rows * min(K, N)) as seen:
        out.backward(gout)
    return seen.n


def test_the_backward_does_not_touch_whole_blocks_once_per_expert():
    old, new = ([_block_writes(fn, e) for e in (4, 16)] for fn in (_lora_delta_loop_reference, _lora_delta_grouped_loop))
    assert old[1] - old[0] >= 2 * (16 - 4), old             # at least a copy of the output and an add of the input, for every expert
    assert new[0] == new[1] <= 2, new


def _trace(work):
    """``work()``, and the CPU allocator's running total over it: the highest and the last, in bytes from where it began. A dispatch mode would
    not do: under one, autograd adds gradients into a new tensor instead of in place."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        res = work()
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    total, top = 0, 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        total += e.nbytes()
        top = max(top, total)
    assert events
    return res, top, total


def _memory(fn, dev, sizes, ad_dtype, wants=(1, 1, 1), K=2048, N=1536, R=16):
    """Bytes above the inputs: the forward's peak, what is held after it (the output included), and the backward's peak."""
    inputs = _inputs(dev, sizes, list(range(len(sizes))), torch.bfloat16, ad_dtype, K=K, N=N, R=R)
    leaves = [t.requires_grad_(bool(w)) for t, w in zip(inputs, wants)]
    if dev == "cpu":
        out, peak, held = _trace(lambda: fn(*leaves, sizes, list(range(len(sizes))), 1.0))
        return peak, held, held + _trace(lambda: out.backward(inputs[3]))[1]
    for _ in range(2):                                       # the first pass fills the lazy workspaces
        for t in leaves:
            t.grad = None
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn(*leaves, sizes, list(range(len(sizes))), 1.0)
        peak, held = torch.cuda.max_memory_allocated() - base, torch.cuda.memory_allocated() - base
        torch.cuda.reset_peak_memory_stats()
        out.backward(inputs[3])
        last = torch.cuda.max_memory_allocated() - base
        out = None
    return peak, held, last


def _makes_a_buffer(ad_dtype, n, N, R=16):
    """Whether this CPU makes a group's delta in a buffer as large as the delta itself. Some do for bf16, in fp32; GitHub's machines are of both kinds."""
    h, b = (torch.ones(rows, R, dtype=ad_dtype) for rows in (n, N))
    _, top, kept = _trace(lambda: h @ b.T)
    return top - kept >= n * N * ad_dtype.itemsize


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("wants", [(1, 1, 1), *WANTS])
@pytest.mark.parametrize("sizes", [[256] * 32, [6000] + [70] * 31], ids=["even", "hot"])
def test_no_peak_rises_and_nothing_more_is_held(dev, ad_dtype, wants, sizes):
    """The rank-wide block is whole from the first group on, where the old body's pieces added up. So the forward may peak that block higher when
    the widest group is not the last, and no higher when the groups are even.

    Where a product takes a buffer of its own, the widest group's product is the peak in both directions, and with that group first two things
    more are there: in the forward the output block, which the old body made after that product; in the backward the rank-wide block, which the
    old body had given back by then (it held a slice of each adapter's gradient instead)."""
    old, new = (_memory(fn, dev, sizes, ad_dtype, wants) for fn in (_lora_delta_loop_reference, _lora_delta_grouped_loop))
    print(f"\n{dev} {ad_dtype} {wants} {max(sizes)}: forward peak, held, backward peak: old {old}, new {new}")
    block, output = (sum(sizes) * width * ad_dtype.itemsize for width in (16, 1536))
    forward, backward = 0 if len(set(sizes)) == 1 else block, 0
    if forward and dev == "cpu" and _makes_a_buffer(ad_dtype, max(sizes), 1536):
        forward, backward = block + output, block
    assert new[0] <= old[0] + forward and new[1] <= old[1] and new[2] <= old[2] + backward, (old, new)


@pytest.mark.parametrize("sizes", [[256] * 32, [70] * 31 + [6000], [6000] + [70] * 31], ids=["even", "hot last", "hot first"])
def test_the_forward_where_every_product_takes_a_buffer(monkeypatch, sizes):
    """The case above on every machine: the products bring the buffer themselves. Only a widest group that comes first costs the output block."""
    real, buffers = torch.Tensor.__matmul__, []

    def product(a, b):
        buffer = torch.empty(a.shape[0], b.shape[1], dtype=torch.float32)
        buffers.append(buffer.shape)
        return real(a, b)

    monkeypatch.setattr(torch.Tensor, "__matmul__", product)
    old, new = (_memory(fn, "cpu", sizes, torch.bfloat16)[0] for fn in (_lora_delta_loop_reference, _lora_delta_grouped_loop))
    assert len(buffers) == 2 * 2 * len(sizes)                                   # two products a group, in both loops
    block, output = (sum(sizes) * width * 2 for width in (16, 1536))
    if sizes[0] == 6000:
        assert output < new - old <= output + block, (old, new)
    else:
        assert new <= old, (old, new)


@pytest.mark.parametrize("wants", [(1, 1, 1), *WANTS])
def test_the_node_saves_only_what_the_gradients_asked_for_need(wants):
    """The rows for A, A for the rows, B for both, the hidden rows for B. What it does not need, a caller may free."""
    a = torch.randn(6, 8, requires_grad=bool(wants[0]))
    A, B = (torch.randn(2, *shape, requires_grad=bool(w)) for shape, w in (((4, 8), wants[1]), ((4, 5), wants[2])))
    B = B.detach().transpose(1, 2).contiguous().requires_grad_(bool(wants[2]))
    out = _lora_delta_grouped_loop(a, A, B, [2, 4], [0, 1])                 # kept: torch 2.8 frees what is saved with the output
    assert [t is not None for t in out.grad_fn.saved_tensors] == [bool(wants[1]), bool(wants[0]), bool(wants[0] or wants[1]), bool(wants[2])]


@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_every_byte_of_the_node_is_accounted_for(ad_dtype):
    """The output, the rank-wide block, and one group's temporaries. A stray copy of anything shows here. Some builds' products take scratch of their
    own (Linux on Arm, torch 2.16: 128 KiB here), so the most that one of these products takes by itself is allowed on top."""
    (T, n, E), (K, N, R), size = (8192, 256, 32), (2048, 1536, 16), ad_dtype.itemsize
    x, a, h, b, g = (torch.ones(shape, dtype=ad_dtype) for shape in ((n, K), (R, K), (n, R), (N, R), (n, N)))
    products = [lambda: x @ a.T, lambda: h @ b.T, lambda: g.mm(b), lambda: g.t().mm(h), lambda: h.t().mm(x), lambda: h.mm(a)]
    scratch = max(top - kept for _, top, kept in map(_trace, products))
    cast = n * K * size if ad_dtype != torch.bfloat16 else 0
    peak, held, last = _memory(_lora_delta_grouped_loop, "cpu", [n] * E, ad_dtype)
    assert held == T * (N + R) * size
    assert 0 <= peak - held - max(n * N * size, cast + n * R * size) <= scratch
    grads = T * K * 2 + E * R * (K + N) * size
    assert 0 <= last - held - grads - n * R * size - max(cast + R * K * size, n * K * size + bool(cast) * n * K * 2) <= scratch
