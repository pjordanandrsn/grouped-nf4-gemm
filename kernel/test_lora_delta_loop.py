"""The per-expert loop of the LoRA delta as one autograd node (``_LoopDelta``), against the plain autograd loop it replaced.

The bar is the BITS, not ``torch.equal``: a negative zero counts as different. The old body stays in the module as
``_lora_delta_loop_reference``. What the node is for is tested too: its backward writes a whole block a fixed number of times,
where the old one did so once per expert, and it holds less between forward and backward. Times need a GPU and are not read here.
"""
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


def _bits(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _same(got, want):
    for name, x, y in zip(NAMES, got, want):
        assert (x is None) == (y is None), name
        if x is not None:
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(_bits(x), _bits(y)), name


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
    got = _run(_lora_delta_grouped_loop, (a, A, B, gout), sizes, eids, scaling)
    _same(got, _run(_lora_delta_loop_reference, (a, A, B, gout), sizes, eids, scaling))
    assert got[0].dtype == ad_dtype and not got[0][sum(sizes):].any()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("rank", [1, 2, 3, 16])
def test_the_same_bits_at_every_rank(dev, act_dtype, ad_dtype, rank):
    """Rank 1 with a group of one row is the corner: autograd takes one product with its operands swapped there."""
    for seed, (sizes, eids) in enumerate([([1, 5, 1], [1, 0, 2]), ([1, 1, 1], [0, 0, 0]), ([1], [0]), ([4, 1], [0, 1])] * 3):
        inputs = _inputs(dev, sizes, eids, act_dtype, ad_dtype, R=rank, seed=seed)
        _same(_run(_lora_delta_grouped_loop, inputs, sizes, eids, 1.0), _run(_lora_delta_loop_reference, inputs, sizes, eids, 1.0))


@pytest.mark.parametrize("dev", DEVICES)
def test_the_ids_may_be_a_tensor(dev):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    _same(_run(_lora_delta_grouped_loop, inputs, sizes, torch.tensor(eids, device=dev), 1.0),
          _run(_lora_delta_loop_reference, inputs, sizes, eids, 1.0))


@pytest.mark.parametrize("sizes", [[], [0, 0, 0]])
def test_no_rows_is_no_tensor(sizes):
    a, A, B, _ = _inputs("cpu", [1, 1, 1], [0, 1, 2], torch.float32, torch.float32)
    assert _lora_delta_grouped_loop(a[:0], A, B, sizes, list(range(len(sizes))), 1.0) is None


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("wants", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1)])
def test_only_the_gradients_asked_for(dev, wants):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    *leaves, gout = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    res = []
    for fn in (_lora_delta_grouped_loop, _lora_delta_loop_reference):
        xs = [t.clone().requires_grad_(bool(w)) for t, w in zip(leaves, wants)]
        out = fn(*xs, sizes, eids, 1.5)
        out.backward(gout)
        res.append((out.detach(), *(x.grad for x in xs)))
    _same(*res)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_under_autocast(dev, ad_dtype):
    """Autocast runs the products in bf16 whatever the adapters are, so the delta comes out in bf16."""
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, ad_dtype)
    res = []
    for fn in (_lora_delta_grouped_loop, _lora_delta_loop_reference):
        a, A, B = (t.clone().requires_grad_(True) for t in inputs[:3])
        with torch.autocast(dev, dtype=torch.bfloat16):
            out = fn(a, A, B, sizes, eids, 2.0)
        assert out.dtype == torch.bfloat16
        out.backward(inputs[3].bfloat16())
        res.append((out.detach(), a.grad, A.grad, B.grad))
    _same(*res)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("reentrant", [True, False])
def test_under_checkpointing(dev, reentrant):
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    _same(_run(lambda *x: checkpoint(_lora_delta_grouped_loop, *x, use_reentrant=reentrant), inputs, sizes, eids, 1.0),
          _run(_lora_delta_loop_reference, inputs, sizes, eids, 1.0))


def test_a_tensor_scaling_keeps_its_own_gradient():
    sizes, eids = [5, 0, 1, 7], [2, 0, 3, 1]
    inputs = _inputs("cpu", sizes, eids, torch.float32, torch.float32)
    res, own = [], []
    for fn in (_lora_delta_grouped_loop, _lora_delta_loop_reference):
        s = torch.tensor(1.7, requires_grad=True)
        res.append(_run(fn, inputs, sizes, eids, s))
        own.append(s.grad)
    _same(*res)
    assert torch.allclose(*own, rtol=1e-5)                 # one sum over the block, not one per expert: close, not the same bits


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
    with pytest.raises(RuntimeError, match="create_graph=True is not supported by the per-expert loop.*PAD_BYTES_LIMIT.*depends on the batch"):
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


def _held(fn, ad_dtype):
    """Bytes the graph saves, by storage, without the caller's own tensors."""
    sizes, eids = [16] * 8, list(range(8))
    a, A, B, _ = _inputs("cpu", sizes, eids, torch.bfloat16, ad_dtype)
    saved = {}

    def pack(t):
        saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn(*(t.requires_grad_(True) for t in (a, A, B)), sizes, eids, 1.0)
    mine = {t.untyped_storage().data_ptr() for t in (a, A, B)}
    return sum(n for p, n in saved.items() if p not in mine), out


@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_only_the_rank_wide_products_are_held(ad_dtype):
    new, _ = _held(_lora_delta_grouped_loop, ad_dtype)
    old, _ = _held(_lora_delta_loop_reference, ad_dtype)
    assert new == 16 * 8 * 8 * ad_dtype.itemsize <= old      # rows x r


@pytest.mark.skipif(not CUDA, reason="device memory is a CUDA statistic")
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_no_device_peak_rises(ad_dtype):
    """Forward peak, bytes held after the forward and backward peak, each at most the old loop's."""
    sizes, eids = [256] * 32, list(range(32))
    inputs = _inputs("cuda", sizes, eids, torch.bfloat16, ad_dtype, K=2048, N=1536, R=16)
    read = {}
    for name, fn in (("old", _lora_delta_loop_reference), ("new", _lora_delta_grouped_loop)):
        for _ in range(2):                                   # the first pass fills the lazy workspaces
            a, A, B = (t.clone().requires_grad_(True) for t in inputs[:3])
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = fn(a, A, B, sizes, eids, 1.0)
            forward, held = torch.cuda.max_memory_allocated() - base, torch.cuda.memory_allocated() - base
            torch.cuda.reset_peak_memory_stats()
            out.backward(inputs[3])
            read[name] = (forward, held, torch.cuda.max_memory_allocated() - base)
            del out, a, A, B
    print(f"\n{ad_dtype}: forward peak, held, backward peak in MiB: " + ", ".join(
        f"{k} {[round(x / 2**20, 1) for x in v]}" for k, v in read.items()))
    assert all(n <= o for n, o in zip(read["new"], read["old"])), read
