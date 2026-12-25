"""NF4_QLORA_COMPACT_BUCKETS (the default since experts4bit-qlora TC1 amendment 66; ``0`` off): the bucketed lean padded delta as one
autograd node (``_CompactBucketedDelta``).

The bar is ``torch.equal`` against the bucketed autograd body (the flag off), for the output and every gradient: the node
issues the same forward ``bmm``s per bucket (into one preallocated output) and, in backward, the same calls ``BmmBackward0``,
the split / ``cat``, ``index_copy_`` and the adapters' gather would. Covered on every bucket case and dtype pair of
``test_lora_delta_pad_buckets.py``, unique and repeated expert ids, CPU and CUDA. The flag must leave the single block and
the ladder's plans alone, and on CUDA the memory a call holds between its forward and its backward must fall. The backward
frees each padded grad at its last use (a census of the buffers' storages), with the same bytes as the body that held them.
"""
import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import nf4_qlora
from nf4_qlora import lora_delta_grouped
from test_lora_delta_pad_buckets import CASES, DEVICES, DTYPES, _fresh, _inputs, _run

CUDA = torch.cuda.is_available()


def _both(monkeypatch, inputs, sizes, eids, scaling, extra=None):
    """(the autograd body's results, the compact node's results, compact calls counted) with the given flags."""
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    for k, v in (extra or {}).items():
        monkeypatch.setenv(k, v)
    res = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", flag)
        _fresh()
        n0 = nf4_qlora.COMPACT_BUCKETS_STATS["calls"]
        res[flag] = _run(lora_delta_grouped, inputs, sizes, eids, scaling)
        res[flag + "n"] = nf4_qlora.COMPACT_BUCKETS_STATS["calls"] - n0
    return res["0"], res["1"], (res["0n"], res["1n"])


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sizes,eids", CASES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("scaling", [1.0, 0.5])
def test_compact_buckets_are_the_same_bytes(monkeypatch, dev, sizes, eids, act_dtype, ad_dtype, scaling):
    inputs = _inputs(dev, sizes, eids, act_dtype, ad_dtype)
    ref, got, (n0, n1) = _both(monkeypatch, inputs, sizes, eids, scaling)
    assert n0 == 0 and n1 == 1, (n0, n1)
    for name, r, x in zip(("out", "grad a", "grad A", "grad B"), ref, got):
        assert torch.equal(r, x), name


@pytest.mark.parametrize("dev", DEVICES)
def test_the_flag_leaves_the_single_block_alone(monkeypatch, dev):
    """With buckets off the flag changes nothing: the single block runs, the node is never called."""
    sizes, eids = [60, 2, 2, 2, 2, 2, 2, 2], list(range(8))
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    _, _, (n0, n1) = _both(monkeypatch, inputs, sizes, eids, 1.0, extra={"NF4_QLORA_PAD_BUCKETS": "0"})
    assert (n0, n1) == (0, 0)
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "0")
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", flag)
        _fresh()
        outs.append(_run(lora_delta_grouped, inputs, sizes, eids, 1.0))
    for name, r, x in zip(("out", "grad a", "grad A", "grad B"), *outs):
        assert torch.equal(r, x), name


def test_the_flag_leaves_the_ladder_alone(monkeypatch):
    """A laddered plan keeps its own body (``_lora_delta_bucketed_ladder``): the node is never called and the values match."""
    sizes, eids = [2, 1, 0, 90, 3, 0, 1, 4, 75, 2, 5, 1], [9, 4, 0, 1, 7, 2, 11, 3, 6, 10, 8, 5]
    inputs = _inputs("cpu", sizes, eids, torch.bfloat16, torch.float32)
    ref, got, (n0, n1) = _both(monkeypatch, inputs, sizes, eids, 1.0, extra={"NF4_QLORA_PAD_BUCKETS_LADDER": "1"})
    assert (n0, n1) == (0, 0)
    for name, r, x in zip(("out", "grad a", "grad A", "grad B"), ref, got):
        assert torch.equal(r, x), name


@pytest.mark.skipif(not CUDA, reason="device memory is a CUDA statistic")
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_held_memory_falls_and_backward_peak_does_not_rise(monkeypatch, ad_dtype):
    """A Zipf-like routing over 64 experts (several buckets): the bytes a call holds from its forward to its backward fall,
    and its backward peak is not above the autograd body's."""
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    g = torch.Generator().manual_seed(1)
    sizes = sorted((int(4000 / (i + 1) ** 0.8) % 900 + 1 for i in range(64)), reverse=True)
    eids = list(torch.randperm(64, generator=g).tolist())
    inputs = _inputs("cuda", sizes, eids, torch.bfloat16, ad_dtype, K=1024, N=768, R=16)
    held, peak = {}, {}
    for flag in ("0", "1"):
        monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", flag)
        _fresh()
        a, A, B, gout = (t.detach().clone() for t in inputs)
        a, A, B = (t.requires_grad_(True) for t in (a, A, B))
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        out = lora_delta_grouped(a, A, B, sizes, eids, 1.0)
        torch.cuda.synchronize()
        held[flag] = torch.cuda.memory_allocated() - base - out.numel() * out.element_size()
        torch.cuda.reset_peak_memory_stats()
        out.backward(gout)
        torch.cuda.synchronize()
        peak[flag] = torch.cuda.max_memory_allocated() - base
        del out, a, A, B
    print(f"\nheld after forward {held['0'] / 2**20:.1f} -> {held['1'] / 2**20:.1f} MiB; backward peak {peak['0'] / 2**20:.1f} -> "
          f"{peak['1'] / 2**20:.1f} MiB ({ad_dtype})")
    assert held["1"] < held["0"] / 2, held
    assert peak["1"] <= peak["0"], peak


@pytest.mark.parametrize("dev", DEVICES)
def test_unset_is_on_and_zero_is_the_autograd_body(monkeypatch, dev):
    """The default: with the variable unset the node runs; ``0`` restores the autograd body, the same bytes."""
    sizes, eids = [40, 3, 0, 9, 3, 17, 1], [2, 5, 0, 2, 5, 3, 2]
    inputs = _inputs(dev, sizes, eids, torch.bfloat16, torch.float32)
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    res, calls = {}, {}
    for flag in (None, "0"):
        if flag is None:
            monkeypatch.delenv("NF4_QLORA_COMPACT_BUCKETS", raising=False)
        else:
            monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", flag)
        _fresh()
        n0 = nf4_qlora.COMPACT_BUCKETS_STATS["calls"]
        res[flag] = _run(lora_delta_grouped, inputs, sizes, eids, 1.0)
        calls[flag] = nf4_qlora.COMPACT_BUCKETS_STATS["calls"] - n0
    assert calls == {None: 1, "0": 0}, calls
    for name, r, x in zip(("out", "grad a", "grad A", "grad B"), res["0"], res[None]):
        assert torch.equal(r, x), name



_NODE = nf4_qlora._CompactBucketedDelta                      # captured before any test patches the module attribute


class _OldBackward(_NODE):
    """The node's backward as it was at grouped-nf4-gemm f0f78573, verbatim. Each loop left its variable bound after the loop,
    a view of the buffer it walked (``gdb`` of the padded output grad ``gd``, ``ghb`` of ``gh``), so ``del gd`` and ``del gh``
    freed nothing and both buffers were held to the return. A test-local reference only."""

    @staticmethod
    def backward(ctx, g):
        a_cat, lora_A, lora_B, eid, flat, h = ctx.saved_tensors
        buckets, unique = ctx.buckets, ctx.unique
        if unique:
            A, B = lora_A.index_select(0, eid), lora_B.index_select(0, eid)
        else:
            A, B = lora_A[eid], lora_B[eid]
        P, R, N = h.shape[0], h.shape[1], B.shape[1]
        gd = g.new_zeros((P,) + tuple(g.shape[1:]))
        gd.index_copy_(0, flat, g)
        gh = torch.empty_like(h)
        gBt = []
        so = sg = 0
        for gb, w in buckets:
            gdb = gd[so:so + gb * w].view(gb, w, N)
            torch.bmm(gdb, B[sg:sg + gb], out=gh[so:so + gb * w].view(gb, w, R))
            gBt.append(h[so:so + gb * w].view(gb, w, R).transpose(1, 2).bmm(gdb))
            so, sg = so + gb * w, sg + gb
        del gd, B
        x = torch.zeros(P, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
        x.index_copy_(0, flat, a_cat.to(A.dtype))
        gx = torch.empty_like(x)
        gAt = []
        so = sg = 0
        for gb, w in buckets:
            ghb = gh[so:so + gb * w].view(gb, w, R)
            torch.bmm(ghb, A[sg:sg + gb], out=gx[so:so + gb * w].view(gb, w, -1))
            gAt.append(x[so:so + gb * w].view(gb, w, -1).transpose(1, 2).bmm(ghb))
            so, sg = so + gb * w, sg + gb
        del x, gh, A
        grad_a = None
        if ctx.needs_input_grad[0]:
            grad_a = gx.index_select(0, flat)
            del gx
            if grad_a.dtype != a_cat.dtype:
                grad_a = grad_a.to(a_cat.dtype)
        else:
            del gx
        gA = gB = None
        if ctx.needs_input_grad[1]:
            gAt_all = gAt[0] if len(gAt) == 1 else torch.cat(gAt)
            gA = torch.zeros_like(lora_A)
            if unique:
                gA.index_copy_(0, eid, gAt_all.transpose(1, 2))
            else:
                gA.index_put_((eid,), gAt_all.transpose(1, 2), accumulate=True)
            del gAt_all
        del gAt
        if ctx.needs_input_grad[2]:
            gBt_all = gBt[0] if len(gBt) == 1 else torch.cat(gBt)
            gB = torch.zeros_like(lora_B)
            if unique:
                gB.index_copy_(0, eid, gBt_all.transpose(1, 2))
            else:
                gB.index_put_((eid,), gBt_all.transpose(1, 2), accumulate=True)
        del gBt
        return grad_a, gA, gB, None, None, None, None


def _compact_only(monkeypatch, node):
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", "1")
    monkeypatch.setattr(nf4_qlora, "_CompactBucketedDelta", node)
    _fresh()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sizes,eids", CASES)
@pytest.mark.parametrize("act_dtype,ad_dtype", DTYPES)
@pytest.mark.parametrize("scaling", [1.0, 0.5])
def test_freeing_the_padded_grads_changes_no_byte(monkeypatch, dev, sizes, eids, act_dtype, ad_dtype, scaling):
    """Dropping each loop's variable with its buffer changes no value: the output and every gradient are the same bytes as the
    old backward's, on every bucket layout, unique and repeated ids, fp32 and bf16 adapters."""
    inputs = _inputs(dev, sizes, eids, act_dtype, ad_dtype)
    res = {}
    for name, node in (("old", _OldBackward), ("new", _NODE)):
        _compact_only(monkeypatch, node)
        n0 = nf4_qlora.COMPACT_BUCKETS_STATS["calls"]
        res[name] = _run(lora_delta_grouped, inputs, sizes, eids, scaling)
        assert nf4_qlora.COMPACT_BUCKETS_STATS["calls"] - n0 == 1, name
    for name, o, n in zip(("out", "grad a", "grad A", "grad B"), res["old"], res["new"]):
        assert o.dtype == n.dtype and o.shape == n.shape, name
        assert torch.equal(o, n), f"{name} differs (max |diff| {(o.float() - n.float()).abs().max().item()})"


class _BufferCensus(TorchDispatchMode):
    """Inside the mode, every buffer an op ALLOCATES (an output whose storage none of its inputs holds) with one of the
    ``tracked`` shapes is followed by a ``StorageWeakRef`` to its storage, so a view that pins the storage -- a loop variable
    left bound after its loop -- keeps the buffer live here as it keeps its memory. ``checkpoints`` maps a name to a predicate
    on (op, output); at the first output that meets it, ``live[name]`` is the set of tracked names whose storage was live."""

    def __init__(self, tracked, checkpoints):
        super().__init__()
        self.tracked, self.checkpoints = tracked, checkpoints
        self.refs = {name: [] for name in tracked}
        self.live = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            for name, hit in self.checkpoints.items():
                if name not in self.live and hit(func, out):
                    self.live[name] = {k for k, refs in self.refs.items() if any(not r.expired() for r in refs)}
            held = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
            for name, shape in self.tracked.items():
                if tuple(out.shape) == shape and out.untyped_storage().data_ptr() not in held:
                    self.refs[name].append(StorageWeakRef(out.untyped_storage()))
        return out


def _live_at(node, sizes, eids, ad_dtype, monkeypatch):
    """One backward through ``node``: which of the padded grads (``gd`` [P, N], ``gh`` [P, r]) were live when the block ``x``
    [P, K] was rebuilt, and when the input's grad was gathered."""
    _compact_only(monkeypatch, node)
    K, N, R = 128, 96, 8
    a, A, B, gout = _inputs("cpu", sizes, eids, torch.bfloat16, ad_dtype, K=K, N=N, R=R)
    a, A, B = (t.requires_grad_(True) for t in (a, A, B))
    out = lora_delta_grouped(a, A, B, sizes, eids, 1.0)
    P = sum(g * w for g, w in nf4_qlora._pad_buckets([s for s in sizes if s])[1])
    rows = sum(sizes)
    census = _BufferCensus({"gd": (P, N), "gh": (P, R)},
                           {"x rebuilt": lambda f, t: tuple(t.shape) == (P, K),
                            "input grad gathered": lambda f, t: (f is torch.ops.aten.index_select.default
                                                                 and tuple(t.shape) == (rows, K))})
    with census:
        out.backward(gout)
    assert census.refs["gd"] and census.refs["gh"], "the census never saw the padded grads allocated"
    return census.live


@pytest.mark.parametrize("sizes,eids", [
    ([3, 3, 3, 3], [0, 1, 2, 3]),                                                     # one bucket
    ([2, 1, 0, 90, 3, 0, 1, 4, 75, 2, 5, 1], [9, 4, 0, 1, 7, 2, 11, 3, 6, 10, 8, 5]),   # several buckets, empty groups
    ([40, 3, 0, 9, 3, 17, 1], [2, 5, 0, 2, 5, 3, 2]),                               # repeated ids across buckets
])
@pytest.mark.parametrize("ad_dtype", [torch.float32, torch.bfloat16])
def test_each_padded_grad_is_freed_at_its_last_use(monkeypatch, sizes, eids, ad_dtype):
    """The padded output grad ``gd`` [P, N] is gone when the block ``x`` [P, K] is rebuilt, and ``gh`` [P, r] once the second
    loop is done (checked where the input's grad is gathered). The census proves it can see the difference: the old backward
    holds both to the return."""
    old = _live_at(_OldBackward, sizes, eids, ad_dtype, monkeypatch)
    assert old == {"x rebuilt": {"gd", "gh"}, "input grad gathered": {"gd", "gh"}}, old
    new = _live_at(_NODE, sizes, eids, ad_dtype, monkeypatch)
    assert new == {"x rebuilt": {"gh"}, "input grad gathered": set()}, new
