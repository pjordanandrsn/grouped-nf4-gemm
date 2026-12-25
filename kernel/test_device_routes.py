# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The device-routes prototype (``nf4_device_routes.py``, #596) without a kernel launch: the tables, the tiled LoRA delta against
the bucketed one, and that nothing reads the device. The frozen kernels under it are ``test_device_routes_interp.py``'s, and the
compiled call is the CUDA test here."""
import pytest
import torch

import nf4_device_routes
import nf4_qlora
from nf4_device_routes import DeviceRoutes, device_routes, fused_grouped_lora_device, lora_delta_device
from nf4_grouped import build_group_tiles

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
# rows per expert: hot, empty at both ends and in the middle, exact tile multiples, one row, many experts, a lone expert
COUNTS = [[300, 0, 7, 64, 1, 0, 0, 33, 128, 0], [0, 0, 5], [1] * 16, [64, 128, 16], [0] * 300 + [70] + [0] * 20, [257]]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("GNF4_DEVICE_ROUTES", "1")


def _ids(counts, seed=0):
    ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    return ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))]


@pytest.mark.parametrize("height", [16, 32, 64])
@pytest.mark.parametrize("counts", COUNTS)
def test_every_row_sits_in_one_tile_of_its_expert(counts, height, monkeypatch):
    monkeypatch.setattr(nf4_device_routes, "_HEIGHTS", (height,))
    ids = _ids(counts)
    r = device_routes(ids, len(counts))
    row0, rows, group = r.tiles
    covered = [(s + i, g) for s, n, g in zip(row0.tolist(), rows.tolist(), group.tolist()) for i in range(n)]
    assert covered == list(enumerate(ids[r.order].tolist()))
    assert row0.numel() == r.n_tiles and 0 <= int(rows.min()) and int(rows.max()) <= height and int(group.max()) < len(counts)
    host = build_group_tiles([n for n in counts if n], height, "cpu")       # the live tiles are the host builder's
    live = rows > 0
    assert torch.equal(row0[live], host[0].to(torch.int32)) and torch.equal(rows[live], host[1].to(torch.int32))
    assert torch.equal(r.expert_of_tile[r.flat // height], ids[r.order])
    assert torch.equal(row0.long()[r.flat // height] + r.flat % height, torch.arange(len(ids)))


def _case(counts, r, dtype, K=48, N=40):
    g = torch.Generator().manual_seed(r)
    E, T = len(counts), sum(counts)
    return (torch.randn(T, K, generator=g).to(torch.bfloat16), torch.randn(E, r, K, generator=g).to(dtype) * 0.3,
            torch.randn(E, N, r, generator=g).to(dtype) * 0.3, torch.randn(T, N, generator=g).to(dtype))


def _run(fn, x, A, B, gout):
    leaves = [t.clone().requires_grad_(True) for t in (x, A, B)]
    out = fn(*leaves)
    out.backward(gout)
    return [out.detach()] + [t.grad for t in leaves]


@pytest.mark.parametrize("part", ["frozen", "delta"])
def test_a_second_gradient_is_refused(monkeypatch, part):
    """#640: the frozen kernel writes outside autograd, and the delta saves a product that autograd takes for a constant."""
    counts = [5, 0, 3]
    x, A, B, _ = _case(counts, 4, torch.float32)
    x, A, B = (t.requires_grad_() for t in (x, A, B))
    routes = device_routes(_ids(counts), len(counts))
    monkeypatch.setattr(nf4_device_routes, "gemm_4bit_grouped_captured", lambda a, *_, **__: a.detach().clone())
    monkeypatch.setattr(nf4_device_routes, "dgrad_4bit_grouped", lambda g, *_, **__: g.detach().clone())
    monkeypatch.setattr(nf4_device_routes, "dgrad_eligible", lambda *_: None)
    packed = torch.zeros(len(counts), 4, 4, dtype=torch.uint8)
    out = lora_delta_device(x, A, B, routes) if part == "delta" else fused_grouped_lora_device(x, packed, packed, routes)
    torch.autograd.grad((out ** 2).sum(), x, retain_graph=True)                # training: as before
    with pytest.raises(RuntimeError, match="not supported by the device routes.*dgrad_kernel=False"):
        torch.autograd.grad((out ** 2).sum(), x, create_graph=True)


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("r", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.bfloat16, 1e-2)])
def test_delta_equals_the_bucketed_one(dtype, tol, r, counts, monkeypatch):
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    case = _case(counts, r, dtype)
    routes = device_routes(_ids(counts), len(counts))
    got = _run(lambda x, A, B: lora_delta_device(x, A, B, routes, 0.5), *case)
    want = _run(lambda x, A, B: nf4_qlora.lora_delta_grouped(x, A, B, counts, list(range(len(counts))), 0.5), *case)
    for name, a, b in zip(("out", "x", "A", "B"), got, want):
        assert a.dtype == b.dtype and a.shape == b.shape
        rel = float((a.float() - b.float()).norm() / b.float().norm())
        assert rel <= (max(tol, 1e-3) if name == "x" else tol), (name, rel)     # x's gradient is bf16 either way
    empty = [e for e, n in enumerate(counts) if n == 0]
    assert not got[2][empty].any() and not got[3][empty].any()


def test_nothing_reads_the_device_and_no_shape_depends_on_the_counts():
    """Fake tensors have shapes and no values: a host read, or a shape taken from the data, raises. The kernel launches are not in
    here; the CUDA test below runs them with synchronizing calls turned into errors."""
    from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode
    with FakeTensorMode():
        ids = torch.zeros(4096, dtype=torch.int64)
        with pytest.raises(DataDependentOutputException):
            ids[0].item()                                               # the instrument works
        routes = device_routes(ids, 128)
        assert routes.tiles[0].numel() == 4096 // routes.height + 128
        x, A, B = (torch.empty(*s, requires_grad=True) for s in ((4096, 48), (128, 8, 48), (128, 40, 8)))
        lora_delta_device(x, A, B, routes, 0.5).sum().backward()
        assert x.grad.shape == x.shape and A.grad.shape == A.shape and B.grad.shape == B.shape


def test_padded_rows_are_bounded_at_every_occupancy():
    r = DeviceRoutes(torch.zeros(32768, dtype=torch.int64), 128)            # every row on one expert: the worst single block
    assert r.height == 64 and r.n_tiles * r.height == 32768 + 128 * 64


def test_refusals(monkeypatch):
    ids = _ids([3, 2])
    routes, x = device_routes(ids, 2), torch.zeros(5, 64, dtype=torch.bfloat16)
    packed, absmax = torch.zeros(2, 8, 32, dtype=torch.uint8), torch.ones(2, 8, 1)
    with pytest.raises(ValueError, match="routes hold"):
        fused_grouped_lora_device(x[:4], packed, absmax, routes)
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "dense")
    with pytest.raises(ValueError, match="fused kernels only"):
        fused_grouped_lora_device(x, packed, absmax, routes)
    monkeypatch.setenv("GNF4_DEVICE_ROUTES", "0")
    with pytest.raises(RuntimeError, match="GNF4_DEVICE_ROUTES=1"):
        device_routes(ids, 2)


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compiled_call_equals_the_host_one_and_never_synchronizes(dtype, monkeypatch):
    pytest.importorskip("triton")
    from nf4_pack_ref import make_stack
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    counts, K, N = COUNTS[0], 256, 192
    packed, absmax = make_stack(len(counts), N, K, device="cuda")
    x, A, B, _ = (t.cuda() for t in _case(counts, 8, dtype, K, N))
    gout = torch.randn(len(x), N, device="cuda").to(torch.bfloat16)
    ids = _ids(counts).cuda()
    host = _run(lambda x, A, B: nf4_qlora.fused_grouped_lora(x, packed, absmax, [n for n in counts if n],
                                                             [e for e, n in enumerate(counts) if n], A, B, scaling=0.5), x, A, B, gout)
    dev = lambda x, A, B: fused_grouped_lora_device(x, packed, absmax, device_routes(ids, len(counts)), A, B, scaling=0.5)  # noqa: E731
    _run(dev, x, A, B, gout)                                            # compile and fill the caches first
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _run(dev, x, A, B, gout)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for name, a, b in zip(("out", "x", "A", "B"), got, host):
        rel = float((a.float() - b.float()).norm() / b.float().norm())
        assert rel <= 1e-2, (name, rel)
