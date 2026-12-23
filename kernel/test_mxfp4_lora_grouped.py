# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``ExpertsMxfp4LoRA``'s fused path takes the grouped LoRA delta instead of gathering every row's own matrices (#598). On a CPU:

1. the delta and its three gradients equal the per-row gather's, for fp32 and bf16 adapters, at ranks 2, 8 and 16, at a skewed
   occupancy, on the single padded block and on buckets;
2. the whole fused forward and backward equal the reference loop's, with the frozen projection (a GPU kernel) replaced by the
   loop's own decode;
3. what autograd keeps no longer grows by one copy of an expert's matrices per row.

The compiled frozen kernel under the same module is ``test_mxfp4_qlora.py::test_fused_matches_loop``, on a GPU.
"""
import pytest
import torch

import mxfp4_qlora
from mxfp4_pack_ref import MX_BLOCK, dequant_mxfp4
from test_mxfp4_qlora import _lora, _make, _route

SIZES, EIDS, E = [40, 1, 7, 3, 1, 12], [0, 2, 3, 5, 6, 9], 11          # skewed, and experts 1, 4, 7, 8 and 10 get no row


def _per_row(x, eids_sorted, A, B, scaling):
    """The replaced path: one copy of A[e] and B[e] for every row."""
    xa = torch.einsum("tk,trk->tr", x.to(A.dtype), A[eids_sorted])
    return (scaling * torch.einsum("tr,tnr->tn", xa, B[eids_sorted])).to(x.dtype)


def _case(r, dtype, K=96, N=64):
    g = torch.Generator().manual_seed(r)
    T = sum(SIZES)
    return (torch.randn(T, K, generator=g).to(torch.bfloat16), torch.randn(E, r, K, generator=g).to(dtype) * 0.3,
            torch.randn(E, N, r, generator=g).to(dtype) * 0.3, torch.randn(T, N, generator=g).to(torch.bfloat16))


def _run(fn, *leaves, gout):
    leaves = [t.clone().requires_grad_(True) for t in leaves]
    out = fn(*leaves)
    out.backward(gout)
    return [out.detach()] + [t.grad for t in leaves]


class _Module:
    scaling = 2.0


def _grouped(x, A, B):
    return mxfp4_qlora.ExpertsMxfp4LoRA._lora_grouped(_Module, x, SIZES, EIDS, A, B)


@pytest.mark.parametrize("buckets", ["0", "1"])
@pytest.mark.parametrize("r", [2, 8, 16])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-3), (torch.bfloat16, 2e-2)])
def test_equals_the_per_row_gather(dtype, tol, r, buckets, monkeypatch):
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", buckets)
    x, A, B, gout = _case(r, dtype)
    ids = torch.repeat_interleave(torch.tensor(EIDS), torch.tensor(SIZES))
    got = _run(_grouped, x, A, B, gout=gout)
    want = _run(lambda x, A, B: _per_row(x, ids, A, B, 2.0), x, A, B, gout=gout)
    for name, a, b in zip(("out", "x", "A", "B"), got, want):
        assert a.dtype == b.dtype and a.shape == b.shape
        rel = (a.float() - b.float()).norm() / b.float().norm()
        assert rel <= tol, (name, float(rel))
    absent = [e for e in range(E) if e not in EIDS]
    assert not got[2][absent].any() and not got[3][absent].any()


class _FrozenStandIn(torch.autograd.Function):
    """The frozen projection as the reference loop computes it: decode the expert to the activations' dtype, then multiply."""

    @staticmethod
    def forward(ctx, a, blocks, scales, sizes, expert_ids):
        _, N, half = blocks.shape
        ctx.w = [dequant_mxfp4(blocks[e].reshape(N, 2 * half // MX_BLOCK, 16), scales[e], dtype=a.dtype) for e in expert_ids.tolist()]
        ctx.sizes = sizes
        return torch.cat([p @ w.T for p, w in zip(a.split(sizes), ctx.w)])

    @staticmethod
    def backward(ctx, g):
        return torch.cat([p @ w for p, w in zip(g.split(ctx.sizes), ctx.w)]), None, None, None, None


def _fused_against_loop(T, device, tol):
    """The module's fused path against its per-expert loop. Adapter B is not zero, so the delta and A's gradient are not either."""
    m = _make(E=8, H=64, I=64, seed=10)
    x, idx, sc = _route(m, T=T, seed=29, device=device)
    if T > 1:
        idx[3, 1] = m["E"]                                              # transformers' padded routing: that pair is dropped
    res = []
    for mode in ("loop", "fused"):
        mod = _lora(m, device, mode=mode, seed=31)
        with torch.no_grad():
            for i, p in enumerate((mod.gate_up_lora_B, mod.down_lora_B)):
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)) * 0.05)
        xi = x.clone().requires_grad_(True)
        out = mod(xi, idx, sc)
        out.float().pow(2).sum().backward()
        res.append([out.detach(), xi.grad] + [p.grad for p in mxfp4_qlora.adapter_parameters(mod)])
    for name, a, b in zip(("out", "x", "gu_A", "gu_B", "dn_A", "dn_B"), res[1], res[0]):
        rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
        assert b.any() and rel <= tol, (name, float(rel))


@pytest.mark.parametrize("T", [1, 48])
def test_the_fused_path_equals_the_loop(T, monkeypatch):
    pytest.importorskip("triton", reason="the fused path's combine is imported from mxfp4_pipelined")
    monkeypatch.setattr(mxfp4_qlora, "_FusedGroupedMxfp4", _FrozenStandIn)
    _fused_against_loop(T, "cpu", 2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("T", [1, 48])
def test_the_compiled_fused_path_equals_the_loop(T):
    """The same with the compiled frozen kernel, in the band of test_mxfp4_qlora.py's test_fused_matches_loop, whose adapter B is zero."""
    pytest.importorskip("triton")
    _fused_against_loop(T, "cuda", 3e-2)


def test_autograd_keeps_no_copy_per_row():
    def kept(fn, x, A, B):
        seen = {}

        def pack(t):
            seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t
        leaves = [t.clone().requires_grad_(True) for t in (x, A, B)]
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = fn(*leaves)                                           # held to the end: the storages stay distinct
        return sum(seen.values()), out
    x, A, B, _ = _case(16, torch.float32)
    ids = torch.repeat_interleave(torch.tensor(EIDS), torch.tensor(SIZES))
    per_row = sum(SIZES) * (A[0].numel() + B[0].numel()) * 4
    old, _o = kept(lambda x, A, B: _per_row(x, ids, A, B, 2.0), x, A, B)
    new, _n = kept(_grouped, x, A, B)
    assert old >= per_row
    assert new < per_row / 2, (new, per_row)
