"""Gradient correctness for the differentiable grouped NF4 GEMM.

The fused kernel is forward-only, so training fell back to
dequantize-then-matmul. nf4_qlora wraps it so dL/dx flows. The bar: gradients
must match the dequantize-then-matmul path they replace, or the fused training
path is silently wrong in a way loss curves would hide for a long time.

The kernel itself is CUDA/Triton, so the fused arm is skipped without a GPU --
but the REFERENCE arm and the LoRA composition are pure torch and run on CPU,
which is what keeps this test meaningful in CI.
"""
import pytest
import torch

from nf4_grouped import dequant_ref
from nf4_pack_ref import quantize_pack_nf4
from nf4_qlora import (ExpertRowOrder, FusedGroupedNf4, fused_grouped_lora,  # noqa: F401
                       lora_delta_grouped)

E, N, K, R = 4, 64, 128, 8
CUDA = torch.cuda.is_available()


def _packed_stack(seed=0):
    torch.manual_seed(seed)
    packed, absmax = [], []
    for _ in range(E):
        w = torch.randn(N, K)
        p, a = quantize_pack_nf4(w)
        packed.append(p.reshape(N, K // 2))
        absmax.append(a.reshape(N, K // 64).float())
    return torch.stack(packed), torch.stack(absmax)


def _grouped_inputs(rows_per_expert=3):
    sizes = [rows_per_expert] * E
    expert_ids = list(range(E))
    a = torch.randn(rows_per_expert * E, K, dtype=torch.float32)
    return a, sizes, expert_ids


def _reference_forward(a_cat, packed, absmax, sizes, expert_ids):
    """What the fused path replaces: decode each expert, dense matmul."""
    outs, row = [], 0
    for g, e in enumerate(expert_ids):
        n = sizes[g]
        w = dequant_ref(packed[e], absmax[e], N, K).to(a_cat.dtype)
        outs.append(a_cat[row:row + n] @ w.T)
        row += n
    return torch.cat(outs, dim=0)


def test_lora_delta_matches_explicit_per_expert_math():
    """The grouped delta must equal B_e @ (A_e @ x) computed row by row."""
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    A = torch.randn(E, R, K) * 0.05
    B = torch.randn(E, N, R) * 0.05
    got = lora_delta_grouped(a, A, B, sizes, eids)
    row = 0
    for g, e in enumerate(eids):
        n = sizes[g]
        want = (a[row:row + n] @ A[e].T) @ B[e].T
        torch.testing.assert_close(got[row:row + n], want, rtol=1e-5, atol=1e-5)
        row += n


def test_delta_applies_lora_alpha_over_r_scaling():
    """The delta must equal scaling * B(Ax), matching ExpertsLoRA._lora.

    Shipped without this, lora_delta_grouped ignored `scaling` while the caller
    ran alpha=16/r=8 -- so every fused update was exactly HALF the reference's.
    Forward parity and bit-exactness both still passed; only the training
    TRAJECTORY diverged (48-layer gate: median loss delta 0.367 vs a 0.05 band).
    A test that only checks shapes or zero-B cannot see this.
    """
    import torch.nn.functional as F
    a, sizes, eids = _grouped_inputs()
    A = torch.randn(E, R, K) * 0.05
    B = torch.randn(E, N, R) * 0.05
    for alpha, r in ((16, 8), (32, 8), (8, 8)):
        scaling = alpha / r
        got = lora_delta_grouped(a, A, B, sizes, eids, scaling)
        row = 0
        for g, e in enumerate(eids):
            n = sizes[g]
            want = scaling * F.linear(F.linear(a[row:row + n], A[e]), B[e])
            torch.testing.assert_close(got[row:row + n], want, rtol=1e-5, atol=1e-5)
            row += n
    # and scaling=1 must NOT silently equal scaling=2
    d1 = lora_delta_grouped(a, A, B, sizes, eids, 1.0)
    d2 = lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    assert not torch.allclose(d1, d2), "scaling argument is being ignored"


def test_zero_B_delta_is_exactly_zero():
    """B is zero-initialised, so an untrained adapter must contribute NOTHING
    -- identically, not approximately. e4b's delegate-to-base decision rests on
    this being exact."""
    a, sizes, eids = _grouped_inputs()
    A = torch.randn(E, R, K)
    B = torch.zeros(E, N, R)
    d = lora_delta_grouped(a, A, B, sizes, eids)
    assert torch.count_nonzero(d) == 0


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_fused_backward_matches_dequant_reference(monkeypatch):
    """dL/dx through the fused kernel == dL/dx through decode-then-matmul."""
    # GNF4_TRAIN_GEMM=fused EXPLICITLY: on compute capability 9.0 the default (`auto`) is the grouped_mm route, whose GEMMs are
    # not this exact loop.
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()

    a_ref = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    out_ref = _reference_forward(a_ref, packed_c, absmax_c, sizes, eids)
    out_ref.sum().backward()

    a_fus = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    # dgrad_kernel=False EXPLICITLY: this test is about the exact loop, and the
    # default became the kernel on 2026-08-12. Pinning the flag here keeps the
    # exactness assertion below meaningful instead of silently re-scoping it to
    # whatever the default happens to be.
    out_fus = FusedGroupedNf4.apply(a_fus, packed_c, absmax_c, sizes, eids,
                                    None, False)
    out_fus.sum().backward()

    # Tolerances from the DTYPE, not from what happens to pass. bf16 carries an
    # 8-bit mantissa (eps ~ 2**-8 ~ 3.9e-3); a K-term dot product accumulates
    # ~sqrt(K)*eps, so at K=128 elementwise agreement better than ~4% is not
    # available, and the kernel accumulates in a different order than a dense
    # matmul. Measured on sm_86 and sm_89: forward relative Frobenius error
    # 0.0027 -- an order of magnitude inside that bound.
    fwd_rel = ((out_fus.float() - out_ref.float()).norm()
               / out_ref.float().norm()).item()
    assert fwd_rel < 1e-2, f"forward relative error {fwd_rel} exceeds bf16 budget"
    torch.testing.assert_close(out_fus, out_ref, rtol=5e-2, atol=5e-2)
    # The gradient is grad_out @ W with W decoded by the same oracle the
    # reference uses, so this should be EXACT, not merely close. Measured 0.0
    # relative error on both architectures. Asserting exactness makes any future
    # drift in the backward loud.
    grad_rel = ((a_fus.grad.float() - a_ref.grad.float()).norm()
                / a_ref.grad.float().norm()).item()
    assert grad_rel == 0.0, f"backward is no longer exact: rel {grad_rel}"


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_lora_params_receive_gradient_through_the_fused_path():
    """The whole point: A and B must train while the kernel does the base GEMM."""
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()
    a_c = a.cuda().to(torch.bfloat16)
    A = (torch.randn(E, R, K, device="cuda") * 0.05).requires_grad_(True)
    B = (torch.zeros(E, N, R, device="cuda")).requires_grad_(True)

    out = fused_grouped_lora(a_c, packed_c, absmax_c, sizes, eids, A, B)
    out.sum().backward()
    assert A.grad is not None and B.grad is not None
    # B starts at zero so dL/dA is zero, but dL/dB must not be
    assert torch.count_nonzero(B.grad) > 0, "B received no gradient"


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_backward_holds_one_decoded_expert_at_a_time():
    """The memory guarantee: backward re-decodes per expert, so peak must scale
    with ONE dense expert, not all of them.

    Sized so weights actually dominate: at the toy size used elsewhere the whole
    stack is 64 KB and peak is swamped by allocator overhead (~17 MB), which is
    why an earlier version of this test asserted something it could not measure.
    """
    BIG_E, BIG_N, BIG_K = 32, 512, 1024
    torch.manual_seed(1)
    packed, absmax = [], []
    for _ in range(BIG_E):
        p, am = quantize_pack_nf4(torch.randn(BIG_N, BIG_K))
        packed.append(p.reshape(BIG_N, BIG_K // 2))
        absmax.append(am.reshape(BIG_N, BIG_K // 64).float())
    packed_c = torch.stack(packed).cuda()
    absmax_c = torch.stack(absmax).cuda()
    sizes = [2] * BIG_E
    eids = list(range(BIG_E))
    a_c = torch.randn(2 * BIG_E, BIG_K, device="cuda",
                      dtype=torch.bfloat16).requires_grad_(True)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = FusedGroupedNf4.apply(a_c, packed_c, absmax_c, sizes, eids)
    out.sum().backward()
    torch.cuda.synchronize()
    growth = torch.cuda.max_memory_allocated() - base

    one_dense = BIG_N * BIG_K * 4          # fp32 decode of a single expert
    all_dense = BIG_E * one_dense
    assert growth < all_dense / 4, (
        f"peak growth {growth} approaches all-experts-dense {all_dense}: "
        "backward looks like it is retaining decoded weights")


# --- lora_delta_grouped: batched padded-bmm vs the per-expert loop it replaced ---
#
# The loop is kept as `_lora_delta_loop_reference` and is the oracle here. These run on
# CPU: the delta is pure torch, so CI exercises them without a GPU.

def _lora_params(n_exp=E, out=N, k=K, r=R, seed=3):
    torch.manual_seed(seed)
    A = torch.randn(n_exp, r, k, dtype=torch.float32) * 0.05
    B = torch.randn(n_exp, out, r, dtype=torch.float32) * 0.05
    return A.requires_grad_(True), B.requires_grad_(True)


def _delta_fwd_bwd(fn, a_cat, A, B, sizes, eids, scaling):
    a = a_cat.detach().clone().requires_grad_(True)
    A2, B2 = A.detach().clone().requires_grad_(True), B.detach().clone().requires_grad_(True)
    out = fn(a, A2, B2, sizes, eids, scaling)
    torch.manual_seed(9)
    (out * torch.randn_like(out)).sum().backward()   # not .sum(): cancellation hides sign errors
    return out.detach(), a.grad.clone(), A2.grad.clone(), B2.grad.clone()


@pytest.mark.parametrize("sizes,eids", [
    ([3, 3, 3, 3], [0, 1, 2, 3]),          # uniform — the batched path, no padding
    ([1, 7, 2, 5], [0, 1, 2, 3]),          # ragged — batched, real padding
    ([4, 0, 6, 0], [0, 1, 2, 3]),          # empty groups must not shift the row map
    ([5, 2], [3, 0]),                      # subset of experts, out of order
])
def test_batched_lora_delta_matches_the_per_expert_loop(sizes, eids):
    """Forward AND all three gradients. A delta that is right in the forward and wrong
    in dL/dA still trains — it just trains something else."""
    from nf4_qlora import _lora_delta_loop_reference, lora_delta_grouped

    torch.manual_seed(4)
    a_cat = torch.randn(sum(sizes), K, dtype=torch.float32)
    A, B = _lora_params()
    ref = _delta_fwd_bwd(_lora_delta_loop_reference, a_cat, A, B, sizes, eids, 2.0)
    got = _delta_fwd_bwd(lora_delta_grouped, a_cat, A, B, sizes, eids, 2.0)
    for name, r, g in zip(("out", "dL/da", "dL/dA", "dL/dB"), ref, got):
        assert torch.allclose(g, r, rtol=1e-4, atol=1e-5), (
            f"{name} diverged: max {(g - r).abs().max():.3e}")


def test_batched_lora_delta_keeps_the_scaling():
    """alpha/r shipping as 1.0 once already made every update half-size and cost a
    48-layer parity gate to catch (see the docstring). Pin it on the batched path."""
    from nf4_qlora import _lora_delta_loop_reference, lora_delta_grouped

    torch.manual_seed(5)
    sizes, eids = [2, 2, 2, 2], [0, 1, 2, 3]
    a_cat = torch.randn(sum(sizes), K, dtype=torch.float32)
    A, B = _lora_params()
    one = lora_delta_grouped(a_cat, A, B, sizes, eids, 1.0)
    two = lora_delta_grouped(a_cat, A, B, sizes, eids, 2.0)
    assert torch.allclose(two, 2.0 * one, rtol=1e-5, atol=1e-6)
    assert torch.allclose(one, _lora_delta_loop_reference(a_cat, A, B, sizes, eids, 1.0),
                          rtol=1e-4, atol=1e-5)


def test_pathological_skew_pads_when_it_fits_and_loops_when_it_would_not(monkeypatch):
    """P46 (experts4bit-qlora RESULTS-p46.md): the `auto` rule is structural. Router skew makes the padded
    block G*max(sizes) rows wide however few are real; since 0.32.1 that is fine while it FITS (the loop is
    launch-bound, the wasted flops are rank-r) and the loop is used only past the padded-bytes limit, or past
    the flop-waste ratio when NF4_QLORA_PAD_WASTE_LIMIT is explicitly set. The route changes, never the result."""
    import nf4_qlora as q
    from nf4_qlora import _PAD_WASTE_LIMIT, lora_delta_grouped, _lora_delta_loop_reference

    n_exp = 8
    sizes, eids = [200] + [1] * (n_exp - 1), list(range(n_exp))   # 1600 padded for 207 real: waste 7.7x
    assert len(sizes) * max(sizes) > _PAD_WASTE_LIMIT * sum(sizes), "fixture not skewed enough"
    torch.manual_seed(6)
    a_cat = torch.randn(sum(sizes), K, dtype=torch.float32)
    A, B = _lora_params(n_exp=n_exp)
    want = _lora_delta_loop_reference(a_cat, A, B, sizes, eids, 1.5)
    monkeypatch.delenv("NF4_QLORA_PAD_WASTE_LIMIT", raising=False)
    monkeypatch.delenv("NF4_QLORA_PAD_BYTES_LIMIT", raising=False)
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "auto")
    before = dict(q.LORA_PATH_STATS)
    assert torch.allclose(lora_delta_grouped(a_cat, A, B, sizes, eids, 1.5), want, rtol=1e-4, atol=1e-5)
    assert q.LORA_PATH_STATS["padded"] == before["padded"] + 1, "skew that fits pads (the P46 rule)"
    assert abs(q.LORA_PAD_WASTE["last"] - 1600 / 207) < 1e-9 and q.LORA_PAD_WASTE["max"] >= q.LORA_PAD_WASTE["last"]
    assert q.LORA_PAD_WASTE["last_bytes"] == 8 * 200 * (K + B.shape[1]) * 4
    # the structural guard: a padded block over the byte limit loops
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", str(q.LORA_PAD_WASTE["last_bytes"] - 1))
    before = dict(q.LORA_PATH_STATS)
    assert torch.allclose(lora_delta_grouped(a_cat, A, B, sizes, eids, 1.5), want, rtol=1e-4, atol=1e-5)
    assert q.LORA_PATH_STATS["loop"] == before["loop"] + 1
    monkeypatch.delenv("NF4_QLORA_PAD_BYTES_LIMIT")
    # the opt-in flop-waste guard still works when asked for
    monkeypatch.setenv("NF4_QLORA_PAD_WASTE_LIMIT", str(_PAD_WASTE_LIMIT))
    before = dict(q.LORA_PATH_STATS)
    assert torch.allclose(lora_delta_grouped(a_cat, A, B, sizes, eids, 1.5), want, rtol=1e-4, atol=1e-5)
    assert q.LORA_PATH_STATS["loop"] == before["loop"] + 1


def test_no_rows_returns_none_as_before():
    """`fused_grouped_lora` does `out + delta`, so this contract is load-bearing."""
    from nf4_qlora import lora_delta_grouped

    A, B = _lora_params()
    assert lora_delta_grouped(torch.zeros(0, K), A, B, [0, 0, 0, 0], [0, 1, 2, 3], 1.0) is None
# --- the opt-in dgrad route through the autograd Function --------------------

@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_dgrad_kernel_is_on_by_default(monkeypatch):
    """The default backward is the single-launch kernel, since 2026-08-12.

    Inverted from `test_dgrad_kernel_is_off_by_default`. The old default was the
    exact loop, defended on the grounds that a ~2.9e-3 gradient should not be
    inherited silently. What it cost is what 0.7.0 already published: the loop
    materializes a decoded expert per group — the very round trip the fused
    forward exists to avoid — and measures an order of magnitude slower than
    the kernel on the same problem.

    This test now pins the OTHER direction: the default must be the kernel, and
    `dgrad_kernel=False` must still reach the exact loop. Both halves are
    asserted here so a future flip in either direction is loud.
    """
    # GNF4_TRAIN_GEMM=fused: these assert the fused dgrad KERNEL; under `auto` a call with few groups takes the dense route
    # off sm_90 (and the grouped_mm route on sm_90), which is not this kernel.
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()

    a_ref = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    _reference_forward(a_ref, packed_c, absmax_c, sizes, eids).sum().backward()

    def _rel(grad):
        return ((grad.float() - a_ref.grad.float()).norm()
                / a_ref.grad.float().norm()).item()

    a_def = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    FusedGroupedNf4.apply(a_def, packed_c, absmax_c, sizes, eids).sum().backward()
    rel_default = _rel(a_def.grad)
    assert rel_default > 0.0, (
        "default backward is exact — the dgrad kernel is off again, or it "
        "silently fell back")
    assert rel_default < 1e-2, (
        f"default backward relative error {rel_default} exceeds the bf16 budget")

    a_exact = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    FusedGroupedNf4.apply(a_exact, packed_c, absmax_c, sizes, eids,
                          None, False).sum().backward()
    assert _rel(a_exact.grad) == 0.0, (
        "dgrad_kernel=False no longer reaches the exact loop — the escape hatch "
        "the new default depends on is broken")


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_dgrad_kernel_route_matches_within_the_bf16_budget(monkeypatch):
    """Opted in, the gradient must still agree with decode-then-matmul."""
    # GNF4_TRAIN_GEMM=fused: these assert the fused dgrad KERNEL; under `auto` a call with few groups takes the dense route
    # off sm_90 (and the grouped_mm route on sm_90), which is not this kernel.
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()

    a_ref = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    _reference_forward(a_ref, packed_c, absmax_c, sizes, eids).sum().backward()

    a_k = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    FusedGroupedNf4.apply(a_k, packed_c, absmax_c, sizes, eids, None, True).sum().backward()
    assert a_k.grad.shape == a_ref.grad.shape
    rel = ((a_k.grad.float() - a_ref.grad.float()).norm()
           / a_ref.grad.float().norm()).item()
    assert rel < 1e-2, f"dgrad-kernel backward relative error {rel} exceeds the bf16 budget"
    assert rel > 0.0, "identical to the loop — the opt-in did not take effect"


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_dgrad_kernel_opt_in_falls_back_for_offload_staged_weights():
    """Opting in is a preference, not an assertion.

    The offload case is the one that matters: `weights_fn` hands back CPU-resident
    storage, and the kernel would need the whole stack on device — the thing
    offload exists to avoid. Backward must quietly take the per-expert staging
    loop and still produce a correct gradient, not raise.
    """
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()

    a_ref = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    _reference_forward(a_ref, packed_c, absmax_c, sizes, eids).sum().backward()

    a_off = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
    out = FusedGroupedNf4.apply(a_off, packed_c, absmax_c, sizes, eids,
                                lambda: (packed, absmax), True)   # CPU-staged
    out.sum().backward()
    assert a_off.grad is not None and torch.isfinite(a_off.grad).all()
    # It took the loop, so the gradient is the EXACT one, not the kernel's.
    rel = ((a_off.grad.float() - a_ref.grad.float()).norm()
           / a_ref.grad.float().norm()).item()
    assert rel == 0.0, f"offload fallback did not take the exact loop: rel {rel}"


@pytest.mark.parametrize("route", ["fused", "decoded"])
def test_a_second_gradient_is_refused_where_the_kernel_would_lose_it(monkeypatch, route):
    """#640. The compiled kernels are stood in for by functions that write outside autograd, as those do; the rest is the shipped code."""
    import nf4_grouped
    import nf4_route
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()

    def by_group(x, B, am, sizes, ids, back):
        with torch.no_grad():
            w = [nf4_grouped.dequant_ref(B[e], am[e], N, K).to(x.dtype) for e in ids]
            return torch.cat([p @ (m if back else m.T) for p, m in zip(x.split(list(sizes)), w)])
    for module, forward, backward in ((nf4_grouped, "gemm_4bit_grouped", "dgrad_4bit_grouped"), (nf4_route, "decoded_forward", "decoded_dgrad")):
        monkeypatch.setattr(module, forward, lambda x, *rest: by_group(x, *rest, False))
        monkeypatch.setattr(module, backward, lambda g, *rest: by_group(g, *rest, True))
    monkeypatch.setattr(nf4_grouped, "dgrad_eligible", lambda *_: None)
    monkeypatch.setattr(nf4_route, "train_gemm_route", lambda *_: route)
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    leaves = [t.requires_grad_() for t in (a, torch.randn(E, R, K) * 0.05, torch.randn(E, N, R) * 0.05)]

    def gradients(loss, graph, **kw):
        out = fused_grouped_lora(leaves[0], packed, absmax, sizes, eids, leaves[1], leaves[2], **kw)
        return torch.autograd.grad(loss(out), leaves, create_graph=graph)

    def square(y):
        return (y ** 2).sum()
    with pytest.raises(RuntimeError, match="create_graph=True is not supported by the compiled backward.*dgrad_kernel=False"):
        gradients(square, True)
    plain = gradients(square, False)                                   # training: as before
    weights = torch.randn(sum(sizes), N)
    linear = gradients(lambda y: (y * weights).sum(), True)            # its gradient carries no graph, so the kernel loses nothing
    assert torch.equal(linear[0], gradients(lambda y: (y * weights).sum(), False)[0])
    out = fused_grouped_lora(leaves[0], packed, absmax, sizes, eids, leaves[1], leaves[2])
    given = torch.autograd.grad(out, leaves, weights.clone().requires_grad_())     # carries a graph, but no second gradient is asked for
    assert torch.equal(given[0], linear[0])

    # the way out that the message names, against autograd's own two passes
    first = gradients(square, True, dgrad_kernel=False)
    got = torch.autograd.grad(sum((t ** 2).sum() for t in first), leaves)
    parts, row = [], 0
    for n, e in zip(sizes, eids):
        x = leaves[0][row:row + n]
        parts.append(x @ nf4_grouped.dequant_ref(packed[e], absmax[e], N, K).T + x @ leaves[1][e].T @ leaves[2][e].T)
        row += n
    want_first = torch.autograd.grad(square(torch.cat(parts)), leaves, create_graph=True)
    want = torch.autograd.grad(sum((t ** 2).sum() for t in want_first), leaves)
    for x, y in zip((*plain, *first, *got), (*want_first, *want_first, *want)):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-4 * float(y.detach().abs().max()))


def test_compact_buckets_name_the_way_out_of_a_second_gradient(monkeypatch):
    """#640: they raised before as well, but with torch's words about ``out=``."""
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    monkeypatch.setenv("NF4_QLORA_SINGLE_LADDER", "0")
    sizes, eids = [5, 2, 7], [2, 1, 3]
    leaves = [torch.randn(s, dtype=torch.float64).requires_grad_() for s in ((14, K), (E, R, K), (E, N, R))]

    def second(buckets, compact):
        monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", buckets)
        monkeypatch.setenv("NF4_QLORA_COMPACT_BUCKETS", compact)
        first = torch.autograd.grad((lora_delta_grouped(*leaves, sizes, eids) ** 2).sum(), leaves, create_graph=True)
        return torch.autograd.grad(sum((t ** 2).sum() for t in first), leaves)
    with pytest.raises(RuntimeError, match="compact buckets: set NF4_QLORA_COMPACT_BUCKETS=0"):
        second("1", "1")
    for x, y in zip(second("1", "0"), second("0", "0")):
        torch.testing.assert_close(x, y)


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_dgrad_stats_name_the_backward_that_served_each_call(monkeypatch):
    """DGRAD_STATS counts the kernel, and every fall to the loop WITH its reason: an engagement census reads it to tell a run
    that had the kernel from one that silently did not."""
    import nf4_qlora
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    monkeypatch.setattr(nf4_qlora, "DGRAD_STATS",
                        {"kernel": 0, "grouped_mm": 0, "dense": 0, "loop": 0, "loop_reasons": {}})
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()

    def _bwd(*extra):
        x = a.clone().cuda().to(torch.bfloat16).requires_grad_(True)
        FusedGroupedNf4.apply(x, packed_c, absmax_c, sizes, eids, *extra).sum().backward()

    _bwd()                                                  # the default: the kernel
    _bwd(None, False)                                       # the exact loop, asked for
    _bwd(lambda: (packed, absmax), True)                    # CPU-staged storage: the loop, not asked for
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "dense")
    _bwd()                                                  # the opt-in dense route (any CUDA card)
    st = nf4_qlora.DGRAD_STATS
    assert (st["kernel"], st["grouped_mm"], st["dense"], st["loop"]) == (1, 0, 1, 2), st
    assert st["loop_reasons"] == {"dgrad_kernel=False": 1, "storage on another device (offload-staged)": 1}, st


@pytest.mark.skipif(not CUDA, reason="fused kernel is CUDA/Triton only")
def test_dgrad_kernel_reaches_lora_params_too():
    """The flag threads through fused_grouped_lora; A and B must still train."""
    packed, absmax = _packed_stack()
    a, sizes, eids = _grouped_inputs()
    packed_c, absmax_c = packed.cuda(), absmax.cuda()
    a_c = a.cuda().to(torch.bfloat16)
    A = (torch.randn(E, R, K, device="cuda") * 0.05).requires_grad_(True)
    B = (torch.randn(E, N, R, device="cuda") * 0.05).requires_grad_(True)
    out = fused_grouped_lora(a_c, packed_c, absmax_c, sizes, eids, A, B,
                             dgrad_kernel=True)
    out.sum().backward()
    assert torch.count_nonzero(A.grad) > 0 and torch.count_nonzero(B.grad) > 0



# --- P46: the delta's path is a recorded choice (NF4_QLORA_LORA_PATH / NF4_QLORA_PAD_WASTE_LIMIT / LORA_PATH_STATS) ---
def _p46_case(seed=0, E=6, r=4, K=16, N=12):
    g = torch.Generator().manual_seed(seed)
    sizes = [7, 0, 1, 30, 2, 5]                       # skewed: 5 groups * widest 30 = 150 > 4 * 45 = 180? no -> ratio 3.3
    eids = list(range(E))
    total = sum(sizes)
    a = torch.randn(total, K, generator=g)
    A = torch.randn(E, r, K, generator=g) * 0.1
    B = torch.randn(E, N, r, generator=g) * 0.1
    return a, A, B, sizes, eids


def test_p46_path_env_selects_and_counts(monkeypatch):
    import nf4_qlora as q
    a, A, B, sizes, eids = _p46_case()
    ref = q._lora_delta_loop_reference(a, A, B, sizes, eids, 2.0)
    for path, key in (("loop", "loop"), ("padded", "padded"), ("auto", "padded")):
        monkeypatch.setenv("NF4_QLORA_LORA_PATH", path)
        before = dict(q.LORA_PATH_STATS)
        got = q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), path
        assert q.LORA_PATH_STATS[key] == before[key] + 1, (path, key)
    # the waste limit is an OPT-IN guard on the auto rule (0.32.1): set, it loops above the ratio; unset, no waste guard
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "auto")
    monkeypatch.setenv("NF4_QLORA_PAD_WASTE_LIMIT", "1.0")     # 150 > 45 -> loop
    before = dict(q.LORA_PATH_STATS)
    q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    assert q.LORA_PATH_STATS["loop"] == before["loop"] + 1
    monkeypatch.setenv("NF4_QLORA_PAD_WASTE_LIMIT", "100")
    before = dict(q.LORA_PATH_STATS)
    q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    assert q.LORA_PATH_STATS["padded"] == before["padded"] + 1
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "nonsense")
    with pytest.raises(ValueError, match="NF4_QLORA_LORA_PATH"):
        q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)


def test_grouped_mm_path_refuses_before_torch_can_loop(monkeypatch):
    """From torch 2.9 on ``torch._grouped_mm`` no longer raises on a card it has no kernel for: it loops over the experts."""
    from types import SimpleNamespace
    import nf4_qlora as q
    import nf4_route

    def looped(*args, **kwargs):
        raise AssertionError("torch._grouped_mm was called")
    monkeypatch.setattr(torch, "_grouped_mm", looped, raising=False)
    monkeypatch.setattr(nf4_route, "_capability", lambda dev: (12, 0))
    a, A, B, sizes, eids = _p46_case()
    on_card = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0), shape=a.shape)
    with pytest.raises(RuntimeError, match=r"NF4_QLORA_LORA_PATH=grouped_mm: .*compute capability 12\.0"):
        q._lora_delta_grouped_mm(on_card, A, B, [s for s in sizes if s], [g for g, s in enumerate(sizes) if s], eids, 2.0)


def test_p46_grouped_mm_refuses_on_cpu_and_matches_on_cuda(monkeypatch):
    import nf4_qlora as q
    a, A, B, sizes, eids = _p46_case()
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "grouped_mm")
    with pytest.raises(RuntimeError, match="needs CUDA"):
        q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    if not CUDA:
        pytest.skip("grouped_mm parity needs a CUDA device")
    a, A, B, sizes, eids = _p46_case(r=8, N=16)     # torch's grouped kernel takes strides of 16 bytes only: 8 bf16 values
    a, A, B = a.cuda().bfloat16(), A.cuda().bfloat16(), B.cuda().bfloat16()
    ref = q._lora_delta_loop_reference(a, A, B, sizes, eids, 2.0)
    from nf4_route import grouped_mm_refusal
    if grouped_mm_refusal(torch.cuda.get_device_capability(), torch.__version__, amd=bool(torch.version.hip)):
        with pytest.raises(RuntimeError, match="NF4_QLORA_LORA_PATH=grouped_mm"):
            q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
        return
    got = q.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    assert got.shape == ref.shape and torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("adapters", [False, True])
def test_physical_row_order_keeps_logical_gradients(monkeypatch, adapters):
    """Only base weights move. The trainable delta and its gradients stay logical."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")
    p, a = (t.cuda() for t in _packed_stack(seed=315))
    layout = ExpertRowOrder([3, 0, 2, 1])
    ids, sizes = [0, 1, 3], [2, 4, 1]
    x = torch.randn(sum(sizes), K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(sum(sizes), N, device="cuda", dtype=torch.bfloat16)
    pair = tuple(torch.randn(shape, device="cuda", dtype=x.dtype, requires_grad=True)
                 for shape in ((E, R, K), (E, N, R))) if adapters else ()

    def run(packed, scales, **kwargs):
        out = fused_grouped_lora(x, packed, scales, sizes, ids, *pair, **kwargs)
        return (out.detach(), *torch.autograd.grad(out, (x, *pair), dy))

    ref = run(p, a)
    order = list(layout.order)
    got = run(p[order], a[order], frozen_expert_ids=layout.slots(ids))
    for original, reordered in zip(ref, got):
        assert original.isfinite().all() and original.count_nonzero()
        assert torch.equal(original, reordered)
    with pytest.raises(ValueError):
        run(p, a, frozen_expert_ids=[0, E, 1])


@pytest.mark.parametrize("missing", [0, 1])
def test_half_pair_rejected_before_kernel(missing):
    pair = [torch.zeros(1), torch.zeros(1)]
    pair[missing] = None
    with pytest.raises(ValueError, match="both LoRA matrices"):
        fused_grouped_lora(None, None, None, (), (), *pair)


def test_small_plans_minimize_rows_and_cover_all():
    layout = ExpertRowOrder.from_counts([3, 0, 9, 2, 5, 0, 0], [3, 0, 1, 2, 3, 0, 0])
    assert layout.order == (4, 0, 3, 2, 1, 5, 6)
    for limit in (1, 2, 4, 8):
        supersets = [mask for mask in range(128) if (mask & ~(mask << 1)).bit_count() <= limit]
        for mask in range(128):
            ids = [e for e in range(7) if mask & (1 << e)]
            want = sum(1 << i for i in layout.slots(ids))
            plan = layout.plan(ids, limit)
            have = sum((1 << stop) - (1 << start) for start, stop in plan)
            assert len(plan) <= limit and have & want == want
            assert have.bit_count() == min(m.bit_count() for m in supersets if m & want == want)


def test_bad_slot_order_and_ids():
    with pytest.raises(ValueError):
        ExpertRowOrder([1, 1])
    with pytest.raises(ValueError):
        ExpertRowOrder([0, 1]).plan([-1], 1)
    with pytest.raises(ValueError):
        ExpertRowOrder([0, 1]).plan([1], 0)


def test_layout_is_fixed_and_supports_one_pass_id_lists():
    order = ExpertRowOrder([1, 2, 0])
    assert order.slots(iter([1, 0, 2])) == [0, 2, 1]
    with pytest.raises(AttributeError):
        order.inverse = (0, 1, 2)
