# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The device-routes prototype's whole training call (``nf4_device_routes.py``, #596) with the real frozen kernels, device-free (Triton
interpreter mode, CPU): output and gradients against the same call on host sizes, at skewed occupancies with empty experts."""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

pytest.importorskip("triton", reason="interpreter mode needs triton (Linux-only dependency)")

import nf4_grouped                                                                 # noqa: E402
import nf4_qlora                                                                   # noqa: E402
from nf4_device_routes import device_routes, fused_grouped_lora_device                                        # noqa: E402
from nf4_grouped import dequant_ref                                                # noqa: E402
from nf4_pack_ref import make_stack                                                # noqa: E402

if os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("the interpreter contract; the compiled check is test_device_routes.py's", allow_module_level=True)

K, N = 128, 72


def _run(fn, *leaves, gout):
    leaves = [t.clone().requires_grad_(True) for t in leaves]
    out = fn(*leaves)
    out.backward(gout)
    return [out.detach()] + [t.grad for t in leaves]


@pytest.mark.parametrize("counts", [[90, 0, 7, 32, 1, 0], [0, 0, 5], [0, 130, 0, 2]])
def test_equals_the_call_on_host_sizes(counts, monkeypatch):
    monkeypatch.setenv("GNF4_DEVICE_ROUTES", "1")
    # the forward's register-LUT loop calls tl.gather through a module alias the interpreter does not patch: take the plain loop,
    # which the interpreter runs correctly (test_interp_contract.py)
    monkeypatch.setattr(nf4_grouped, "HAS_TL_GATHER", False)
    monkeypatch.setattr(nf4_grouped, "_ALLOW_UNVERIFIED_V5", True)
    E, T = len(counts), sum(counts)
    packed, absmax = make_stack(E, N, K)
    g = torch.Generator().manual_seed(1)
    ids = torch.repeat_interleave(torch.arange(E), torch.tensor(counts))[torch.randperm(T, generator=g)]
    x, gout = torch.randn(T, K, generator=g).to(torch.bfloat16), torch.randn(T, N, generator=g).to(torch.bfloat16)
    A, B = torch.randn(E, 4, K, generator=g) * 0.1, torch.randn(E, N, 4, generator=g) * 0.1
    routes = device_routes(ids, E)
    sizes, present = [n for n in counts if n], [e for e, n in enumerate(counts) if n]
    got = _run(lambda x, A, B: fused_grouped_lora_device(x, packed, absmax, routes, A, B, scaling=0.5), x, A, B, gout=gout)
    want = _run(lambda x, A, B: nf4_qlora.fused_grouped_lora(x, packed, absmax, sizes, present, A, B, scaling=0.5), x, A, B, gout=gout)
    for name, a, b in zip(("out", "x", "A", "B"), got, want):
        rel = float((a.float() - b.float()).norm() / b.float().norm())
        assert a.dtype == b.dtype and rel <= 5e-3, (name, rel)
    # and the frozen part alone against the decoded weights
    out, gx = _run(lambda x: fused_grouped_lora_device(x, packed, absmax, routes), x, gout=gout)
    W = [dequant_ref(packed[e], absmax[e], N, K).float() for e in present]
    for got1, src, mul in ((out, x, lambda p, w: p @ w.T), (gx, gout, lambda p, w: p @ w)):
        ref = torch.cat([mul(p.float(), w) for p, w in zip(src.split(sizes), W)])
        assert float((got1.float() - ref).norm() / ref.norm()) <= 1e-2
