"""GNF4_TRITON_PREBIND (on by default; =0 turns it off): the training GEMMs' launches without Triton's per-call binding, and the host work
around them remembered by value, give the SAME values, bit for bit.

The prebound launch (``_triton_shim.prebind``) launches the very compiled kernel Triton's own lookup returns, across odd shapes and
misaligned pointers, and takes Triton's own path on a Triton release it was not written for, under a launch hook (or, from triton
3.7 on, a stages hook), or with a callable grid. Without a card, a stand-in for one keeps what each way hands a kernel's launcher: the same. ``_ValueMemo`` -- behind the faster ``to_device_i32`` hit, ``_prefill_block_m_cost`` and the grouped_mm route's
``_plan`` -- only ever answers with what the full path would build: a changed list, context or element type is a miss. The bar is
``torch.equal`` against the flag off for the fused forward, the dgrad and the route's dequant.
"""
import contextlib
import copy
import gc
import sys
import warnings
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import _triton_shim as shim
import nf4_grouped as NG
import nf4_route as NR

CUDA = torch.cuda.is_available()
SUPPORTED = shim.HAS_TRITON and shim._triton_version() in shim.PREBIND_TRITON
gpu = pytest.mark.skipif(not (CUDA and SUPPORTED), reason="needs CUDA and a Triton release the prebound path supports")


def test_on_unless_turned_off(monkeypatch):
    sentinel = object()
    monkeypatch.delenv("GNF4_TRITON_PREBIND", raising=False)
    assert shim.prebind_requested()                  # the default (experts4bit-qlora TC1 amendments 26 / 30)
    monkeypatch.setenv("GNF4_TRITON_PREBIND", "0")
    assert not shim.prebind_requested() and shim.prebind(sentinel) is sentinel
    monkeypatch.setenv("GNF4_TRITON_PREBIND", "1")
    assert shim.prebind_requested()
    assert shim.prebind(sentinel) is sentinel        # not a Triton kernel (or no Triton at all): returned as is
    assert NG._gemm_nf4_grouped_launch is NG._gemm_nf4_grouped or NG._PREBIND
    assert NR._dequant_groups_launch is NR._dequant_groups_kernel or NR._PREBIND


@pytest.mark.skipif(not shim.HAS_TRITON, reason="needs triton")
def test_unsupported_triton_version_keeps_tritons_launch(monkeypatch):
    k = NG._dgrad_nf4_grouped
    if SUPPORTED and type(k).__name__ == "JITFunction":
        assert isinstance(shim.prebind(k, force=True), shim.Prebound)
    monkeypatch.setattr(shim, "_PREBIND_WARNED", set())
    for v in ((3, 3), (3, 5), (3, 10), (4, 0), None):
        monkeypatch.setattr(shim, "_triton_version", lambda v=v: v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert shim.prebind(k, force=True) is k


@pytest.mark.skipif(not shim.HAS_TRITON or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs triton, compiled")
def test_an_unknown_triton_is_named_once(monkeypatch):
    """One warning a release; none for a covered one, with the shortcut off, on a ROCm build or for a function that is not Triton's."""
    k = NG._dgrad_nf4_grouped

    def heard(version, flag="1", hip=None, fn=k):
        monkeypatch.setattr(shim, "_triton_version", lambda: version)
        monkeypatch.setattr(torch.version, "hip", hip, raising=False)
        monkeypatch.setenv("GNF4_TRITON_PREBIND", flag)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            got = shim.prebind(fn)
        assert got is fn or version in shim.PREBIND_TRITON
        return [str(x.message) for x in w]

    monkeypatch.setattr(shim, "_PREBIND_WARNED", set())
    assert heard((3, 10), flag="0") == heard((3, 10), hip="6.2") == heard((3, 10), fn=len) == []
    (text,) = heard((3, 10))
    assert "covers Triton 3.4, 3.6, 3.7, 3.8, 3.9, not " in text and "the same results" in text
    assert heard((3, 10)) == [] and len(heard((4, 0))) == len(heard(None)) == 1
    assert [heard(v) for v in shim.PREBIND_TRITON] == [[]] * len(shim.PREBIND_TRITON)


@pytest.mark.skipif(not SUPPORTED or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs a supported Triton, compiled")
@pytest.mark.parametrize("change", ["moved", "no version", "both", "moved, covered"])
def test_an_unknown_triton_never_stops_the_import(monkeypatch, change):
    """``prebind`` runs while the kernels are imported: a Triton that moved its launch code or carries no version keeps its own launch."""
    monkeypatch.setattr(shim, "_PREBIND_WARNED", set())
    if "moved" in change:
        monkeypatch.setitem(sys.modules, "triton.runtime.jit", None)     # from here on importing it raises ModuleNotFoundError
    if change == "moved":
        monkeypatch.setattr(shim.triton, "__version__", "4.0.0")
    elif "covered" not in change:
        monkeypatch.delattr(shim.triton, "__version__")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert shim.prebind(NG._dgrad_nf4_grouped, force=True) is NG._dgrad_nf4_grouped
    want = {"moved": ["not 4.0.0: "], "moved, covered": []}.get(change, ["not this one: "])
    assert len(w) == len(want) and all(text in str(x.message) for text, x in zip(want, w))


@pytest.mark.skipif(not SUPPORTED or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs a supported Triton, compiled")
@pytest.mark.parametrize("knob,value", [("instrumentation_mode", "consan"), ("fpsan_homomorphic_casts", True)])
def test_a_changed_compile_knob_is_another_kernel(knob, value):
    """Triton puts these knobs into every launch's options, so a changed one must not reach the kernel kept for the old value. No GPU:
    Triton's launch is a stand-in that returns a new kernel each time."""
    p = shim.Prebound(NG._dgrad_nf4_grouped)
    p.device, p.stream = (lambda: 0), (lambda dev: 0)
    p.compilation = SimpleNamespace(instrumentation_mode="", fpsan_homomorphic_casts=False)
    p._triton = lambda grid, args, kwargs: SimpleNamespace(run=lambda *a: None, function=0, packed_metadata=b"")
    args = tuple(range(len(p.names)))
    first = p[(1,)](*args)
    assert p[(1,)](*args) is first and len(p.kernels) == 1
    setattr(p.compilation, knob, value)
    assert p[(1,)](*args) is not first and len(p.kernels) == 2


def _launches(name):
    """``(kernel, [(grid, args, kwargs), ...])`` in the shape of the package's own call sites, on CPU tensors. The first is a plain call; each
    of the others changes one thing Triton compiles another kernel for: a stride past 32 bits, a size that is odd, 1 or 17 (the same % 16 as
    1), pointers off a 16-byte boundary, and a launch option."""
    fn, grid, kw = {
        "dequant": (NR._dequant_groups_kernel, (2, 2, 3), dict(BLOCK_N=16, BLOCK_KB=256, QB=32)),
        "bf16": (NR._grouped_bf16_gemm_kernel, (3, 2), dict(BM=32, BN=64, BK=64, DOT_BF16=True, num_stages=3)),
        "forward": (NG._gemm_nf4_grouped, (5, 12), dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=64, GROUPS=1, VARIANT=0, num_stages=2)),
        "backward": (NG._dgrad_nf4_grouped, (5, 32), dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=64, num_stages=2)),
    }[name]
    out = []
    for k, n, wide, shift, warps in ((2048, 768, 4096, 0, 4), (2048, 768, 1 << 33, 0, 4), (2049, 768, 4096, 0, 4), (2048, 1, 4096, 0, 4),
                                     (2048, 17, 4096, 0, 4), (2048, 768, 4096, 1, 4), (2048, 768, 4096, 0, 8)):
        x, y, packed, scales, lut = (torch.zeros(64, dtype=t)[shift:] for t in (torch.bfloat16, torch.bfloat16, torch.uint8, torch.float32, torch.float32))
        row0, rows, group, ids = (torch.zeros(8, dtype=torch.int32) for _ in range(4))
        out.append((grid, {"dequant": (packed, scales, ids, lut, x, n, k, wide, 1024, 64, 1, 4096, 1),
                           "bf16": (x, y, x, row0, rows, group, shift * 42, n, k, 2048, wide, 1, 1, 768)}.get(
                               name, (x, packed, scales, y, lut, row0, rows, group, ids, k, n, wide, 1024, 64, 1)), dict(kw, num_warps=warps)))
    return fn, out


def _own(fn):
    """``fn`` with caches of its own: nothing compiled here stays with the package's kernel, and all of it goes when the copy does."""
    k = copy.copy(fn)
    k.device_caches = defaultdict(k.create_binder)
    return k


@contextlib.contextmanager
def _stand_in(launcher, unloaded=lambda function: None):
    """No card: Triton's own ``run``, key and compiler with a driver that stands in for an RTX 5090. ``launcher`` gets what a kernel's launcher
    is handed, ``unloaded`` the function whose module was unloaded. Every kernel made inside has to be gone, or without a module, at the end."""
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver
    functions = iter(range(1, 999))

    def load(*a):
        function = next(functions)
        return function, function, 0, 0, 1024                            # the module goes by its function's number
    card = SimpleNamespace(get_current_device=lambda: 63, get_current_stream=lambda dev: 700 + dev, get_current_target=lambda: GPUTarget("cuda", 120, 32),
                           launcher_cls=lambda src, meta: lambda *a: launcher(a),
                           utils=SimpleNamespace(load_binary=load, unload_module=unloaded, get_device_properties=lambda dev: {"max_shared_mem": 1 << 20}))
    saved = dict(vars(driver))
    driver.set_active(card)
    try:
        yield
    finally:
        vars(driver).clear()
        vars(driver).update(saved)


@pytest.mark.skipif(not SUPPORTED or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs a supported Triton, compiled")
@pytest.mark.parametrize("name", ["dequant", "bf16", "forward", "backward"])
def test_both_launches_hand_triton_the_same(name):
    """What each way hands a kernel's launcher, over launches that Triton compiles different kernels for."""
    fn, launches = _launches(name)
    k, calls = _own(fn), []

    def nothing(x):                                                      # no hook, a chain without one, or the metadata for it
        return x is None or type(x).__name__ == "LazyDict" or getattr(x, "calls", x) == []
    with _stand_in(calls.append):
        p = shim.Prebound(k)
        try:
            for grid, args, kw in launches:
                tritons = k[grid](*args, **kw)
                p[grid](*args, **kw)                                     # Triton's own launch the first time
                before = shim.PREBIND_STATS["prebound"]
                assert p[grid](*args, **kw) is tritons and shim.PREBIND_STATS["prebound"] == before + 1   # the very kernel: the same binary
                want, _, got = calls[-3:]
                assert got[:4] == tuple(grid) + (1,) * (3 - len(grid)) + (763,) and len(want) == len(got) == 9 + len(k.params)
                assert all(a is b or (nothing(a) if b is None else type(a) is type(b) and not torch.is_tensor(a) and a == b)
                           for a, b in zip(want, got))
                assert all(a is b for a, b in zip(args, got[9:]) if torch.is_tensor(a))
            assert len({c[4] for c in calls}) == len(launches)           # each case above is another kernel to Triton
        finally:
            for made in k.device_caches[63][0].values():
                made.module = None                                       # nothing to unload when it is freed


@pytest.mark.skipif(not SUPPORTED or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs a supported Triton, compiled")
def test_every_chunk_of_the_decoded_route_runs_one_compiled_kernel():
    """A chunk's place in the tile table, on or off a 16-byte boundary, and its first group are nothing Triton compiles for."""
    fn, ((grid, args, kw), *_) = _launches("bf16")
    k, made = _own(fn), set()
    with _stand_in(lambda a: made.add(a[4])):
        try:
            for at, first in ((0, 0), (4, 16), (1, 1), (3, 42), (2, 85)):
                k[grid](*args[:3], *(t[at:] for t in args[3:6]), first, *args[7:], **kw)
            assert len(made) == 1
        finally:
            for m in k.device_caches[63][0].values():
                m.module = None


def test_value_memo_answers_only_what_the_full_path_would_build():
    m = NG._ValueMemo(2)
    sizes, ids = [3, 5, 7], [0, 4, 9]
    m.put((sizes, ids), "ctx", "plan")
    assert m.get(([3, 5, 7], [0, 4, 9]), "ctx") == "plan"
    assert m.get(([3, 5, 7], [0, 4, 9]), "other stream") is None
    assert m.get(([3, 5, 8], [0, 4, 9]), "ctx") is None
    assert m.get(([3, 5, 7.0], [0, 4, 9]), "ctx") == "plan"            # 7.0 == 7: int(7.0) is what the full path uploads
    assert m.get(([3, 5, 7.5], [0, 4, 9]), "ctx") is None
    sizes[0] = 4                                                         # the snapshot is a copy: the caller's later edit is a miss
    assert m.get((sizes, ids), "ctx") is None
    m.put(([1.5, 2], [0, 1]), "ctx", "floats")                           # only all-int snapshots are stored
    assert m.get(([1.5, 2], [0, 1]), "ctx") is None
    m.put(([1], [2]), "a", 1)
    m.put(([1], [2]), "b", 2)
    assert m.get(([3, 5, 7], [0, 4, 9]), "ctx") is None                  # bounded: the oldest entry aged out


def test_block_m_cost_memo_is_value_identical(monkeypatch):
    g = torch.Generator().manual_seed(0)
    cases = [[1], [16, 17], [3, 300, 7, 64], [128] * 64] + [torch.randint(1, 900, (n,), generator=g).tolist() for n in (8, 128, 128)]
    monkeypatch.setattr(NG, "_PREBIND", False)
    want = [NG._prefill_block_m_cost(s) for s in cases] + [NG._prefill_block_m_cost(s, 40.0) for s in cases]
    monkeypatch.setattr(NG, "_PREBIND", True)
    for _ in range(2):
        got = [NG._prefill_block_m_cost(s) for s in cases] + [NG._prefill_block_m_cost(s, 40.0) for s in cases]
        assert got == want
    s = list(cases[-1])
    NG._prefill_block_m_cost(s)
    s[:] = [1] * len(s)                                                  # mutated in place after a call
    monkeypatch.setattr(NG, "_PREBIND", False)
    assert NG._prefill_block_m_cost(list(s)) == NG._block_m_cost(s, NG._TILE_D_DEFAULT)
    monkeypatch.setattr(NG, "_PREBIND", True)
    assert NG._prefill_block_m_cost(s) == NG._block_m_cost(s, NG._TILE_D_DEFAULT)


def test_capability_is_read_once_per_indexed_device(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (calls.append(d), (9, 0))[1])
    monkeypatch.setattr(NR, "_CAPABILITY", {})
    monkeypatch.setattr(NR, "_PREBIND", False)
    d0 = torch.device("cuda", 0)
    assert NR._capability(d0) == (9, 0) and NR._capability(d0) == (9, 0) and len(calls) == 2
    monkeypatch.setattr(NR, "_PREBIND", True)
    assert [NR._capability(d0) for _ in range(3)] == [(9, 0)] * 3 and len(calls) == 3
    NR._capability(torch.device("cuda"))                                 # no index: "the current device" may change, so not kept
    NR._capability(torch.device("cuda"))
    assert len(calls) == 5


def _flag(monkeypatch, on):
    monkeypatch.setattr(NG, "_PREBIND", on)
    monkeypatch.setattr(NR, "_PREBIND", on)
    for mod, name, k in ((NG, "_gemm_nf4_grouped_launch", NG._gemm_nf4_grouped), (NG, "_dgrad_nf4_grouped_launch", NG._dgrad_nf4_grouped),
                         (NR, "_dequant_groups_launch", NR._dequant_groups_kernel)):
        monkeypatch.setattr(mod, name, shim.prebind(k, force=True) if on else k)


def _stack(E, N, K, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    B = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda", generator=g)
    am = torch.rand(E, N, K // 64, device="cuda", generator=g) * 0.05 + 0.01
    return B, am


# (N, K, sizes, expert ids, elements of offset the activations start at): odd N, K at and off 128, many and few groups
CASES = [
    (96, 128, [3, 3, 3, 3], [0, 1, 2, 3], 0),
    (130, 192, [5, 1, 7], [2, 0, 3], 1),
    (17, 640, [9, 2, 4, 1], [5, 1, 4, 0], 3),
    (1536, 2048, [40, 1, 77, 16], [6, 1, 3, 7], 0),
    (2048, 768, [64] * 8, list(range(8)), 1),
]


@gpu
@pytest.mark.parametrize("N,K,sizes,eids,skip", CASES)
def test_fused_forward_dgrad_and_dequant_are_bit_identical(monkeypatch, N, K, sizes, eids, skip):
    E = 8
    B, am = _stack(E, N, K, seed=N + K)
    T = sum(sizes)
    g = torch.Generator(device="cuda").manual_seed(T)
    a = torch.randn(T * K + skip, device="cuda", generator=g).to(torch.bfloat16)[skip:].view(T, K)   # skip > 0: misaligned
    go = torch.randn(T, N, device="cuda", generator=g).to(torch.bfloat16)
    e_dev = torch.tensor(eids, dtype=torch.int32, device="cuda")
    outs = {}
    for on in (False, True):
        _flag(monkeypatch, on)
        for rep in range(2):                                             # the first call of a key fills, the second is the hit
            before = shim.PREBIND_STATS["prebound"]
            outs[on, rep] = (NG.gemm_4bit_grouped(a, B, am, list(sizes), list(eids)),
                             NG.dgrad_4bit_grouped(go, B, am, list(sizes), list(eids)),
                             NR.dequant_groups(B, am, e_dev, N, K))
            assert shim.PREBIND_STATS["prebound"] - before == (3 if on and rep else 0)       # each kernel really went the way it is compared for
    for rep in range(2):
        for x, y in zip(outs[False, rep], outs[True, rep]):
            assert torch.equal(x, y)


@gpu
def test_route_plan_is_value_identical_and_never_stale(monkeypatch):
    dev = torch.device("cuda", torch.cuda.current_device())
    sizes, eids = [5, 1, 7, 2], [6, 0, 3, 1]
    _flag(monkeypatch, False)
    want = [t.clone() for t in NR._plan(sizes, eids, dev)]
    _flag(monkeypatch, True)
    for _ in range(3):
        assert all(torch.equal(x, y) for x, y in zip(NR._plan(sizes, eids, dev), want))
    sizes[1] = 9                                                         # the same list object, new values: a new plan
    got = NR._plan(sizes, eids, dev)
    assert got[1].tolist() == [5, 14, 21, 23] and got[0].tolist() == eids
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):                                        # another stream: its own upload
        other = NR._plan(sizes, eids, dev)
    torch.cuda.synchronize()
    assert other[1] is not got[1] and torch.equal(other[1], got[1])


@gpu
def test_upload_fast_path_is_value_identical(monkeypatch):
    dev = torch.device("cuda", torch.cuda.current_device())
    _flag(monkeypatch, True)
    a, b = [3, 1, 4, 1, 5], [9, 2, 6]
    first = NG.to_device_i32((a, b), dev)
    again = NG.to_device_i32((list(a), list(b)), dev)
    assert [t.tolist() for t in again] == [a, b] and all(x is y for x, y in zip(first, again))
    a[0] = 7
    assert NG.to_device_i32((a, b), dev)[0].tolist() == a
    assert NG.to_device_i32(([3, 1], torch.tensor([2, 2])), dev)[1].tolist() == [2, 2]   # not all lists: the full path


@gpu
def test_prebound_launches_tritons_own_compiled_kernel():
    from triton import knobs
    from triton.runtime.driver import driver
    p = shim.Prebound(NR._dequant_groups_kernel)
    for N, K in ((96, 128), (17, 640), (1536, 2048)):
        B, am = _stack(4, N, K, seed=N)
        for G in (1, 3):
            e = torch.arange(G, dtype=torch.int32, device="cuda")
            out = torch.empty(G, N, K, dtype=torch.bfloat16, device="cuda")
            args = (B, am, e, NG._lut(B.device), out, N, K // 2, B.stride(0), B.stride(1), am.stride(0), am.stride(1), out.stride(0),
                    out.stride(1))
            kw = dict(BLOCK_N=16, BLOCK_KB=256, QB=32, num_warps=8)
            grid = (G, -(-N // 16), -(-(K // 2) // 256))
            p[grid](*args, **kw)
            k = p[grid](*args, **kw)
            kw2 = dict(kw, debug=kw.get("debug", NR._dequant_groups_kernel.debug) or knobs.runtime.debug)
            if shim._triton_version() >= (3, 6):
                kw2["instrumentation_mode"] = knobs.compilation.instrumentation_mode
            if shim._triton_version() >= (3, 9):
                kw2["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
            caches = NR._dequant_groups_kernel.device_caches[driver.active.get_current_device()]
            _, spec, opts = caches[-1](*args, **kw2)
            if len(caches) == 5:
                from triton.runtime.jit import compute_cache_key
                theirs = caches[0].get(compute_cache_key(caches[1], spec, opts))
            else:
                theirs = caches[0].get(str(spec) + str(opts))
            assert k is not None and k is theirs, (N, K, G)


@gpu
def test_launch_hook_and_callable_grid_take_tritons_path(monkeypatch):
    from triton import knobs
    p = shim.Prebound(NR._dequant_groups_kernel)
    B, am = _stack(2, 32, 128, seed=1)
    e = torch.arange(2, dtype=torch.int32, device="cuda")
    out = torch.empty(2, 32, 128, dtype=torch.bfloat16, device="cuda")
    args = (B, am, e, NG._lut(B.device), out, 32, 64, B.stride(0), B.stride(1), am.stride(0), am.stride(1), out.stride(0), out.stride(1))
    kw = dict(BLOCK_N=16, BLOCK_KB=256, QB=32, num_warps=8)
    p[(2, 2, 1)](*args, **kw)
    seen = []
    chain = knobs.runtime.launch_enter_hook
    if hasattr(chain, "add"):                                            # 3.6: a HookChain
        chain.add(seen.append)
    else:
        knobs.runtime.launch_enter_hook = seen.append
    try:
        before = shim.PREBIND_STATS["triton"]
        p[(2, 2, 1)](*args, **kw)
        torch.cuda.synchronize()
        assert seen and shim.PREBIND_STATS["triton"] == before + 1
    finally:
        if hasattr(chain, "remove"):
            chain.remove(seen.append)
        else:
            knobs.runtime.launch_enter_hook = None
    before = dict(shim.PREBIND_STATS)
    p[lambda meta: (2, 2, 1)](*args, **kw)
    assert shim.PREBIND_STATS == before                                  # a callable grid is Triton's own launch
    for g in range(2):
        assert torch.equal(out[g], NG.dequant_ref(B[g], am[g], 32, 128).to(torch.bfloat16))


def _tritons_kernel(fn, args, kw):
    """The compiled kernel Triton's own ``run`` would launch for these arguments (its binder, key and per-device cache)."""
    from triton import knobs
    from triton.runtime.driver import driver
    kw = dict(kw, debug=kw.get("debug", fn.debug) or knobs.runtime.debug)
    if shim._triton_version() >= (3, 6):
        kw["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    if shim._triton_version() >= (3, 9):
        kw["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
    caches = fn.device_caches[driver.active.get_current_device()]
    _, spec, opts = caches[-1](*args, **kw)
    if len(caches) == 5:
        from triton.runtime.jit import compute_cache_key
        return caches[0].get(compute_cache_key(caches[1], spec, opts))
    return caches[0].get(str(spec) + str(opts))


@gpu
def test_a_stages_hook_takes_tritons_path_under_triton_37():
    """Triton 3.7 adds a registered compiler-stages hook's pipeline hash to its kernel key (3.4 and 3.6 do not), so under 3.7 a launch
    with one registered takes Triton's path."""
    if shim._triton_version() < (3, 7):
        pytest.skip("this Triton does not key a launch on the stages hook")
    from triton import knobs
    p = shim.Prebound(NR._dequant_groups_kernel)
    B, am = _stack(2, 32, 128, seed=2)
    e = torch.arange(2, dtype=torch.int32, device="cuda")
    out = torch.empty(2, 32, 128, dtype=torch.bfloat16, device="cuda")
    args = (B, am, e, NG._lut(B.device), out, 32, 64, B.stride(0), B.stride(1), am.stride(0), am.stride(1), out.stride(0), out.stride(1))
    kw = dict(BLOCK_N=16, BLOCK_KB=256, QB=32, num_warps=8)
    for _ in range(2):
        p[(2, 2, 1)](*args, **kw)

    def hook(*a):                                                        # bare: the key's (key, hash); with the stages at compile
        return ("prebind-test", "0") if not a else None

    saved, knobs.runtime.add_stages_inspection_hook = knobs.runtime.add_stages_inspection_hook, hook
    try:
        before = dict(shim.PREBIND_STATS)
        out.zero_()
        p[(2, 2, 1)](*args, **kw)
        assert shim.PREBIND_STATS == {"prebound": before["prebound"], "triton": before["triton"] + 1}
    finally:
        knobs.runtime.add_stages_inspection_hook = saved
    for g in range(2):
        assert torch.equal(out[g], NG.dequant_ref(B[g], am[g], 32, 128).to(torch.bfloat16))


if shim.HAS_TRITON:
    tl = shim.tl

    @shim.triton.jit
    def _plus_one(X, Y, n, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        m = i < n
        tl.store(Y + i, tl.load(X + i, mask=m) + 1, mask=m)


@gpu
def test_async_compile_keeps_only_tritons_compiled_kernel():
    """Under AsyncCompileMode the launch that compiles a key returns a FutureKernel proxy in triton 3.7 (3.6 resolves it first): what
    is kept is the CompiledKernel Triton's own lookup returns, never the proxy."""
    ac = pytest.importorskip("triton.runtime._async_compile")
    from concurrent.futures import ThreadPoolExecutor
    p = shim.Prebound(_plus_one)                                         # a kernel no other test compiles
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    ys = [torch.empty_like(x) for _ in range(3)]
    with ThreadPoolExecutor(1) as pool, ac.AsyncCompileMode(pool):
        got = [p[(1,)](x, y, 32, BLOCK=32) for y in ys]
    ((kept, *_),) = p.kernels.values()
    assert not hasattr(kept, "result") and kept is _tritons_kernel(_plus_one, (x, ys[0], 32), dict(BLOCK=32)) and got[-1] is kept
    assert all(torch.equal(y, x + 1) for y in ys)


@pytest.mark.skipif(not SUPPORTED or type(NG._dgrad_nf4_grouped).__name__ != "JITFunction", reason="needs a supported Triton, compiled")
@pytest.mark.parametrize("where", ["stand-in", pytest.param("card", marks=gpu)])
def test_a_kept_kernel_outlives_the_ones_that_are_dropped(where):
    """From Triton 3.8 on a freed kernel unloads its module. The shortcut's still launches after 24 others were compiled, launched and freed and
    Triton's own cache let go of it too."""
    dead, device = [], "cuda" if where == "card" else "cpu"

    def launcher(a):
        assert a[4] not in dead, "a launch of an unloaded function"
        a[10][:a[11]] = a[9][:a[11]] + 1
    with _stand_in(launcher, dead.append) if where != "card" else contextlib.nullcontext():
        x = torch.arange(32, device=device, dtype=torch.float32)

        def right(p, **kw):
            y = torch.zeros_like(x)
            p[(1,)](x, y, 32, **kw)
            return torch.equal(y, x + 1)
        p = shim.Prebound(_own(_plus_one))
        assert right(p, BLOCK=32) and right(p, BLOCK=32)
        for block in (256, 512, 1024, 2048, 4096, 8192):
            for warps in (1, 2, 4, 8):
                other = shim.Prebound(_own(_plus_one))
                assert right(other, BLOCK=block, num_warps=warps) and right(other, BLOCK=block, num_warps=warps)
        del other
        p.fn.device_caches.clear()
        gc.collect()
        before = shim.PREBIND_STATS["prebound"]
        assert right(p, BLOCK=32) and shim.PREBIND_STATS["prebound"] == before + 1
        if where != "card":
            unloads = shim._triton_version() >= (3, 8)
            assert len(dead) == (24 if unloads else 0)
            del p
            gc.collect()
            assert len(dead) == (25 if unloads else 0)                   # nothing else holds a kernel back
