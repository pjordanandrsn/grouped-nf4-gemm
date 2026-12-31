# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).

"""Grouped W4A16 GEMM over fused NF4 expert stacks — dequant inside the mainloop.

Computes, in ONE launch, ``out[t, :] = a[t, :] @ dequant_nf4(B[e(t)]).T`` for
tokens grouped by expert (KERNEL_CONTRACT.md: `bitsandbytes::gemm_4bit_grouped`
= the #1949 conventions + (group_offsets, expert_ids) + expert-major B/absmax).
The bf16 weight is never materialized in global memory: packed nibbles are
LUT-decoded to fp32 in registers, scaled by the fp32 blockwise absmax, and fed
to tensor-core ``tl.dot`` (TF32 on sm_86: 10-bit-mantissa inputs — *less*
rounding than the dequant path's bf16 materialization, which is the P-fid
mechanism) with fp32 accumulation and a single bf16 downcast at the epilogue.

Jagged grouping: the host expands groups into fixed-size M-tiles and passes
three small int32 descriptor arrays (tile→row0, tile→valid-rows, tile→expert);
the grid is (m_tiles, N/BLOCK_N). Empty groups never reach the kernel (the
caller drops them — a grouped GEMM never launches a 0-row tile). BLOCK_K == the
quant blocksize (64), so each (n, k-step) needs exactly one absmax scalar.

v1 scope per the contract: plain fp32 absmax (nested/`compress_statistics`
states are de-nested on the host at repack), no bias, nf4 only.
"""

from __future__ import annotations

import collections
import os

import numpy as np
import torch
# ``triton`` is a Linux-only dependency (pyproject marks it
# ``platform_system == 'Linux'``), so a supported macOS install has none and a
# bare ``import triton`` here made the whole module unimportable there. The shim
# binds the real thing when it exists — this file is unchanged below in that
# case — and otherwise lets the kernels still DEFINE while a launch raises.
from _triton_shim import tl, triton  # noqa: F401  (re-exported names)
from _triton_shim import UnsupportedShapeError, device_shared_mem_limit  # noqa: F401
from _triton_shim import prebind, prebind_requested

#: GNF4_TRITON_PREBIND (on by default, =0 off, read at import; _triton_shim.prebind): the training GEMMs launch without Triton's per-call argument
#: binding, and the host work around them that repeats for one grouping -- the expert-id upload's key, the M-tile height -- is
#: remembered by value (_ValueMemo). Values identical.
_PREBIND = prebind_requested()

#: ``tl.gather`` arrived in triton 3.3. Bind it ONCE here rather than naming it
#: inside a kernel, because triton's JIT walks the whole kernel AST to build its
#: cache key and calls ``getattr`` on every attribute it sees — including inside
#: a ``tl.constexpr`` branch that codegen would prune. So merely *mentioning*
#: ``tl.gather`` in the source raises AttributeError on triton < 3.3, even when
#: the variant that uses it was never selected. That made the whole fused path
#: unusable on triton 3.2, which is what torch 2.6 pins. Resolving the name to
#: None here keeps the walker happy; the pruned branch never calls it.
_TL_GATHER = getattr(tl, "gather", None)
HAS_TL_GATHER = _TL_GATHER is not None
#: Same bind-once treatment for ``tl.interleave`` (triton >= 3.0): the JIT's
#: AST walker getattrs every attribute it sees even in pruned constexpr
#: branches, so the kernels must reference this module-level name, never
#: ``tl.interleave`` directly (PREREG-k2-vectorized-nibbles).
_TL_INTERLEAVE = getattr(tl, "interleave", None)
HAS_TL_INTERLEAVE = _TL_INTERLEAVE is not None


def _vec_loads() -> bool:
    """REFUTED-FOR-VARIANT (RESULTS-k2): the vectorized dual-nibble
    mainloop measured 10% SLOWER than the legacy path on sm_120 (80.0
    vs 72.8 us at the K1 winner configs; 14.20 vs 13.89 ms e2e) with
    bitwise-identical outputs -- L2 absorbs the duplicate byte reads
    and the interleave shuffles cost more than the loads save. Legacy
    is the default per the registered consequence;
    ``GNF4_GEMV_VEC_LOADS=1`` opts in for A/Bs on other parts."""
    return (HAS_TL_INTERLEAVE
            and os.environ.get("GNF4_GEMV_VEC_LOADS") == "1")


def _wide_loads() -> bool:
    """K4 (PREREG-k4-wide-loads): uint32 word loads -- 8x fewer load
    instructions, 8 nibbles unpacked per word. Aimed by K3's account
    (the loads-only floor is ~85% of the kernel at 5-7x roofline: the
    wall is load-instruction ISSUE RATE, which width addresses and
    K2's count-halving could not). Opt-in until its cert:
    ``GNF4_GEMV_WIDE_LOADS=1``. Takes precedence over the (refuted,
    kept-for-A/B) vec path when both are set."""
    return os.environ.get("GNF4_GEMV_WIDE_LOADS") == "1"


#: PREREG-m3 mechanism receipt. An env var is a REQUEST, not a fact:
#: the dot-pad path also requires the shape to be in _DOTPAD_CONFIGS
#: and the part to carry >= 160 SMs, so ``GNF4_GEMV_DOTPAD=1`` on a
#: smaller part quietly selects the scalar path -- and a benchmark
#: comparing "dot-pad ON" against "OFF" would then be comparing the
#: certified path against itself and calling the null result a pass.
#: Recording os.environ is no defence: it records what was ASKED for.
#: These counters record which kernel actually dispatched
#: ([[attribute-from-the-profile]] -- source shows what CAN run, not
#: what ran).
#:
#: Under CUDA-graph capture the increment happens once, at capture
#: time; replays never re-enter Python. That is the correct
#: semantics rather than a limitation -- what was captured is
#: exactly what every replay goes on to execute.
_DISPATCH_COUNTS = {"dotpad": 0, "dotpad_splitk": 0,
                    "scalar": 0, "scalar_splitk": 0,
                    "bw_tree": 0, "bw_prmt32": 0, "bw_splitk": 0}


def dispatch_counts() -> dict:
    """Copy of the decode GEMV dispatch tally (PREREG-m3 receipt)."""
    return dict(_DISPATCH_COUNTS)


def reset_dispatch_counts() -> None:
    """Zero the tally, so a caller can scope it to one window."""
    for _k in _DISPATCH_COUNTS:
        _DISPATCH_COUNTS[_k] = 0


def _dotpad():
    """Route the decode GEMV through the dot-pad kernel.

    **ON by default as of RESULTS-m3-default-on** (PASS: 8192 scored
    tokens, dppl -0.0133 against a +-0.05 bar, 0.81 ms off a 7.84 ms
    step). It was opt-in through K6-B pending exactly that quality
    evidence.

    Set ``GNF4_GEMV_DOTPAD=0`` to force the certified scalar path.

    No capability guard is needed HERE, unlike the fp8 attention
    default: the dispatch site already requires the shape to be in
    ``_DOTPAD_CONFIGS`` and the part to carry >= 160 SMs, so a
    non-qualifying call silently takes the certified scalar path
    instead of failing. That silent fallback is real, and it is what
    ``dispatch_counts()`` exists to make visible -- M3's arms proved
    the knob engaged rather than trusting the env var.
    """
    v = os.environ.get("GNF4_GEMV_DOTPAD")
    if v is None:
        return True                      # M3 PASS
    if v not in ("0", "1"):
        raise ValueError(
            f"GNF4_GEMV_DOTPAD={v!r} is not 0 or 1. Refusing rather "
            "than treating an unrecognised value as OFF -- a typo'd "
            "'true' silently running the scalar path would be "
            "recorded as the dot-pad arm.")
    return v == "1"


def _splitk_plan_sk(N: int, K: int):
    """PREREG-k7 opt-in: split-K factor for the dot-pad decode GEMV.

    ``GNF4_GEMV_SPLITK`` holds an explicit shape plan
    (``"1536,2048=4;2048,768=4"``); a shape not listed -- and the bare
    ``"1"`` form -- returns None and keeps the plain dot-pad launch.
    No baked default until the K7 receipts land
    (harness-defaults-are-values); the RESULTS bakes the winners."""
    plan = os.environ.get("GNF4_GEMV_SPLITK")
    if not plan or "=" not in plan:
        return None
    for entry in plan.split(";"):
        shape, _, sk_s = entry.partition("=")
        n_s, _, k_s = shape.partition(",")
        try:
            if int(n_s) == N and int(k_s) == K:
                sk = int(sk_s)
                return sk if sk > 1 else None
        except ValueError:
            return None
    return None


#: K6 re-gate winners (receipts-k6-bespoke/regate), gated like K1's
#: baked configs: exact census shapes on >= 160-SM parts only.
_DOTPAD_CONFIGS = {
    (1536, 2048): (16, 2, 2),      # gate_up: bn, warps, stages
    (2048, 768): (16, 4, 2),       # down
}


#: Escape hatch for debugging the v5 loop; never for real results.
_ALLOW_UNVERIFIED_V5 = os.environ.get("GNF4_ALLOW_UNVERIFIED_V5") == "1"


# ---------------------------------------------------------------------------
# K33 (kernel/PREREG-k33-nf4-decode-gemv-bw.md): the bandwidth-targeted NF4 decode GEMV, opt-in.
# ---------------------------------------------------------------------------

#: Where ``GNF4_GEMV_BW=auto`` (the default) engages on >= 160-SM parts: exact (N, K) shapes, each licensed by a served
#: read of experts4bit-qlora's on an RTX 5090. Other shapes keep their route until a served lane reads them.
#: - Qwen3-30B-A3B's gate_up and down (1536, 2048) / (2048, 768): P116 read DEFAULT_ON, one request 1.2417x as fast, 16
#:   unchanged, within P110's quality bar (register row ``e4b.serve.p116.gemv-bw.qwen3.5090.2026-10-07``).
#: - Granite-3.1-3b-a800m's (1024, 1536) / (1536, 512) and OLMoE-1B-7B's (2048, 2048) / (2048, 1024): P134 read each
#:   family LICENSED (run ``p134-5090-1``, experts4bit-qlora#1697): one request 1.3979x and 1.5011x as fast, 16
#:   unchanged (0.9992, 0.9954), within P110's quality bar. Its registration licenses shapes, not families: Granite's
#:   pair also covers the Granite-4.0-h fixture.
#: - Mixtral-8x7B's (28672, 4096) / (4096, 14336): P141 read LICENSED (run ``p141-5090-2``, experts4bit-qlora#1754) at
#:   the plans its phase 1 selected on the card: one request 2.4075x as fast, 16 unchanged (0.9964), within P110's
#:   quality bar. Shapes, not families: any model with these expert shapes takes them.
_BW_SHAPES: frozenset = frozenset({(1536, 2048), (2048, 768),       # Qwen3-30B-A3B (P116)
                                   (1024, 1536), (1536, 512),       # Granite-3.1-3b-a800m (P134)
                                   (2048, 2048), (2048, 1024),      # OLMoE-1B-7B (P134)
                                   (28672, 4096), (4096, 14336)})   # Mixtral-8x7B (P141)

#: The one sub-160 part auto also engages on: compute capability 8.9 with exactly this many SMs (the RTX 4090), at
#: :data:`_BW_SM89_SHAPES` only. experts4bit-qlora's served lane P133 read it LICENSED on an RTX 4090 with the shipped
#: plans (run ``p133-4090-2``, experts4bit-qlora#1695): one request decoded 1.5145x as fast, 16 unchanged (0.9998), within
#: P110's quality bar. Its registration licenses this capability and SM count, at Qwen3's two shapes, only.
_BW_SM89_SMS = 128
_BW_SM89_SHAPES: frozenset = frozenset({(1536, 2048), (2048, 768)})

#: (BLOCK_N, KC, num_warps, split_k): 16 output rows x 256 columns (4 absmax blocks, 32 words) per program and K-step,
#: 4 warps, no split -- the plan for a shape :data:`_BW_PLANS` does not list.
_BW_PLAN_DEFAULT = (16, 256, 4, 1)

#: The selected plan per (N, K) on an RTX 5090. K33's (``kernel/receipts-k33/5090/k33.json``): Qwen3-30B-A3B gate_up /
#: down, Granite-3.1-3b-a800m gate_up / down, OLMoE-1B-7B gate_up / down; P116 served Qwen3's two at these plans.
#: Mixtral-8x7B's gate_up / down: experts4bit-qlora P141's phase 1 (K33's twelve plans, contract first, the lowest median
#: over 40 rounds; run ``p141-5090-2``), the plans its served read ran. ``GNF4_GEMV_BW_PLAN`` still overrides a shape.
_BW_PLANS = {(1536, 2048): (16, 1024, 4, 1), (2048, 768): (16, 256, 4, 1),
             (1024, 1536): (16, 512, 8, 1), (1536, 512): (16, 256, 8, 1),
             (2048, 2048): (16, 1024, 4, 1), (2048, 1024): (16, 256, 4, 1),
             (28672, 4096): (16, 1024, 4, 1), (4096, 14336): (16, 512, 4, 2)}

_BW_DECODES = {"tree": 0, "prmt32": 2}


def _bw() -> str:
    """``GNF4_GEMV_BW``: route single-row decode calls through :func:`_gemv_nf4_bw`.

    * ``auto`` (the default; also unset or empty): at :data:`_BW_SHAPES` on >= 160-SM parts, where experts4bit-qlora's
      served lanes P116, P134 and P141 read it, and at :data:`_BW_SM89_SHAPES` on 128-SM sm_89 parts, where P133 read it
      LICENSED; every other call keeps its route (dot-pad, the scalar GEMV);
    * ``1``: every single-row decode call, on every device (the interpreter included);
    * ``0``: off -- the dot-pad / scalar routes everywhere.

    Anything else is refused rather than read as off (the ``GNF4_GEMV_DOTPAD`` rule)."""
    v = (os.environ.get("GNF4_GEMV_BW") or "").strip().lower() or "auto"
    if v not in ("0", "1", "auto"):
        raise ValueError(f"GNF4_GEMV_BW={os.environ.get('GNF4_GEMV_BW')!r}: expected '0', '1' or 'auto'")
    return v


def _bw_engages(N: int, K: int, device) -> bool:
    mode = _bw()
    if mode == "1":
        return True
    if mode != "auto" or (N, K) not in _BW_SHAPES:
        return False
    sms = _sm_count(device)
    if sms >= 160:
        return True
    return sms == _BW_SM89_SMS and (N, K) in _BW_SM89_SHAPES and _capability(device) == (8, 9)


def _bw_plan(N: int, K: int) -> tuple:
    """(BLOCK_N, KC, num_warps, split_k) for one (N, K): ``GNF4_GEMV_BW_PLAN="1536,2048=16,256,4,1;2048,768=..."`` first
    (the ``GNF4_DECODE_PLAN`` pattern), then K33's table :data:`_BW_PLANS`, then :data:`_BW_PLAN_DEFAULT`."""
    env = os.environ.get("GNF4_GEMV_BW_PLAN")
    if env:
        for entry in env.split(";"):
            shape, _, cfg = entry.partition("=")
            n_s, _, k_s = shape.partition(",")
            if int(n_s) == N and int(k_s) == K:
                bn, kc, w, sk = (int(x) for x in cfg.split(","))
                return bn, kc, w, sk
    return _BW_PLANS.get((N, K), _BW_PLAN_DEFAULT)


def _bw_check_plan(plan: tuple) -> None:
    bn, kc, warps, sk = plan
    nb = kc // BLOCKSIZE
    if bn < 1 or bn & (bn - 1) or kc % BLOCKSIZE or nb < 1 or nb & (nb - 1) or warps < 1 or sk < 1:
        raise ValueError(f"GNF4_GEMV_BW plan {plan}: BLOCK_N a power of 2, KC a power-of-2 multiple of {BLOCKSIZE}, "
                         "warps >= 1 and split_k >= 1")


def _bw_decode(device) -> str:
    """The codebook decode: ``prmt32`` (the PTX byte-permute table, exact fp32 codebook) on a compiled CUDA device,
    ``tree`` (an exact 4-level select tree) under the interpreter or off CUDA. ``GNF4_GEMV_BW_DECODE`` forces one; asking
    for ``prmt32`` where inline PTX cannot run is refused, never downgraded."""
    interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    compiled = (not interp) and torch.device(device).type == "cuda" and not torch.version.hip
    v = (os.environ.get("GNF4_GEMV_BW_DECODE") or "").strip().lower()
    if not v:
        return "prmt32" if compiled else "tree"
    if v not in _BW_DECODES:
        raise ValueError(f"GNF4_GEMV_BW_DECODE={v!r}: expected one of {sorted(_BW_DECODES)}")
    if v == "prmt32" and not compiled:
        raise ValueError("GNF4_GEMV_BW_DECODE=prmt32 needs a compiled NVIDIA target (inline PTX); "
                         "the interpreter and non-PTX backends take 'tree'")
    return v


def _bw_table_words() -> list:
    """The prmt32 decode's 16 table words: byte plane p (0 = least significant) of the fp32 codebook, four entries per
    word -- word ``4p + q`` holds plane p of codes ``4q .. 4q+3``, code ``4q`` in its low byte."""
    import struct
    planes = [struct.pack("<f", v) for v in NF4_LUT]
    out = []
    for p in range(4):
        for q in range(4):
            w = sum(planes[4 * q + i][p] << (8 * i) for i in range(4))
            out.append(w - (1 << 32) if w >= (1 << 31) else w)
    return out


_BW_TABLE_CACHE: dict = {}


def _bw_tables(device):
    key = str(device)
    if key not in _BW_TABLE_CACHE:
        _BW_TABLE_CACHE[key] = torch.tensor(_bw_table_words(), dtype=torch.int32, device=device)
    return _BW_TABLE_CACHE[key]

# The NF4 codebook (QLoRA appendix / bitsandbytes source). Code 7 decodes to
# exactly 0.0 — the zero-decode byte 0x77 the e4b mask fix relies on. The
# property suite asserts EXACT agreement (values and nibble order) against the
# installed bitsandbytes' dequantize_4bit, so a drift there fails loudly.
NF4_LUT = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]
BLOCKSIZE = 64  # quant blocksize; K % 64 == 0 enforced (locked e4b design)


def repack_from_bnb(packed_list, states, N: int, K: int):
    """bnb per-expert quantize_4bit output -> the contract's expert-major tensors.

    Returns ``B [E, N, K//2] uint8`` and ``absmax [E, N, K//64] fp32``. bnb's
    packed tensor is the row-major flat [N*K/2, 1]; its absmax is flat
    [N*K/64] over the same row-major order, so both reshape cleanly when
    K % 64 == 0. Nested (compress_statistics) states are de-nested here —
    v1 of the kernel takes plain fp32 absmax per the contract."""
    assert K % BLOCKSIZE == 0, f"K={K} not a multiple of blocksize {BLOCKSIZE}"
    E = len(packed_list)
    dev = packed_list[0].device
    B = torch.empty(E, N, K // 2, dtype=torch.uint8, device=dev)
    A = torch.empty(E, N, K // BLOCKSIZE, dtype=torch.float32, device=dev)
    for e in range(E):
        B[e] = packed_list[e].reshape(N, K // 2)
        st = states[e]
        am = st.absmax
        if getattr(st, "nested", False):
            from bitsandbytes import functional as F

            am = F.dequantize_blockwise(st.absmax, st.state2) + st.offset
        A[e] = am.to(torch.float32).reshape(N, K // BLOCKSIZE)
    return B, A


class _PinnedIndexArena:
    """A persistent pinned staging arena for the small int32 index tensors the
    grouped kernels need (tile tables, expert ids, LoRA group sizes).

    WHY AN ARENA AND NOT JUST `.pin_memory()` PER CALL. Measured on an RTX A2000
    (torch 2.8.0+cu128), each construct captured in its own process against a
    trivial kernel:

        torch.tensor(list, device='cuda')          FAIL
        torch.tensor(list).pin_memory().to(cuda)   FAIL   <- pinned, still fails
        <pre-allocated pinned>.to(cuda, nb=True)   OK
        dev.copy_(<pre-allocated pinned>, nb=True) OK
        dev.copy_(<pre-allocated pinned>, nb=False) FAIL  <- nb=True is required
        torch.arange(..., device='cuda')           OK
        .pin_memory() with the result discarded    OK

    So "use pinned memory" is not the fix on its own: pinned memory ALLOCATED
    INSIDE the capture region still fails. The staging buffer has to already
    exist when capture starts, which is what this arena is for.

    SLICES TAKEN DURING A CAPTURE ARE PERMANENT: `off` is monotone and never
    rewinds. A captured graph's H2D nodes RE-READ their pinned host slices on
    EVERY replay, for as long as the graph lives -- so reusing those bytes for
    anything else would silently corrupt later replays. (The pre-0.13.1 design
    rewound on an event fence once transfers completed; that fence proves the
    COPY finished, not that no graph still reads the bytes -- a latent replay
    hazard, found while fixing the Bugbot report on PR #88, closed by
    permanence.) Since 0.13.1 `take` runs only under capture, so everything
    ever taken is capture-owned and permanence costs exactly the bytes the
    process's captures consumed: with the 1 Mi-int default, hundreds of
    captured whole-model steps.

    Growth keeps the old arena alive rather than freeing it -- retired buffers
    may still be read by live graphs.

    THE ARENA MUST NOT GROW DURING A CAPTURE, and that is why the default is
    generous. Inside a capture nothing completes, so the bump pointer never
    rewinds and one capture consumes the SUM of every call in it -- a whole-model
    step is hundreds of calls, not the handful a single-projection cell makes.
    Growing would allocate pinned memory inside the region, which is measured to
    break capture (the `pin_inside_then_to` row above). So growth is refused
    while capturing, with a named error, rather than producing the opaque
    "previous error during capture" this whole change exists to eliminate.

    The default holds 1 Mi int32 = 4 MiB of pinned host memory, allocated once
    per device on first use. That is enough for a very large model step; raise it
    with ``GNF4_PIN_ARENA_INTS`` if a capture ever reports exhaustion.
    """

    DEFAULT_INTS = int(os.environ.get("GNF4_PIN_ARENA_INTS", 1 << 20))

    def __init__(self, device, n: int | None = None):
        self.device = device
        self.host = torch.empty(n or self.DEFAULT_INTS, dtype=torch.int32,
                                pin_memory=True)
        self.off = 0
        self.evt = torch.cuda.Event()
        self._retired: list = []

    def _capturing(self) -> bool:
        try:
            return torch.cuda.is_current_stream_capturing()
        except Exception:
            return False

    def take(self, n: int):
        """A pinned int32 host view of length ``n``, permanently owned by the
        capture that takes it. Never rewinds -- see the class docstring."""
        capturing = self._capturing()
        if self.off + n > self.host.numel():
            if capturing:
                raise RuntimeError(
                    "grouped-nf4: the pinned index arena (%d int32, %d already "
                    "owned by this process's captures) cannot hold %d more ints, "
                    "and growing it would allocate pinned memory inside the "
                    "capture region, which is not capturable — so this refuses "
                    "instead of failing later with an opaque 'previous error "
                    "during capture'. Slices taken under capture are permanent "
                    "(replays re-read them), so set GNF4_PIN_ARENA_INTS to at "
                    "least %d (int32: %.1f MiB pinned) and re-run, or call "
                    "reserve() outside capture."
                    % (self.host.numel(), self.off, n, 2 * (self.off + n),
                       2 * (self.off + n) * 4 / 2**20))
            self._grow(self.off + n)
        view = self.host[self.off:self.off + n]
        self.off += n
        return view, capturing

    def _grow(self, need: int):
        """Replace the staging buffer with a larger one, OUTSIDE capture only.
        The old buffer is retired, never freed eagerly: live graphs may still
        read slices of it on replay, and `off` keeps counting in the new buffer
        from where the old one left off (owned bytes stay owned)."""
        self._retired.append(self.host)
        new_n = max(2 * self.host.numel(), need)
        fresh = torch.empty(new_n, dtype=torch.int32, pin_memory=True)
        # Owned prefix carries over so pre-capture reservation composes with
        # slices already owned by earlier captures in this process.
        fresh[: self.off] = self.host[: self.off]
        self.host = fresh

    def reserve(self, n_more: int):
        """Ensure ``n_more`` ints fit above the current watermark. Call OUTSIDE
        capture (raises inside one); this is how a caller sizes the arena for an
        upcoming capture instead of trusting the default."""
        if self._capturing():
            raise RuntimeError("reserve() inside a capture would allocate "
                               "pinned memory in the region; call it before "
                               "capturing.")
        if self.off + n_more > self.host.numel():
            self._grow(self.off + n_more)

    def mark(self):
        """Vestigial since permanence (nothing rewinds, so nothing waits on the
        fence). Kept as a no-op-shaped hook so call sites need not churn; never
        records inside a capture, where an event record becomes a graph node."""
        if not self._capturing():
            self.evt.record()


_ARENAS: dict = {}


def _arena(device) -> _PinnedIndexArena:
    key = str(device)
    if key not in _ARENAS:
        _ARENAS[key] = _PinnedIndexArena(device)
    return _ARENAS[key]


class _PinnedRing:
    """NON-CAPTURE pinned staging for ``to_device_i32`` -- the DEFAULT since experts4bit-qlora#945's 5090 A/B
    (``GNF4_PINNED_RING=0`` restores the pageable build).

    Outside a capture, ``to_device_i32`` builds a pageable tensor, and a pageable
    host-to-device copy is ``cudaMemcpyAsync`` + ``cudaStreamSynchronize``: the host
    waits for EVERYTHING already queued. On the host-bound 3060 Ti e2e step that wait
    was free (the queue was empty), which is why the capture arena is capture-only
    (§11). It is not free everywhere: experts4bit-qlora's TC1 profile of the fused
    training step on an RTX 5090 (Qwen3-30B-A3B, tc1-5090-16) spent 1.27 s of a
    7.28 s profiled step inside ``cudaStreamSynchronize``, and the per-layer
    accounting (experts4bit-qlora#945) puts 8 of the 13 syncs per MoE layer pass here
    (5 forward, 3 backward). This ring removes them without the arena's
    permanence: slots are REUSED, so it must never serve a capture (the arena does).

    Each call takes the next slot, writes the ints into pinned memory, issues a
    non-blocking copy and records the slot's event. A slot is rewritten only after
    its event has completed; if the ring wraps onto a copy still in flight, the host
    waits for that one copy (counted in ``waits``) rather than corrupting it. Values
    are identical to the pageable path's, so every downstream kernel sees the same
    bytes. A call larger than one slot falls back to the pageable build.
    """

    def __init__(self, device):
        # Read at construction (one ring per device, built on first use), so a test can
        # resize it by clearing ``_RINGS`` rather than reloading the module.
        self.SLOTS = int(os.environ.get("GNF4_PINNED_RING_SLOTS", 256))
        self.SLOT_INTS = int(os.environ.get("GNF4_PINNED_RING_SLOT_INTS", 1 << 14))
        self.device = torch.device(device)
        self.host = torch.empty(self.SLOTS, self.SLOT_INTS, dtype=torch.int32, pin_memory=True)
        self.events = [torch.cuda.Event() for _ in range(self.SLOTS)]
        self.recorded = [False] * self.SLOTS
        self.i = 0
        self.waits = 0
        self.staged = 0
        self.overflow = 0      # calls larger than a slot: they take the pageable, syncing copy (GNF4_PINNED_RING_SLOT_INTS)

    def stage(self, flat, n):
        """Device int32 tensor holding ``flat[:n]``, or None when ``n`` exceeds a slot."""
        if n > self.SLOT_INTS:
            self.overflow += 1
            return None
        s = self.i
        self.i = (s + 1) % self.SLOTS
        ev = self.events[s]
        if self.recorded[s] and not ev.query():
            self.waits += 1
            ev.synchronize()
        buf = self.host[s, :n]
        buf.copy_(torch.as_tensor(flat, dtype=torch.int32))
        out = buf.to(self.device, non_blocking=True)
        ev.record(torch.cuda.current_stream(self.device))
        self.recorded[s] = True
        self.staged += 1
        return out


_RINGS: dict = {}


# Host-reuse memo for `to_device_i32` (on by default since TC1 amendment 20; GNF4_HOST_REUSE=0 turns it off). A fused MoE training layer pass uploads the SAME host
# integers several times: the gate_up and down GEMMs each upload `expert_ids`, the two LoRA deltas each upload
# (rows, ids), and the dgrad kernels upload `expert_ids` again in backward: 8 uploads per layer forward + backward,
# 4 of them repeats. This memo returns the device tensor an identical earlier upload produced. Identical VALUES by
# construction (the key is the uploaded integers themselves); the key also carries the device and the current
# stream, so a consumer on another stream never sees a tensor whose copy it has no dependency on. Never consulted or
# filled under capture (a captured graph must own its staging -- see _PinnedIndexArena), and callers must not
# mutate the returned tensors -- already the contract: every in-tree consumer reads them as kernel indices or
# converts them with a dtype-changing `.to()`.
_UPLOAD_MEMO: "collections.OrderedDict" = collections.OrderedDict()
_UPLOAD_MEMO_SIZE = _UPLOAD_MEMO_SHIPPED = 8
HOST_REUSE_STATS = {"upload_hits": 0, "upload_misses": 0, "plan_hits": 0, "plan_misses": 0}


class _ValueMemo:
    """A few recent results keyed on HOST INT LISTS compared by value, plus a hashable context (device, stream, ...).

    The memos above key on ``tuple(int(v) for v in ...)``: one ``int()`` per element and a tuple hash on every call, paid by every
    training GEMM. Here a lookup is one C-level list ``==`` per
    entry. Only an all-``int`` snapshot is stored, so a caller's elements compare by numeric value against plain ints: a hit means
    ``int(v)`` equals the stored value for every element (a float or a 0-dim tensor compares by value too), so the result is the
    one the full path would build. Used unless GNF4_TRITON_PREBIND=0."""

    def __init__(self, size: int = 8):
        self.entries = collections.deque(maxlen=size)

    def get(self, lists, ctx):
        for snap, c, out in self.entries:
            if c == ctx and snap == lists:
                return out
        return None

    def put(self, lists, ctx, out):
        if all(type(v) is int for s in lists for v in s):
            self.entries.appendleft((tuple([list(s) for s in lists]), ctx, out))
        return out


def _lists_of_ints_shape(seqs) -> bool:
    """Every sequence a plain ``list`` (what the value memo compares against its snapshots)."""
    return type(seqs) is tuple and all(type(s) is list for s in seqs)


def _raw_stream_key(dev):
    """(device, raw current-stream handle) for a CUDA device, without building a ``torch.cuda.Stream`` object."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return (dev, torch._C._cuda_getCurrentRawStream(idx))


_UPLOAD_FAST = _ValueMemo()


def _host_reuse_enabled() -> bool:
    """On unless ``GNF4_HOST_REUSE=0``. Value-identical host-side reuse (see ``_UPLOAD_MEMO`` and
    ``nf4_qlora.lora_delta_grouped``). Measured (experts4bit-qlora TC1 amendment 20, tc1-5090-51, one RTX 5090, every other
    default in force): the fused Qwen3-30B-A3B training step at 0.933 (shipped arm) / 0.951 (matched arm) of the flag off,
    held-out unchanged; that registered decision rule made it the default. The opt-out is for A/B work."""
    return os.environ.get("GNF4_HOST_REUSE", "1").strip() != "0"


def _stream_key(dev):
    return (str(dev), torch.cuda.current_stream(dev).cuda_stream)


def _pinned_ring_enabled() -> bool:
    """On unless ``GNF4_PINNED_RING=0``. Measured (experts4bit-qlora TC1 amendment 10, tc1-5090-38, one RTX 5090): with
    e4b's single-read grouping, the ring took a fused MoE training layer pass from 13 host syncs to 1 and the training
    step to 0.866 (shipped arm) / 0.847 (matched arm) of the pageable path, values identical; that registered decision
    rule made it the default. The opt-out is for A/B work and for a host-bound path that measures otherwise."""
    return os.environ.get("GNF4_PINNED_RING", "1").strip() != "0"


def _ring(device) -> _PinnedRing:
    key = str(device)
    if key not in _RINGS:
        _RINGS[key] = _PinnedRing(device)
    return _RINGS[key]


def to_device_i32(seqs, device):
    """Small host-side integer sequences to device, in one transfer whose KIND
    depends on whether the stream is capturing. Returns one int32 device view
    per input, in order — identical values on every path.

    UNDER CAPTURE: one pinned, async transfer staged from the persistent arena
    (a pageable build syncs, and a sync invalidates the capture). OTHERWISE:
    the plain pageable build the pre-capturability code used — measured 1.8%
    cheaper at the median on the host-bound e2e step (§11), because outside a
    capture the sync costs nothing while the extra host work does.

    Why this exists, and why it is batched
    --------------------------------------
    ``torch.tensor(list, device='cuda')`` builds a PAGEABLE host tensor and
    copies it with ``cudaMemcpyAsync`` followed by ``cudaStreamSynchronize``.
    That sync is illegal inside a CUDA graph capture, and it is why the fused
    training path could not be captured while the dequant-on-forward baseline
    could -- the asymmetry recorded in
    ``bench/phase1/results/dequant_forward/FINDING-host-bound-small-batch.md``.
    A copy whose source is PINNED needs no such sync, so it is capturable, and it
    is also the cheaper transfer.

    The bisection (``bench/phase1/probe_capture_bisect.py``, RTX A2000, each
    attempt in its own process) found FIVE such sites in the fused training step,
    only two of which had been named as candidates. ``build_group_tiles`` alone
    issued three per call and is called twice per step -- forward M-tile path and
    backward dgrad -- so a single fused training step made **eight** separate
    syncing transfers of a few hundred bytes each. Batching makes it one per call
    site.

    What this does NOT buy
    ----------------------
    A REPLAYED graph re-reads the staging buffer, so the routing metadata baked
    into a capture is whatever it held at capture time. MoE routing changes every
    step, so a captured fused graph is not usable without a padding or bucketing
    scheme, which is a separate question with its own registration
    (``kernel/prereg_capturability_scope.json``). **Capturability is a
    precondition, not a speedup.**
    """
    if _PREBIND and _lists_of_ints_shape(seqs) and _host_reuse_enabled():
        # GNF4_TRITON_PREBIND: the upload memo below, looked up by value instead of through its int()-converted tuple key
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_current_stream_capturing():
            ctx = _raw_stream_key(dev)
            hit = _UPLOAD_FAST.get(seqs, ctx)
            if hit is not None:
                HOST_REUSE_STATS["upload_hits"] += 1
                return list(hit)
            return list(_UPLOAD_FAST.put(seqs, ctx, tuple(_to_device_i32(seqs, device))))
    return _to_device_i32(seqs, device)


def _to_device_i32(seqs, device):
    lens = [len(s) for s in seqs]
    total = sum(lens)
    dev = torch.device(device)
    # The staging arena needs a CUDA context; the interpreter/CPU contract path
    # has none, and there is nothing to make capturable there either.
    cuda = dev.type == "cuda" and torch.cuda.is_available()
    if total == 0:
        return [torch.empty(0, dtype=torch.int32, device=dev) for _ in seqs]
    # CAPTURE-CONDITIONAL, and this conditional is the whole repair for a
    # measured regression (RESULTS-capturability.md §11). The pinned-arena
    # transfer exists to be legal INSIDE a CUDA graph capture; outside one it is
    # strictly extra host work — staging writes, event queries, arena
    # bookkeeping — bought to remove syncs that cost nothing while the GPU is
    # idle. Measured on a whole-machine 3060 Ti (instrument clean to 2.2%): the
    # unconditional arena path priced the host-bound e2e step 1.8% down at the
    # median. So: the arena serves capture, the pre-change pageable build serves
    # everything else, and the branch below is the pre-change path restored by
    # construction.
    capturing = False
    if cuda:
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        # The arena must EXIST before capture starts — pinned allocation inside
        # a capture region is the measured-illegal construct this whole file is
        # about. Touching it here, on every CUDA call including the pageable
        # ones, guarantees any later capture finds it already allocated (the
        # capture discipline always runs warm-up steps uncaptured first).
        ar = _arena(dev)
        if capturing and ar.off + total > ar.host.numel():
            raise RuntimeError(
                "grouped-nf4: the pinned index arena (%d int32, %d owned by "
                "prior captures) cannot hold this call's %d ints, and growing "
                "inside a capture is not capturable. Set GNF4_PIN_ARENA_INTS "
                "to at least %d, or reserve() the arena before capturing."
                % (ar.host.numel(), ar.off, total, 2 * (ar.off + total)))
    key = None
    if not capturing:
        flat = [int(v) for s in seqs for v in s]
        if cuda and _host_reuse_enabled():
            key = (tuple(lens), tuple(flat), _stream_key(dev))
            hit = _UPLOAD_MEMO.get(key)
            if hit is not None:
                _UPLOAD_MEMO.move_to_end(key)
                HOST_REUSE_STATS["upload_hits"] += 1
                return list(hit)
        packed = None
        if cuda and _pinned_ring_enabled():
            # The default (GNF4_PINNED_RING=0 turns it off): a reused pinned slot, no
            # sync -- see _PinnedRing and _pinned_ring_enabled for the measurement.
            packed = _ring(dev).stage(flat, total)
        if packed is None:
            # Not capturing (or not CUDA, or the ring is off / the call is larger
            # than a slot): the PRE-CHANGE transfer. A pageable build syncs, and
            # on the host-bound paths that reach here the sync is free — the
            # pipeline it would drain is idle.
            packed = torch.tensor(flat, dtype=torch.int32, device=dev)
    else:
        host, _ = ar.take(total)
        off = 0
        for s, n in zip(seqs, lens):
            if n:
                # torch.as_tensor handles both host sequences and host TENSORS
                # (a CPU tensor is host data and takes this path too — Bugbot,
                # PR #85). Either way the write into `host` is a CPU->CPU copy
                # into pinned memory, no CUDA call, so it stays capture-legal.
                host[off:off + n] = torch.as_tensor(s, dtype=torch.int32).reshape(-1)
            off += n
        # non_blocking is REQUIRED, not an optimisation: the blocking form is
        # `cudaMemcpyAsync` + `cudaStreamSynchronize`, and the sync is what is
        # illegal under capture (measured — see _PinnedIndexArena).
        packed = host.to(dev, non_blocking=True)
        ar.mark()
    out, off = [], 0
    for n in lens:
        out.append(packed[off:off + n])
        off += n
    if key is not None:
        _UPLOAD_MEMO[key] = tuple(out)
        if len(_UPLOAD_MEMO) > _UPLOAD_MEMO_SIZE:
            _UPLOAD_MEMO.popitem(last=False)
        HOST_REUSE_STATS["upload_misses"] += 1
    return out


_TILE_MEMO: dict = {}
# Read once at import (a hasattr on torch._C; it initializes nothing): a torch build without CUDA keeps the string key.
_CUDA_COMPILED = torch.cuda._is_compiled()


def _tile_memo_key(sizes, block_m: int, device):
    """The `_TILE_MEMO` key for a LIST call, or None when the memo must not be used.

    A memoized table is the result of an upload queued on the stream that built it. On CUDA the key therefore carries
    the device index and the raw current-stream handle (the same context `to_device_i32`'s upload memo keys on), so
    another stream builds its own table instead of reading one whose copy it has no dependency on; the gate_up -> down
    twin runs on one stream and still hits. Under capture there is no key: a captured graph stages its own copy, and an
    eager caller is never handed a tensor a capture produced.

    This runs on every list call, hits included, so it calls the CUDA bindings directly: a `torch.device` argument is
    used as given rather than rebuilt, the capture query is the binding `torch.cuda.is_current_stream_capturing` wraps
    (it creates no context), and there is no `torch.cuda.is_available()` probe, which reads an environment variable on
    every call. A "cuda" device on a machine without one fails at the upload either way, as it did before the memo."""
    dev = device if type(device) is torch.device else torch.device(device)
    if dev.type != "cuda" or not _CUDA_COMPILED:
        return (tuple(sizes), block_m, str(device))
    if torch._C._cuda_isCurrentStreamCapturing():
        return None
    idx = dev.index
    if idx is None:
        idx = torch.cuda.current_device()
    return (tuple(sizes), block_m, idx, torch._C._cuda_getCurrentRawStream(idx))


def build_group_tiles(sizes, block_m: int, device):
    """Expand jagged group sizes into fixed M-tiles: (row0, valid_rows, group_idx).

    LIST calls are memoized (one entry): a grouped MoE layer runs two GEMMs
    (gate_up, then down) off the SAME grouping, and block_m depends only on
    max(sizes), so the second build is always the twin of the first — yet it
    paid the full Python walk plus a syncing H2D again. Measured at B=16
    decode (Qwen3-30B-A3B, RTX 5090) the twin build was half of a
    4-transfers-per-layer host bill; the memo plus keeping expert ids on
    device took `to_device_i32` traffic ÷4 and the step 1.206x. The key
    snapshots the sizes (tuple), so later mutation of the caller's list
    cannot corrupt a hit; tensor `sizes` bypass the memo (0-dim views are
    identity-hashed — a value key would be a hidden D2H). Callers must not
    mutate the returned tensors, which was already the contract (the kernel
    only reads them). On CUDA a hit is per device and per current stream, and
    a capture neither reads nor fills the memo (`_tile_memo_key`): a table
    memoized on one stream is never returned to another.

    ``sizes`` is READ-ONLY here, and `int(m)` is what keeps it that way. When
    `sizes` is a tensor, `enumerate` yields 0-dim VIEWS into it, so a bare
    `left = m` followed by `left -= take` subtracts *in place* and zeroes the
    caller's tensor. Every caller until now passed a Python list (where `m` is
    an int and `-=` rebinds) or called once and discarded the tensor, so the
    aliasing never surfaced; the first caller to run two GEMMs off one `sizes`
    tensor — gate/up/down within a single MoE layer — saw `[0, 0]` on the
    second call.
    """
    key = _tile_memo_key(sizes, block_m, device) if isinstance(sizes, list) else None
    if key is not None:
        hit = _TILE_MEMO.get(key)
        if hit is not None:
            return hit
    t_row0, t_rows, t_group = [], [], []
    row = 0
    for g, m in enumerate(sizes):
        m = int(m)
        left = m
        while left > 0:
            take = min(block_m, left)
            t_row0.append(row + (m - left))
            t_rows.append(take)
            t_group.append(g)
            left -= take
        row += m
    # ONE pinned transfer for all three, not three pageable ones. Same values,
    # same dtype, same shapes -- see to_device_i32 for why the transfer kind
    # matters.
    a, b, c = to_device_i32((t_row0, t_rows, t_group), device)
    if key is not None:
        _TILE_MEMO.clear()          # one entry: only the gu->dn twin repeats
        _TILE_MEMO[key] = (a, b, c)
    return a, b, c


# GNF4_ONE_UPLOAD (auto | 0 | 1, read at every call), where it is on: everything the frozen projection's launches and the adapters' plan read about
# one grouping -- both tile tables, the expert ids, the row counts and the groups' starts -- is built with array operations and sent in
# ONE upload, and a backward keeps what its forward made. Today that is five uploads and a Python walk per tile. The fused and the decoded route.
# The upload goes through the pinned ring as every other: a slot is written again only after its copy has completed.
# `auto`, the default, is on for the RTX 5090, the card it was timed on, and not while experts4bit-qlora's E4B_BACKWARD_INDEX_CACHE holds the
# upload memo widened (its layer-major step with offloaded experts): that cache keeps a forward's uploads for the recompute, while this
# keeps the last grouping only, so a recompute would send its tables again. `1` is on whatever the card and the memo.
# ONE_UPLOAD_STATS: each forward with the switch on counts as one of built / found / not_served, each backward that read its tables as
# backward. "auto" counts the forwards where the default switched it on and no setting did, whether served or not: with nothing set it is
# built + found + not_served.
ONE_UPLOAD_STATS = {"built": 0, "found": 0, "not_served": 0, "backward": 0, "auto": 0}
#: What the default of GNF4_ONE_UPLOAD does on an RTX 5090.
_ONE_UPLOAD_AUTO = True


def _one_upload_enabled(device) -> str:
    """``""`` where the switch is off for a call on ``device``, else what turned it on: ``"1"`` (the setting) or ``"auto"``."""
    v = os.environ.get("GNF4_ONE_UPLOAD", "").strip().lower() or "auto"
    if v not in ("auto", "0", "1"):
        raise ValueError(f"GNF4_ONE_UPLOAD={v!r}: expected auto | 0 | 1")
    if v == "auto":
        return v if _ONE_UPLOAD_AUTO and _UPLOAD_MEMO_SIZE <= _UPLOAD_MEMO_SHIPPED and _is_rtx_5090(device) else ""
    return v if v == "1" else ""


def _tile_table(sizes, block_m: int):
    """:func:`build_group_tiles`' three columns for host ``sizes`` (an integer array, every group with a row), as integer arrays."""
    n = (sizes + (block_m - 1)) // block_m                                 # tiles of each group
    ends = np.cumsum(n)
    rows = np.full(ends[-1], block_m)
    rows[ends - 1] = sizes - (n - 1) * block_m                             # a group's last tile takes what is left
    return np.cumsum(rows) - rows, rows, np.repeat(np.arange(len(sizes)), n)


class GroupingTables(list):
    """One call's group sizes -- it IS that list -- with the grouping on the device, all of it views into one upload. ``forward`` is the
    tile table at ``block_m`` and ``backward`` the one at ``config[0]`` (``(row0, rows, group)`` each), ``ids`` the expert ids as int32,
    ``ids64`` / ``sizes64`` the ids and row counts as int64, ``starts`` the groups' first rows and the total. Read only, like every table
    here. The block, a few kB, stays on the device as long as the call's autograd node does: until nothing refers to its output or a loss
    made from it. A private copy of the caller's list, and a list, so that an autograd node carries it in the ``ctx.sizes`` it has anyway:
    experts4bit-qlora's ``engines/down_skip.py`` runs the node's backward with a context of its own and refuses a node that needs a field
    it does not know."""
    __slots__ = ("expert_ids", "context", "block_m", "config", "forward", "backward", "ids", "ids64", "sizes64", "starts")


_GROUPING: list = [None]        # the last grouping: gate_up's is down's, and the adapters'


def _grouping_context(device):
    """The device and stream a grouping's upload was queued on, or None under capture (a captured graph stages its own copies)."""
    if device.type != "cuda":
        return str(device)
    if torch.cuda.is_current_stream_capturing():
        return None
    return _raw_stream_key(device)


def grouping_found(sizes, expert_ids, device):
    """The :class:`GroupingTables` for these host lists on this device and stream, else None. A call's own forward left it in ``sizes``;
    for plain lists it is the last one made, if that holds these very values (a checkpoint's recompute has just made it) and the switch is
    on. Never under capture: a captured graph would read tables it does not own."""
    if type(sizes) is GroupingTables:
        found = sizes
    else:
        found = _GROUPING[0] if type(sizes) is list and _one_upload_enabled(device) else None
        if found is None or found != sizes:
            return None
    ours = type(expert_ids) is list and found.expert_ids == expert_ids and found.context == _grouping_context(device)
    return found if ours else None


def grouping_tables(sizes, expert_ids, N: int, K: int, rows: int, device, one_height: int | None = None):
    """:class:`GroupingTables` for one training projection, or None: with the switch off, and for a call today's path must serve (sizes
    or ids that are not lists of plain ints, a group of no rows, one row a group, a capture, the pinned ring or the host reuse turned
    off, more integers than a ring slot holds).

    ``one_height`` is the decoded route's (``nf4_route.decoded_tables``): one tile table of that height, which serves its forward and its
    backward. ``config`` and ``backward`` are then None, so that a fused backward handed these tables builds its own."""
    on = _one_upload_enabled(device)
    if not on:
        return None
    if on == "auto":
        ONE_UPLOAD_STATS["auto"] += 1
    context, last, counts = _grouping_context(device), _GROUPING[0], None
    served = (context is not None and type(sizes) is list and type(expert_ids) is list and len(sizes) == len(expert_ids)
              and (device.type != "cuda" or (_pinned_ring_enabled() and _host_reuse_enabled())))
    same = served and last is not None and last.context == context and last == sizes and last.expert_ids == expert_ids
    if served and not same:
        served = (set(map(type, sizes)) == {int} and set(map(type, expert_ids)) == {int} and min(sizes) > 0 and max(sizes) > 1)
        counts = np.array(sizes, dtype=np.int64) if served else None
    if not served:
        ONE_UPLOAD_STATS["not_served"] += 1
        return None
    block_m, config = (one_height, None) if one_height else (_prefill_height(sizes, N, K, rows, device, counts), _dgrad_config(sizes))
    if same and last.block_m == block_m and last.config == config:
        ONE_UPLOAD_STATS["found"] += 1
        return last
    counts, ids = np.array(sizes, dtype=np.int64) if counts is None else counts, np.array(expert_ids, dtype=np.int64)
    forward = _tile_table(counts, block_m)
    backward = forward if config is None or config[0] == block_m else _tile_table(counts, config[0])
    starts = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    parts = [ids.view(np.int32), counts.view(np.int32), ids, starts, *forward]
    if backward is not forward:
        parts.extend(backward)
    # Every part starts on 16 bytes: Triton compiles a kernel once per pattern of aligned pointers, and int64 views need 8.
    lens = [n for p in parts for n in (len(p), -len(p) % 4)]
    block, at = np.zeros(sum(lens), dtype=np.int32), 0
    for p, n in zip(parts, lens[1::2]):
        block[at:at + len(p)] = p
        at += len(p) + n
    sent = _ring(device).stage(block, len(block)) if device.type == "cuda" else torch.from_numpy(block)
    if sent is None:
        ONE_UPLOAD_STATS["not_served"] += 1
        return None
    views = sent.split(lens)[::2]
    out = GroupingTables(sizes)
    out.expert_ids, out.context, out.block_m, out.config = list(expert_ids), context, block_m, config
    out.ids64, out.sizes64, out.ids, out.starts = views[0].view(torch.int64), views[1].view(torch.int64), views[2], views[3]
    out.forward, out.backward = views[4:7], None if config is None else views[-3:]
    ONE_UPLOAD_STATS["built"] += 1
    _GROUPING[0] = out
    return out


def build_group_tiles_device(expert_ids, n_experts: int, block_m: int,
                            tiles_budget: int | None = None):
    """CAPTURE-SAFE tile construction (e4b PREREG-s3-grouped-verify).

    ``build_group_tiles`` walks a python list and does one H2D copy --
    both illegal inside CUDA-graph capture, and the host-size dependency
    (``unique_consecutive().tolist()``) is why captured T>1 MoE has had
    to fall back to one M=1 group per route assignment, which disables
    expert-weight reuse entirely.

    This builds the same three tensors entirely on device from a flat
    ``expert_ids[R]``, with NO ``.item()``, no host round-trip, and a
    STATIC output shape. Returns
    ``(t_row0, t_rows, t_group, order, counts)`` where ``order`` sorts
    rows into expert-major order (the caller gathers by it and scatters
    back by its inverse) and ``counts[E]`` is the per-expert row count.

    Shape budget: an expert with ``c`` rows needs ``ceil(c/BM)`` tiles,
    and ``sum ceil(c_e/BM) <= R/BM + E``, so ``ceil(R/BM) + E`` tiles
    always suffice. Slots past the true tile count carry ``rows = 0``,
    which the kernel's own ``m_mask`` turns into a no-op -- that is what
    keeps the launch shape static without knowing the active count.

    The tile->expert map is a ``searchsorted`` over the exclusive prefix
    of per-expert tile counts: device-side, in-stream, capture-legal.
    """
    dev = expert_ids.device
    r = expert_ids.numel()
    if tiles_budget is None:
        tiles_budget = -(-r // block_m) + n_experts
    ids = expert_ids.to(torch.int64)
    order = torch.argsort(ids, stable=True)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=dev)
    counts.scatter_add_(0, ids, torch.ones_like(ids))
    row_off = torch.cumsum(counts, 0) - counts          # exclusive
    tpe = (counts + block_m - 1) // block_m             # tiles per expert
    tile_off = torch.cumsum(tpe, 0) - tpe               # exclusive
    j = torch.arange(tiles_budget, dtype=torch.int64, device=dev)
    # which expert owns slot j: last e with tile_off[e] <= j, clamped so
    # over-budget slots land on the final expert and are zeroed below
    e = torch.searchsorted(tile_off, j, right=True) - 1
    e = e.clamp_(0, n_experts - 1)
    i = j - tile_off.index_select(0, e)                 # tile within expert
    rows = (counts.index_select(0, e) - i * block_m).clamp_(0, block_m)
    live = (j < tile_off[-1] + tpe[-1]) & (i < tpe.index_select(0, e))
    rows = torch.where(live, rows, torch.zeros_like(rows))
    row0 = row_off.index_select(0, e) + i * block_m
    row0 = torch.where(live, row0, torch.zeros_like(row0))
    grp = torch.where(live, e, torch.zeros_like(e))
    return (row0.to(torch.int32), rows.to(torch.int32),
            grp.to(torch.int32), order, counts)


def build_group_tiles_split(expert_ids, n_experts: int, big_m: int, small_m: int = 16):
    """Two capture-safe tile tables for one grouping (e4b#846, opt-in): each expert's rows as
    ``floor(c / big_m)`` FULL ``big_m``-row tiles, then the remainder in ``small_m``-row tiles.

    The prefill rows of a MoE layer are bimodal on Qwen3-30B-A3B (a shape census on SC2's prompts: per 512-token
    chunk one expert takes a median 398 of the 4,096 routed rows, the other ~90 a median 24). On one uniform 16-row
    table the heavy expert runs as ~25 tiles, each re-reading and re-dequantising the same weight slice; uniform taller
    tiles pad the light experts instead. The split keeps the 16-row table's padding exactly (only an expert's last
    remainder tile is short) and puts each heavy expert's full blocks on tall tiles.

    Built like :func:`build_group_tiles_device`: on device, no ``.item()``, no host round-trip, STATIC shapes. Both
    tables come out of ONE stacked pass (row 0 the tall tiles, row 1 the short ones), so the build costs about the
    launches of the one-table chained builder, not twice them. Returns
    ``((big_row0, big_rows, big_group), (small_row0, small_rows, small_group), order, counts)``. Both tables index the
    SAME ``order`` (expert-major, stable), so a kernel reading tiles from either one gathers and stores exactly the rows
    it would under the 16-row table. Big tiles always hold ``big_m`` rows; small tiles hold at most ``small_m``.

    Budgets: a big tile holds ``big_m`` real rows, so ``R // big_m`` big slots always suffice; remainders sum to at most
    ``R`` and each expert's is below ``big_m``, so ``ceil(R / small_m) + E`` small slots suffice. Slots past the true
    counts carry ``rows = 0`` (the kernel's zero-tile exit)."""
    if big_m % small_m or big_m <= small_m:
        raise ValueError(f"big_m={big_m} must be a multiple of small_m={small_m} and larger than it")
    dev = expert_ids.device
    r = expert_ids.numel()
    ids = expert_ids.to(torch.int64)
    order = torch.argsort(ids, stable=True)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=dev)
    counts.scatter_add_(0, ids, torch.ones_like(ids))
    row_off = torch.cumsum(counts, 0) - counts                  # exclusive
    nbig = counts // big_m                                      # full big tiles per expert
    in_big = nbig * big_m
    rem = counts - in_big
    # row 0: the tall tiles; row 1: the remainders -- one pass over both
    per = torch.stack((nbig, (rem + (small_m - 1)) // small_m))             # [2, E] tiles per expert
    base = torch.stack((row_off, row_off + in_big))                         # [2, E] each table's first row
    cap = torch.stack((in_big, rem))                                        # [2, E] rows each table covers
    hgt = small_m + (big_m - small_m) * (1 - torch.arange(2, dtype=torch.int64, device=dev)).unsqueeze(1)  # [2, 1]
    off = torch.cumsum(per, 1) - per                                        # [2, E] exclusive tile offsets
    budget = -(-r // small_m) + n_experts
    j = torch.arange(budget, dtype=torch.int64, device=dev).repeat(2, 1)    # [2, budget]
    e = (torch.searchsorted(off, j, right=True) - 1).clamp_(0, n_experts - 1)
    i = j - off.gather(1, e)
    live = (j < off[:, -1:] + per[:, -1:]) & (i < per.gather(1, e))
    rows = torch.minimum((cap.gather(1, e) - i * hgt).clamp_(min=0), hgt)
    rows = torch.where(live, rows, 0).to(torch.int32)
    row0 = torch.where(live, base.gather(1, e) + i * hgt, 0).to(torch.int32)
    grp = torch.where(live, e, 0).to(torch.int32)
    nb = max(1, r // big_m)
    return (row0[0, :nb], rows[0, :nb], grp[0, :nb]), (row0[1], rows[1], grp[1]), order, counts


def gemm_4bit_grouped_captured(a_sorted, B, absmax, t_row0, t_rows,
                               t_group, block_m: int,
                               prefill_variant: int | None = None,
                               prefill_config=None):
    """The M-tile GEMM against PREBUILT device tiles (e4b
    PREREG-s3-grouped-verify): every launch parameter is static and
    every input is a device tensor, so the call is legal inside CUDA
    graph capture. Pair with :func:`build_group_tiles_device` -- the
    caller gathers rows into expert-major order by that function's
    ``order`` and hands the sorted activations here.

    ``t_group`` values are LOCAL expert indices into ``B``/``absmax``
    (expert-major == stack order), so the kernel's expert_ids indirection
    is the identity -- an ``arange`` is passed rather than adding an
    id-less kernel variant. Padding tiles (``rows == 0``) EXIT before the
    K-loop -- they cost a program launch and two tile-table loads, which
    is the price of a static grid (documented in the device builder).
    Before the exit they ran full weight reads: measured 1.651x
    captured-vs-eager at a 1.66x tile ratio on the B=16 census routing.

    No allocations beyond ``out`` and the arange (both legal in capture:
    they ride the graph's private pool -- the b1d-certified pattern)."""
    dev = a_sorted.device
    R, K = a_sorted.shape
    E, N, _kb = B.shape
    if prefill_variant is None:
        prefill_variant = 1 if HAS_TL_GATHER else 0
    # the same refusals the product wrapper enforces -- host-side
    # raises, capture-legal, and dropping them here would reopen the
    # known-wrong v5-without-gather path the wrapper already closed
    # (Bugbot, gnf4#255)
    if prefill_variant == 1 and not HAS_TL_GATHER:
        raise RuntimeError("prefill_variant=1 needs triton with tl.gather")
    if prefill_variant == 0 and not HAS_TL_GATHER \
            and not _ALLOW_UNVERIFIED_V5:
        raise RuntimeError(
            "the v5 loop without tl.gather is numerically unverified on "
            "this triton; set GNF4_ALLOW_UNVERIFIED_V5=1 only for "
            "development")
    if prefill_config is not None:
        block_n, warps, stages = prefill_config
    elif prefill_variant == 1:
        block_n, warps, stages = 128, 4, 3        # the v6 rule
    else:
        block_n, warps, stages = 128, 4, 2
    out = torch.empty(R, N, dtype=torch.bfloat16, device=dev)
    eids = torch.arange(E, dtype=torch.int32, device=dev)
    _gemm_nf4_grouped[(t_row0.numel(), triton.cdiv(N, block_n))](
        a_sorted, B, absmax, out, _lut(dev), t_row0, t_rows, t_group,
        eids, K, N, B.stride(0), B.stride(1), absmax.stride(0),
        absmax.stride(1), BLOCK_M=block_m, BLOCK_N=block_n,
        BLOCK_K=BLOCKSIZE, GROUPS=1, VARIANT=prefill_variant,
        num_warps=warps, num_stages=stages)
    return out



@triton.jit
def _gemv_nf4_dotpad(a_ptr, b_ptr, amax_ptr, out_ptr, lut_ptr, eids_ptr,
                     K, N, stride_be, stride_bn, stride_ae, stride_an,
                     BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """K6-B: the dot-pad decode GEMV (PREREG-k6-bespoke-gemv, certified
    Stage A under AMENDMENT-k6-frame). Wide uint32 loads and dequant
    IDENTICAL to the wide-scalar path; the mul-reduce runs as tl.dot
    with x in M-row 0 and 15 zero rows -- a GEMV has no free M
    dimension, so the M slot is deliberate waste and the win is MMA
    throughput vs scalar FMA (pair ratios 0.589/0.668 on two boxes).
    NUMERICS DIFFER from the scalar chain: both operands round to bf16
    before the MMA (~2^-8 relative per call) and absmax folds before
    the dot. Ship-gated by PREREG-k6b's P-fid stage, never by bitwise
    claims. b_ptr is the int32 VIEW of the packed weights."""
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    eid = tl.load(eids_ptr + g).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    b_base = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn
    a_base = a_ptr + g * K
    offs_kw = tl.arange(0, BLOCK_K // 8)
    sh = tl.arange(0, 8)
    shift = (sh // 2) * 8 + tl.where(sh % 2 == 0, 4, 0)
    offs_m = tl.arange(0, 16)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        words = tl.load(b_base + (k0 // 8) + offs_kw[None, :],
                        mask=n_mask[:, None], other=0)
        nib = (words[:, :, None] >> shift[None, None, :]) & 0xF
        nib = tl.reshape(nib, (BLOCK_N, BLOCK_K))
        w = tl.load(lut_ptr + nib)
        am = tl.load(amax_ptr + eid * stride_ae + offs_n * stride_an
                     + (k0 // BLOCK_K), mask=n_mask, other=0.0)
        wt = tl.trans((w * am[:, None]).to(tl.bfloat16))
        a = tl.load(a_base + kk).to(tl.float32)
        av = tl.where(offs_m[:, None] == 0, a[None, :], 0.0)
        acc = tl.dot(av.to(tl.bfloat16), wt, acc)
    y = tl.sum(tl.where(offs_m[:, None] == 0, acc, 0.0), axis=0)
    tl.store(out_ptr + g * N + offs_n, y.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _gemv_nf4_dotpad_splitk(a_ptr, b_ptr, amax_ptr, ws_ptr, lut_ptr,
                            eids_ptr, K, N, T, KBLOCKS_PER_SPLIT,
                            stride_be, stride_bn, stride_ae, stride_an,
                            BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """PREREG-k7: the dot-pad mainloop under the split-K grid. Dequant
    and MMA are byte-for-byte the `_gemv_nf4_dotpad` chain (K6-B
    certified mechanism, 2^-7 band); program (g, n-tile, k-split) owns
    KBLOCKS_PER_SPLIT whole absmax blocks and stores its fp32 PARTIAL
    to ``ws[k_split, g, n]``. The host reduces ``ws.sum(0)``
    (deterministic two-pass, no atomics -- PREREG-k7 G2 bans
    order-nondeterministic reduction) and downcasts to bf16 ONCE, the
    same contract as `_gemv_nf4_grouped_splitk`. A split whose span
    starts past K stores zeros."""
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    eid = tl.load(eids_ptr + g).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    b_base = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn
    a_base = a_ptr + g * K
    offs_kw = tl.arange(0, BLOCK_K // 8)
    sh = tl.arange(0, 8)
    shift = (sh // 2) * 8 + tl.where(sh % 2 == 0, 4, 0)
    offs_m = tl.arange(0, 16)
    k_lo = pid_k * KBLOCKS_PER_SPLIT * BLOCK_K
    k_hi = tl.minimum(k_lo + KBLOCKS_PER_SPLIT * BLOCK_K, K)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BLOCK_K):
        kk = k0 + offs_k
        words = tl.load(b_base + (k0 // 8) + offs_kw[None, :],
                        mask=n_mask[:, None], other=0)
        nib = (words[:, :, None] >> shift[None, None, :]) & 0xF
        nib = tl.reshape(nib, (BLOCK_N, BLOCK_K))
        w = tl.load(lut_ptr + nib)
        am = tl.load(amax_ptr + eid * stride_ae + offs_n * stride_an
                     + (k0 // BLOCK_K), mask=n_mask, other=0.0)
        wt = tl.trans((w * am[:, None]).to(tl.bfloat16))
        a = tl.load(a_base + kk).to(tl.float32)
        av = tl.where(offs_m[:, None] == 0, a[None, :], 0.0)
        acc = tl.dot(av.to(tl.bfloat16), wt, acc)
    y = tl.sum(tl.where(offs_m[:, None] == 0, acc, 0.0), axis=0)
    tl.store(ws_ptr + (pid_k * T + g) * N + offs_n, y, mask=n_mask)


@triton.jit
def _pdl_enter_nf4(PDL: tl.constexpr):
    """The PDL preamble, first in the K33 decode GEMV: ``int4_b32._pdl_enter``'s two PTX lines (that module imports
    triton directly, so this one does not import it at module level). ``griddepcontrol.wait`` holds every memory access
    below it until the previous kernel on the stream has completed; ``launch_dependents`` lets the next one launch and
    park. Empty with ``PDL`` off."""
    if PDL:
        tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _nf4_tree(nib, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15):
    """The codebook as an exact 4-level select tree over the code's bits (K25's decode): fp32 codebook values in, the
    same values out -- no gather, no rounding."""
    b0 = (nib & 1) != 0
    b1 = (nib & 2) != 0
    b2 = (nib & 4) != 0
    b3 = (nib & 8) != 0
    l0 = tl.where(b0, c1, c0)
    l1 = tl.where(b0, c3, c2)
    l2 = tl.where(b0, c5, c4)
    l3 = tl.where(b0, c7, c6)
    l4 = tl.where(b0, c9, c8)
    l5 = tl.where(b0, c11, c10)
    l6 = tl.where(b0, c13, c12)
    l7 = tl.where(b0, c15, c14)
    m0 = tl.where(b1, l1, l0)
    m1 = tl.where(b1, l3, l2)
    m2 = tl.where(b1, l5, l4)
    m3 = tl.where(b1, l7, l6)
    n0 = tl.where(b2, m1, m0)
    n1 = tl.where(b2, m3, m2)
    return tl.where(b3, n1, n0)


@triton.jit
def _nf4_prmt32(words, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15):
    """One packed word -> its 8 codebook values as fp32 BITS (int32), in k order, by PTX byte-permute (``prmt``)
    table lookups: no memory gather, exact fp32.

    ``t{4p+q}`` is byte plane ``p`` of codes ``4q..4q+3`` (:func:`_bw_table_words`). Element ``e`` of the word is the
    nibble at shift ``(e//2)*8 + (4 if e even else 0)`` (bitsandbytes: element 2j high, 2j+1 low). Per half-word:
    ``prmt`` with the codes' low 3 bits as selectors reads entries 0-7 and 8-15 of a plane; a sign-replicating ``prmt``
    turns each code's bit 3 into a byte mask (0x9D8C / 0xBFAE: bit 7 of the source byte, the high nibble's own bit 3
    or the low nibble's moved up by the shift); ``lop3`` 0xCA selects per byte (mask ? hi : lo); two more ``prmt``
    rounds put each element's four plane bytes into one word (0x5140 / 0x7362 pair planes 0-1 and 2-3; 0x5410 /
    0x7632 join them)."""
    return tl.inline_asm_elementwise(
        """
        {
        .reg .b32 s7, s7h, sh, ql, qh, lo, hi, r0, r1, r2, r3, a01, a23, b01, b23;
        and.b32 s7, $8, 0x77777777;
        shl.b32 sh, $8, 4;
        shr.b32 s7h, s7, 16;
        prmt.b32 ql, $8, sh, 0x9D8C;
        prmt.b32 qh, $8, sh, 0xBFAE;
        prmt.b32 lo, $9, $10, s7;
        prmt.b32 hi, $11, $12, s7;
        lop3.b32 r0, ql, hi, lo, 0xCA;
        prmt.b32 lo, $13, $14, s7;
        prmt.b32 hi, $15, $16, s7;
        lop3.b32 r1, ql, hi, lo, 0xCA;
        prmt.b32 lo, $17, $18, s7;
        prmt.b32 hi, $19, $20, s7;
        lop3.b32 r2, ql, hi, lo, 0xCA;
        prmt.b32 lo, $21, $22, s7;
        prmt.b32 hi, $23, $24, s7;
        lop3.b32 r3, ql, hi, lo, 0xCA;
        prmt.b32 a01, r0, r1, 0x5140;
        prmt.b32 a23, r2, r3, 0x5140;
        prmt.b32 b01, r0, r1, 0x7362;
        prmt.b32 b23, r2, r3, 0x7362;
        prmt.b32 $1, a01, a23, 0x5410;
        prmt.b32 $0, a01, a23, 0x7632;
        prmt.b32 $3, b01, b23, 0x5410;
        prmt.b32 $2, b01, b23, 0x7632;
        prmt.b32 lo, $9, $10, s7h;
        prmt.b32 hi, $11, $12, s7h;
        lop3.b32 r0, qh, hi, lo, 0xCA;
        prmt.b32 lo, $13, $14, s7h;
        prmt.b32 hi, $15, $16, s7h;
        lop3.b32 r1, qh, hi, lo, 0xCA;
        prmt.b32 lo, $17, $18, s7h;
        prmt.b32 hi, $19, $20, s7h;
        lop3.b32 r2, qh, hi, lo, 0xCA;
        prmt.b32 lo, $21, $22, s7h;
        prmt.b32 hi, $23, $24, s7h;
        lop3.b32 r3, qh, hi, lo, 0xCA;
        prmt.b32 a01, r0, r1, 0x5140;
        prmt.b32 a23, r2, r3, 0x5140;
        prmt.b32 b01, r0, r1, 0x7362;
        prmt.b32 b23, r2, r3, 0x7362;
        prmt.b32 $5, a01, a23, 0x5410;
        prmt.b32 $4, a01, a23, 0x7632;
        prmt.b32 $7, b01, b23, 0x5410;
        prmt.b32 $6, b01, b23, 0x7632;
        }
        """,
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        [words, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32, tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True, pack=1)


@triton.jit
def _gemv_nf4_bw(a_ptr, b_ptr, amax_ptr, out_ptr, lut_ptr, tbl_ptr, eids_ptr,
                 K, N, T, KBLOCKS_PER_SPLIT,
                 stride_be, stride_bn, stride_ae, stride_an,
                 BLOCK_N: tl.constexpr, KC: tl.constexpr, DECODE: tl.constexpr,
                 SPLITK: tl.constexpr, GATHER_DIV: tl.constexpr = 1, PDL: tl.constexpr = False):
    """K33: the single-row NF4 decode GEMV, aimed at the streaming ceiling (kernel/PREREG-k33-nf4-decode-gemv-bw.md).

    Program (g, n-tile, k-split) computes ``out[g, n]`` for BLOCK_N rows of expert ``eids[g]`` over its K span. Per
    K-step it loads one ``[BLOCK_N, KC/64, 8]`` int32 tile -- each (row, absmax block) is 8 contiguous words, 16-byte
    aligned, the int4-b32 GEMV's proven tile shape -- decodes each word's 8 codes (``DECODE`` 0: :func:`_nf4_tree`, 2:
    :func:`_nf4_prmt32`; both exact fp32 codebook values), and accumulates in fp32:

        part[n, blk, w] = sum_j code(n, blk, w, j) * x[blk*64 + w*8 + j]     (j = 0..7 in order)
        acc[n]         += sum_blk (sum_w part[n, blk, w]) * absmax[n, blk]

    -- absmax multiplies each 64-block's sum, as the scalar GEMV and ``dequant_ref`` associate it. The reduction tree
    differs from the scalar GEMV's, so the two are NOT bitwise equal (the tolerance contract applies); the two decodes
    are bitwise equal to each other, the result never depends on T, and a one-hot activation reads ``dequant_ref``
    exactly. ``SPLITK`` stores fp32 partials ``ws[(k_split * T + g) * N + n]`` (host-reduced in split order, as the
    scalar split-K path does); otherwise one bf16 store. b_ptr is the int32 VIEW of the packed weights. ``GATHER_DIV``
    (default 1): row g's activation is row ``g // GATHER_DIV`` of ``a_ptr`` -- the token rows a top-k MoE expands to
    (token, slot) rows, read where they are rather than copied ``GATHER_DIV`` times (experts4bit-qlora#1313, P127)."""
    _pdl_enter_nf4(PDL)
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    eid = tl.load(eids_ptr + g).to(tl.int64)           # int64 before any stride product (the Boundaries rule)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    NB: tl.constexpr = KC // 64
    nb = tl.arange(0, NB)
    w8 = tl.arange(0, 8)
    b_base = b_ptr + eid * stride_be + offs_n[:, None, None] * stride_bn
    am_base = amax_ptr + eid * stride_ae + offs_n[:, None] * stride_an
    a_base = a_ptr + (g // GATHER_DIV) * K
    KB = K // 64
    if SPLITK:
        kb_lo = pid_k * KBLOCKS_PER_SPLIT
        kb_hi = tl.minimum(kb_lo + KBLOCKS_PER_SPLIT, KB)
    else:
        kb_lo = 0
        kb_hi = KB
    if DECODE == 0:
        c0 = tl.load(lut_ptr + 0)
        c1 = tl.load(lut_ptr + 1)
        c2 = tl.load(lut_ptr + 2)
        c3 = tl.load(lut_ptr + 3)
        c4 = tl.load(lut_ptr + 4)
        c5 = tl.load(lut_ptr + 5)
        c6 = tl.load(lut_ptr + 6)
        c7 = tl.load(lut_ptr + 7)
        c8 = tl.load(lut_ptr + 8)
        c9 = tl.load(lut_ptr + 9)
        c10 = tl.load(lut_ptr + 10)
        c11 = tl.load(lut_ptr + 11)
        c12 = tl.load(lut_ptr + 12)
        c13 = tl.load(lut_ptr + 13)
        c14 = tl.load(lut_ptr + 14)
        c15 = tl.load(lut_ptr + 15)
    else:
        t0 = tl.load(tbl_ptr + 0)
        t1 = tl.load(tbl_ptr + 1)
        t2 = tl.load(tbl_ptr + 2)
        t3 = tl.load(tbl_ptr + 3)
        t4 = tl.load(tbl_ptr + 4)
        t5 = tl.load(tbl_ptr + 5)
        t6 = tl.load(tbl_ptr + 6)
        t7 = tl.load(tbl_ptr + 7)
        t8 = tl.load(tbl_ptr + 8)
        t9 = tl.load(tbl_ptr + 9)
        t10 = tl.load(tbl_ptr + 10)
        t11 = tl.load(tbl_ptr + 11)
        t12 = tl.load(tbl_ptr + 12)
        t13 = tl.load(tbl_ptr + 13)
        t14 = tl.load(tbl_ptr + 14)
        t15 = tl.load(tbl_ptr + 15)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb0 in range(kb_lo, kb_hi, NB):
        blk = kb0 + nb
        bmask = blk < kb_hi
        words = tl.load(b_base + blk[None, :, None] * 8 + w8[None, None, :],
                        mask=n_mask[:, None, None] & bmask[None, :, None], other=0)
        xoff = a_base + blk[:, None] * 64 + w8[None, :] * 8
        part = tl.zeros((BLOCK_N, NB, 8), dtype=tl.float32)
        if DECODE == 0:
            for j in tl.static_range(8):
                nib = (words >> ((j // 2) * 8 + 4 * (1 - j % 2))) & 0xF
                wj = _nf4_tree(nib, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15)
                xj = tl.load(xoff + j, mask=bmask[:, None], other=0.0).to(tl.float32)
                part += wj * xj[None, :, :]
        else:
            e0, e1, e2, e3, e4, e5, e6, e7 = _nf4_prmt32(words, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                                                          t12, t13, t14, t15)
            part += e0.to(tl.float32, bitcast=True) * tl.load(xoff + 0, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e1.to(tl.float32, bitcast=True) * tl.load(xoff + 1, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e2.to(tl.float32, bitcast=True) * tl.load(xoff + 2, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e3.to(tl.float32, bitcast=True) * tl.load(xoff + 3, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e4.to(tl.float32, bitcast=True) * tl.load(xoff + 4, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e5.to(tl.float32, bitcast=True) * tl.load(xoff + 5, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e6.to(tl.float32, bitcast=True) * tl.load(xoff + 6, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
            part += e7.to(tl.float32, bitcast=True) * tl.load(xoff + 7, mask=bmask[:, None], other=0.0).to(tl.float32)[None, :, :]
        am = tl.load(am_base + blk[None, :], mask=n_mask[:, None] & bmask[None, :], other=0.0)
        acc += tl.sum(tl.sum(part, axis=2) * am, axis=1)
    if SPLITK:
        tl.store(out_ptr + (pid_k * T + g) * N + offs_n, acc, mask=n_mask)
    else:
        tl.store(out_ptr + g * N + offs_n, acc.to(tl.bfloat16), mask=n_mask)


def _gemv_nf4_bw_launch(a_cat, B, absmax, eids, out, N, K, T, dev, bw_config=None, gather_div=1):
    """Launch :func:`_gemv_nf4_bw` for one single-row decode call; returns ``out``. ``bw_config`` (BLOCK_N, KC,
    num_warps, split_k) overrides :func:`_bw_plan` (harness sweeps). ``gather_div``: ``a_cat`` holds T // gather_div
    token rows and row g reads token g // gather_div."""
    plan = tuple(bw_config) if bw_config is not None else _bw_plan(N, K)
    _bw_check_plan(plan)
    bn, kc, warps, sk = plan
    decode = _bw_decode(dev)
    eids_t = eids if torch.is_tensor(eids) else torch.as_tensor(eids, dtype=torch.int32, device=dev)
    bw = B.view(torch.int32)
    kb = K // BLOCKSIZE
    try:                                   # PDL: int4_b32's switch and cap (GNF4_PDL / GNF4_PDL_MAX_ROWS)
        from int4_b32 import _pdl_kw
        pdl = _pdl_kw(dev, T)
    except ImportError:
        pdl = {}
    common = dict(BLOCK_N=bn, KC=kc, DECODE=_BW_DECODES[decode], GATHER_DIV=int(gather_div), num_warps=warps,
                  num_stages=2, **pdl)
    _DISPATCH_COUNTS["bw_" + decode] += 1
    if sk > 1:
        span = -(-kb // sk)
        ws = torch.empty(sk, T, N, dtype=torch.float32, device=dev)
        _DISPATCH_COUNTS["bw_splitk"] += 1
        _gemv_nf4_bw[(T, triton.cdiv(N, bn), sk)](
            a_cat, bw, absmax, ws, _lut(dev), _bw_tables(dev), eids_t, K, N, T, span,
            bw.stride(0), bw.stride(1), absmax.stride(0), absmax.stride(1), SPLITK=True, **common)
        out.copy_(ws.sum(dim=0))           # split order, one bf16 downcast (the scalar split-K contract)
        return out
    _gemv_nf4_bw[(T, triton.cdiv(N, bn), 1)](
        a_cat, bw, absmax, out, _lut(dev), _bw_tables(dev), eids_t, K, N, T, kb,
        bw.stride(0), bw.stride(1), absmax.stride(0), absmax.stride(1), SPLITK=False, **common)
    return out


@triton.jit
def _gemm_nf4_grouped(
    a_ptr,
    b_ptr,
    amax_ptr,
    out_ptr,
    lut_ptr,
    t_row0_ptr,
    t_rows_ptr,
    t_group_ptr,
    expert_ids_ptr,
    K,
    N,
    stride_be,
    stride_bn,  # B strides (bytes dim contiguous)
    stride_ae,
    stride_an,  # absmax strides (block dim contiguous)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUPS: tl.constexpr,   # quant groups per K-step (BLOCK_K // 64)
    VARIANT: tl.constexpr,  # 0 = v5 mainloop; 1 = register-LUT tl.gather;
                            # 3 = OPT-IN bf16 MMA (documented looser P-fid)
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # int64 row base: (row0 + offs_m) * K / * N index the activation and
    # output rows and wrap once T * max(K, N) reaches 2^31 elements; the cast
    # is one scalar per program (docs/KERNEL_CONTRACT.md, Boundaries).
    row0 = tl.load(t_row0_ptr + pid_m).to(tl.int64)
    rows = tl.load(t_rows_ptr + pid_m)
    # The static-budget tile table (build_group_tiles_device) pads to
    # ceil(R/BM) + E tiles and marks the padding rows == 0. The store
    # below is m_masked, so a rows == 0 tile writes NOTHING -- but
    # without this exit it still ran its full K-loop of weight reads:
    # measured 1.651x captured-vs-eager at a 1.66x tile ratio (B=16
    # census routing, 136 budget vs ~82 real tiles). Exiting before
    # the loop makes padding tiles genuinely free. Host-built tile
    # tables never emit rows == 0, so the eager path is untouched.
    if rows == 0:
        return
    grp = tl.load(t_group_ptr + pid_m)
    eid = tl.load(expert_ids_ptr + grp)
    # int64 BEFORE any stride product: eid * stride_be overflows signed int32
    # the moment the packed stack passes 2^31 bytes — measured exactly at the
    # boundary (256 x 8 MiB passes, 257 faults; 128 x 16 MiB predicted, hit).
    eid = eid.to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < rows
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    b_base = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn
    a_base = a_ptr + (row0 + offs_m)[:, None] * K
    if VARIANT == 1:
        lut_reg = tl.load(lut_ptr + tl.arange(0, 16))  # codebook in registers

    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        bytes_ = tl.load(b_base + (kk[None, :] // 2), mask=n_mask[:, None], other=0).to(
            tl.int32
        )
        # bnb packs element 2j into the HIGH nibble, 2j+1 into the LOW nibble
        nib = tl.where((kk[None, :] % 2) == 0, (bytes_ >> 4) & 0xF, bytes_ & 0xF)
        if VARIANT == 1:
            # register-resident codebook: shuffle-gather, no per-element L1 LDG
            w = tl.reshape(
                _TL_GATHER(lut_reg, tl.reshape(nib, [BLOCK_N * BLOCK_K]), 0),
                [BLOCK_N, BLOCK_K],
            )
        else:
            w = tl.load(lut_ptr + nib)  # [BN, BK] fp32 codebook gather
        g0 = k0 // 64
        if GROUPS == 1:
            am = tl.load(
                amax_ptr + eid * stride_ae + offs_n * stride_an + g0,
                mask=n_mask,
                other=0.0,
            )
            scale = am[:, None]
        else:  # two quant groups per K-step (wrapper guarantees K % BLOCK_K == 0)
            am0 = tl.load(
                amax_ptr + eid * stride_ae + offs_n * stride_an + g0,
                mask=n_mask,
                other=0.0,
            )
            am1 = tl.load(
                amax_ptr + eid * stride_ae + offs_n * stride_an + (g0 + 1),
                mask=n_mask,
                other=0.0,
            )
            scale = tl.where(offs_k[None, :] < 64, am0[:, None], am1[:, None])
        if VARIANT == 3:
            # OPT-IN bf16 MMA: weight rounding matches the dequant baseline
            # (P-fid parity, not the fp32/TF32 edge); full-rate HMMA on sm_86.
            wb = (w * scale).to(tl.bfloat16)
            a = tl.load(a_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            acc += tl.dot(a, tl.trans(wb))
        else:
            w = w * scale
            a = tl.load(a_base + kk[None, :], mask=m_mask[:, None], other=0.0).to(
                tl.float32
            )
            acc += tl.dot(a, tl.trans(w))  # TF32 tensor cores on sm_86, fp32 acc

    out_ptrs = out_ptr + (row0 + offs_m)[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


# GNF4_TRITON_PREBIND (on unless =0): the training forward's launch without Triton's per-call argument binding (_triton_shim.prebind)
_gemm_nf4_grouped_launch = prebind(_gemm_nf4_grouped)


@triton.jit
def _gemv_nf4_grouped(
    a_ptr,
    b_ptr,
    amax_ptr,
    out_ptr,
    lut_ptr,
    expert_ids_ptr,
    K,
    N,
    stride_be,
    stride_bn,
    stride_ae,
    stride_an,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VEC_LOADS: tl.constexpr,
    WIDE_LOADS: tl.constexpr,
):
    """Decode-specialized path: one token per group (M==1 everywhere), so a
    tensor-core M-tile would waste 15/16 of its lanes. Straight reduction:
    program (g, n-tile) accumulates out[g, n] = sum_k a[g,k] * w[n,k].

    ``WIDE_LOADS`` (K4): the wrapper passes B VIEWED AS int32 (strides in
    words) and the mainloop loads ``[BN, BK/8]`` words -- 8x fewer load
    instructions, the axis K3's account licensed. Element ``8m + e`` sits
    at shift ``(e//2)*8 + (4 if e%2==0 else 0)`` of word ``m``
    (little-endian; arithmetic >> is safe under the &0xF). Same nibbles,
    same lanes => bitwise-equal outputs at any fixed config.

    ``VEC_LOADS`` (K2): load the packed row half-width and contiguous,
    expand both nibbles via interleave -- the legacy path makes lane
    PAIRS hit the same byte address (kk // 2), wasting half of every
    transaction. bnb packs element 2j in the HIGH nibble, 2j+1 LOW, so
    ``interleave(hi, lo)`` reproduces the element order exactly:
    bitwise-equal outputs at any fixed config (the K2 hard gate)."""
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    eid = tl.load(expert_ids_ptr + g)
    # int64 before the stride product — see the boundary note in the M-tile
    # kernel; same signed-int32 overflow, same fix.
    eid = eid.to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    b_base = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn
    a_base = a_ptr + g * K

    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_kw = tl.arange(0, BLOCK_K // 8)
    sh = tl.arange(0, 8)
    shift = (sh // 2) * 8 + tl.where(sh % 2 == 0, 4, 0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        if WIDE_LOADS:
            words = tl.load(b_base + (k0 // 8) + offs_kw[None, :],
                            mask=n_mask[:, None], other=0)
            nib = (words[:, :, None] >> shift[None, None, :]) & 0xF
            nib = tl.reshape(nib, (BLOCK_N, BLOCK_K))
        elif VEC_LOADS:
            by = tl.load(b_base + (k0 // 2) + offs_kb[None, :],
                         mask=n_mask[:, None], other=0).to(tl.int32)
            nib = _TL_INTERLEAVE((by >> 4) & 0xF, by & 0xF)
        else:
            bytes_ = tl.load(b_base + (kk[None, :] // 2),
                             mask=n_mask[:, None], other=0).to(tl.int32)
            nib = tl.where((kk[None, :] % 2) == 0,
                           (bytes_ >> 4) & 0xF, bytes_ & 0xF)
        w = tl.load(lut_ptr + nib)
        am = tl.load(
            amax_ptr + eid * stride_ae + offs_n * stride_an + (k0 // BLOCK_K),
            mask=n_mask,
            other=0.0,
        )
        a = tl.load(a_base + kk).to(tl.float32)
        acc += tl.sum(w * a[None, :], axis=1) * am

    tl.store(out_ptr + g * N + offs_n, acc.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _gemv_nf4_grouped_splitk(
    a_ptr,
    b_ptr,
    amax_ptr,
    ws_ptr,
    lut_ptr,
    expert_ids_ptr,
    K,
    N,
    T,
    KBLOCKS_PER_SPLIT,
    stride_be,
    stride_bn,
    stride_ae,
    stride_an,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VEC_LOADS: tl.constexpr,
    WIDE_LOADS: tl.constexpr,
):
    """Split-K variant of the decode reduction for occupancy-starved grids
    (few groups x few n-tiles, e.g. top_k=1): program (g, n-tile, k-split)
    accumulates a PARTIAL fp32 sum over its span of whole absmax blocks into
    ``ws[k_split, g, n]``; the host reduces ``ws.sum(0)`` (deterministic
    two-pass, no atomics) and downcasts once. Decode math is identical to
    ``_gemv_nf4_grouped``. A split whose span starts past K stores zeros."""
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    eid = tl.load(expert_ids_ptr + g)
    # int64 before the stride product — see the boundary note in the M-tile
    # kernel; same signed-int32 overflow, same fix.
    eid = eid.to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    b_base = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn
    a_base = a_ptr + g * K

    k_lo = pid_k * KBLOCKS_PER_SPLIT * BLOCK_K
    k_hi = tl.minimum(k_lo + KBLOCKS_PER_SPLIT * BLOCK_K, K)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_kw = tl.arange(0, BLOCK_K // 8)
    sh = tl.arange(0, 8)
    shift = (sh // 2) * 8 + tl.where(sh % 2 == 0, 4, 0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BLOCK_K):
        kk = k0 + offs_k
        if WIDE_LOADS:
            words = tl.load(b_base + (k0 // 8) + offs_kw[None, :],
                            mask=n_mask[:, None], other=0)
            nib = (words[:, :, None] >> shift[None, None, :]) & 0xF
            nib = tl.reshape(nib, (BLOCK_N, BLOCK_K))
        elif VEC_LOADS:
            by = tl.load(b_base + (k0 // 2) + offs_kb[None, :],
                         mask=n_mask[:, None], other=0).to(tl.int32)
            nib = _TL_INTERLEAVE((by >> 4) & 0xF, by & 0xF)
        else:
            bytes_ = tl.load(b_base + (kk[None, :] // 2),
                             mask=n_mask[:, None], other=0).to(tl.int32)
            nib = tl.where((kk[None, :] % 2) == 0,
                           (bytes_ >> 4) & 0xF, bytes_ & 0xF)
        w = tl.load(lut_ptr + nib)
        am = tl.load(
            amax_ptr + eid * stride_ae + offs_n * stride_an + (k0 // BLOCK_K),
            mask=n_mask,
            other=0.0,
        )
        a = tl.load(a_base + kk).to(tl.float32)
        acc += tl.sum(w * a[None, :], axis=1) * am

    tl.store(ws_ptr + pid_k * (T * N) + g * N + offs_n, acc, mask=n_mask)


_LUT_CACHE: dict = {}
_SM_CACHE: dict = {}
_CC_CACHE: dict = {}


def _capability(device):
    """(major, minor) of a CUDA device, or None off CUDA (the CPU, the interpreter) and on ROCm, whose gfx capability is
    never read as an NVIDIA one."""
    key = str(device)
    if key not in _CC_CACHE:
        cuda = torch.cuda.is_available() and "cuda" in key and not torch.version.hip
        _CC_CACHE[key] = tuple(torch.cuda.get_device_capability(device)) if cuda else None
    return _CC_CACHE[key]


def _sm_count(device) -> int:
    key = str(device)
    if key not in _SM_CACHE:
        # CPU / interpreter mode (correctness testing, no GPU) can't query cuda;
        # the count only feeds split-K planning, so a nominal value is safe there.
        # On a real cuda device the true count is still used (no perf-path change).
        if torch.cuda.is_available() and "cuda" in key:
            _SM_CACHE[key] = torch.cuda.get_device_properties(device).multi_processor_count
        else:
            _SM_CACHE[key] = 64
    return _SM_CACHE[key]


# v4 dispatch constants (each carries its measured basis; see the prereg/results
# docs for the runs behind the numbers):
# - DECODE_MIN_FUSED_BYTES: below this per-call weight+absmax traffic the fused
#   launch loses OUTRIGHT to the dequant path (v3 blind: Switch-Base cells at
#   1.3-2.7 MB ran 0.24-0.35x speed and 4-7x energy on both devices, while
#   granite down at 3.5 MB kept a 1.13-1.97x win). Product integrations should
#   route below-floor calls to the dequant path via decode_dispatch().
# - SPLITK_MIN_BLOCKS: a split must own at least this many absmax blocks —
#   v3 blind showed the starvation-only trigger splitting 12-block cells hurt
#   (Switch gu paired 0.655 on the A5000) while >=32-block splits helped
#   (Scout down 1.46x, Hunyuan down 1.18x paired).
DECODE_MIN_FUSED_BYTES = 3_000_000
SPLITK_MIN_BLOCKS = 32


def _decode_plan(N: int, K: int, T: int, sm_count: int):
    """Decode launch plan: (BLOCK_N, num_warps, split_k).

    Config is the universal constant (64, 2) — a dense (N, K, T) sweep on an
    RTX A5000 put it at median regret 1.000 (bench/phase2/sweeps/; the RTX
    A2000 grid beside it is not speed evidence, the A2000 being a
    correctness-only testbed); the v3 confirmatory showed the v2-era A2000
    preference for 128/4 did not reproduce (config deltas on the 26-SM card
    are run-context noise), so the SM-conditional branch is reverted.

    Split-K engages only for truly starved grids (programs < 2*SM — census
    cells never split) AND only when each split owns >= SPLITK_MIN_BLOCKS
    absmax blocks (v3: splitting tiny-K cells hurt). fp32 partials are
    host-reduced; power-of-2, capped at 8."""
    # PREREG-m1-decode-config (K1) ablation override: dead unless
    # exported. Shape-keyed so an A/B arm can select PER-SHAPE winners
    # (gate_up and down want different configs) without code edits:
    #   GNF4_DECODE_PLAN="1536,2048=64,4,8;2048,768=128,2,4"
    # maps (N, K) -> (bn, warps, split_k); shapes not listed fall
    # through to the plan below. Unset => byte-identical behavior.
    plan_env = os.environ.get("GNF4_DECODE_PLAN")
    if plan_env:
        for entry in plan_env.split(";"):
            shape, _, cfg = entry.partition("=")
            n_s, _, k_s = shape.partition(",")
            if int(n_s) == N and int(k_s) == K:
                bn_s, w_s, sk_s = cfg.split(",")
                return int(bn_s), int(w_s), int(sk_s)
    # PREREG-m1-decode-config K1 winners, baked under the prereg's
    # PARTIAL consequence (H-K ratio 0.794 in the (2/3, 0.826] band,
    # H-E 13.46 ms <= 13.8 bar, token agreement 127/127, property
    # suite 48/48 under the winners) -- full disclosure in
    # RESULTS-m1-decode-config.md, receipts in receipts-m1-config/.
    # Guarded to sm_120-class parts at the collapsed M=1 census shapes;
    # everything else keeps the universal constant below.
    if sm_count >= 160:
        if (N, K, T) == (1536, 2048, 8):
            return 64, 2, 16
        if (N, K, T) == (2048, 768, 8):
            return 32, 2, 1
    bn, warps = 64, 2
    programs = T * -(-N // bn)
    split_k = 1
    if programs < 2 * sm_count:
        want = -(-(4 * sm_count) // programs)
        while split_k < want and split_k < 8:
            split_k *= 2
        kblocks = max(K // BLOCKSIZE, 1)
        while split_k > 1 and kblocks // split_k < SPLITK_MIN_BLOCKS:
            split_k //= 2
    return bn, warps, split_k


def decode_dispatch(N: int, K: int, T: int, sm_count: int):
    """Product-layer path choice for one decode call: ``("dequant",)`` when
    the call is below the fused floor (tiny cells belong to the dequant
    path — v3 measured them losing outright), else
    ``("fused", BLOCK_N, num_warps, split_k)``.

    The op itself (gemm_4bit_grouped) always runs fused — an op that
    silently ran a different algorithm would be a contract violation — so
    integrations consult this helper and call the dequant path themselves
    for below-floor cells. The benchmark's ``fused_routed`` backend does
    exactly that."""
    traffic = T * N * (K // 2 + K // 16)  # packed nibbles + fp32 absmax bytes
    if traffic < DECODE_MIN_FUSED_BYTES:
        return ("dequant",)
    return ("fused", *_decode_plan(N, K, T, sm_count))


def _lut(device):
    key = str(device)
    if key not in _LUT_CACHE:
        _LUT_CACHE[key] = torch.tensor(NF4_LUT, dtype=torch.float32, device=device)
    return _LUT_CACHE[key]


def _device_shared_limit(dev) -> int:
    """Per-device shared-memory (LDS) cap in bytes, cached; 0 if unqueryable.

    NVIDIA SMs expose 100-228 KB; CDNA3 (MI300X, gfx942) exposes 64 KB. The
    prefill M-tile config is tuned for the NVIDIA budget, so on a smaller-LDS
    device it must be trimmed to fit (see ``prefill_fit``). Returning 0
    (unqueryable — no CUDA/HIP device, interpreter mode, or a driver that
    doesn't expose the property) makes the fit-down a no-op, so the
    CPU/TRITON_INTERPRET path is never perturbed. One query per device,
    shared with the other kernels through ``_triton_shim``.
    """
    return device_shared_mem_limit(dev)


#: Headroom the fit-down keeps under the device limit for the compiler's own
#: scratch (barriers, reductions) that the tile estimate does not count.
PREFILL_SMEM_HEADROOM = 8192


def prefill_smem_bytes(block_m: int, block_n: int, block_k: int, stages: int,
                       variant: int) -> int:
    """Shared-memory estimate of the M-tile pipeline: per stage, the
    activation tile plus (variant 0) a dequantized-B tile or (variant 1 / 3)
    the packed-B tile. The tuned (bm=128, stages=3) config needs
    3*(128*64*2 + 128*64*2) = 98304 B for variant 0 — fine on NVIDIA
    (100-228 KB LDS), over CDNA3's 64 KB."""
    a = block_m * block_k * 2
    b = block_n * block_k * 2 if variant == 0 else block_n * (block_k // 2)
    return stages * (a + b)


def prefill_fit(block_m: int, block_n: int, block_k: int, stages: int,
                variant: int, smem_limit: int,
                headroom: int = PREFILL_SMEM_HEADROOM) -> tuple[int, int]:
    """Largest feasible ``(block_m, stages)`` for the M-tile kernel under a
    shared-memory limit; raises :class:`UnsupportedShapeError` when none is.

    Steps stages (down to 2) then block_m (down to 64) then stages (to 1)
    until ``prefill_smem_bytes`` fits under ``smem_limit - headroom``, in
    that order so the pipelining depth goes before the tile height. A
    no-op where the config already fits (every NVIDIA cell) or the limit
    is unqueryable (``smem_limit == 0``). Only correctness-preserving
    knobs move — tiling and pipelining, never numerics — and the smallest
    config that still overflows is refused BEFORE any launch, with the
    numbers, instead of surfacing a Triton ``OutOfResources`` (gnf4#324).
    Pure Python: the CPU unit test drives it with a mocked limit.
    """
    if not smem_limit:
        return block_m, stages
    budget = smem_limit - headroom
    while stages > 2 and prefill_smem_bytes(block_m, block_n, block_k, stages, variant) > budget:
        stages -= 1
    while block_m > 64 and prefill_smem_bytes(block_m, block_n, block_k, stages, variant) > budget:
        block_m //= 2
    while stages > 1 and prefill_smem_bytes(block_m, block_n, block_k, stages, variant) > budget:
        stages -= 1
    need = prefill_smem_bytes(block_m, block_n, block_k, stages, variant)
    if need > budget:
        raise UnsupportedShapeError(
            "nf4_grouped._gemm_nf4_grouped",
            {"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k,
             "num_stages": stages, "VARIANT": variant},
            need + headroom, smem_limit,
            hint="no smaller M-tile configuration fits; pass prefill_config= "
                 "to override the tile, or route this call to the dequant path")
    return block_m, stages


def _prefill_block_m(max_rows: int) -> int:
    """Group-size-keyed M-tile height (sweep basis in the wrapper comment)."""
    if max_rows <= 16:
        return 16
    if max_rows <= 32:
        return 32
    if max_rows <= 64:
        return 64
    return 128


#: Per-tile overhead of the M-tile path in row-equivalents for the ``cost`` rule below. 96 comes from a timing fit on an RTX
#: A2000 (sm_86) at Qwen3-30B-A3B's expert shapes over 42 routed batches. The A2000 is a correctness-only testbed, so that
#: fit is not speed evidence and D is not tuned on any target card: the rule's default rests on experts4bit-qlora TC1
#: amendment 14's RTX 5090 step read, taken at D = 96 (below). ``GNF4_PREFILL_TILE_D`` overrides it.
_TILE_D_DEFAULT = 96.0
#: M-tile heights the prefill path actually launched, after ``prefill_fit`` (ints only -- consumers cast). Lets a training
#: census say which rule served a step: under ``cost`` at training-sized batches the 128 count stops dominating.
PREFILL_BM_STATS = {16: 0, 32: 0, 64: 0, 128: 0}


def _prefill_tile_rule() -> str:
    """``cost`` (the default since experts4bit-qlora's TC1 amendment 14): the height that minimises
    ``tiles x (D + BLOCK_M)`` over the actual group sizes. ``max`` (``GNF4_PREFILL_TILE_RULE=max``, the previous default):
    the M-tile height keyed on the LARGEST group, :func:`_prefill_block_m`, which lets one hot expert put every group on
    128-row tiles. Measured on an RTX 5090 at Qwen3-30B-A3B's field recipe (``tc1-5090-43``): ``cost`` steps the fused
    training step at 0.924 (shipped) / 0.968 (matched) of ``max``, outputs identical."""
    v = os.environ.get("GNF4_PREFILL_TILE_RULE", "cost").strip().lower()
    if v not in ("max", "cost"):
        raise ValueError(f"GNF4_PREFILL_TILE_RULE={v!r}: expected max | cost")
    return v


#: Where ``GNF4_PREFILL_TILE_MAX=auto`` (the default) caps the forward at 64 rows: compute capability 12.0 with exactly this many SMs (the
#: RTX 5090), at Qwen3-30B-A3B's gate_up and down (N, K), for 12,288 to 65,536 routed rows (1,536 to 8,192 tokens at top-8). Lane TRS read
#: whole training steps at 2,048 and 4,096 tokens (0.921 to 0.971 of the time), lane FTH a stand-in for the layers at all four lengths.
#: In July 2026's sweeps a 128-row tile costs an RTX 5090 1.9 to 2.1 times a 64-row one, and a B200 or an H200 1.1 to 1.4 times: there a
#: cap would lose. So every other card, shape and size keeps 128 until a lane reads it.
_CAP64_SMS = 170
_CAP64_SHAPES: frozenset = frozenset({(1536, 2048), (2048, 768)})
_CAP64_ROWS = (12_288, 65_536)


def _is_rtx_5090(device) -> bool:
    """Compute capability 12.0 with an RTX 5090's SM count: the card several defaults were timed on. Never the CPU or the interpreter."""
    return _sm_count(device) == _CAP64_SMS and _capability(device) == (12, 0)


def _prefill_tile_auto(N: int, K: int, rows: int, device) -> int:
    """The tallest M-tile for one call when ``GNF4_PREFILL_TILE_MAX`` leaves it open: 64 where the lanes read it, else 128 (no cap)."""
    if (N, K) not in _CAP64_SHAPES or not _CAP64_ROWS[0] <= rows <= _CAP64_ROWS[1]:
        return 128
    return 64 if _is_rtx_5090(device) else 128


def _prefill_tile_max() -> int | None:
    """``GNF4_PREFILL_TILE_MAX``, the tallest M-tile the ``cost`` rule may take, or None for ``auto`` (also unset), which leaves it to
    :func:`_prefill_tile_auto`. ``128`` turns the cap off everywhere. A speed choice: no height changes a bit of the output."""
    v = os.environ.get("GNF4_PREFILL_TILE_MAX", "auto").strip()
    if v not in ("auto", "16", "32", "64", "128"):
        raise ValueError(f"GNF4_PREFILL_TILE_MAX={v!r}: expected auto | 16 | 32 | 64 | 128")
    return None if v == "auto" else int(v)


def _prefill_height(sizes, N: int, K: int, rows: int, device, counts=None) -> int:
    """The M-tile height one call takes for its group ``sizes`` (``counts``: as an array, if there is one) under ``GNF4_PREFILL_TILE_RULE``."""
    if _prefill_tile_rule() == "cost":
        return _prefill_block_m_cost(sizes, auto=_prefill_tile_auto(N, K, rows, device), counts=counts)
    return _prefill_block_m(max(sizes))


_BLOCK_M_FAST = _ValueMemo(4)


def _prefill_block_m_cost(sizes, d: float | None = None, auto: int = 128, counts=None) -> int:
    """The M-tile height in (16, 32, 64, 128) minimising ``sum(ceil(rows / BLOCK_M)) x (D + BLOCK_M)``: each tile pays a
    fixed decode of its expert's weight slice (``D`` rows' worth) plus its rows' MMA, padding included. Ties go to the
    taller tile. One pass over ``sizes`` (host ints), about 13 us for 128 groups. :func:`_prefill_tile_max` may cap it; ``auto`` is the
    cap where that leaves it open. ``counts``: ``sizes`` as an integer array, for the same sums without the pass."""
    if d is None:
        v = os.environ.get("GNF4_PREFILL_TILE_D")
        d = float(v) if v else _TILE_D_DEFAULT
    top = _prefill_tile_max() or auto
    if _PREBIND and type(sizes) is list:       # GNF4_TRITON_PREBIND: one grouping's gate_up and down calls share the answer
        hit = _BLOCK_M_FAST.get((sizes,), (d, top))
        return hit if hit is not None else _BLOCK_M_FAST.put((sizes,), (d, top), _block_m_cost(sizes, d, top, counts))
    return _block_m_cost(sizes, d, top, counts)


def _block_m_cost(sizes, d: float, top: int = 128, counts=None) -> int:
    t16 = t32 = t64 = t128 = 0
    if counts is not None:
        t16, t32, t64, t128 = (int(((counts + (h - 1)) // h).sum()) for h in (16, 32, 64, 128))
        sizes = ()
    for r in sizes:
        r = int(r)
        t16 += (r + 15) >> 4
        t32 += (r + 31) >> 5
        t64 += (r + 63) >> 6
        t128 += (r + 127) >> 7
    cands = ((16, t16), (32, t32), (64, t64), (128, t128))
    return min((c for c in cands if c[0] <= top), key=lambda c: (c[1] * (d + c[0]), -c[0]))[0]


# The expert-id dtypes the grouped NF4 kernels read as they are: every one loads its id and widens it to int64
# before any stride product (docs/KERNEL_CONTRACT.md, Boundaries), so an int64 CUDA tensor rides through
# gemm_4bit_grouped uncast -- a caller holding torch's int64 top-k indices skips a cast launch per call
# (experts4bit-qlora#1313, lane P127). Any other dtype is cast to int32, as before. Callers may read this tuple to
# decide whether to cast.
EXPERT_ID_DTYPES = (torch.int32, torch.int64)


def gemm_4bit_grouped(
    a_cat,
    B,
    absmax,
    sizes,
    expert_ids,
    block_m: int | None = None,
    decode_config: tuple | None = None,
    split_k: int | None = None,
    prefill_config: tuple | None = None,
    prefill_variant: int | None = None,
    prefill_groups: int = 1,
    bw_config: tuple | None = None,
    gather_div: int = 1,
    tiles: tuple | None = None,
):
    """Single-launch grouped NF4 GEMM. ``a_cat [T,K]`` bf16/fp16 in group-sorted
    order, ``B [E,N,K//2]`` uint8, ``absmax [E,N,K//64]`` fp32, ``sizes`` the
    per-group token counts (all > 0), ``expert_ids [G]`` int32/int64/list (a CUDA tensor in
    ``EXPERT_ID_DTYPES`` is used as it is). Returns
    ``[T, N]`` bf16 in the same group order. ``decode_config`` overrides the
    decode path's (BLOCK_N, num_warps); ``split_k`` overrides the decode
    split-K factor (None = plan, 1 = off); ``bw_config`` overrides the ``GNF4_GEMV_BW`` route's plan
    (BLOCK_N, KC, num_warps, split_k), and when that route engages ``decode_config`` and ``split_k`` are not
    used; ``prefill_config`` overrides the
    M-tile path's (BLOCK_N, num_warps, num_stages) — benchmark/ablation
    support only. ``prefill_variant``: None = auto (register-LUT mainloop
    when triton has ``tl.gather``, else the v5 loop), 0 = force v5 loop,
    1 = register-LUT tl.gather (the v6 default: fidelity-identical, kills
    the per-element L1 codebook gather), 3 = OPT-IN bf16 MMA (P-fid parity
    with the dequant baseline, not the fp32/TF32 edge — measured slower
    than variant 1 everywhere in the v6 matrix; see RESULTS-phase2-v1.1 and
    bench/phase2/v6_prefill_matrix.py). ``prefill_groups``: quant groups
    per K-step (2 = BLOCK_K 128: dead on sm_86 — SMEM blowout; kept for
    ablation only).

    Use it when the per-expert dequantise-then-matmul loop is the bottleneck: one launch for
    every active expert over the bitsandbytes ``gemm_4bit`` NF4 layout (``B [E, N, K//2]``
    uint8, ``absmax [E, N, K//64]`` fp32). Returns ``[T, N]`` bf16 in the group-sorted row
    order of ``a_cat``; assert it on first use against the per-group oracle
    ``a_g @ dequant_ref(B[e], absmax[e], N, K).t()`` (``a_g`` the group's rows of ``a_cat``,
    ``e`` its expert id). Refuses a
    CPU tensor with an error that names ``dequant_ref``. Needs a CUDA GPU (sm_80+) and Triton
    (Linux). See ``docs/solutions/nf4-grouped-gemm-without-bf16-materialization.md``.

    ``gather_div`` (default 1; the singleton decode only, every group one row): ``a_cat`` holds TOKEN rows and row
    ``r`` of the call reads token ``r // gather_div`` -- a top-k MoE's (token, slot) rows, token-major, without the
    caller's ``index_select`` expanding them. The bandwidth GEMV reads the token rows where they are; the other
    single-row routes make that expansion here, so every route's output is bitwise the expanded call's
    (experts4bit-qlora#1313, lane P127).

    ``tiles`` is a prebuilt device table ``(t_row0, t_rows, t_group)`` for ``sizes`` at the ``block_m`` given with it. It is not read
    where every group has one row, or where a card with little shared memory needs a lower tile: that table is built here.
    """
    if tiles is not None and block_m is None:
        raise ValueError("tiles= needs the block_m its table was built for")
    tiles_m = block_m
    E, N, _ = B.shape
    gd = int(gather_div)
    if gd < 1:
        raise ValueError(f"gather_div must be >= 1, got {gather_div}")
    if gd > 1 and max(sizes) != 1:
        raise ValueError("gather_div serves the singleton decode (every group one row) only")
    T, K = a_cat.shape
    T *= gd
    assert sum(sizes) == T, (sum(sizes), T)
    dev = a_cat.device
    # CUDA-only in real use; TRITON_INTERPRET=1 runs the kernel on CPU tensors
    # (the interpreter-contract suite), so exempt that path from the guard.
    if dev.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"gemm_4bit_grouped runs the fused Triton kernel and requires CUDA tensors "
            f"(got device '{dev.type}'). For a CPU-checkable decode of the same NF4 bytes, "
            f"use dequant_ref(packed, absmax, N, K) — the pure-torch reference the property "
            f"suite pins the kernel against."
        )
    # A CUDA tensor passes straight through; anything HOST — a list, or a CPU
    # tensor (Bugbot, PR #85: `torch.tensor([...])` with no device= used to work
    # via the per-element path and must keep working) — is converted ONCE here,
    # at the boundary, through a pinned transfer (to_device_i32). It used to be
    # a pageable `torch.tensor(list, device=dev)`, which syncs and is not
    # capturable; a CPU tensor handed to the launch below would not work at all.
    eids = (
        expert_ids
        if torch.is_tensor(expert_ids) and expert_ids.is_cuda
        else to_device_i32((expert_ids,), dev)[0]
    )
    if eids.dtype not in EXPERT_ID_DTYPES:
        eids = eids.to(torch.int32)
    out = torch.empty(T, N, dtype=torch.bfloat16, device=dev)
    if max(sizes) == 1:
        # decode: every group is one token; the reduction path skips the M-tile.
        # Launch plan (_decode_plan): SM-conditional constant + split-K for
        # starved grids. Each part carries its measured basis in the plan's
        # docstring; the ablation kwargs let a harness force either off.
        bn, warps, sk = _decode_plan(N, K, T, _sm_count(dev))
        if decode_config is not None:
            bn, warps = decode_config
        if split_k is not None:
            sk = split_k
        # K33 opt-in (GNF4_GEMV_BW): the bandwidth-targeted single-row GEMV, ahead of dot-pad when it engages;
        # off (the default) leaves every route below exactly as it was.
        if _bw_engages(N, K, dev):
            return _gemv_nf4_bw_launch(a_cat, B, absmax, eids, out, N, K, T, dev, bw_config, gather_div=gd)
        if gd > 1:
            # the other single-row routes read one row per program: make the (token, slot) rows the caller skipped
            a_cat = a_cat.repeat_interleave(gd, dim=0)
        # K4: under wide loads the kernels address B in uint32 WORDS, so
        # the wrapper hands them the int32 view and word strides (legal:
        # K/2 % 4 == 0 whenever K % 8 == 0, which BLOCKSIZE enforces)
        # PREREG-k6b opt-in: dot-pad at the re-gate winners' exact
        # census shapes on >= 160-SM parts; every other cell (and the
        # knob OFF) keeps the certified scalar path. eids must ride as
        # a device tensor here (it may be a host list on this path).
        if _dotpad() and (N, K) in _DOTPAD_CONFIGS \
                and _sm_count(dev) >= 160:
            dbn, dw, dst = _DOTPAD_CONFIGS[(N, K)]
            if decode_config is not None:
                dbn, dw = decode_config
            eids_t = (eids if torch.is_tensor(eids)
                      else torch.as_tensor(eids, dtype=torch.int32,
                                           device=dev))
            bw = B.view(torch.int32)
            # PREREG-k7: split-K grid under the same dot-pad math.
            # Engages on the explicit kwarg (harness sweeps) or the
            # GNF4_GEMV_SPLITK shape plan; fp32 partials host-reduced
            # by ws.sum(0) -- deterministic two-pass, no atomics (G2),
            # downcast once, the _gemv_nf4_grouped_splitk contract.
            sk7 = split_k if split_k is not None \
                else _splitk_plan_sk(N, K)
            if sk7 is not None and sk7 > 1:
                kblocks = -(-K // BLOCKSIZE)
                span = -(-kblocks // sk7)
                ws = torch.empty(sk7, T, N, dtype=torch.float32,
                                 device=dev)
                _DISPATCH_COUNTS["dotpad_splitk"] += 1
                _gemv_nf4_dotpad_splitk[
                        (T, triton.cdiv(N, dbn), sk7)](
                    a_cat, bw, absmax, ws, _lut(dev), eids_t, K, N, T,
                    span, bw.stride(0), bw.stride(1),
                    absmax.stride(0), absmax.stride(1), BLOCK_N=dbn,
                    BLOCK_K=BLOCKSIZE, num_warps=dw, num_stages=dst)
                out.copy_(ws.sum(dim=0))
                return out
            _DISPATCH_COUNTS["dotpad"] += 1
            _gemv_nf4_dotpad[(T, triton.cdiv(N, dbn))](
                a_cat, bw, absmax, out, _lut(dev), eids_t, K, N,
                bw.stride(0), bw.stride(1), absmax.stride(0),
                absmax.stride(1), BLOCK_N=dbn, BLOCK_K=BLOCKSIZE,
                num_warps=dw, num_stages=dst)
            return out
        wide = _wide_loads()
        b_pass = B.view(torch.int32) if wide else B
        vec = _vec_loads() and not wide
        if sk <= 1:
            grid = (T, triton.cdiv(N, bn))
            _DISPATCH_COUNTS["scalar"] += 1
            _gemv_nf4_grouped[grid](
                a_cat,
                b_pass,
                absmax,
                out,
                _lut(dev),
                eids,
                K,
                N,
                b_pass.stride(0),
                b_pass.stride(1),
                absmax.stride(0),
                absmax.stride(1),
                BLOCK_N=bn,
                BLOCK_K=BLOCKSIZE,
                VEC_LOADS=vec,
                WIDE_LOADS=wide,
                num_warps=warps,
                num_stages=3,
            )
            return out
        kblocks = -(-K // BLOCKSIZE)
        span = -(-kblocks // sk)
        ws = torch.empty(sk, T, N, dtype=torch.float32, device=dev)
        grid = (T, triton.cdiv(N, bn), sk)
        _DISPATCH_COUNTS["scalar_splitk"] += 1
        _gemv_nf4_grouped_splitk[grid](
            a_cat,
            b_pass,
            absmax,
            ws,
            _lut(dev),
            eids,
            K,
            N,
            T,
            span,
            b_pass.stride(0),
            b_pass.stride(1),
            absmax.stride(0),
            absmax.stride(1),
            BLOCK_N=bn,
            BLOCK_K=BLOCKSIZE,
            VEC_LOADS=vec,
            WIDE_LOADS=wide,
            num_warps=warps,
            num_stages=3,
        )
        out.copy_(ws.sum(dim=0))  # fp32 partial reduce, single bf16 downcast
        return out
    if block_m is None:
        block_m = _prefill_height(sizes, N, K, T, dev)
    if prefill_variant is None:
        prefill_variant = 1 if HAS_TL_GATHER else 0
    if prefill_config is not None:
        block_n, warps, stages = prefill_config
    elif prefill_variant == 1:
        # v6 register-LUT mainloop rule (bench/phase2/v6_prefill_matrix.py,
        # A5000): bn=128/w4/s3 with the group-size-keyed BLOCK_M is the
        # per-cell oracle on 6/8 census prefill cells, worst regret 1.034.
        # Under it the M-tile path runs 1.20-2.88x the dequant baseline on
        # every census cell except OLMoE gate_up (0.62x, the remaining
        # known loser; was 0.38x on the v5 loop).
        block_n = 128
        warps = 4
        stages = 3
    else:
        # v4 group-size-keyed rule for the v5 (VARIANT=0) loop
        # (bench/phase2/sweeps/v4_prefill_*.json): 128/128/w8/s3 for m >= 128
        # groups, 64-and-below groups want the narrower 64-row tile at w4/s2.
        # Rule regret vs per-cell oracle: worst 1.058, 13/16 cells at 1.00-1.02.
        block_n = 128
        warps = 8 if block_m >= 128 else 4
        stages = 3 if block_m >= 128 else 2
    if prefill_variant == 1 and not HAS_TL_GATHER:
        raise RuntimeError("prefill_variant=1 needs triton with tl.gather")
    if prefill_variant == 0 and not HAS_TL_GATHER and not _ALLOW_UNVERIFIED_V5:
        # The v5 loop is the automatic fallback on triton < 3.3, and it is
        # WRONG there. Measured on triton 3.2.0 against an fp32 ground truth
        # built from the pre-quantization weights: the NF4 baseline lands at
        # 1.7e-01 relative (ordinary 4-bit error) while this path lands at
        # 1.7e+00 — not a rounding difference, a different answer.
        #
        # It went unnoticed because CI runs on triton >= 3.3, where variant 1
        # is always selected, so nothing ever exercised this loop; and on older
        # triton the kernel failed to compile at all, so the wrong numbers were
        # masked by a crash. Refusing here keeps that property: a user on old
        # triton still cannot get silently wrong logits, but now they get a
        # sentence explaining why instead of an AttributeError from the JIT.
        raise RuntimeError(
            "grouped-nf4 prefill: this triton (%s) lacks tl.gather, and the v5 "
            "fallback loop is numerically WRONG here (measured 1.7e+00 relative "
            "vs fp32 truth, against 1.7e-01 for the NF4 reference). Upgrade to "
            "triton >= 3.3, or set GNF4_ALLOW_UNVERIFIED_V5=1 to run it anyway "
            "for debugging — do not use it to produce results."
            % getattr(triton, "__version__", "?"))
    block_k = BLOCKSIZE * prefill_groups
    if prefill_groups != 1:
        assert prefill_groups == 2 and K % block_k == 0, (prefill_groups, K)
    # --- fit the M-tile pipeline to the device's shared-memory (LDS) budget ---
    # ``prefill_fit`` trims stages, then block_m, then stages again until the
    # tile estimate fits (no-op on every NVIDIA cell; CDNA3's 64 KB is the
    # device it exists for) and refuses with UnsupportedShapeError, before
    # any launch, if even the smallest configuration overflows. An explicit
    # prefill_config= is the caller's choice and is launched as given.
    if prefill_config is None:
        block_m, stages = prefill_fit(block_m, block_n, block_k, stages,
                                      prefill_variant, _device_shared_limit(dev))
    PREFILL_BM_STATS[block_m] = PREFILL_BM_STATS.get(block_m, 0) + 1
    t_row0, t_rows, t_group = tiles if tiles is not None and block_m == tiles_m else build_group_tiles(sizes, block_m, dev)
    grid = (t_row0.numel(), triton.cdiv(N, block_n))
    _gemm_nf4_grouped_launch[grid](
        a_cat,
        B,
        absmax,
        out,
        _lut(dev),
        t_row0,
        t_rows,
        t_group,
        eids,
        K,
        N,
        B.stride(0),
        B.stride(1),
        absmax.stride(0),
        absmax.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUPS=prefill_groups,
        VARIANT=prefill_variant,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def dequant_ref(packed_row_major: torch.Tensor, absmax: torch.Tensor, N: int, K: int):
    """Pure-torch reference decode (same LUT + nibble order as the kernel) —
    the property suite asserts this matches bnb's dequantize_4bit EXACTLY,
    which pins both the codebook values and the high-nibble-first order.
    Runs on CPU (no CUDA/Triton), so it is the checkable oracle for the kernel.

    Example:
        >>> from nf4_pack_ref import quantize_pack_nf4
        >>> from nf4_grouped import dequant_ref
        >>> packed, absmax = quantize_pack_nf4(torch.randn(128, 256))
        >>> w = dequant_ref(packed, absmax, 128, 256)      # [128, 256] fp32
    Use it as the pure-torch oracle (any device, no Triton): it is what every NF4 kernel is
    asserted against and is bit-equal to bitsandbytes' ``dequantize_4bit`` on the same bytes.
    See ``docs/solutions/nf4-grouped-gemm-without-bf16-materialization.md``.
    """
    lut = _lut(packed_row_major.device)
    flat = packed_row_major.reshape(-1).to(torch.int32)
    hi = (flat >> 4) & 0xF
    lo = flat & 0xF
    codes = torch.stack([hi, lo], dim=1).reshape(-1)  # element 2j = high nibble
    vals = lut[codes]
    am = absmax.to(torch.float32).reshape(-1).repeat_interleave(BLOCKSIZE)
    return (vals * am).reshape(N, K)


# ---------------------------------------------------------------------------
# dgrad: the backward of `gemm_4bit_grouped`.
#
# `gemm_4bit_grouped` computes out = a @ dequant(B).T, contracting over K. Its
# backward needs grad_a = grad_out @ dequant(B), contracting over N — identical
# FLOPs, identical packed-byte traffic, different axis. Until this existed there
# was no backward kernel at all: `nf4_qlora.FusedGroupedNf4.backward` looped the
# active experts in Python, one `dequant_ref` + matmul each. At 256 experts over
# 40 layers that is ~10k decode+matmul pairs per step, and it measured 78-84% of
# an experts4bit-qlora training step.
#
# The transposed contraction costs nothing structurally. The weight tile is
# [BLOCK_N, BLOCK_K] here exactly as in the forward, from the same pointer
# arithmetic; what changes is that the mainloop walks N instead of K, `a` becomes
# grad_out (strided by N), the output tile is [BLOCK_M, BLOCK_K], and `tl.dot`
# needs no transpose. With BLOCK_K dividing 64 the whole output tile sits inside
# one quant group, so the absmax column index is a compile-time-constant scalar
# and the load is the forward's [BLOCK_N] read rather than a per-element gather.
# ---------------------------------------------------------------------------


@triton.jit
def _dgrad_nf4_grouped(
    g_ptr,
    b_ptr,
    amax_ptr,
    out_ptr,
    lut_ptr,
    t_row0_ptr,
    t_rows_ptr,
    t_group_ptr,
    expert_ids_ptr,
    K,
    N,
    stride_be,
    stride_bn,
    stride_ae,
    stride_an,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    # int64 row base, as in the forward: grad_out / grad_a row offsets wrap
    # once T * max(K, N) reaches 2^31 elements.
    row0 = tl.load(t_row0_ptr + pid_m).to(tl.int64)
    rows = tl.load(t_rows_ptr + pid_m)
    grp = tl.load(t_group_ptr + pid_m)
    eid = tl.load(expert_ids_ptr + grp)
    # int64 BEFORE any stride product: eid * stride_be overflows signed int32
    # the moment the packed stack passes 2^31 bytes — measured exactly at the
    # boundary (256 x 8 MiB passes, 257 faults; 128 x 16 MiB predicted, hit).
    eid = eid.to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < rows
    k_mask = offs_k < K

    lut_reg = tl.load(lut_ptr + tl.arange(0, 16))  # codebook in registers
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    g_base = g_ptr + (row0 + offs_m)[:, None] * N
    # BLOCK_K divides 64, so every element of this output tile shares one quant
    # group and the absmax column is a scalar — not a gather. The 64 is the
    # literal `BLOCKSIZE`, spelled out because a @triton.jit body cannot read a
    # module global that is not a tl.constexpr; the forward mainloop does the same.
    g0 = (pid_k * BLOCK_K) // 64

    for n0 in range(0, N, BLOCK_N):
        nn = n0 + offs_n
        n_mask = nn < N
        bytes_ = tl.load(
            b_ptr + eid * stride_be + nn[:, None] * stride_bn + (offs_k[None, :] // 2),
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.int32)
        # bnb packs element 2j into the HIGH nibble, 2j+1 into the LOW nibble
        nib = tl.where((offs_k[None, :] % 2) == 0, (bytes_ >> 4) & 0xF, bytes_ & 0xF)
        w = tl.reshape(
            tl.gather(lut_reg, tl.reshape(nib, [BLOCK_N * BLOCK_K]), 0),
            [BLOCK_N, BLOCK_K],
        )
        am = tl.load(amax_ptr + eid * stride_ae + nn * stride_an + g0, mask=n_mask, other=0.0)
        w = w * am[:, None]
        g = tl.load(
            g_base + nn[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.dot(g, w)  # [BM,BN] @ [BN,BK] — no transpose, unlike the forward

    out_ptrs = out_ptr + (row0 + offs_m)[:, None] * K + offs_k[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & k_mask[None, :])


# GNF4_TRITON_PREBIND (on unless =0): the dgrad launch without Triton's per-call argument binding (_triton_shim.prebind)
_dgrad_nf4_grouped_launch = prebind(_dgrad_nf4_grouped)

# Chosen by a (BLOCK_M, BLOCK_N, BLOCK_K, num_warps) timing sweep on an RTX A2000
# over the E=256 gate_up shape (N=1536, K=512, T_cat=4096). The A2000 is a
# correctness-only testbed, so this config is not tuned on any target card. Every
# config in the sweep produced bit-identical output, so this is a speed choice,
# not a fidelity one: a re-sweep on a rented card can change speed, never results.
_DGRAD_DEFAULT = (32, 64, 64, 2)  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps

#: What one M-tile of the input-gradient kernel costs, by BLOCK_M, for ``GNF4_DGRAD_TILE_RULE=cost``: the instructions its two warps
#: issue in the compiled code (sm_120, triton 3.4.0, Qwen3-30B-A3B's gate_up; ``down`` and sm_86 have the same ratio within 2 %). A
#: count, not a timing: ``bench/dgrad-tiles/tile_cost.py`` makes it and says why 128 rows and other warp counts are not here. Timed on an
#: RTX 5090, a 64-row tile costs 1.52 to 1.60 of a 32-row one, not 1.36 (lane DTH, whose bar at 4,096 tokens failed: the rule stays off).
_DGRAD_TILE_COST = {32: 36374, 64: 49646}
#: Input-gradient launches by the M-tile height they took.
DGRAD_BM_STATS = {32: 0, 64: 0}


def _dgrad_config(sizes):
    """The launch config for host ``sizes``. ``GNF4_DGRAD_TILE_RULE=fixed`` (the default): :data:`_DGRAD_DEFAULT`, tiles of 32 rows.
    ``cost``: 64 rows where those tiles cost less in total than tiles of 32 (:data:`_DGRAD_TILE_COST`), the rest unchanged."""
    rule = os.environ.get("GNF4_DGRAD_TILE_RULE", "fixed").strip().lower()
    if rule not in ("fixed", "cost"):
        raise ValueError(f"GNF4_DGRAD_TILE_RULE={rule!r}: expected fixed | cost")
    if rule == "fixed":
        return _DGRAD_DEFAULT
    memo = _PREBIND and type(sizes) is list    # as _prefill_block_m_cost: one grouping's two calls share the answer
    config = _BLOCK_M_FAST.get((sizes,), "dgrad") if memo else None
    if config is None:
        cost = {h: c * sum(-(-int(r) // h) for r in sizes) for h, c in _DGRAD_TILE_COST.items()}
        config = (min(cost, key=cost.get),) + _DGRAD_DEFAULT[1:]
        if memo:
            _BLOCK_M_FAST.put((sizes,), "dgrad", config)
    return config


def dgrad_eligible(grad_out, B, absmax, block_k: int = 64):
    """None if this problem can take the dgrad kernel, else the reason it cannot.

    Separate from the launch so callers can decide *before* committing — the
    training path falls back to its per-expert loop rather than failing.
    """
    if grad_out.dtype != torch.bfloat16:
        # The kernel's epilogue stores bf16. fp16 callers would get a silent
        # dtype change, so they keep the reference path.
        return f"grad_out dtype {grad_out.dtype} is not bfloat16"
    if BLOCKSIZE % block_k:
        return f"BLOCK_K {block_k} does not divide the quant blocksize {BLOCKSIZE}"
    K = B.shape[2] * 2
    if K % block_k:
        return f"K {K} not divisible by BLOCK_K {block_k}"
    if absmax.shape[2] * BLOCKSIZE != K:
        return f"absmax blocks {absmax.shape[2]} do not tile K {K} at blocksize {BLOCKSIZE}"
    if B.numel() == 0:
        return "packed storage is empty (evicted?)"
    return None


def dgrad_4bit_grouped(grad_out, B, absmax, sizes, expert_ids, config=None, tiles=None):
    """``grad_a[t, :] = grad_out[t, :] @ dequant_nf4(B[e(t)])`` in one launch.

    The backward companion to :func:`gemm_4bit_grouped`, taking the same
    group-sorted layout: ``grad_out [T, N]`` bf16, ``B [E, N, K//2]`` uint8,
    ``absmax [E, N, K//64]`` fp32, ``sizes`` the per-group row counts,
    ``expert_ids [G]``. Returns ``[T, K]`` bf16 in the same group order.

    Materializes nothing — the decode happens in registers inside the GEMM,
    exactly as the forward does, so this preserves the "packed bytes are the only
    residency" property that a whole-stack dequantize would spend.

    ``config`` overrides ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps)``; without it :func:`_dgrad_config` decides. Benchmark support —
    the output does not depend on it, except on sm_90 at 4 or more warps with 64 or more rows, where Triton multiplies another way.

    ``tiles`` is a prebuilt device table ``(t_row0, t_rows, t_group)`` for this ``BLOCK_M`` and takes the place of ``sizes``, which
    is then not read. Tiles of 0 rows write nothing.
    """
    E, N, half = B.shape
    K = half * 2
    T = grad_out.shape[0]
    assert tiles is not None or sum(sizes) == T, (sum(sizes), T)
    dev = grad_out.device
    if dev.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"dgrad_4bit_grouped runs the fused Triton kernel and requires CUDA tensors "
            f"(got device '{dev.type}'). The CPU-checkable equivalent is "
            f"grad_out @ dequant_ref(packed, absmax, N, K) per group."
        )
    block_m, block_n, block_k, warps = config or (_dgrad_config(sizes) if tiles is None else _DGRAD_DEFAULT)
    why = dgrad_eligible(grad_out, B, absmax, block_k)
    if why is not None:
        raise ValueError(
            f"dgrad_4bit_grouped cannot run this problem: {why}. Callers that can "
            "fall back should check dgrad_eligible() first rather than catching this."
        )
    DGRAD_BM_STATS[block_m] = DGRAD_BM_STATS.get(block_m, 0) + 1
    t_row0, t_rows, t_group = tiles if tiles is not None else build_group_tiles(sizes, block_m, dev)
    # Same boundary conversion as the forward's: a CUDA tensor passes through,
    # anything host (list or CPU tensor) converts once through a pinned
    # transfer. `ctx` hands this whatever the caller supplied, unchanged.
    eids = (
        expert_ids
        if torch.is_tensor(expert_ids) and expert_ids.is_cuda
        else to_device_i32((expert_ids,), dev)[0]
    ).to(torch.int32)
    out = torch.empty(T, K, dtype=torch.bfloat16, device=dev)
    _dgrad_nf4_grouped_launch[(t_row0.numel(), triton.cdiv(K, block_k))](
        grad_out.contiguous(),
        B,
        absmax,
        out,
        _lut(dev),
        t_row0,
        t_rows,
        t_group,
        eids,
        K,
        N,
        B.stride(0),
        B.stride(1),
        absmax.stride(0),
        absmax.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    return out
