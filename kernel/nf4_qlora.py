"""Differentiable grouped NF4 GEMM — the training half of the fused lane.

``gemm_4bit_grouped`` is forward-only, so training could never reach it: any
graph that needs ``dL/dx`` through the expert projection had to fall back to
dequantize-then-matmul. This wraps the same kernel in an ``autograd.Function``
whose backward re-decodes one expert at a time, so the dequantized weight is
never stored across the forward-to-backward window.

This mirrors ``_FusedGroupedMxfp4`` in ``mxfp4_qlora.py`` exactly — same
recompute-in-backward guarantee, same "packed bytes are the only residency"
property — for the NF4/bitsandbytes layout instead of native MXFP4.

The base weight is frozen, so backward needs only ``grad_out @ W`` (the input
gradient). There is no ``dW``: nothing here trains the quantized weight.

Composing with LoRA: the delta must be added to the **pre-activation**
projection, because ``act(Wx + BAx) != act(Wx) + d`` for any cheap ``d``. So
callers add ``B(Ax)`` to this function's output *before* the SwiGLU, not after.
See ``fused_grouped_lora`` below, which does exactly that.
"""
from __future__ import annotations

import functools
import itertools
import os
from dataclasses import dataclass

import torch

# Padded-bmm cutoff for `lora_delta_grouped`: fall back to the per-expert loop once
# padding would inflate the row count past this multiple of the real rows. 4x is a
# guard against pathological router skew, not a tuned optimum — at uniform-ish
# routing the ratio sits near 1 and never approaches it.
_PAD_WASTE_LIMIT = 4.0          # historical: the shipped `auto` rule until 0.32.1 (P46 read it as the defect); now an OPT-IN guard
_PAD_BYTES_LIMIT = 2 * 2 ** 30   # `auto` pads unless the padded block would exceed this many bytes (P46: structure, not flops)
# The adapter delta's path is a RECORDED choice (experts4bit-qlora P46, bench/p46/P46-PREREG.md / RESULTS-p46.md), never a
# silent branch. `NF4_QLORA_LORA_PATH` = auto | padded | loop | grouped_mm. The `auto` rule since 0.32.1: the padded bmm
# path unless the padded block `G * max(rows) * (K + N) * itemsize` would exceed `NF4_QLORA_PAD_BYTES_LIMIT` (default
# 2 GiB) -- what padding actually risks is MEMORY; the flops it wastes are r-rank matmuls that cost nothing next to the
# launches the loop pays (P46: at Qwen3-30B-A3B's field recipe the 4x waste guard sent >= 85 % of calls to the loop and the
# step took 24.5 s where the padded path took 4.2 s, same loss, same peak VRAM). `NF4_QLORA_PAD_WASTE_LIMIT`, when SET,
# re-arms the old flop-waste guard on top (loop above that ratio); unset means no waste guard. `grouped_mm` = two
# `torch._grouped_mm` calls over the jagged groups (no padding; CUDA, bf16, sm_90 in torch 2.8; refuses where torch has no
# kernel for the part). `LORA_PATH_STATS` counts calls per path (ints only -- consumers cast) and `LORA_PAD_WASTE` records
# the last / max padding-waste ratio seen, so a training census can say which path served a step and at what skew.
# `padded_bucketed` counts the calls `NF4_QLORA_PAD_BUCKETS=1` sent through the bucketed lean padded delta (instead of, not as
# well as, `padded`); each such call also writes `LORA_PAD_WASTE`'s `last_rows_single` (the one block's `G * widest`),
# `last_rows_bucketed` (the buckets' total padded rows) and `last_buckets`. Nothing else writes those three keys.
LORA_PATH_STATS = {"loop": 0, "padded": 0, "grouped_mm": 0, "padded_bucketed": 0}
#: Bucketed calls that took the compact node (the default; ``NF4_QLORA_COMPACT_BUCKETS=0`` off, :class:`_CompactBucketedDelta`), a subset of
#: ``LORA_PATH_STATS["padded_bucketed"]``.
COMPACT_BUCKETS_STATS = {"calls": 0}
# The paired runtime may budget the compact path more tightly only when the
# last output-gradient view dies before the input block is reconstructed.
COMPACT_BUCKETS_RELEASES_OUTPUT_GRAD = True
#: Calls whose compact node made its padded blocks with one write per slot, by ``NF4_QLORA_ONE_WRITE`` level (:func:`_one_write_level`);
#: "auto" counts those of them where the default chose the level and no setting did.
ONE_WRITE_STATS = {"1": 0, "2": 0, "auto": 0}
#: The level the default of ``NF4_QLORA_ONE_WRITE`` takes on an RTX 5090: ``"2"``, ``"1"``, or ``"0"`` for off.
_ONE_WRITE_AUTO = "2"
# Which backward served each frozen-GEMM dgrad: the single-launch kernel, the grouped_mm route, the dense route, or the
# per-expert decode loop -- with the loop's reason (`dgrad_eligible`'s, offload-staged storage, or dgrad_kernel=False). The loop is
# exact and slow; it used to be taken silently, so a run asking for the kernel could not tell it had not had it.
DGRAD_STATS = {"kernel": 0, "grouped_mm": 0, "dense": 0, "decoded": 0, "loop": 0, "loop_reasons": {}}
LORA_PAD_WASTE = {"last": 0.0, "max": 0.0, "last_bytes": 0, "last_bytes_alloc": 0,
                  "last_rows_single": 0, "last_rows_bucketed": 0, "last_buckets": 0}


def _lora_path() -> str:
    import os
    v = os.environ.get("NF4_QLORA_LORA_PATH", "auto").strip().lower()
    if v not in ("auto", "padded", "loop", "grouped_mm"):
        raise ValueError(f"NF4_QLORA_LORA_PATH={v!r}: expected auto | padded | loop | grouped_mm")
    return v


def _pad_waste_limit():
    """The OPT-IN flop-waste guard: a ratio when `NF4_QLORA_PAD_WASTE_LIMIT` is set, else None (no waste guard)."""
    import os
    v = os.environ.get("NF4_QLORA_PAD_WASTE_LIMIT")
    return float(v) if v else None


def _pad_bytes_limit() -> int:
    import os
    v = os.environ.get("NF4_QLORA_PAD_BYTES_LIMIT")
    return int(float(v)) if v else _PAD_BYTES_LIMIT


def _lean_delta_enabled() -> bool:
    """The padded delta's trimmed body is the default; ``NF4_QLORA_LEAN_DELTA=0``
    restores the previous body -- bit-identical output and gradients -- so the
    two can be timed against each other on one box (experts4bit-qlora#945)."""
    import os
    return os.environ.get("NF4_QLORA_LEAN_DELTA", "1").strip() != "0"


# Within one bucket of the bucketed padded delta the widest group has at most this many times the narrowest group's rows.
_PAD_BUCKET_RATIO = 2


#: ``NF4_QLORA_PAD_BUCKETS=auto``'s gate: a call buckets when it carries at least this many routed rows (the sum of its group
#: sizes, tokens x top-k). Placed from a census of every delta call in experts4bit-qlora's TC1 (amendment 49's re-ask): at the
#: field recipe (Qwen3-30B-A3B, seq 2048, micro-batch 2) the calls carried 3,968 routed rows at the median and 9,040 at most; on
#: packed 4,096-token rows every call carries 32,768 (4,096 x top-8), where buckets took 4.29 GB off the fp32 arm's peak and
#: stepped it 0.893 (TC1 amendment 48). ``NF4_QLORA_PAD_BUCKETS_MIN_ROWS`` overrides it.
_PAD_BUCKETS_AUTO_MIN_ROWS = 16384


def _pad_buckets_mode() -> str:
    """``"auto"`` (the DEFAULT, also when unset: bucketed where the call carries at least ``_pad_buckets_min_rows()`` routed rows),
    ``"1"`` (every call bucketed) or ``"0"`` (the single block everywhere), from ``NF4_QLORA_PAD_BUCKETS``. Any other value is the
    single block. ``auto`` became the default by experts4bit-qlora TC1 amendment 50's registered rule: at the field recipe its gate never
    fired (49,152 calls per arm, all single block; held-out and peak unchanged), and on packed 4,096-token rows buckets stepped the fp32
    arm 0.893 of the single block's time with 4.29 GB off its peak, the bf16 arm 0.933 (amendment 48)."""
    v = os.environ.get("NF4_QLORA_PAD_BUCKETS", "").strip().lower()
    if v == "":
        return "auto"
    return v if v in ("1", "auto") else "0"


def _pad_buckets_min_rows() -> int:
    v = os.environ.get("NF4_QLORA_PAD_BUCKETS_MIN_ROWS")
    return int(v) if v else _PAD_BUCKETS_AUTO_MIN_ROWS


def _pad_buckets_enabled(total=None) -> bool:
    """Whether this call pads by buckets (``_lora_delta_bucketed``: each bucket of similar-sized groups padded to its own widest
    group instead of every group to the hottest one). ``NF4_QLORA_PAD_BUCKETS=1``: always; ``auto`` (the default, also when unset):
    when ``total`` (the call's routed rows) is at least ``_pad_buckets_min_rows()``; ``0``: never -- the single block, op for op."""
    mode = _pad_buckets_mode()
    if mode == "1":
        return True
    return mode == "auto" and total is not None and total >= _pad_buckets_min_rows()


#: ``NF4_QLORA_BUCKET_ADMISSION``'s record. ``byte_refused`` counts every ``auto`` call whose single padded block is over
#: ``_pad_bytes_limit()``, with the flag on or off. With it on, ``admitted`` of them took the bucketed delta and ``too_big`` kept the
#: loop because the bucketed block is over the limit too; the rest kept the loop because the call is not one that buckets.
BUCKET_ADMISSION_STATS = {"byte_refused": 0, "admitted": 0, "too_big": 0}


def _bucket_admission_enabled() -> bool:
    """Off unless ``NF4_QLORA_BUCKET_ADMISSION=1``: where the single padded block is over the byte limit, size the BUCKETED block
    before giving the call to the per-expert loop.

    The ``auto`` rule sizes ``G * max(rows)`` rows, but a call past the bucket gate never allocates that block: it allocates
    ``sum(G_b * W_b)`` rows, at most twice the real ones. So a call with one hot expert is refused for a block it would not have
    built. Opt-in: on an RTX 5090 it made skewed steps 7 to 10 % faster with no higher peak, and failed its gradient bar
    (``bench/bucket-admission/RESULTS-bka.md``). With fp32 adapters its gradients were farther from the exact ones than the loop's
    (``RESULTS-exact.md`` there)."""
    return os.environ.get("NF4_QLORA_BUCKET_ADMISSION", "0").strip() == "1"


def _admit_buckets(rows, total, width, itemsize):
    """The bucket plan for a call the byte limit refused as a single block, or ``None`` when the call keeps the loop: the flag is
    off, the call is not one that buckets, or the bucketed block is over the limit as well. ``width`` is ``K + N``. ``itemsize`` is
    the ALLOCATED one (the adapters' when it is wider), so fp32 adapters are sized at what they take."""
    BUCKET_ADMISSION_STATS["byte_refused"] += 1
    if not (_bucket_admission_enabled() and _pad_buckets_enabled(total) and _lean_delta_enabled()):
        return None
    plan = _pad_buckets(rows)
    nbytes = sum(_bucket_groups(b) * b[1] for b in plan[1]) * width * itemsize
    LORA_PAD_WASTE["last_bytes_bucketed"] = nbytes
    if nbytes > _pad_bytes_limit():
        BUCKET_ADMISSION_STATS["too_big"] += 1
        return None
    BUCKET_ADMISSION_STATS["admitted"] += 1
    return plan


def _pad_ladder_enabled() -> bool:
    """Off unless ``NF4_QLORA_PAD_BUCKETS_LADDER=1``: round every bucket's width AND group count up to ``_ladder_up``'s rungs, so
    the bucketed delta's batched products repeat their shapes from call to call. Opt-in: its first training A/B (experts4bit-qlora
    TC1 amendment 54, torch 2.8, fp32 adapters, on a host where the step was not host-bound) read 1.010 of the default buckets' time,
    with ``aten::bmm``'s CPU self time per call cut about tenfold; where the host is the bottleneck it is unread.

    Why: the router makes nearly every call's bucket shapes new, and a cuBLAS fp32 batched product costs host time per NEW shape
    (experts4bit-qlora TC1 amendment 24 on an RTX 5090: 119 us on a shape the process had not used against 38 us on a repeated one,
    the same under torch 2.8 and 2.12). Profiled in training (amendment 53), the bucketed fp32 arm's ``aten::bmm`` read about 268 us
    of CPU self time per call under torch 2.8 against 86 us under torch 2.12, while 59.7 % of torch 2.8's added step was not device time.
    Self time also counts waits on a full launch queue, so 268 us is an upper bound on its host work. A batched product's shape is
    ``(G_b, W_b)`` per projection, so both have to land on a fixed set for a shape to come back."""
    return os.environ.get("NF4_QLORA_PAD_BUCKETS_LADDER", "0").strip() == "1"


def _single_ladder_enabled(adapter_dtype=None) -> bool:
    """``auto`` by default (unset): with fp32 adapters, put the SINGLE padded block's group count and width on ``_ladder_up``'s
    rungs (``1``: always; ``0``: never),
    as ``NF4_QLORA_PAD_BUCKETS_LADDER=1`` does for each bucket. The single block is what every call below the bucket gate takes
    (``NF4_QLORA_PAD_BUCKETS=auto``), so this is the ladder for short rows: at TC1's field recipe (experts4bit-qlora TC1
    amendment 69, Qwen3-30B-A3B, one RTX 5090, torch 2.12) the padded delta's ``aten::bmm`` made about 3,076 calls a step at
    about 172 us of CPU self time each, above its 120 us of device time, on a step whose GPU was busy for 0.49 of its time.

    The ``G' - G`` padded groups take zero adapters (``F.pad``, whose backward drops their slots) and zero rows, and ``flat``
    never reads them, so every real row gets the same arithmetic; the ``bmm``s run at other shapes, so the values are equal to
    rounding, not promised bit for bit. The padded block holds at most ``1.25 * 1.25`` times the single block's rows. It applies
    to the lean single block only: not under ``NF4_QLORA_LEAN_DELTA=0`` or ``NF4_QLORA_COMPACT_DELTA=1`` (whose bodies it does
    not touch), and not to bucketed calls (``NF4_QLORA_PAD_BUCKETS_LADDER`` governs those). ``SINGLE_LADDER_STATS`` counts it.

    ``auto`` engages only when the adapters (and so the padded block and its ``bmm``s) are fp32. The per-new-shape host cost is
    cuBLAS's fp32 batched product's. At TC1's field recipe on a host-bound RTX 5090 box (experts4bit-qlora TC1 amendment 70), the
    fp32-adapter arm's ``aten::bmm`` took about 305 us of CPU self time per call and the ladder cut it to about 24 us. That arm
    stepped 0.797 of its time. The bf16-adapter arm's took about 28 us with or without the ladder, and that arm stepped 1.015, paying
    the padding's 3 % of device time for nothing. ``auto`` is the default since experts4bit-qlora TC1 amendment 72: on a
    GPU-bound box (tc1-5090-141) the fp32-adapter arm stepped 1.031 of its time, within the registered 1.05, and the bf16 arm
    1.002. Any value other than ``1``, ``auto`` and unset is off."""
    v = os.environ.get("NF4_QLORA_SINGLE_LADDER", "auto").strip().lower() or "auto"
    if v == "auto":
        return adapter_dtype == torch.float32
    return v == "1"


#: ``NF4_QLORA_SINGLE_LADDER=1``'s calls (``calls``) and the padded rows it ran against the single block's (``rows_laddered``,
#: ``rows_single``), for a receipt.
SINGLE_LADDER_STATS = {"calls": 0, "rows_laddered": 0, "rows_single": 0}


def _ladder_up(n: int) -> int:
    """The smallest rung >= ``n``: every integer up to 4, then four rungs per octave (``{4, 5, 6, 7} * 2**k``), so a rung is at
    most 25 % above ``n`` (``n <= _ladder_up(n) < 1.25 * n`` for ``n > 4``): ``n`` from 1 to 65,535 lands on 60 rungs."""
    n = int(n)
    if n <= 4:
        return max(n, 0)
    step = 1 << (n.bit_length() - 3)                   # 2**(floor(log2 n) - 2): a quarter of n's octave
    return -(-n // step) * step


def _bucket_groups(b) -> int:
    """A bucket's batch count: ``G_b``, or its laddered ``G_b'`` when the plan carries one (``(G_b, W_b, G_b')``)."""
    return b[2] if len(b) > 2 else b[0]


def _pad_buckets(rows):
    """The bucket plan for the non-empty groups' row counts ``rows`` (host ints, in the caller's group order).

    Sort the groups by rows (stable: equal counts keep the caller's order) and cut greedily from the narrowest: a
    bucket takes every next group whose rows are at most ``_PAD_BUCKET_RATIO`` times its first group's, so in every
    bucket ``W_b <= 2 * min_b`` and the bucketed block never holds more than twice the real rows (the single block holds
    ``G * max(rows)``, unbounded in the skew). Greedy from the narrowest is the fewest buckets under that rule.

    Returns ``(order, buckets, pstart)``: ``order`` the group positions in bucket order (the sort), ``buckets`` one
    ``(G_b, W_b)`` per consecutive run of ``order``, and ``pstart[j]`` the first padded row of group ``j`` (caller's order)
    in the concatenated blocks, whose total is ``sum(G_b * W_b)``. Pure host arithmetic: no device read.

    With ``NF4_QLORA_PAD_BUCKETS_LADDER=1`` each ``W_b`` is rounded up to ``_ladder_up``'s rung and each bucket carries a third
    entry, its batch count rounded the same way: ``(G_b, W_b, G_b')``. The ``G_b' - G_b`` padded groups follow the real ones in the
    bucket's block, hold no row and take zero adapters, so every real row's arithmetic is unchanged; the total is
    ``sum(G_b' * W_b)``, at most ``2 * 1.25 * 1.25`` times the real rows."""
    order = sorted(range(len(rows)), key=rows.__getitem__)
    buckets, pstart = [], [0] * len(rows)
    ladder = _pad_ladder_enabled()
    base = i = 0
    while i < len(order):
        lo, j = rows[order[i]], i
        while j < len(order) and rows[order[j]] <= _PAD_BUCKET_RATIO * lo:
            j += 1
        w = rows[order[j - 1]]
        if ladder:                                     # NF4_QLORA_PAD_BUCKETS_LADDER=1: the width and the batch count on rungs
            w = _ladder_up(w)
        for slot, g in enumerate(order[i:j]):
            pstart[g] = base + slot * w
        gp = _ladder_up(j - i) if ladder else j - i    # the padded groups (gp - (j - i) of them) sit after the real ones, all zero
        buckets.append((j - i, w, gp) if ladder else (j - i, w))
        base += gp * w
        i = j
    return order, buckets, pstart


def _refuse_second_gradient(grad_out):
    """The compiled kernels write the input gradient outside autograd. Under ``create_graph=True`` a second gradient through it would be
    missing: silently, wherever another part (an adapter's delta) still carries a graph (#640). Only a ``grad_out`` that carries a graph
    itself is refused; for any other the input gradient is a constant, and nothing is missing."""
    if torch.is_grad_enabled() and grad_out.requires_grad:
        raise RuntimeError(
            "create_graph=True is not supported by the compiled backward of the frozen NF4 projection: second gradients would miss this part. "
            "Pass dgrad_kernel=False for the per-expert loop, which supports it.")


class FusedGroupedNf4(torch.autograd.Function):
    """Grouped NF4 forward through the fused kernel; recompute-decode backward.

    ``a_cat`` is group-sorted ``[T_cat, K]``. ``packed`` is ``[E, N, K//2]``
    uint8 and ``absmax`` is ``[E, N, K//64]`` float — kernel-shaped views, both
    non-differentiable constants (stashed on ctx, not ``save_for_backward``:
    they are frozen storage, and saving them would imply a gradient).

    Backward: ``grad_a[rows_g] = grad_out[rows_g] @ decode(e_g)`` per group,
    one decoded expert live at a time.
    """

    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn=None,
                dgrad_kernel=True):
        from nf4_grouped import gemm_4bit_grouped, grouping_tables

        ctx.dgrad_kernel = dgrad_kernel
        t = None
        # GNF4_TRAIN_GEMM (nf4_route.py): `auto`, the default, takes the grouped_mm route -- dequantize + torch._grouped_mm,
        # forward and dgrad alike -- on compute capability 9.0; elsewhere the dense route (one expert at a time) for a call with
        # at most DENSE_AUTO_MAX_GROUPS present groups, the fused kernel above that; `fused` / `grouped_mm` / `dense` force one, and
        # `decoded` (opt-in only: auto never takes it) is dequant_groups + one grouped bf16 GEMM launch per chunk of groups.
        # The choice is made here, per call, and remembered, so a backward never mixes routes.
        from nf4_route import route_by_rows, train_gemm_route
        ctx.route = train_gemm_route(a_cat.device, len(sizes))   # validates the value; raises on an unknown one
        ctx.route = route_by_rows(ctx.route, len(sizes), a_cat.shape[0])      # GNF4_DECODED_FROM_ROWS, off by default
        if ctx.route == "grouped_mm":
            from nf4_route import grouped_mm_forward
            out = grouped_mm_forward(a_cat, packed, absmax, sizes, expert_ids)
        elif ctx.route == "dense":
            from nf4_route import dense_forward
            out = dense_forward(a_cat, packed, absmax, sizes, expert_ids)
        elif ctx.route == "decoded":
            from nf4_route import decoded_forward, decoded_tables
            t = decoded_tables(sizes, expert_ids, a_cat.shape[0], a_cat.device)      # GNF4_ONE_UPLOAD, as below
            out = decoded_forward(a_cat, packed, absmax, sizes if t is None else t, expert_ids)
        else:
            # GNF4_ONE_UPLOAD: the sizes with this grouping's tables from one upload, kept for the backward; None otherwise
            t = grouping_tables(sizes, expert_ids, packed.shape[1], packed.shape[2] * 2, a_cat.shape[0], a_cat.device)
            out = (gemm_4bit_grouped(a_cat, packed, absmax, sizes, expert_ids) if t is None else
                   gemm_4bit_grouped(a_cat, packed, absmax, sizes, t.ids, block_m=t.block_m, tiles=t.forward))
        # DO NOT stash the weight tensors themselves when a weights_fn is
        # supplied. e4b's expert offload keeps a SINGLE layer GPU-resident:
        # staging a layer evicts the previous one by reassigning ``.data``.
        # A tensor object held on ctx keeps that evicted storage alive by
        # refcount, so all 48 layers accumulate on device. Measured on a 24 GB
        # RTX 4090 / Qwen3-30B-A3B: the reference arm peaks at 9.13 GB while
        # holding tensors here OOMed at 22.41 GB asking for another 96 MiB.
        #
        # Holding a CALLABLE instead lets backward re-read whatever is staged
        # at the time it runs -- which under gradient checkpointing is exactly
        # this layer, because the recompute forward re-stages it first. Same
        # approach as ``_FrozenLinearRecomputeBackward``'s ``dequant_fn`` in
        # the MXFP4 lane.
        ctx.weights_fn = weights_fn
        if weights_fn is None:
            ctx.packed, ctx.absmax = packed, absmax
        else:
            ctx.packed = ctx.absmax = None
            ctx.wshape = (packed.shape[0], packed.shape[1], packed.shape[2])
        # Kept AS GIVEN. This used to be `[int(e) for e in expert_ids]`, which on
        # a device tensor is one device-to-host sync PER GROUP -- eight of them
        # on an 8-group cell, measured -- and a sync is illegal inside a CUDA
        # graph capture. It was one of the five hazards that made the fused
        # training path uncapturable while the dequant-on-forward baseline
        # captured cleanly (bisected in bench/phase1/probe_capture_bisect.py).
        #
        # `sizes` stays a host sequence by contract: the kernel launch grid is
        # derived from it, so it has to be host-readable anyway. `expert_ids`
        # does not, and is passed through to the backward's dgrad kernel
        # untouched. The per-expert fallback loop in backward is the only reader
        # that needs host ints, and it materialises them ONCE, on its own branch,
        # rather than making every step pay for a path it usually does not take.
        ctx.sizes = sizes if t is None else t
        ctx.expert_ids = expert_ids
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from nf4_grouped import dequant_ref, dgrad_4bit_grouped, dgrad_eligible, grouping_found, ONE_UPLOAD_STATS
        from nf4_route import route_by_rows

        grad_a = None
        if ctx.needs_input_grad[0]:
            packed, absmax = ((ctx.packed, ctx.absmax) if ctx.weights_fn is None
                              else ctx.weights_fn())
            _E, N, half = packed.shape
            K = half * 2
            grad_out = grad_out.contiguous()

            # Single-launch dgrad. ON by default since 2026-08-12.
            #
            # It was off on the argument that the loop below decodes with
            # `dequant_ref` -- the same oracle the reference path uses -- so its
            # gradient is EXACT, while the kernel accumulates in fp32 over a
            # different order and lands at ~2.9e-3 relative. Inside the bf16
            # budget, but not zero, so exactness was treated as something a
            # training run should not silently inherit.
            #
            # What that left out is the price. experts4bit-qlora's dgrad gate
            # (bench/dgrad-gate/, Qwen3-30B-A3B at 48 layers on a rented RTX
            # A6000, the published 0.7.0 wheel) read the fused training step at
            # 2.52x the reference loop with this kernel and 1.72x without it.
            # The loop materializes a decoded
            # expert per group, which is precisely the round trip the fused
            # forward exists to avoid, so the shipped default was paying the
            # forward's whole thesis back in the backward.
            #
            # 2.9e-3 sits an order of magnitude inside the bf16 mantissa budget
            # (eps ~3.9e-3, and a K-term dot accumulates ~sqrt(K) of it), so
            # this gradient is not distinguishable from the loop's at the dtype
            # training actually runs in.
            #
            # `dgrad_kernel=False` restores the exact loop, and is the right
            # choice for gradient-equivalence work: bit-exact A/B against a
            # reference trainer, or convergence forensics. The guards below are
            # unchanged -- an ineligible shape or offload-staged storage still
            # falls back to the loop -- so exactness is never merely a flag away
            # from being silently wrong.
            why = dgrad_eligible(grad_out, packed, absmax) if ctx.dgrad_kernel else "dgrad_kernel=False"
            if why is None:
                # The forward's route. Asked by rows once more for a caller that sets the route itself (experts4bit-qlora's down_skip does,
                # by train_gemm_route alone): the rule reads the sizes only, so the answer is the one the forward would have had.
                route = route_by_rows(getattr(ctx, "route", "fused"), len(ctx.sizes), grad_out.shape[0])
                if packed.device == grad_out.device and route == "grouped_mm":
                    from nf4_route import grouped_mm_dgrad
                    DGRAD_STATS["grouped_mm"] += 1
                    return ((grouped_mm_dgrad(grad_out, packed, absmax, ctx.sizes, ctx.expert_ids),) + (None,) * 6)
                if packed.device == grad_out.device and route == "dense":
                    from nf4_route import dense_dgrad
                    DGRAD_STATS["dense"] += 1
                    return ((dense_dgrad(grad_out, packed, absmax, ctx.sizes, ctx.expert_ids),) + (None,) * 6)
                if packed.device == grad_out.device:                       # the routes `decoded` and `fused`
                    _refuse_second_gradient(grad_out)
                if packed.device == grad_out.device and route == "decoded":
                    from nf4_route import decoded_dgrad
                    DGRAD_STATS["decoded"] += 1
                    return ((decoded_dgrad(grad_out, packed, absmax, ctx.sizes, ctx.expert_ids),) + (None,) * 6)
                if packed.device == grad_out.device:
                    DGRAD_STATS["kernel"] += 1
                    t = grouping_found(ctx.sizes, ctx.expert_ids, grad_out.device)      # None with GNF4_ONE_UPLOAD off
                    if t is not None:
                        ONE_UPLOAD_STATS["backward"] += 1
                        return (dgrad_4bit_grouped(grad_out, packed, absmax, ctx.sizes, t.ids, t.config, t.backward),) + (None,) * 6
                    return ((dgrad_4bit_grouped(grad_out, packed, absmax,
                                                ctx.sizes, ctx.expert_ids),)
                            + (None,) * 6)
                # Offload-staged on another device: the kernel would need the
                # whole stack resident, which is the thing offload exists to
                # avoid. Per-expert staging below stays correct there.
                why = "storage on another device (offload-staged)"
            DGRAD_STATS["loop"] += 1
            DGRAD_STATS["loop_reasons"][str(why)] = DGRAD_STATS["loop_reasons"].get(str(why), 0) + 1

            grad_a = torch.empty(grad_out.shape[0], K, dtype=grad_out.dtype,
                                 device=grad_out.device)
            # The fallback loop is the ONLY reader here that needs host ints, so
            # the device->host trip happens here and once (`.tolist()`), not per
            # element in every forward. This branch cannot be captured anyway --
            # it enqueues per-expert work from python, which is the cost the
            # fused forward exists to remove.
            sizes_h = (ctx.sizes if isinstance(ctx.sizes, (list, tuple))
                       else ctx.sizes.tolist())
            eids_h = (ctx.expert_ids if isinstance(ctx.expert_ids, (list, tuple))
                      else ctx.expert_ids.tolist())
            row = 0
            for g, e in enumerate(eids_h):
                n = int(sizes_h[g])
                if n == 0:
                    continue
                # recomputed, one expert live at a time -- never stored.
                # Stage this expert's packed bytes only (a few MB), not the
                # whole stack, then let them fall out of scope.
                pe = packed[e]
                ae = absmax[e]
                if pe.device != grad_out.device:
                    pe = pe.to(grad_out.device, non_blocking=True)
                    ae = ae.to(grad_out.device, non_blocking=True)
                w = dequant_ref(pe, ae, N, K).to(grad_out.dtype)
                grad_a[row:row + n] = grad_out[row:row + n] @ w
                del pe, ae, w
                row += n
        return grad_a, None, None, None, None, None, None


def gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids,
                            weights_fn=None, dgrad_kernel=True):
    """Differentiable ``gemm_4bit_grouped``. Same arguments, same output; the
    only difference is that ``a_cat`` may require grad.

    ``weights_fn``: optional zero-arg callable returning ``(packed, absmax)``
    at BACKWARD time. Pass it whenever the storage is offload-staged, so this
    function holds no reference that would defeat eviction. Omit it when the
    weights are permanently resident."""
    return FusedGroupedNf4.apply(a_cat, packed, absmax, sizes, expert_ids,
                                 weights_fn, dgrad_kernel)


class _GatherRows(torch.autograd.Function):
    """``src.index_select(0, idx)`` for UNIQUE ``idx``, whose backward is a plain
    scatter. Autograd's own backward for ``index_select`` is ``index_add_``, which
    must assume repeats and so adds atomically, where unique rows need only a
    plain scatter. With every row written at most once a copy is the same bytes:
    ``0 + g == g``."""

    @staticmethod
    def forward(ctx, src, idx):
        ctx.save_for_backward(idx)
        ctx.rows = src.shape[0]
        return src.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        gs = g.new_zeros((ctx.rows,) + tuple(g.shape[1:]))
        gs.index_copy_(0, idx, g)
        return gs, None


def _scaled(d, scaling):
    """``scaling * d``, skipped when ``scaling`` is exactly 1: ``1.0 * x == x`` for
    every float, so the skip is bit-exact, and at alpha == r (the field recipe)
    the multiply was a full elementwise pass -- forward, recompute and backward --
    over every LoRA delta for nothing. A tensor ``scaling`` is always applied
    (comparing it would read the device)."""
    if isinstance(scaling, (int, float)) and scaling == 1:
        return d
    return scaling * d


def lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
    """Per-expert low-rank delta over a group-sorted activation block.

    ``a_cat`` is ``[T_cat, K]`` grouped by expert; ``lora_A`` is ``[E, r, K]``
    and ``lora_B`` is ``[E, N, r]``. Returns ``[T_cat, N]`` where each group's
    rows got ``scaling * (B_e @ (A_e @ x))``.

    ``scaling`` is LoRA's ``alpha / r`` and is NOT optional in practice: the
    reference adapter applies it (``ExpertsLoRA.scaling``), so omitting it makes
    every update the wrong size. Shipping it defaulted to 1.0 while the caller
    used alpha=16/r=8 made the fused delta exactly HALF the reference's, which
    trained visibly slower -- caught by the 48-layer parity gate at a median
    loss delta of 0.367 against a 0.05 band, after 16-layer parity had passed.

    Kept separate from the kernel call so the caller controls *where* the delta
    lands — for gate_up it must be added before the activation.

    Batched by default. This ran as a Python loop over experts, which put ``2E``
    matmul nodes per projection per layer on the autograd graph and paid for them
    again in backward. Padding the groups and running two ``bmm``s instead
    takes those nodes off the graph for +36% peak memory (RTX A2000, E=256,
    512 tokens, top_k 8, hidden 512), with gradients agreeing to 1.6e-3 —
    inside the bf16 noise floor of ~6.5e-3. Batching the *backward's* decode
    loop instead cost 4.4x peak memory, because that one has to materialize
    the weight stack and this one does not. (The step times read beside these
    were on the A2000, a correctness-only testbed, and are not quoted.)

    Padding is the one hazard. Group sizes come from the router, so a hot expert
    makes ``max(sizes)`` large and the padded block ``G * max(sizes)`` rows wide
    regardless of how few rows are real. Until 0.32.1 the rule sent any call past
    a 4x flop-waste ratio to the loop; experts4bit-qlora's P46 (RESULTS-p46.md)
    measured that guard choosing the loop for >= 85 % of calls at the field recipe
    and costing 20 s of a 24.5 s step -- the loop is launch-bound and the wasted
    flops are rank-r matmuls. The `auto` rule is now structural: pad unless the
    padded block would exceed ``_PAD_BYTES_LIMIT`` bytes (``NF4_QLORA_PAD_BYTES_LIMIT``),
    where the loop is what fits. ``NF4_QLORA_PAD_WASTE_LIMIT``, when set, re-arms the
    flop-waste guard on top. Either way the route changes, never the result.

    ``NF4_QLORA_PAD_BUCKETS=1`` (``0`` is the single block, op for op; the default
    is ``auto``, below) pads the lean path by buckets instead: the groups sorted by rows and cut
    greedily so that no bucket's widest group has more than twice its narrowest's
    rows, each bucket padded to its own widest (``_pad_buckets``,
    ``_lora_delta_bucketed``). The padded rows drop from ``G * max(rows)`` to at
    most twice the real rows: at 4,096 tokens, top-8 of 128 experts with a
    Zipf(1) router (the test's seeded case), from 13.5x the real rows to 1.35x,
    in six buckets. Values equal the single block's to rounding (the ``bmm``
    shapes differ). It applies where the single block would pad (the `auto` rule
    still sizes the single block), not to ``NF4_QLORA_LEAN_DELTA=0``'s body; with
    ``NF4_QLORA_COMPACT_DELTA=1`` also set, buckets win.
    ``LORA_PATH_STATS["padded_bucketed"]`` counts it. ``NF4_QLORA_PAD_BUCKETS=auto``
    buckets only a call carrying at least ``_PAD_BUCKETS_AUTO_MIN_ROWS`` (16,384)
    routed rows (``NF4_QLORA_PAD_BUCKETS_MIN_ROWS`` overrides it) and gives every
    smaller call the single block, op for op.

    ``NF4_QLORA_BUCKET_ADMISSION=1`` (off by default) sizes the bucketed block, in the dtype it is allocated in, for a call
    the byte limit refused as a single block, and buckets it when that fits (``_bucket_admission_enabled``). It never
    overrides a forced path or ``NF4_QLORA_PAD_WASTE_LIMIT``. ``BUCKET_ADMISSION_STATS`` counts it.
    """
    # `sizes` is a host sequence by contract (the kernel launch grid comes off
    # it), so which groups are non-empty is a host-side fact and needs no device
    # read. `expert_ids` may be either form and is NEVER iterated in Python here:
    # on a device tensor that would be one sync per group.
    nz = [g for g in range(len(sizes)) if int(sizes[g]) > 0]
    if not nz:
        return None                      # unchanged: no rows, no delta tensor
    rows = [int(sizes[g]) for g in nz]
    total, widest = sum(rows), max(rows)
    path = _lora_path()
    waste = len(rows) * widest / total
    pad_bytes = len(rows) * widest * (a_cat.shape[1] + lora_B.shape[1]) * a_cat.element_size()
    LORA_PAD_WASTE["last"], LORA_PAD_WASTE["last_bytes"] = waste, pad_bytes
    LORA_PAD_WASTE["last_widest"] = widest
    # The padded block is allocated in the ADAPTER dtype (fp32 on a matched-init arm), so the bytes it really takes can be twice
    # `pad_bytes`, which sizes it at the activations' itemsize. Recorded, not acted on: the route rule is unchanged until a full
    # step reads what accounting it should use.
    LORA_PAD_WASTE["last_bytes_alloc"] = len(rows) * widest * (a_cat.shape[1] + lora_B.shape[1]) * max(
        a_cat.element_size(), lora_A.element_size())
    LORA_PAD_WASTE["max"] = max(LORA_PAD_WASTE["max"], waste)
    plan = None
    if path == "auto":
        wl = _pad_waste_limit()
        if wl is not None and waste > wl:
            path = "loop"
        elif pad_bytes > _pad_bytes_limit():
            plan = _admit_buckets(rows, total, a_cat.shape[1] + lora_B.shape[1], max(a_cat.element_size(), lora_A.element_size()))
            if plan is None:
                path = "loop"
    if path == "loop":
        LORA_PATH_STATS["loop"] += 1
        return _lora_delta_grouped_loop(a_cat, lora_A, lora_B, sizes,
                                        expert_ids, scaling)
    if path == "grouped_mm":
        LORA_PATH_STATS["grouped_mm"] += 1
        return _lora_delta_grouped_mm(a_cat, lora_A, lora_B, rows, nz, expert_ids, scaling)
    if _pad_buckets_enabled(total) and _lean_delta_enabled():   # NF4_QLORA_PAD_BUCKETS=1, or auto past its row gate: padded per bucket
        LORA_PATH_STATS["padded_bucketed"] += 1
        return _lora_delta_grouped_bucketed(a_cat, lora_A, lora_B, rows, nz, expert_ids, widest, scaling, plan)
    LORA_PATH_STATS["padded"] += 1

    dev = a_cat.device
    from nf4_grouped import to_device_i32, grouping_found, _host_reuse_enabled, _stream_key, HOST_REUSE_STATS
    host_ids = None if (torch.is_tensor(expert_ids) and expert_ids.is_cuda) else [int(expert_ids[g]) for g in nz]
    # NF4_QLORA_SINGLE_LADDER=1: the block's width on a rung (the plan's `flat` is built at that width) and, in the body, its
    # group count too. Lean single block only (not the previous body, not the compact node).
    ladder = _single_ladder_enabled(lora_A.dtype) and _lean_delta_enabled() and not _compact_delta_enabled()
    if ladder:
        widest = _ladder_up(widest)
    # GNF4_HOST_REUSE (on by default; =0 turns it off): the gate_up and down deltas of one MoE layer pass share their grouping, so the
    # down call reuses the gate_up call's device plan (`eid`, `flat`) instead of re-uploading the ids and
    # rebuilding the flat index -- about ten launches and one transfer per pass, values identical (the key is the
    # host grouping itself, plus device and stream). Host ids only (a device `expert_ids` would need a read to
    # key on), never under capture, lean path only.
    pkey = None
    once = _one_write_level(a_cat, lora_B, rows, widest)       # NF4_QLORA_ONE_WRITE, 0 unless the compact node serves this call
    if (host_ids is not None and _lean_delta_enabled() and dev.type == "cuda" and _host_reuse_enabled()
            and not torch.cuda.is_current_stream_capturing()):
        pkey = _single_plan_key(rows, host_ids, _stream_key(dev), ladder, once)
        plan = _PLAN_MEMO.get(pkey)
        if plan is not None:
            HOST_REUSE_STATS["plan_hits"] += 1
            eid, flat, unique = plan
            if ladder:
                return _lora_delta_padded_ladder(a_cat, lora_A, lora_B, eid, flat, len(rows), widest, unique, scaling)
            return _lora_delta_padded(a_cat, lora_A, lora_B, eid, flat, len(rows), widest, unique, scaling)
    tables = None if host_ids is None else grouping_found(rows, host_ids, dev)      # GNF4_ONE_UPLOAD: already there
    if once:
        eid, flat, unique = _one_write_plan(rows, nz, host_ids, expert_ids, widest, once, dev, tables)
        if pkey is not None:
            _PLAN_MEMO.clear()
            _PLAN_MEMO[pkey] = (eid, flat, unique)
            HOST_REUSE_STATS["plan_misses"] += 1
        return _lora_delta_padded(a_cat, lora_A, lora_B, eid, flat, len(rows), widest, unique and pkey is not None, scaling)
    if host_ids is None:
        # Select the surviving groups ON DEVICE. One index_select, no round trip.
        sz_i32, nz_i = to_device_i32((rows, nz), dev)
        eid = expert_ids[nz_i.to(torch.int64)].to(torch.int64)
    elif tables is not None:
        sz_i32, eid = tables.sizes64, tables.ids64
    else:
        # Host data: a list, or a CPU tensor (Bugbot, PR #85 — the old
        # per-element path accepted CPU tensors and indexing one with the CUDA
        # `nz_i` above raises). `int(expert_ids[g])` is host-only for both.
        sz_i32, eid_i32 = to_device_i32((rows, host_ids), dev)
        eid = eid_i32.to(torch.int64)
    sz = sz_i32.to(torch.int64)
    # Row -> (group, slot within group). Built on device: the whole point is to
    # stop enqueuing per-expert work from Python.
    #
    # `output_size=total` is load-bearing, not a micro-optimisation: without it
    # repeat_interleave has to READ `sz` to learn how long its output is, which
    # is a device-to-host sync and is illegal inside a CUDA graph capture. The
    # value is already known on the host (`sum(rows)`), so handing it over costs
    # nothing and removes the sync.
    if not _lean_delta_enabled():           # the previous body, kept for the A/B
        grp = torch.repeat_interleave(torch.arange(len(rows), device=dev), sz,
                                      output_size=total)
        slot = torch.arange(total, device=dev) - (torch.cumsum(sz, 0) - sz)[grp]
        A, B = lora_A[eid], lora_B[eid]
        x = a_cat.new_zeros(len(rows), widest, a_cat.shape[1]).to(A.dtype)
        x[grp, slot] = a_cat.to(A.dtype)
        d = scaling * torch.bmm(torch.bmm(x, A.transpose(1, 2)), B.transpose(1, 2))
        out = torch.zeros(a_cat.shape[0], B.shape[1], dtype=d.dtype, device=dev)
        out[:total] = d[grp, slot]
        return out

    # One FLAT index (row -> padded row g * widest + slot) rather than the
    # (group, slot) pair: 1-D index_copy_ / index_select cost fewer launches than
    # two-index advanced indexing, whose backward sorted its indices first.
    G = len(rows)
    flat = _flat_index(sz, G, widest, total, dev)
    unique = False
    if pkey is not None:
        unique = len(set(host_ids)) == len(host_ids)
        _PLAN_MEMO.clear()                 # one entry: only the gate_up -> down twin repeats
        _PLAN_MEMO[pkey] = (eid, flat, unique)
        HOST_REUSE_STATS["plan_misses"] += 1
    if ladder:
        return _lora_delta_padded_ladder(a_cat, lora_A, lora_B, eid, flat, G, widest, unique, scaling)
    return _lora_delta_padded(a_cat, lora_A, lora_B, eid, flat, G, widest, unique, scaling)


_PLAN_MEMO: dict = {}


def _single_plan_key(rows, host_ids, stream, ladder, once):
    """What one single-block plan depends on: the grouping, the device and stream, and which body its row index is for."""
    return ((tuple(rows), tuple(host_ids), stream) + (("single-ladder",) if ladder else ()) + ((("one-write", once),) if once else ()))


def _flat_index(sz, G, widest, total, dev):
    """Row -> padded row ``g * widest + slot``, built on the device from the groups' row counts ``sz`` (int64)."""
    shift = torch.repeat_interleave(
        torch.arange(G, device=dev) * widest - (torch.cumsum(sz, 0) - sz), sz,
        output_size=total)
    return torch.arange(total, device=dev) + shift


_JAGGED_TO_PADDED, _PADDED_TO_JAGGED = (getattr(getattr(torch.ops.aten, name, None), "default", None) for name in
                                        ("_jagged_to_padded_dense_forward", "_padded_dense_to_jagged_forward"))


@functools.lru_cache(maxsize=None)
def _one_write_ops(device_type: str) -> bool:
    """Whether this torch has both operations, with a kernel for tensors on ``device_type``."""
    return _JAGGED_TO_PADDED is not None and _PADDED_TO_JAGGED is not None and all(
        torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), device_type.upper()) for op in (_JAGGED_TO_PADDED, _PADDED_TO_JAGGED))


def _one_write_level(a_cat, lora_B, rows, widest) -> int:
    """What ``NF4_QLORA_ONE_WRITE`` (``auto``, ``0``, ``1`` or ``2``) makes of this call: ``0``, ``1`` or ``2``. ``auto``, the default, is
    :data:`_ONE_WRITE_AUTO` on the RTX 5090, the card it was timed on, and ``0`` on any other and where torch lacks the operation. Read by
    the compact node only (``NF4_QLORA_COMPACT_DELTA=1``); every other path ignores it. Set it at a step's edge: a backward pads as its
    own forward did, but between a non-reentrant checkpoint's forward and its recompute the node would save other tensors, and torch
    raises CheckpointError. ``create_graph=True`` takes the body without the switch.

    The node pads three times a pass: the input block in the forward and again in the backward, and the output gradient. Each time it
    fills ``[G, W, *]`` with zeros and then copies the real rows in: two launches, and every real slot written twice. With ``1`` one
    launch writes each slot once, a real row or an exact zero (``aten::_jagged_to_padded_dense_forward``, which torch's nested tensors
    pad with). ``2`` also takes the real rows back out with that operation's inverse, so the row index ``flat`` is not built: on the
    device that index is a cast, two ``arange``, a multiply, two ``cumsum``, two subtractions, two launches of ``repeat_interleave``
    and an add: eleven launches, more where a ``cumsum`` takes two.

    Both need the groups' first rows, which travel in the upload the call makes anyway. (On compute capability 9.0 at the default route
    that upload was the base projection's, found again: there the starts cost one small copy of their own.) The blocks have the same
    bytes, strides and dtype, and the products are the same calls. ``2`` allocates a second ``[rows, *]`` buffer while it takes the rows
    out, because torch's operation makes one it does not use. In the backward that adds ``rows x K x item size`` to the node's own peak:
    33 MB with bf16 adapters at 8,080 rows of 2,048, 66 MB with fp32. A block of 2**31 elements or more keeps today's body: the
    operation indexes with 32 bits."""
    from nf4_grouped import _is_rtx_5090
    v = os.environ.get("NF4_QLORA_ONE_WRITE", "").strip().lower() or "auto"
    if v == "0" or not (_compact_delta_enabled() and _lean_delta_enabled()):
        return 0
    if v not in ("auto", "1", "2"):
        raise ValueError(f"NF4_QLORA_ONE_WRITE={v!r}: expected auto | 0 | 1 | 2")
    auto = v == "auto"
    if auto:
        v = _ONE_WRITE_AUTO
        if v == "0" or not _is_rtx_5090(a_cat.device):
            return 0
    if not _one_write_ops(a_cat.device.type):
        if auto:
            return 0
        raise RuntimeError(f"NF4_QLORA_ONE_WRITE={v}: torch {torch.__version__} has no jagged-to-padded operation for "
                           f"{a_cat.device.type} tensors; unset it")
    if len(rows) * widest * max(a_cat.shape[1], lora_B.shape[1]) >= 2 ** 31:
        return 0
    if a_cat.shape[0] != sum(rows):        # today's index_copy_ refuses this; the operation would read past the end
        raise ValueError(f"the groups hold {sum(rows)} rows and a_cat has {a_cat.shape[0]}")
    ONE_WRITE_STATS[v] += 1
    ONE_WRITE_STATS["auto"] += auto
    return int(v)


@dataclass(frozen=True)
class _Starts:
    """What replaces ``flat`` under ``NF4_QLORA_ONE_WRITE``: ``starts`` int32 ``[G + 1]``, group ``g``'s rows are ``starts[g]:starts[g + 1]``;
    ``flat`` is the row index at level 1 and None at level 2."""
    starts: torch.Tensor
    flat: torch.Tensor | None


def _one_write_plan(rows, nz, host_ids, expert_ids, widest, level, dev, tables=None):
    """``(eid, _Starts, distinct ids)`` with one upload, as the plan without the switch; with none where ``tables`` already hold them."""
    from nf4_grouped import to_device_i32
    if tables is not None:
        flat = _flat_index(tables.sizes64, len(rows), widest, sum(rows), dev) if level == 1 else None
        return tables.ids64, _Starts(tables.starts, flat), len(set(host_ids)) == len(host_ids)
    starts = [0, *itertools.accumulate(rows)]
    ids = nz if host_ids is None else host_ids
    if level == 1:
        starts_i32, ids_i32, sz = to_device_i32((starts, ids, rows), dev)
        flat = _flat_index(sz.to(torch.int64), len(rows), widest, starts[-1], dev)
    else:
        starts_i32, ids_i32 = to_device_i32((starts, ids), dev)
        flat = None
    ids_i64 = ids_i32.to(torch.int64)
    eid = ids_i64 if host_ids is not None else expert_ids[ids_i64].to(torch.int64)
    return eid, _Starts(starts_i32, flat), host_ids is not None and len(set(host_ids)) == len(host_ids)


def _lora_delta_padded(a_cat, lora_A, lora_B, eid, flat, G, widest, unique, scaling):
    """The lean padded delta given its device plan (``eid`` the [G] expert ids, ``flat`` row -> padded row).

    ``unique`` (host-known distinct ids, with GNF4_HOST_REUSE on) gathers the adapters through ``_GatherRows``
    instead of advanced indexing. Same forward values (both are row copies); the backward differs only in
    route: advanced indexing's backward is ``index_put_(accumulate=True)``, which SORTS its indices first (a
    radix sort plus index arithmetic, ~10 launches per adapter), while ``_GatherRows``' is a zero fill and
    one ``index_copy_`` -- no sort and no atomics (``index_select``'s own backward, ``index_add_``, adds
    atomically). With distinct ids every gradient row
    receives exactly one value on both routes, so the gradients are equal.
    """
    if _compact_delta_enabled():
        return _scaled(_CompactPaddedDelta.apply(a_cat, lora_A, lora_B, eid, flat, G, widest, unique), scaling)
    dev = a_cat.device
    if unique:
        A, B = _GatherRows.apply(lora_A, eid), _GatherRows.apply(lora_B, eid)
    else:
        A, B = lora_A[eid], lora_B[eid]                # [G, r, K], [G, N, r]
    x = torch.zeros(G * widest, a_cat.shape[1], dtype=A.dtype, device=dev)
    x.index_copy_(0, flat, a_cat.to(A.dtype))
    d = torch.bmm(torch.bmm(x.view(G, widest, -1), A.transpose(1, 2)),
                  B.transpose(1, 2))
    # Back into the caller's row order. Zero-size groups were dropped above, so
    # `flat` addresses exactly the real rows -- and `a_cat` has exactly `total`
    # of them (the copy above refuses anything else), so the gather IS the
    # output: no zero fill, no slice copy. `scaling` lands on the gathered
    # rows, not the padded block, and not at all when it is 1 -- both exact.
    return _scaled(_GatherRows.apply(d.view(G * widest, -1), flat), scaling)


def _lora_delta_padded_ladder(a_cat, lora_A, lora_B, eid, flat, G, width, unique, scaling):
    """``NF4_QLORA_SINGLE_LADDER=1``: the lean single block at ``[G', width, K]``, ``width`` already on a rung (the plan's ``flat``
    was built at it) and ``G' = _ladder_up(G)``. The gathered adapters are zero-padded from ``G`` to ``G'`` groups (``F.pad``: its
    backward drops the padded slots' gradient), the block's padded groups hold zero rows, and ``flat`` never reads them, so every
    real row gets the single block's arithmetic at a shape that repeats from call to call."""
    import torch.nn.functional as F
    Gp = _ladder_up(G)
    SINGLE_LADDER_STATS["calls"] += 1
    SINGLE_LADDER_STATS["rows_laddered"] += Gp * width
    SINGLE_LADDER_STATS["rows_single"] += G * int(LORA_PAD_WASTE.get("last_widest") or width)
    if unique:
        A, B = _GatherRows.apply(lora_A, eid), _GatherRows.apply(lora_B, eid)
    else:
        A, B = lora_A[eid], lora_B[eid]                # [G, r, K], [G, N, r]
    if Gp > G:
        A, B = F.pad(A, (0, 0, 0, 0, 0, Gp - G)), F.pad(B, (0, 0, 0, 0, 0, Gp - G))
    x = torch.zeros(Gp * width, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
    x.index_copy_(0, flat, a_cat.to(A.dtype))
    d = torch.bmm(torch.bmm(x.view(Gp, width, -1), A.transpose(1, 2)), B.transpose(1, 2))
    return _scaled(_GatherRows.apply(d.view(Gp * width, -1), flat), scaling)


def _lora_delta_grouped_bucketed(a_cat, lora_A, lora_B, rows, nz, expert_ids, widest, scaling, bucket_plan=None):
    """``NF4_QLORA_PAD_BUCKETS=1``: the bucketed lean padded delta's device plan, then the delta.

    The single block's plan, built the same way -- the uploads batched in one ``to_device_i32`` and ``repeat_interleave``
    handed its ``output_size``, so nothing reads the device and the path is capture-safe exactly as the single block is --
    with two differences: ``eid`` is in bucket order (``_pad_buckets``' sort), and ``flat`` sends a caller row of group
    ``g`` to ``pstart[g] + slot`` in the concatenated bucket blocks rather than to ``g * widest + slot``.

    GNF4_HOST_REUSE: the plan memo is EXTENDED, not bypassed. A bucketed plan carries its bucket list and is stored under
    its own key (the single block's key plus a ``"buckets"`` tag, so neither path ever reads the other's plan), so the down
    call reuses the gate_up call's bucketed plan as the single block's does, under the same conditions (host ids, CUDA,
    not capturing) and in the same one-entry memo.

    ``bucket_plan`` is ``_pad_buckets(rows)`` when the caller already has it (``_admit_buckets`` sized it).
    """
    dev = a_cat.device
    from nf4_grouped import to_device_i32, _host_reuse_enabled, _stream_key, HOST_REUSE_STATS
    host_ids = None if (torch.is_tensor(expert_ids) and expert_ids.is_cuda) else [int(expert_ids[g]) for g in nz]
    single_rows = len(rows) * widest
    pkey = None
    if (host_ids is not None and dev.type == "cuda" and _host_reuse_enabled()
            and not torch.cuda.is_current_stream_capturing()):
        pkey = (tuple(rows), tuple(host_ids), _stream_key(dev), "buckets-ladder" if _pad_ladder_enabled() else "buckets")
        plan = _PLAN_MEMO.get(pkey)
        if plan is not None:
            HOST_REUSE_STATS["plan_hits"] += 1
            eid, flat, unique, buckets = plan
            _record_buckets(single_rows, buckets)
            return _lora_delta_bucketed(a_cat, lora_A, lora_B, eid, flat, buckets, unique, scaling)
    order, buckets, pstart = bucket_plan or _pad_buckets(rows)
    _record_buckets(single_rows, buckets)
    if host_ids is None:
        # Device ids: select the surviving groups, in bucket order, ON DEVICE (one index_select, no round trip).
        sz_i32, nzb_i, ps_i32 = to_device_i32((rows, [nz[g] for g in order], pstart), dev)
        eid = expert_ids[nzb_i.to(torch.int64)].to(torch.int64)
    else:
        sz_i32, eid_i32, ps_i32 = to_device_i32((rows, [host_ids[g] for g in order], pstart), dev)
        eid = eid_i32.to(torch.int64)
    sz = sz_i32.to(torch.int64)
    total = sum(rows)
    shift = torch.repeat_interleave(ps_i32.to(torch.int64) - (torch.cumsum(sz, 0) - sz), sz, output_size=total)
    flat = torch.arange(total, device=dev) + shift
    unique = False
    if pkey is not None:
        unique = len(set(host_ids)) == len(host_ids)     # a permutation of the caller's ids: distinct iff they are
        _PLAN_MEMO.clear()
        _PLAN_MEMO[pkey] = (eid, flat, unique, buckets)
        HOST_REUSE_STATS["plan_misses"] += 1
    return _lora_delta_bucketed(a_cat, lora_A, lora_B, eid, flat, buckets, unique, scaling)


def _record_buckets(single_rows, buckets):
    """A bucketed call's padded rows beside the single block's, for a receipt (``LORA_PAD_WASTE``)."""
    LORA_PAD_WASTE["last_rows_single"] = single_rows
    LORA_PAD_WASTE["last_rows_bucketed"] = sum(_bucket_groups(b) * b[1] for b in buckets)
    LORA_PAD_WASTE["last_buckets"] = len(buckets)


def _lora_delta_bucketed(a_cat, lora_A, lora_B, eid, flat, buckets, unique, scaling):
    """The bucketed lean padded delta given its device plan (``eid`` the [G] expert ids in bucket order, ``flat`` caller
    row -> padded row, ``buckets`` the host ``(G_b, W_b)`` list).

    One zero-filled buffer of ``sum(G_b * W_b)`` rows in the adapters' dtype takes every real row in ONE ``index_copy_``,
    as the single block does, and is split into the buckets' ``[G_b * W_b, K]`` blocks: views, so the split copies
    nothing forward and its backward is one ``cat`` of the blocks' grads. The adapters are gathered once, in bucket order
    (``_GatherRows`` for host-known distinct ids, as on the single block), and split the same way. Each bucket runs the
    single block's two ``bmm``s at its own width ``W_b``; the buckets' outputs are concatenated (one bucket: no copy) and
    ONE gather through ``flat`` puts the real rows back in the caller's order (``_GatherRows``: the rows are unique, so its
    backward is a scatter). Only standard autograd ops, so the gradients take the single block's route, bucket by bucket.

    ``NF4_QLORA_COMPACT_DELTA`` is not consulted: with both flags set, buckets win (``_CompactPaddedDelta`` is a
    single-block body, and this path never calls it).

    Values: each real row gets the same arithmetic as on the single block (the same row times the same adapters, the
    padded rows zero either way), but the ``bmm``s run at other shapes, so a BLAS that picks its kernel, or splits a
    reduction, by shape can round differently. Equal to rounding, not promised bit for bit.
    """
    if _compact_buckets_enabled() and not any(len(b) > 2 for b in buckets):   # the compact node (default; =0 off; not the ladder's plans)
        COMPACT_BUCKETS_STATS["calls"] += 1
        return _scaled(_CompactBucketedDelta.apply(a_cat, lora_A, lora_B, eid, flat, tuple(buckets), unique), scaling)
    if unique:
        A, B = _GatherRows.apply(lora_A, eid), _GatherRows.apply(lora_B, eid)
    else:
        A, B = lora_A[eid], lora_B[eid]                # [G, r, K], [G, N, r], bucket order
    if any(len(b) > 2 for b in buckets):             # NF4_QLORA_PAD_BUCKETS_LADDER=1: laddered batch counts
        return _lora_delta_bucketed_ladder(a_cat, A, B, flat, buckets, scaling)
    x = torch.zeros(sum(g * w for g, w in buckets), a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
    x.index_copy_(0, flat, a_cat.to(A.dtype))
    if len(buckets) == 1:
        ((g, w),) = buckets
        d = torch.bmm(torch.bmm(x.view(g, w, -1), A.transpose(1, 2)), B.transpose(1, 2)).view(g * w, -1)
    else:
        per = [g for g, _ in buckets]
        d = torch.cat([torch.bmm(torch.bmm(xb.view(g, w, -1), Ab.transpose(1, 2)), Bb.transpose(1, 2)).view(g * w, -1)
                       for xb, Ab, Bb, (g, w) in zip(x.split([g * w for g, w in buckets]), A.split(per), B.split(per),
                                                     buckets)])
    return _scaled(_GatherRows.apply(d, flat), scaling)


def _lora_delta_bucketed_ladder(a_cat, A, B, flat, buckets, scaling):
    """``_lora_delta_bucketed``'s body for a laddered plan (``(G_b, W_b, G_b')`` buckets): each bucket's gathered adapters are
    zero-padded from ``G_b`` to ``G_b'`` groups (``F.pad``: its backward drops the padded slots' gradient), so the two ``bmm``s run
    at ``[G_b', W_b, K]`` -- shapes on the ladder's rungs. The padded groups' rows are zero and ``flat`` never reads them."""
    import torch.nn.functional as F
    x = torch.zeros(sum(gp * w for _, w, gp in buckets), a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
    x.index_copy_(0, flat, a_cat.to(A.dtype))
    per = [g for g, _, _ in buckets]
    outs = []
    for xb, Ab, Bb, (g, w, gp) in zip(x.split([gp * w for _, w, gp in buckets]), A.split(per), B.split(per), buckets):
        if gp > g:
            Ab, Bb = F.pad(Ab, (0, 0, 0, 0, 0, gp - g)), F.pad(Bb, (0, 0, 0, 0, 0, gp - g))
        outs.append(torch.bmm(torch.bmm(xb.view(gp, w, -1), Ab.transpose(1, 2)), Bb.transpose(1, 2)).view(gp * w, -1))
    d = outs[0] if len(outs) == 1 else torch.cat(outs)
    return _scaled(_GatherRows.apply(d, flat), scaling)


def _compact_buckets_enabled() -> bool:
    """On unless ``NF4_QLORA_COMPACT_BUCKETS=0``: the bucketed delta through :class:`_CompactBucketedDelta` (the same bytes,
    forward and gradients; a fraction of the memory held between a layer's forward and its backward). The default since
    experts4bit-qlora TC1 amendment 66 (Qwen3-30B-A3B, packed 4,096-token rows, one RTX 5090, torch 2.12): the matched arm's
    training-phase peak fell 0.654 GB and both arms stepped faster (0.972 matched, 0.977 shipped) with less device time per step
    (0.973 / 0.978), held-out unchanged. ``=0`` restores the autograd body exactly. Independent of ``NF4_QLORA_COMPACT_DELTA``,
    which governs the single block only; the single block and the ladder's plans never take this node."""
    return os.environ.get("NF4_QLORA_COMPACT_BUCKETS", "").strip() != "0"


class _CompactBucketedDelta(torch.autograd.Function):
    """``_lora_delta_bucketed``'s body as ONE autograd node: the same forward arithmetic and the same gradient bytes, with
    far less held between a layer's forward and its backward.

    The autograd body keeps, per projection, the zero-filled padded block ``x`` ``[sum(G_b * W_b), K]`` (each bucket's
    first ``bmm`` saves its slice) and the adapters'-dtype copy of ``a_cat`` (``index_copy_``'s backward keeps its
    source), and its forward builds every bucket's output before one ``cat``. On Qwen3-30B-A3B's packed 4,096-token rows
    with fp32 adapters, those sites (``nf4_qlora.py`` 672, 673 and 679) held about 1.70 GB at the training peak
    (experts4bit-qlora TC1 amendment 65). This node:
    - writes each bucket's two ``bmm``s into one preallocated output (``out=``, no list, no ``cat``) and returns the real
      rows by ``index_select``, as ``_GatherRows`` does;
    - saves only ``a_cat`` (an alias of the caller's tensor), the adapters, ``eid``, ``flat`` and the first ``bmm``s'
      ``[P, r]`` output;
    - in backward, scatters the incoming gradient as ``_GatherRows`` does, rebuilds ``x`` with the same fill and
      ``index_copy_``, and issues per bucket the calls ``BmmBackward0`` would on the same operand layouts, freeing each
      buffer at its last use.
    Every gradient is therefore the same bytes as the autograd body's (``kernel/test_compact_buckets.py``). The adapters'
    gradients are scattered as ``_GatherRows``'s backward (unique ids) or accumulated as advanced indexing's (repeated ids).
    """

    @staticmethod
    def forward(ctx, a_cat, lora_A, lora_B, eid, flat, buckets, unique):
        if unique:
            A, B = lora_A.index_select(0, eid), lora_B.index_select(0, eid)
        else:
            A, B = lora_A[eid], lora_B[eid]
        P = sum(g * w for g, w in buckets)
        R, N = A.shape[1], B.shape[1]
        x = torch.zeros(P, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
        x.index_copy_(0, flat, a_cat.to(A.dtype))
        h = torch.empty(P, R, dtype=A.dtype, device=a_cat.device)
        d = torch.empty(P, N, dtype=A.dtype, device=a_cat.device)
        so = sg = 0
        for g, w in buckets:
            hb = h[so:so + g * w].view(g, w, R)
            torch.bmm(x[so:so + g * w].view(g, w, -1), A[sg:sg + g].transpose(1, 2), out=hb)
            torch.bmm(hb, B[sg:sg + g].transpose(1, 2), out=d[so:so + g * w].view(g, w, N))
            so, sg = so + g * w, sg + g
        del x, A, B
        ctx.save_for_backward(a_cat, lora_A, lora_B, eid, flat, h)
        ctx.buckets, ctx.unique = buckets, unique
        return d.index_select(0, flat)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():                                        # torch would raise below, without a way out
            raise RuntimeError("create_graph=True is not supported by the LoRA delta's compact buckets: set NF4_QLORA_COMPACT_BUCKETS=0")
        a_cat, lora_A, lora_B, eid, flat, h = ctx.saved_tensors
        buckets, unique = ctx.buckets, ctx.unique
        if unique:
            A, B = lora_A.index_select(0, eid), lora_B.index_select(0, eid)
        else:
            A, B = lora_A[eid], lora_B[eid]
        P, R, N = h.shape[0], h.shape[1], B.shape[1]
        gd = g.new_zeros((P,) + tuple(g.shape[1:]))                       # _GatherRows' backward: a scatter
        gd.index_copy_(0, flat, g)
        gh = torch.empty_like(h)
        gBt = []
        so = sg = 0
        for gb, w in buckets:                                              # BmmBackward0 of d_b = h_b @ B_b^T
            gdb = gd[so:so + gb * w].view(gb, w, N)
            torch.bmm(gdb, B[sg:sg + gb], out=gh[so:so + gb * w].view(gb, w, R))
            gBt.append(h[so:so + gb * w].view(gb, w, R).transpose(1, 2).bmm(gdb))
            so, sg = so + gb * w, sg + gb
        # The loop variable is a view of `gd` and pins its storage: drop both, or the padded [P, N] grad stays live while the
        # block `x` and its grad `gx` are built below (`del gd` alone frees nothing).
        del gd, gdb, B
        x = torch.zeros(P, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
        x.index_copy_(0, flat, a_cat.to(A.dtype))
        gx = torch.empty_like(x)
        gAt = []
        so = sg = 0
        for gb, w in buckets:                                              # BmmBackward0 of h_b = x_b @ A_b^T
            ghb = gh[so:so + gb * w].view(gb, w, R)
            torch.bmm(ghb, A[sg:sg + gb], out=gx[so:so + gb * w].view(gb, w, -1))
            gAt.append(x[so:so + gb * w].view(gb, w, -1).transpose(1, 2).bmm(ghb))
            so, sg = so + gb * w, sg + gb
        del x, gh, ghb, A                                                  # `ghb` is a view of `gh`: the same pin
        grad_a = None
        if ctx.needs_input_grad[0]:
            grad_a = gx.index_select(0, flat)                              # index_copy_'s backward for its source
            del gx
            if grad_a.dtype != a_cat.dtype:
                grad_a = grad_a.to(a_cat.dtype)                            # the .to(A.dtype)'s backward
        else:
            del gx
        gA = gB = None
        if ctx.needs_input_grad[1]:
            gAt_all = gAt[0] if len(gAt) == 1 else torch.cat(gAt)          # the split's backward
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


def _compact_delta_enabled() -> bool:
    """Off unless ``NF4_QLORA_COMPACT_DELTA=1``: the lean padded delta through ``_CompactPaddedDelta`` (same values, a
    fraction of the saved memory); opt-in until a within-box A/B decides the default."""
    return os.environ.get("NF4_QLORA_COMPACT_DELTA", "0").strip() == "1"


class _CompactPaddedDelta(torch.autograd.Function):
    """The lean padded LoRA delta as ONE autograd node that saves its INPUT, not its padded block.

    Under autograd the padded path saves, per projection, the zero-padded input block ``[G, widest, K]`` (the
    first bmm's operand) and the gathered adapters ``[G, r, K]`` / ``[G, N, r]``. With a hot expert the block is
    ``G * widest`` rows wide whatever the real row count: at Qwen3-30B-A3B's shape (380 tokens, top-8, fp32
    adapters) one MoE layer saved 229 MB, 85 MB of it the gate_up block alone. This node runs the same forward ops
    and saves ``a_cat`` (an alias of the caller's tensor), ``eid``, ``flat`` and the first bmm's ``[G, widest, r]``
    output; its backward re-gathers the adapters, rebuilds the block with the same zero fill and ``index_copy_``,
    and issues the same calls autograd's own backward would (``BmmBackward0``'s two products on the same operand
    layouts, ``index_copy_``'s ``index_select``, the gather's scatter, the adapters' scatter or sorted
    ``index_put_``), so every gradient is the same bytes. The rebuild costs one fill and one copy of the block in
    backward; the node replaces about ten autograd nodes per projection.
    """

    @staticmethod
    def forward(ctx, a_cat, lora_A, lora_B, eid, flat, G, widest, unique):
        starts, flat = (flat.starts, flat.flat) if isinstance(flat, _Starts) else (None, flat)
        if unique:
            A, B = lora_A.index_select(0, eid), lora_B.index_select(0, eid)
        else:
            A, B = lora_A[eid], lora_B[eid]
        if starts is None:
            x = torch.zeros(G * widest, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
            x.index_copy_(0, flat, a_cat.to(A.dtype))
        else:
            x = _JAGGED_TO_PADDED(a_cat.to(A.dtype), [starts], [widest], 0.0)
        h = torch.bmm(x.view(G, widest, -1), A.transpose(1, 2))           # [G, widest, r]
        # The block is not saved (backward rebuilds it) and nothing else holds it: freed here, before the delta is built, so the
        # [G, W, K] block and the [G, W, N] delta are never live together (the forward twin of the backward's order).
        del x, A
        d = torch.bmm(h, B.transpose(1, 2))                                # [G, widest, N]
        del B
        ctx.save_for_backward(a_cat, lora_A, lora_B, eid, flat, h, *(() if starts is None else (starts,)))
        ctx.G, ctx.widest, ctx.unique = G, widest, unique
        if flat is None:
            return _PADDED_TO_JAGGED(d, [starts], a_cat.shape[0])
        return d.view(G * widest, -1).index_select(0, flat)

    @staticmethod
    def backward(ctx, g):
        # Every intermediate is dropped at its last use, as autograd frees each node's buffers once that node has run. Held to
        # the return, the padded output grad `gd` [G, W, N] was still live while the block `x` and its grad `gx` (both
        # [G, W, K]) were built -- a larger transient than the autograd path's, which has freed `gd` before `gx` exists
        # (experts4bit-qlora TC1 amendment 36: training peak +0.23 GB with fp32 adapters). Every op, operand layout and dtype
        # is autograd's, so every gradient is the same bytes. ONE ORDER DIFFERS: of h = x @ A^T's two products, the adapters'
        # gAt = x^T @ gh runs BEFORE the block's gx = gh @ A, and the rebuilt block `x` is freed between them, so `x` and `gx`
        # (each [G * W, K] in the adapter dtype) are never live together. Each product reads the same operands either way.
        # experts4bit-qlora TC1 amendment 75: with fp32 adapters at Qwen3-30B-A3B's field recipe the two were 0.811 GB each
        # and together held the training peak once the padded delta and the LM loss were lean.
        a_cat, lora_A, lora_B, eid, flat, h, *starts = ctx.saved_tensors   # `starts`: one tensor under NF4_QLORA_ONE_WRITE, else none
        G, W, unique = ctx.G, ctx.widest, ctx.unique
        second = torch.is_grad_enabled()                                   # create_graph=True: only operations torch has a backward for
        if second and starts:
            if flat is None:
                flat = _flat_index((starts[0][1:] - starts[0][:-1]).to(torch.int64), G, W, a_cat.shape[0], a_cat.device)
            starts = []
        if unique:
            A, B = lora_A.index_select(0, eid), lora_B.index_select(0, eid)
        else:
            A, B = lora_A[eid], lora_B[eid]
        if second:                                                         # the saved `h` is a constant to autograd: a gradient of these
            x = torch.zeros(G * W, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)       # gradients would miss what runs through it
            x.index_copy_(0, flat, a_cat.to(A.dtype))
            h = torch.bmm(x.view(G, W, -1), A.transpose(1, 2))
        if starts:
            gd = _JAGGED_TO_PADDED(g, starts, [W], 0.0)
        else:
            gd = g.new_zeros((G * W,) + tuple(g.shape[1:]))               # the gather's backward: a scatter
            gd.index_copy_(0, flat, g)                                     # (`g` itself is held by autograd until this returns)
            gd = gd.view(G, W, -1)
        gh = gd.bmm(B)                                                     # BmmBackward0 of d = h @ B^T
        del B
        gBt = h.transpose(1, 2).bmm(gd)
        del gd, h                                                          # before the block is rebuilt (`h` stays saved on ctx)
        if starts:
            x = _JAGGED_TO_PADDED(a_cat.to(A.dtype), starts, [W], 0.0)
        else:
            x = torch.zeros(G * W, a_cat.shape[1], dtype=A.dtype, device=a_cat.device)
            x.index_copy_(0, flat, a_cat.to(A.dtype))
        gAt = x.view(G, W, -1).transpose(1, 2).bmm(gh)                     # BmmBackward0 of h = x @ A^T: the adapters' grad
        del x                                                              # before the block's grad exists: never both live
        gx = gh.bmm(A)                                                     # BmmBackward0 of h = x @ A^T: the block's grad
        del A, gh
        grad_a = None
        if ctx.needs_input_grad[0]:
            # index_copy_'s backward for its source
            grad_a = (gx.view(G * W, -1).index_select(0, flat) if flat is not None
                      else _PADDED_TO_JAGGED(gx, starts, a_cat.shape[0]))
            del gx                                                         # before the cast's copy and the adapters' grads
            if grad_a.dtype != a_cat.dtype:
                grad_a = grad_a.to(a_cat.dtype)                            # the .to(A.dtype)'s backward
        else:
            del gx
        gA = gB = None
        if ctx.needs_input_grad[1]:
            gA = torch.zeros_like(lora_A)
            if unique:
                gA.index_copy_(0, eid, gAt.transpose(1, 2))
            else:
                gA.index_put_((eid,), gAt.transpose(1, 2), accumulate=True)
        del gAt
        if ctx.needs_input_grad[2]:
            gB = torch.zeros_like(lora_B)
            if unique:
                gB.index_copy_(0, eid, gBt.transpose(1, 2))
            else:
                gB.index_put_((eid,), gBt.transpose(1, 2), accumulate=True)
        del gBt
        return grad_a, gA, gB, None, None, None, None, None


def _lora_delta_grouped_mm(a_cat, lora_A, lora_B, rows, nz, expert_ids, scaling=1.0):
    """The jagged path: two ``torch._grouped_mm`` calls over the expert-sorted rows with cumulative offsets -- no
    padding, no per-expert Python, no ``[G, widest, K]`` scratch. bf16 operands (the op's contract); the result is
    cast back to the adapter dtype so the caller's arithmetic is unchanged. Refuses, with the reason, where torch has
    no grouped-GEMM kernel for this device, rather than falling back silently -- the fallback is a choice the caller
    makes by setting NF4_QLORA_LORA_PATH. Asked of ``nf4_route.grouped_mm_refusal`` first: from torch 2.9 on the op
    does not raise there but loops over the experts itself."""
    dev = a_cat.device
    if not a_cat.is_cuda:
        raise RuntimeError("NF4_QLORA_LORA_PATH=grouped_mm needs CUDA tensors (torch._grouped_mm has no CPU kernel for these shapes)")
    from nf4_route import _capability, grouped_mm_refusal, rocm_version
    why = grouped_mm_refusal(_capability(dev), torch.__version__, amd=bool(rocm_version()))
    if why:
        raise RuntimeError(f"NF4_QLORA_LORA_PATH=grouped_mm: {why}")
    offs = torch.tensor(rows, device=dev, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    total = int(sum(rows))
    if torch.is_tensor(expert_ids):
        eid = expert_ids[torch.tensor(nz, device=expert_ids.device, dtype=torch.int64)].to(torch.int64)
    else:
        eid = torch.tensor([int(expert_ids[g]) for g in nz], device=dev, dtype=torch.int64)
    A = lora_A[eid].to(torch.bfloat16)                     # [G, r, K]
    B = lora_B[eid].to(torch.bfloat16)                     # [G, N, r]
    x = a_cat[:total].to(torch.bfloat16).contiguous()
    try:
        h = torch._grouped_mm(x, A.transpose(1, 2).contiguous(), offs=offs)          # [total, r]
        d = torch._grouped_mm(h.to(torch.bfloat16).contiguous(), B.transpose(1, 2).contiguous(), offs=offs)   # [total, N]
    except (RuntimeError, NotImplementedError) as e:
        raise RuntimeError(f"NF4_QLORA_LORA_PATH=grouped_mm: torch._grouped_mm refused on this device/shape: {str(e)[:200]}") from e
    d = _scaled(d.to(lora_A.dtype), scaling)
    out = torch.zeros(a_cat.shape[0], B.shape[1], dtype=d.dtype, device=dev)
    out[:total] = d
    return out


def _lora_delta_loop_reference(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
    """The per-expert loop as plain autograd: the reference ``_lora_delta_grouped_loop`` is held to bit for bit, and the
    oracle the batched paths are tested against. Only a call with a tensor ``scaling`` still runs it, and the training path
    passes none. Its backward is slow on long calls: each expert's ``a_cat[...]`` and ``out[...] = d`` make autograd zero,
    add and copy a whole ``[T_cat, ...]`` block, and each ``lora_A[e]`` / ``lora_B[e]`` a whole adapter stack."""
    out = None
    row = 0
    # One materialisation, not one per group: `enumerate` over a device tensor
    # syncs on every element. This path already enqueues per-expert work from
    # python and is not capturable either way, but it should not pay 2E syncs
    # to find that out.
    eids_h = (expert_ids if isinstance(expert_ids, (list, tuple))
              else expert_ids.tolist())
    for g, e in enumerate(eids_h):
        n = int(sizes[g])
        if n == 0:
            continue
        x = a_cat[row:row + n]
        A, B = lora_A[e], lora_B[e]
        d = _scaled((x.to(A.dtype) @ A.T) @ B.T, scaling)   # [n, r] -> [n, N]
        if out is None:
            out = torch.zeros(a_cat.shape[0], B.shape[0], dtype=d.dtype,
                              device=a_cat.device)
        out[row:row + n] = d
        row += n
    return out


class _LoopDelta(torch.autograd.Function):
    """:func:`_lora_delta_loop_reference`'s body as ONE autograd node: the same products per expert, each written once into its
    own rows of one block, so the backward's cost follows the rows and not rows times experts.

    - It saves what the gradients asked for need: an alias of ``a_cat``, the adapters, and the ``[T, r]`` products between
      them. The autograd body also kept every expert's rows in the adapters' dtype.
    - The forward peaks no higher than the autograd body's when the groups are even. When the widest group is not the last
      it can peak higher, by the ``[T, r]`` block at most: that block is whole from the first group on. Some CPUs make a
      bf16 product in an fp32 buffer of the result's size. There, when the widest group is the first, the forward can peak
      higher by the output block too, which the autograd body made after that product, and the backward by the ``[T, r]``
      block, which the autograd body had given back by then.
    - Every gradient is the bytes autograd gives (``kernel/test_lora_delta_loop.py``). Four things keep it so: the backward
      issues ``mm`` on the operand layouts ``MmBackward0`` uses; it copies a gradient that is not row-major, as autograd's
      slice assignment did; it goes from the last group to the first, the order in which autograd sums the gradients of an
      expert id that comes more than once; and it adds into zeros when there is more than one group and copies when there is
      one, which is what autograd leaves of a negative zero. Transposed views of the adapters or of ``a_cat``, and widths of 1,
      were found to differ in the last bit; no caller has any of them.
    - The products run in the dtype the first one comes out in. That is the adapters', except under ``torch.autocast``.
    - What the autograd body allowed and this raises on: ``create_graph=True``; a saved tensor changed in place before the
      backward, where the autograd body had a copy (``a_cat``, when its dtype is not the adapters'); ``torch.func``
      transforms, forward-mode gradients, and calling ``out.grad_fn`` by hand.
    """

    @staticmethod
    def forward(ctx, a_cat, lora_A, lora_B, rows, expert_ids, scaling):
        out = h = None
        row = 0
        for n, e in zip(rows, expert_ids):
            s = slice(row, row + n)
            row += n
            hs = a_cat[s].to(lora_A.dtype) @ lora_A[e].T                    # [n, r]
            if out is None:
                h = hs.new_empty((a_cat.shape[0], hs.shape[1]))
                out = hs.new_empty((a_cat.shape[0], lora_B.shape[1]))
            h[s] = hs
            del hs                                                         # one copy of these rows, not two, beside the delta
            out[s] = _scaled(h[s] @ lora_B[e].T, scaling)                  # [n, N]
        out[row:] = 0
        want_a, want_A, want_B = ctx.needs_input_grad[:3]
        ctx.save_for_backward(a_cat if want_A else None, lora_A if want_a else None, lora_B if want_a or want_A else None, h if want_B else None)
        ctx.like = [(t.shape, t.dtype) for t in (a_cat, lora_A, lora_B)]
        ctx.rank, ctx.dtype = h.shape[1], h.dtype
        ctx.rows, ctx.expert_ids, ctx.scaling = rows, expert_ids, scaling
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if torch.is_grad_enabled():              # create_graph=True. once_differentiable would let some wrong second gradients through
            raise RuntimeError(
                "create_graph=True is not supported by the per-expert loop of lora_delta_grouped (NF4 adapters). An adapter call takes the loop "
                "when its padded block would pass NF4_QLORA_PAD_BYTES_LIMIT (2 GiB), so whether you see this depends on the batch. For a graph of "
                "the gradient, set NF4_QLORA_COMPACT_BUCKETS=0 and either raise NF4_QLORA_PAD_BYTES_LIMIT or set NF4_QLORA_BUCKET_ADMISSION=1.")
        a_cat, lora_A, lora_B, h = ctx.saved_tensors
        if ctx.rows[0] != grad_out.shape[0]:     # one group over the whole block: autograd passed the gradient on as it came
            grad_out = grad_out.contiguous()
        grad_a, grad_A, grad_B = (grad_out.new_zeros(shape, dtype=dtype) if want else None
                                  for want, (shape, dtype) in zip(ctx.needs_input_grad, ctx.like))
        put = torch.Tensor.add_ if len(ctx.rows) > 1 else torch.Tensor.copy_
        stored = ctx.like[1][1]                  # lora_A's dtype, which a_cat's rows pass through
        row = sum(ctx.rows)
        for n, e in zip(reversed(ctx.rows), reversed(ctx.expert_ids)):
            s = slice(row - n, row)
            row -= n
            g = _scaled(grad_out[s], ctx.scaling)
            if grad_B is not None:
                put(grad_B[e], g.t().mm(h[s]).to(grad_B.dtype))
            if grad_a is not None or grad_A is not None:
                b = lora_B[e].to(ctx.dtype)
                # a [1, 1] hidden product counts as column-major, and MmBackward0 then swaps the operands, which can round differently
                gh = b.t().mm(g.t()).t() if n == ctx.rank == 1 else g.mm(b)
                if grad_A is not None:
                    put(grad_A[e], gh.t().mm(a_cat[s].to(stored).to(ctx.dtype)).to(grad_A.dtype))
                if grad_a is not None:
                    put(grad_a[s], gh.mm(lora_A[e].to(ctx.dtype)).to(stored).to(grad_a.dtype))
        return grad_a, grad_A, grad_B, None, None, None


def _lora_delta_grouped_loop(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
    """The delta one expert at a time: the path a call takes when padding would not fit (``lora_delta_grouped``). One autograd
    node (:class:`_LoopDelta`), with the output and gradient bytes of :func:`_lora_delta_loop_reference`. A tensor ``scaling``
    may want a gradient of its own, so such a call runs that body itself."""
    if torch.is_tensor(scaling):
        return _lora_delta_loop_reference(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    # One materialisation, not one per group: `enumerate` over a device tensor syncs on every element.
    eids_h = expert_ids if isinstance(expert_ids, (list, tuple)) else expert_ids.tolist()
    groups = [(int(sizes[g]), int(e)) for g, e in enumerate(eids_h) if int(sizes[g]) > 0]
    if not groups:
        return None                          # no rows, no delta tensor
    rows, eids = zip(*groups)
    return _LoopDelta.apply(a_cat, lora_A, lora_B, rows, eids, scaling)


@dataclass(frozen=True, init=False)
class ExpertRowOrder:
    """Immutable placement of packed base rows, independent of logical adapter IDs."""

    order: tuple[int, ...]
    inverse: tuple[int, ...]

    def __init__(self, order):
        object.__setattr__(self, 'order', tuple(order))
        n = len(self.order)
        if not n or any(type(e) is not int for e in self.order) or sorted(self.order) != list(range(n)):
            raise ValueError("expert order must be a permutation of all logical IDs")
        inverse = [0] * n
        for slot, logical in enumerate(self.order):
            inverse[logical] = slot
        object.__setattr__(self, 'inverse', tuple(inverse))

    @classmethod
    def from_counts(cls, tokens, hits=None):
        """Sort by window hits then tokens when hits are available. Ties use logical ID."""
        if hits is None:
            hits = [0] * len(tokens)
        if len(hits) != len(tokens) or any(v < 0 for v in (*tokens, *hits)):
            raise ValueError("invalid profile counts")
        return cls(sorted(range(len(tokens)), key=lambda e: (-int(hits[e]), -int(tokens[e]), e)))

    def slots(self, ids):
        ids = tuple(ids)
        if any(type(e) is not int or not 0 <= e < len(self.order) for e in ids):
            raise ValueError("invalid logical expert ID")
        return [self.inverse[e] for e in ids]

    def plan(self, ids, limit):
        """Minimal same-width row count in at most limit contiguous half-open intervals."""
        if type(limit) is not int or limit < 1:
            raise ValueError("at least one interval is required")
        rows = sorted(set(self.slots(ids)))
        if not rows:
            return []
        gaps = [(b - a - 1, j + 1) for j, (a, b) in enumerate(zip(rows, rows[1:])) if b > a + 1]
        cuts = sorted(idx for _, idx in sorted(gaps, reverse=True)[:limit - 1])
        return [(rows[a], rows[b - 1] + 1) for a, b in zip([0] + cuts, cuts + [len(rows)])]


def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids,
                       lora_A=None, lora_B=None, weights_fn=None, scaling=1.0,
                       dgrad_kernel=True, *, frozen_expert_ids=None):
    """Frozen 4-bit projection through the fused kernel **plus** the trainable
    low-rank delta, returned pre-activation so callers can apply SwiGLU after.

    Optional frozen_expert_ids select physical slots for the packed base and its
    input gradient only. LoRA and grouped rows retain logical expert order.

    This is the composition the forward-only kernel could not express:
    ``W x`` fused and differentiable w.r.t. ``x``, ``B(Ax)`` differentiable
    w.r.t. ``A`` and ``B``, summed before any nonlinearity.
    """
    if (lora_A is None) != (lora_B is None):
        raise ValueError("supply both LoRA matrices or neither for a frozen projection")
    physical = expert_ids if frozen_expert_ids is None else frozen_expert_ids
    if frozen_expert_ids is not None and (len(physical) != len(sizes) or len(physical) != len(expert_ids)
                                          or any(type(x) is not int or not 0 <= x < packed.shape[0] for x in physical)):
        raise ValueError("invalid frozen expert slots")
    out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, physical,
                                  weights_fn=weights_fn, dgrad_kernel=dgrad_kernel)
    if lora_A is None:
        return out
    delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    return out + delta.to(out.dtype)
