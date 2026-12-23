# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU reference for an UNPADDED grouped-LoRA delta: one expert's rows are one segment, and no row is padded (#595, #598).

A pure-torch reference, not a fast path: it says what a segmented kernel must compute, and the tests hold today's paths to it.
No shipped code calls it.

For a segment of rows ``[s, e)`` that belongs to expert ``i``, with ``x`` in the adapters' dtype and ``c`` the scaling::

    forward    h = round(x @ A_i^T)          d   = round(h @ B_i^T) * c
    backward   gh = round((c * g) @ B_i)     gx  = round(gh @ A_i)
               gA_i += gh^T @ x              gB_i += (c * g)^T @ h

``round`` is one rounding from fp32 to the adapters' dtype, where today's ``bmm``s round. The adapter gradients are accumulated in
fp32 over the expert's segments in row order and rounded once at the end.

``tile_rows`` cuts every segment into tiles of at most that many rows. That is the shape a compiled kernel needs, and it is where
an expert's gradient stops being one product: each tile gives a partial and the partials must be summed. Here they are summed in
row order. A kernel that sums them another way (atomics) can differ in the last places from run to run.

Between forward and backward it keeps the input rows by alias and ``h`` ``[T, r]``: no padded block, and no per-row copy of an
expert's matrices.
"""
import torch


def segments(sizes, expert_ids, tile_rows=None):
    """``(start, rows, expert)`` per segment, in row order. Empty groups have none; ``tile_rows`` cuts the long ones."""
    out, start = [], 0
    for n, e in zip(sizes, expert_ids):
        n = int(n)
        step = int(tile_rows) if tile_rows else max(n, 1)
        out += [(start + o, min(step, n - o), int(e)) for o in range(0, n, step)]
        start += n
    return out


class _SegmentedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, lora_A, lora_B, segs, scaling):
        dt, x = lora_A.dtype, a_cat.to(lora_A.dtype).float()
        h = torch.empty(a_cat.shape[0], lora_A.shape[1], dtype=dt)
        d = torch.empty(a_cat.shape[0], lora_B.shape[1], dtype=dt)
        for s, n, e in segs:
            h[s:s + n] = x[s:s + n] @ lora_A[e].float().T
            d[s:s + n] = h[s:s + n].float() @ lora_B[e].float().T
        ctx.save_for_backward(a_cat, lora_A, lora_B, h)
        ctx.segs, ctx.scaling = segs, scaling
        return d if scaling == 1 else d * scaling

    @staticmethod
    def backward(ctx, g):
        a_cat, lora_A, lora_B, h = ctx.saved_tensors
        dt, x = lora_A.dtype, a_cat.to(lora_A.dtype).float()
        g = (g if ctx.scaling == 1 else g * ctx.scaling).float()
        gx = torch.empty(a_cat.shape, dtype=dt)
        gA, gB = torch.zeros(lora_A.shape), torch.zeros(lora_B.shape)          # fp32; an unrouted expert's stay zero
        for s, n, e in ctx.segs:
            gh = (g[s:s + n] @ lora_B[e].float()).to(dt).float()
            gx[s:s + n] = gh @ lora_A[e].float()
            gA[e] += gh.T @ x[s:s + n]
            gB[e] += g[s:s + n].T @ h[s:s + n].float()
        return gx.to(a_cat.dtype), gA.to(dt), gB.to(dt), None, None


def lora_delta_segmented_ref(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0, tile_rows=None):
    """``lora_delta_grouped``'s contract (rows sorted by group, ``lora_A`` ``[E, r, K]``, ``lora_B`` ``[E, N, r]``), unpadded.
    CPU tensors only; ``None`` when no row is routed. ``expert_ids`` may repeat: that expert's gradient is the sum."""
    if a_cat.device.type != "cpu":
        raise ValueError("lora_delta_segmented_ref is a CPU reference")
    if sum(int(n) for n in sizes) != a_cat.shape[0]:
        raise ValueError("sizes must cover every row of a_cat")
    segs = segments(sizes, expert_ids, tile_rows)
    return _SegmentedDelta.apply(a_cat, lora_A, lora_B, segs, scaling) if segs else None


def scratch_bytes(sizes, K, N, r, itemsize):
    """Bytes of row-shaped buffers one delta call works in, per layout, from the group sizes alone.

    ``single`` and ``bucketed`` are the padded input and output blocks; ``segmented`` is the same two at the real rows; ``per_row``
    adds a copy of the row's own ``A`` and ``B`` for every row, as GPT-OSS's fused path gathered them before #612; ``distinct`` is
    one copy of each present expert's matrices, which is all the segmented form reads. Arithmetic, not a measured peak."""
    from nf4_qlora import _bucket_groups, _pad_buckets
    rows = [int(n) for n in sizes if int(n) > 0]
    total, wide, pair = sum(rows), (K + N) * itemsize, r * (K + N) * itemsize
    bucketed = sum(_bucket_groups(b) * b[1] for b in _pad_buckets(rows)[1])
    return {"single": len(rows) * max(rows) * wide, "bucketed": bucketed * wide, "segmented": total * wide,
            "per_row": total * (wide + pair), "distinct": len(rows) * pair}
