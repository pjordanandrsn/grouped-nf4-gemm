# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""PROTOTYPE, off by default: a fused NF4 training call whose group sizes never reach the host (#596, experts4bit-qlora#2287).

Today a caller reads the router's per-expert counts back to the host, and every later step takes its shapes from them: the tile
tables, the launch grids, the LoRA delta's padded block. That read waits for the GPU to finish everything queued before it. This
path keeps the counts on the device and takes every shape from two numbers the host already has, the routed rows ``R`` and the
experts ``E``. For tiles of ``W`` rows, ``ceil(R / W) + E`` tiles hold any split of ``R`` rows over ``E`` experts, so tables and
buffers have that fixed size and the unused tiles hold 0 rows.

What that costs: the frozen forward skips the unused tiles, the input-gradient kernel decodes them for nothing, and the delta always
works on about ``R + E * W`` rows.

Use, with ``GNF4_DEVICE_ROUTES=1``::

    routes = device_routes(router_indices.reshape(-1), E)      # one per layer pass; both projections share it
    a_cat = hidden.index_select(0, routes.order // k)
    out = fused_grouped_lora_device(a_cat, packed, absmax, routes, lora_A, lora_B, weights_fn=..., scaling=...)

It always takes the fused kernels, on every card. There is no fallback: a problem they cannot run raises in the forward. The module is
not in the wheel, and nothing shipped calls it. One RTX 5090 reading, on a stack of layers with no model: 0.92 of the step time of
route-plan reuse at 4,096 tokens, and 1.10 (bf16 adapters) or 1.00 (fp32) at 512. ``bench/device-routes/RESULTS-grt.md`` has the limits.
"""
import os

import torch

from nf4_grouped import _DGRAD_DEFAULT, _TILE_D_DEFAULT, dgrad_4bit_grouped, dgrad_eligible, gemm_4bit_grouped_captured
from nf4_qlora import _scaled

_HEIGHTS = (16, 32, 64)     # one height serves both kernels and the delta; at 128 the delta's fixed padding costs more than the kernels gain


def device_routes_enabled() -> bool:
    return os.environ.get("GNF4_DEVICE_ROUTES", "0").strip() == "1"


class DeviceRoutes:
    """Which rows belong to which expert, as device tensors cut into ``n_tiles`` tiles of at most ``height`` rows of one expert.

    ``order`` ``[R]`` sorts the routed rows by expert. ``tiles`` is ``(first row, rows, expert)`` per tile, live tiles first in
    expert order, then unused ones with 0 rows. ``flat`` ``[R]`` is where each sorted row sits in ``n_tiles * height`` padded rows."""

    def __init__(self, expert_ids, n_experts: int):
        ids, dev = expert_ids.to(torch.int64), expert_ids.device
        self.n_rows, self.n_experts = ids.numel(), int(n_experts)
        # _prefill_block_m_cost's rule at the tile count that is always enough; ties go to the taller tile
        self.height = h = min(_HEIGHTS, key=lambda w: (self.budget(w) * (_TILE_D_DEFAULT + w), -w))
        self.n_tiles = self.budget(h)
        self.order = torch.argsort(ids, stable=True)
        counts = torch.zeros(self.n_experts, dtype=torch.int64, device=dev).scatter_add_(0, ids, torch.ones_like(ids))
        row_off = torch.cumsum(counts, 0) - counts
        tiles = (counts + h - 1) // h
        tile_off = torch.cumsum(tiles, 0) - tiles
        j = torch.arange(self.n_tiles, device=dev)
        # The last expert whose first tile is at or before j. An empty expert shares its first tile with the next one and is never
        # last there; past the last live tile it is the last expert, with no rows left.
        e = torch.searchsorted(tile_off, j, right=True) - 1
        done = (j - tile_off.index_select(0, e)) * h
        rows = (counts.index_select(0, e) - done).clamp_(0, h)
        self.tiles = (row_off.index_select(0, e) + done).to(torch.int32), rows.to(torch.int32), e.to(torch.int32)
        self.expert_of_tile = e
        self.flat = torch.arange(self.n_rows, device=dev) + (tile_off * h - row_off).index_select(0, ids.index_select(0, self.order))

    def budget(self, height: int) -> int:
        """Enough tiles for any split of the rows over the experts: ``sum(ceil(c / h)) <= ceil(R / h) + E``."""
        return -(-self.n_rows // height) + self.n_experts


def device_routes(expert_ids, n_experts: int) -> DeviceRoutes:
    """The routes of one layer pass from the router's flat expert ids ``[R]``, every id in ``[0, n_experts)``. Reads nothing."""
    if not device_routes_enabled():
        raise RuntimeError("device routes are a prototype: set GNF4_DEVICE_ROUTES=1 to use them")
    return DeviceRoutes(expert_ids, n_experts)


def _refuse_second_gradient():
    if torch.is_grad_enabled():                                            # create_graph=True
        raise RuntimeError("create_graph=True is not supported by the device routes: second gradients would be wrong (#640). Use "
                           "nf4_qlora.fused_grouped_lora with dgrad_kernel=False")


class _FrozenDeviceRouted(torch.autograd.Function):
    """``FusedGroupedNf4`` on a device table: the fused forward, and the fused input gradient at backward. ``weights_fn`` as there."""

    @staticmethod
    def forward(ctx, a_cat, packed, absmax, routes, weights_fn):
        out = gemm_4bit_grouped_captured(a_cat.contiguous(), packed, absmax, *routes.tiles, block_m=routes.height)
        why = dgrad_eligible(out, packed, absmax)
        if why is not None:
            raise ValueError(f"device routes have no fallback for the input gradient: {why}")
        ctx.routes = routes
        ctx.weights_fn = weights_fn or (lambda: (packed, absmax))          # a caller that evicts storage passes its own
        return out

    @staticmethod
    def backward(ctx, g):
        _refuse_second_gradient()
        packed, absmax = ctx.weights_fn()
        ids = torch.arange(packed.shape[0], dtype=torch.int32, device=g.device)
        config = (ctx.routes.height,) + _DGRAD_DEFAULT[1:]
        return dgrad_4bit_grouped(g, packed, absmax, None, ids, config, tiles=ctx.routes.tiles), None, None, None, None


class _TiledDelta(torch.autograd.Function):
    """``_CompactBucketedDelta`` with fixed tiles in place of buckets. An expert's rows can span tiles, so its adapter gradient is a
    sum of tile partials: a product with the 0/1 matrix ``[E, tiles]`` in fp32, which has no atomics."""

    @staticmethod
    def forward(ctx, a_cat, lora_A, lora_B, routes):
        t, height, flat, owner, dt = routes.n_tiles, routes.height, routes.flat, routes.expert_of_tile, lora_A.dtype
        x = torch.zeros(t * height, a_cat.shape[1], dtype=dt, device=a_cat.device).index_copy_(0, flat, a_cat.to(dt))
        h = torch.bmm(x.view(t, height, -1), lora_A.index_select(0, owner).transpose(1, 2))
        del x
        d = torch.bmm(h, lora_B.index_select(0, owner).transpose(1, 2))
        ctx.save_for_backward(a_cat, lora_A, lora_B, h, flat, owner)
        return d.view(t * height, -1).index_select(0, flat)

    @staticmethod
    def backward(ctx, g):
        _refuse_second_gradient()                                          # `h` is a constant to autograd
        a_cat, lora_A, lora_B, h, flat, owner = ctx.saved_tensors
        t, height, _ = h.shape
        mine = (owner == torch.arange(lora_A.shape[0], device=owner.device)[:, None]).float()       # [E, tiles]

        def per_expert(partial, like):
            return (mine @ partial.reshape(t, -1).float()).view_as(like).to(like.dtype)
        gd = g.new_zeros(t * height, g.shape[1]).index_copy_(0, flat, g).view(t, height, -1)
        gh = torch.bmm(gd, lora_B.index_select(0, owner))
        gB = per_expert(torch.bmm(gd.transpose(1, 2), h), lora_B) if ctx.needs_input_grad[2] else None
        del gd
        gA = gx = None
        if ctx.needs_input_grad[1]:
            x = torch.zeros(t * height, a_cat.shape[1], dtype=h.dtype, device=h.device).index_copy_(0, flat, a_cat.to(h.dtype))
            gA = per_expert(torch.bmm(gh.transpose(1, 2), x.view(t, height, -1)), lora_A)
            del x
        if ctx.needs_input_grad[0]:
            gx = torch.bmm(gh, lora_A.index_select(0, owner)).view(t * height, -1).index_select(0, flat).to(a_cat.dtype)
        return gx, gA, gB, None


def lora_delta_device(a_cat, lora_A, lora_B, routes, scaling=1.0):
    """``lora_delta_grouped`` on device routes."""
    return _scaled(_TiledDelta.apply(a_cat, lora_A, lora_B, routes), scaling)


def fused_grouped_lora_device(a_cat, packed, absmax, routes, lora_A=None, lora_B=None, weights_fn=None, scaling=1.0):
    """:func:`nf4_qlora.fused_grouped_lora` on device routes."""
    if os.environ.get("GNF4_TRAIN_GEMM", "auto").strip().lower() not in ("auto", "fused"):
        raise ValueError("device routes run the fused kernels only; unset GNF4_TRAIN_GEMM or GNF4_DEVICE_ROUTES")
    if a_cat.shape[0] != routes.n_rows or packed.shape[0] != routes.n_experts:
        raise ValueError(f"{a_cat.shape[0]} rows and {packed.shape[0]} experts, but the routes hold {routes.n_rows} and {routes.n_experts}")
    out = _FrozenDeviceRouted.apply(a_cat, packed, absmax, routes, weights_fn)
    return out if lora_A is None else out + lora_delta_device(a_cat, lora_A, lora_B, routes, scaling).to(out.dtype)
