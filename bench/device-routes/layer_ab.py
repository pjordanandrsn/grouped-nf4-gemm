# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""#596: is a training step faster when the group sizes never reach the host? No model: a stack of fused MoE layers at Qwen3-30B-A3B's
per-layer shape on made-up routing, checkpointed, forward then backward, the three arms side by side.

    python layer_ab.py --out FILE            on a GPU
    python layer_ab.py --out FILE --smoke    small, on a CPU through Triton's interpreter: wiring only, never a reading

Arms:
    host     the counts are read once per layer pass, in the forward and in the recompute: experts4bit-qlora's default
    reuse    the forward's sizes are kept for the recompute, so one read a layer is left: its E4B_ROUTE_PLAN_REUSE=1
    device   device routes, kept for the recompute: no read

``device`` against ``reuse`` is what the prototype adds; ``reuse`` against ``host`` needs no kernel change. Each layer's read waits for the
layers queued before it. 4,096 tokens is a packed row; 512 is a short batch, where the device waits for the host more and the prototype's
fixed padding weighs most.
"""
import argparse
import json
import os
import statistics
import time

os.environ["GNF4_DEVICE_ROUTES"] = "1"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--reps", type=int, default=12)
a = ap.parse_args()
if a.smoke:
    os.environ["TRITON_INTERPRET"] = "1"

import torch                                                                       # noqa: E402
import torch.utils.checkpoint as ckpt                                              # noqa: E402

import nf4_grouped                                                                 # noqa: E402
from nf4_device_routes import device_routes, fused_grouped_lora_device             # noqa: E402
from nf4_pack_ref import make_stack                                                # noqa: E402
from nf4_qlora import LORA_PATH_STATS, fused_grouped_lora                          # noqa: E402

CUDA = torch.cuda.is_available()
if not CUDA and not a.smoke:
    raise SystemExit("needs CUDA (or --smoke)")
dev = "cuda" if CUDA else "cpu"
E, TOPK, HID, INTER, RANK = (6, 2, 64, 64, 4) if a.smoke else (128, 8, 2048, 768, 16)
TOKENS, LAYERS, REPS = ((24,), 2, 1) if a.smoke else ((4096, 512), a.layers, a.reps)
ARMS = ("host", "reuse", "device")
if a.smoke:                                     # the interpreter does not run the register-LUT loop (test_interp_contract.py)
    nf4_grouped.HAS_TL_GATHER, nf4_grouped._ALLOW_UNVERIFIED_V5 = False, True


def sync():
    if CUDA:
        torch.cuda.synchronize()


def stack(N, K, seed):
    """E experts' packed weights. On the full shape one packed expert is repeated: values do not matter to the time."""
    B, A = make_stack(E if a.smoke else 1, N, K, seed=seed)
    return (B if a.smoke else B.repeat(E, 1, 1)).to(dev), (A if a.smoke else A.repeat(E, 1, 1)).to(dev)


GATE_UP, DOWN = stack(2 * INTER, HID, 0), stack(HID, INTER, 1)


class Layer(torch.nn.Module):
    def __init__(self, seed, dtype, tokens):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def p(*s):
            return torch.nn.Parameter((torch.randn(*s, generator=g) * 0.02).to(dev, dtype))
        self.guA, self.guB, self.dnA, self.dnB = p(E, RANK, HID), p(E, 2 * INTER, RANK), p(E, RANK, INTER), p(E, HID, RANK)
        hot = torch.arange(1, E + 1).float().pow(-0.7)[torch.randperm(E, generator=g)]
        self.ids = torch.multinomial(hot.expand(tokens, E), TOPK, generator=g).to(dev).reshape(-1)
        self.kept, self.reads = None, 0

    def plan(self, arm):
        kept, self.kept = self.kept, None                                   # the recompute takes what its forward left
        if kept is not None:
            return kept
        if arm == "device":
            made = device_routes(self.ids, E)
        else:
            order = torch.argsort(self.ids, stable=True)
            counts = torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, self.ids, torch.ones_like(self.ids)).tolist()
            self.reads += 1
            made = order, [n for n in counts if n], [e for e, n in enumerate(counts) if n]
        if arm != "host":
            self.kept = made
        return made

    def forward(self, x, arm):
        plan = self.plan(arm)
        order = plan.order if arm == "device" else plan[0]

        def lin(z, W, A, B):
            if arm == "device":
                return fused_grouped_lora_device(z, *W, plan, A, B)
            return fused_grouped_lora(z, *W, *plan[1:], A, B)
        gate, up = lin(x.index_select(0, order // TOPK), GATE_UP, self.guA, self.guB).chunk(2, dim=-1)
        out = lin(torch.nn.functional.silu(gate) * up, DOWN, self.dnA, self.dnB)
        return x + torch.zeros_like(out).index_copy(0, order, out).view(len(x), TOPK, HID).sum(1) / TOPK      # token order, no atomics


def step(net, x, arm):
    for p in net.parameters():
        p.grad = None
    for layer in net:
        layer.kept, layer.reads = None, 0
    sync()
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    h = x.clone().requires_grad_(True)
    for layer in net:
        h = ckpt.checkpoint(layer, h, arm, use_reentrant=False)
    h.float().pow(2).mean().backward()
    host = time.perf_counter() - t0
    sync()
    wall = time.perf_counter() - t0
    assert sum(layer.reads for layer in net) == {"host": 2, "reuse": 1, "device": 0}[arm] * len(net)
    return {"ms": wall * 1e3, "host_ms": host * 1e3, "peak": torch.cuda.max_memory_allocated() if CUDA else 0}


res = {"smoke": a.smoke, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if CUDA else "cpu", "layers": LAYERS, "cells": []}
for tokens in TOKENS:
    for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        net = torch.nn.ModuleList(Layer(s, dtype, tokens) for s in range(LAYERS))
        x = (torch.randn(tokens, HID, generator=torch.Generator().manual_seed(9)) * 0.5).to(dev, torch.bfloat16)
        cell, ref = {"tokens": tokens, "adapters": name, "grad_cos_min": {}}, None
        for arm in ARMS:                                                    # uncounted: compiles and fills every memo
            before = dict(LORA_PATH_STATS)
            step(net, x, arm)
            cell[arm] = {"delta_paths": {q: v - before[q] for q, v in LORA_PATH_STATS.items() if v != before[q]}}
            grads = [p.grad.float().flatten() for p in net.parameters()]
            ref = ref or grads
            cell["grad_cos_min"][arm] = min(float(torch.nn.functional.cosine_similarity(u, v, dim=0)) for u, v in zip(ref, grads))
        del ref, grads
        got = {arm: [] for arm in ARMS}
        for i in range(REPS):
            for arm in ARMS[i % 3:] + ARMS[:i % 3]:
                got[arm].append(step(net, x, arm))
        for arm, v in got.items():
            cell[arm] |= {f: statistics.median(q[f] for q in v) for f in ("ms", "host_ms")} | {"peak": max(q["peak"] for q in v)}
            cell[arm]["ms_all"] = [round(q["ms"], 3) for q in v]
        cell["device_over_reuse"], cell["reuse_over_host"] = (statistics.median(p["ms"] / q["ms"] for p, q in zip(got[m], got[n]))
                                                              for m, n in (("device", "reuse"), ("reuse", "host")))
        res["cells"].append(cell)
        print("LAYER_AB " + json.dumps(cell), flush=True)
with open(a.out, "w") as f:
    json.dump(res, f, indent=1)
