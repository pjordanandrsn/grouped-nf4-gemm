# How do I run paged decode attention over an FP8 KV cache for a quantized MoE serving path, with sliding windows, attention sinks and a custom scale?
<!-- summary: fp8_paged_decode_attention runs paged flash-decode over an E4M3 KV cache with windows, sinks and a custom scale; the fp8 compute path is supported on sm_89+, the f32 path (the sm_80–sm_88 default) since #319's close. -->

Use `fp8_paged_attn.fp8_paged_decode_attention` from `grouped-nf4-gemm`. It is a Triton kernel for a quantized MoE serving path: it runs paged decode attention over an FP8 KV cache. It takes sliding windows (`window`), attention sinks (`sinks`) and a custom scale (`sm_scale`).

It is checked against a pure-torch reference, `fp8_paged_attn.paged_attn_ref`. The package also has the KV quantize and pack functions (`fp8_kv`) and the decode glue kernels (`int4_b32`).

## Symptoms

- The 4-bit MoE keeps its expert weights small, but the bf16 KV cache and its attention kernel now dominate the decode step and the VRAM budget.
- You need one paged decode kernel for Granite (custom attention scale), Gemma-4 (sliding layers beside full layers, two KV geometries in one pool) and gpt-oss (attention sinks), not a kernel per model.
- The non-GEMM part of the step is a tail of small launches: RMSNorm, residual add, rotary, router softmax and top-k.

## Why it happens

At batch-1 decode, no kernel is limited by compute. Each one costs a launch plus a read. A bf16 copy of an fp8 cache adds the round trip that fp8 storage was meant to remove.

So this kernel decodes E4M3 as it reads the cache, without a bf16 copy. Its grid runs over (sequence, KV head, split). A per-query-head grid would re-read shared K/V heads.

## Which project solves it

`grouped-nf4-gemm` provides the paged attention kernel, its reference, the FP8 KV functions, the KV row pool (`row_pool.RowPool`) and the decode glue.

[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora) ([PyPI](https://pypi.org/project/experts4bit-qlora/)) serves models with them. It handles KV allocation, block tables, batching and model wiring.

## Install

Install the kernel package:

```bash
pip install grouped-nf4-gemm
```

Linux, NVIDIA GPU sm_80 or newer, `triton>=3.4` (Linux-only distribution), `torch>=2.8` (pre-releases accepted); CI tests Python 3.11. The fp8 compute path needs sm_89 or newer; sm_80–sm_88 take the f32 path, supported since #319's close (below). `fp8_kv` and `paged_attn_ref` are pure torch. Through the model consumer:

```bash
pip install "experts4bit-qlora[fast]"
```

## Two compute paths, two capability entries

The kernel has two numerical paths, and both are supported. [`capabilities.json`](../capabilities.json) lists them as two entries. The fp8 path is the default on sm_89 and newer cards, when the requirements in the table are met. The f32 path is the default on sm_80–sm_88, and the fallback otherwise.

| path | entry in `capabilities.json` | who takes it | requirements (the predicate is `fp8_paged_attn.fp8_compute_unsupported`; the default selector and the path's own asserts share it) | measured on | status |
|---|---|---|---|---|---|
| **fp8 compute** (`compute="fp8"`; the default where it can run) | `fp8-paged-attention-fp8-compute` | sm_89+ with `GNF4_ATTN_COMPUTE` unset and every constraint passing; any explicit fp8 request (never downgraded: the asserts refuse instead) | sm_89 or newer; `v_groups == 1`; `k_groups` in (1, 2, 4, 8, 16); `head_dim // k_groups >= 32`; `q` bf16/fp16; split branch: `ktile >= 32` when supplied; packed branch (`pack_heads=True`): `block_tokens * n_kv_heads >= 32` | RTX 5090 (sm_120) only — sm_89 and sm_90 meet the requirement, no registered cell was run there (claims `gnf4.serve.fp8-paged-attn-windows-sinks-scale`, `gnf4.serve.m3-defaults-on`, both measured) | supported |
| **f32 compute** (`compute="f32"`, split or packed kernel) | `fp8-paged-attention-f32-compute` | sm_80–sm_88 by default; sm_89+ whenever a constraint above fails with the env unset; every explicit `GNF4_ATTN_COMPUTE=f32` / `compute="f32"` on any card | sm_80 or newer | RTX A2000 (sm_86) and RTX 5090 (sm_120), 2026-09-21, arms pinned to the mode they name (claim `gnf4.serve.f32-arms-ran-fp8`, measured) | supported — [#319](https://github.com/pjordanandrsn/grouped-nf4-gemm/issues/319) is closed: its failures were the shape arms running the fp8 kernel while judged at the f32 tolerance, never a defect in these kernels (the earlier claim `gnf4.open.f32-compute-modes-triton34` is **retired**) |

Request a path with `compute="f32"|"fp8"` or `GNF4_ATTN_COMPUTE`. Then read `compute_counts()` to see which path actually ran. An explicit fp8 request is never downgraded. It fails an assertion instead.

## Smallest correct example

This block runs on CPU. It packs a paged KV pool, runs the reference and checks it against plain attention over the dequantized values.

```python
# CPU-only (pure torch; no GPU, no triton)
import torch
from fp8_kv import quantize_kv_fp8, dequant_kv_fp8_ref, pack_kv_block, kv_block_bytes
from fp8_paged_attn import paged_attn_ref

BT, H_KV, H_Q, D, T = 16, 2, 4, 64, 40            # 16-token blocks, GQA 2:1, 40 live tokens
n_blk = (T + BT - 1) // BT
row = kv_block_bytes(BT, H_KV, D)                  # fp8 payload + fp32 scales per block
k_pool = torch.zeros(n_blk * row, dtype=torch.uint8)
v_pool = torch.zeros(n_blk * row, dtype=torch.uint8)
kt, vt = torch.randn(n_blk * BT, H_KV, D), torch.randn(n_blk * BT, H_KV, D)
table = torch.tensor([[2, 0, 1]], dtype=torch.int32)   # block table, permuted on purpose
kd, vd = [], []
for i in range(n_blk):
    r = int(table[0, i])
    qk, sk = quantize_kv_fp8(kt[i * BT:(i + 1) * BT]); pack_kv_block(qk, sk, k_pool[r * row:(r + 1) * row])
    qv, sv = quantize_kv_fp8(vt[i * BT:(i + 1) * BT]); pack_kv_block(qv, sv, v_pool[r * row:(r + 1) * row])
    kd.append(dequant_kv_fp8_ref(qk, sk, dtype=torch.float32))
    vd.append(dequant_kv_fp8_ref(qv, sv, dtype=torch.float32))
q = torch.randn(1, H_Q, D).to(torch.bfloat16)      # one decode token for one sequence
lens = torch.tensor([T], dtype=torch.int32)
out = paged_attn_ref(q, k_pool, v_pool, table, lens, n_kv_heads=H_KV, head_dim=D)  # [1, H_Q, D]

k = torch.cat(kd)[:T].permute(1, 0, 2); v = torch.cat(vd)[:T].permute(1, 0, 2)      # [H_KV, T, D]
qq = q[0].float().view(H_KV, H_Q // H_KV, D)
w = torch.softmax(torch.einsum("hgd,htd->hgt", qq, k) * D ** -0.5, dim=-1)
want = torch.einsum("hgt,htd->hgd", w, v).reshape(1, H_Q, D)
torch.testing.assert_close(out.float(), want, rtol=1e-2, atol=1e-2)
```

On a GPU, run the kernel against the reference and record which compute mode ran.

```python
# GPU (sm_89+ for the fp8 compute default) + triton; sm_80-sm_88 take the f32 path,
# supported: #319 closed as a mislabelled test arm (claim gnf4.serve.f32-arms-ran-fp8)
import torch
from fp8_paged_attn import (fp8_paged_decode_attention, paged_attn_ref,
                            paged_attn_available, compute_counts)
# build q, k_pool, v_pool, table, lens, H_KV, D exactly as in the CPU block
assert paged_attn_available()
before = compute_counts()
got = fp8_paged_decode_attention(q.cuda(), k_pool.cuda(), v_pool.cuda(),
                                 table.cuda(), lens.cuda(),
                                 n_kv_heads=H_KV, head_dim=D, window=0, sinks=None)
mode = "fp8" if compute_counts()["fp8"] > before["fp8"] else "f32"   # what ran, not what was asked
want = paged_attn_ref(q, k_pool, v_pool, table, lens, n_kv_heads=H_KV, head_dim=D)
tol = 1.5e-1 if mode == "fp8" else 2e-2          # the suite's per-mode bounds
torch.testing.assert_close(got.cpu().float(), want.float(), rtol=tol, atol=tol)
print("compute mode:", mode)
```

## Expected result

The CPU block passes: the packed pool reproduces attention over the dequantized K/V to bf16 output precision. The GPU block prints the compute mode that ran and passes its bound.

- `window=W` restricts each query to the last `W` keys.
- `sinks` is an `[H_q]` fp32 tensor. It adds one logit per query head to the softmax denominator, with no value. This is the gpt-oss `s_aux` convention.
- `sm_scale` replaces `D ** -0.5`.

`paged_attn_ref` accepts the same three options.

## Supported scope

- **Inputs.** `q [B, H_q, D]` in bf16 or fp16, one decode token per sequence. `k_pool` and `v_pool` are flat uint8 pools of 16-token packed rows, in the `fp8_kv.pack_kv_block` layout. `block_table [B, MAX_BLOCKS]` and `seq_lens [B]` are int32.
- **Sub-row key scales.** `k_groups` in (1, 2, 4, 8, 16).
- **Wider pools.** Pass `k_row_bytes`/`v_row_bytes` when the pool's stride is wider than this layer's row.
- **Writing the cache.** `fp8_kv.quantize_kv_fp8(x, group=None)` quantizes K/V. `fp8_kv.fp8_kv_append_t1(...)` appends one token in one launch and is capture-safe.
- **Decode glue kernels in `int4_b32`.** RMSNorm (`rmsnorm_rows`, `rmsnorm_resid_rows`), residual add (`scaled_resid_add_rows`), rotary (`rope_heads`) and the router epilogue (`router_epilogue`). The router epilogue does softmax then top-k, or top-k on logits with an optional bias.

## Limitations

- The fp8 path needs an sm_89 or newer card and the shapes in the table. It is measured only on an RTX 5090 card, not on Ada or Hopper.
- The fp8 path adds one e4m3 rounding on `q` and on `p`, so its tolerance is wider.
- The f32 path is measured on sm_86 and sm_120 and meets its tolerance on both.
- `pack_heads=True` falls back to the split kernel where its shared-memory demand exceeds the card. You get a one-time `RuntimeWarning`.
- This page shows only the kernel against `paged_attn_ref`. Fidelity of a served model (Granite, gpt-oss, Gemma-4) is measured in experts4bit-qlora, and those results are private. So are the results for the glue kernels used together.
- This is not a serving engine. It needs CUDA and Triton. `paged_attn_ref` is slow and meant for test sizes.

## Related

[`STATUS.md`](../STATUS.md) · [`claims.json`](../claims.json) · [`context-budgets.md`](../context-budgets.md) (KB/token, rung one only) · [`int4-decode-gemv.md`](int4-decode-gemv.md) · [`nf4-grouped-gemm-without-bf16-materialization.md`](nf4-grouped-gemm-without-bf16-materialization.md) · `kernel/test_fp8_paged_attn.py` · `kernel/test_fp8_kv.py`

## Evidence

Register: [`claims.json`](../claims.json). Measured, fp8 compute path: claim `gnf4.serve.fp8-paged-attn-windows-sinks-scale` (windows, sinks, scale and stride overrides; fp8-mode GPU suite on an RTX 5090), claim `gnf4.serve.m3-defaults-on` (both decode knobs on by default, capability-conditional, with a paired perplexity check). Measured, f32 compute path: claim `gnf4.serve.f32-arms-ran-fp8` (sm_86 and sm_120; it replaces `gnf4.open.f32-compute-modes-triton34`, which is **retired**). Measured-private, labelled: claim `gnf4.serve.decode-glue-kernels` (its own capability entry, `decode-glue-kernels`). The single-stream decode anchor, claim `gnf4.serve.decode-anchor-5090`, is a consumer-measured anchor of the serving class on a knob-off basis, not a measurement of this kernel, and is not cited as its evidence. Receipts: `kernel/RESULTS-m3-default-on.md`, `kernel/RESULTS-k8-fp8-compute-attn.md`, `kernel/RESULTS-m2-anchor-recert.md`.
