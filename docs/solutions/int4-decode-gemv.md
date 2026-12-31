# How do I run a single-token INT4 decode GEMV over routed MoE experts, and pack calibrated (GPTQ) weights for it?
<!-- summary: gemv_int4_b32 runs the batch-1 int4-b32 decode GEMV with exact integer accumulation, and gptq_pack_int4_b32 packs calibrated weights onto the same bytes; the served GEMV's throughput and the calibrated pack's quality are measured-private, while the small-M GEMM and the two opt-in GEMV variants are measured in public, and the split-K planner plans from (N, K) alone since K30 read its row-count term OFF. -->

Use the int4-b32 format of `grouped-nf4-gemm` for single-token decode. It has three parts:

- `int4_pack_ref.pack_int4_b32` packs a weight onto a uniform symmetric int4 grid, with one fp16 scale per 32 elements.
- `int4_b32.gemv_int4_b32` runs the decode GEMV on int8-quantised activations, with exact integer accumulation and split-K partials.
- `gptq_pack.gptq_pack_int4_b32` is the calibrated (GPTQ) pack. It chooses grid points against calibration activations and emits the byte-identical format.

## Symptoms

- At batch-1 decode the expert and attention projections are GEMVs (one row each), bound by weight bytes and launch count; a codebook gather per element (NF4's LUT) is the wrong inner loop for that regime.
- You want an INT4 format that unpacks arithmetically so the inner loop is integer multiply-accumulate, exact in int32.
- Round-to-nearest int4 on attention projections fails your perplexity gate, and you want a calibrated pack (GPTQ-style) that keeps the same bytes, scales and kernels.
- You need the same format under CUDA-graph capture for batched decode.

## Why it happens

NF4 is a non-uniform grid, so a GEMV pays a gather per weight before it can multiply. A uniform grid decodes as `(nibble - 8) * scale`. With int8 activations, the block dot product is then an exact int32 sum. Only the fp32 scale products and the final bf16 rounding are inexact.

Rounding each weight to its nearest grid point minimises weight error. That is not what a perplexity gate measures. GPTQ minimises the activation-weighted output error under `H = 2 X Xᵀ`. It pushes each column's residual into the columns that follow.

## Which project solves it

`grouped-nf4-gemm` owns the format: both packers and their reference decode, the GEMV, the grouped M-tile int4 GEMM against prebuilt tiles, and the split-K reduce.

[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora) ([PyPI](https://pypi.org/project/experts4bit-qlora/)) decides which projections use the format, runs the perplexity gate, and serves.

## Install

The kernel package alone is the minimum:

```bash
pip install grouped-nf4-gemm
```

Linux, NVIDIA GPU sm_80 or newer (the lane was tuned on sm_120, the primary serving target), `triton>=3.4` (Linux-only distribution), `torch>=2.8` (pre-releases accepted); CI tests Python 3.11. `int4_pack_ref` and `gptq_pack` are pure torch; `int4_b32` imports triton at module level. Through the model consumer:

```bash
pip install "experts4bit-qlora[fast]"
```

## Smallest correct example

On CPU: make the plain pack and the calibrated pack, and decode both with the reference.

```python
# CPU-only (pure torch; no GPU, no triton)
import torch
from int4_pack_ref import BLOCK, pack_int4_b32, dequant_int4_ref
from gptq_pack import HessianAccumulator, gptq_pack_int4_b32

N, K = 64, 256                                    # K % 32 == 0
w = torch.randn(N, K) * 0.1
packed, scales = pack_int4_b32(w)                 # [N, K//2] u8, [N, K//32] fp16
deq = dequant_int4_ref(packed, scales, N, K)      # [N, K] fp32
# round-to-nearest lands within half a grid step (scale rounded to fp16)
assert ((w - deq).abs() <= 0.51 * scales.float().repeat_interleave(BLOCK, dim=1)).all()

acc = HessianAccumulator(K)                       # accumulates H = 2 X X^T
x = torch.randn(1024, K) * torch.logspace(-1, 1, K)   # skewed input channels
acc.add(x)
p_cal, s_cal = gptq_pack_int4_b32(w, acc.H)       # same byte format, different grid points
assert p_cal.shape == packed.shape and p_cal.dtype == packed.dtype
assert s_cal.shape == scales.shape and s_cal.dtype == scales.dtype
d_cal = dequant_int4_ref(p_cal, s_cal, N, K)
err_rtn = (x @ (deq - w).t()).pow(2).mean().item()
err_cal = (x @ (d_cal - w).t()).pow(2).mean().item()
print("output MSE  rtn:", err_rtn, " calibrated:", err_cal)   # calibrated is expected lower
```

On a GPU: run the grouped decode GEMV against the fp32 reference of the same int4 values and int8 activations.

```python
# GPU (sm_80+) + triton
import torch
from int4_pack_ref import BLOCK, pack_int4_b32, dequant_int4_ref
from int4_b32 import quant_x_rows, gemv_int4_b32

E, N, K, R = 8, 256, 2048, 4
W = torch.randn(E, N, K) * 0.1
pk, sc = zip(*[pack_int4_b32(W[e]) for e in range(E)])
packed = torch.stack(pk).cuda().contiguous()      # [E, N, K//2] u8
scales = torch.stack(sc).cuda().contiguous()      # [E, N, K//32] fp16
eids = torch.tensor([5, 0, 5, 2], dtype=torch.int32, device="cuda")   # expert per row
x = (torch.randn(R, K) * 0.2).cuda().to(torch.bfloat16)

xq, xs = quant_x_rows(x)                          # int8 rows + fp32 per-32 scales
out = gemv_int4_b32(xq, xs, packed, scales, eids, N, K)   # [R, N] bf16

ref = torch.stack([
    (dequant_int4_ref(packed[int(e)].cpu(), scales[int(e)].cpu(), N, K).cuda()
     * (xq[i].float() * xs[i].repeat_interleave(BLOCK))[None, :]).sum(-1)
    for i, e in enumerate(eids)])
assert (out.float() - ref).abs().max() <= ref.abs().max() * 2 ** -7   # bf16 output rounding only
```

## Expected result

The CPU block passes its assertions and prints two output errors, one for each pack. On skewed channels, expect the calibrated one to be lower. The in-tree test asserts a margin over three regimes.

The GPU block returns a bf16 `[R, N]` tensor. It differs from the fp32 reference only by output rounding, because the integer accumulation is exact.

## Supported scope

- **Format.** A symmetric grid with levels -8..7, stored offset-binary, with even `k` in the low nibble. `packed [E, N, K//2]` is uint8 and `scales [E, N, K//32]` is fp16. `K % 32 == 0`.
- **Decode GEMV.** `int4_b32.quant_x_rows(x [R, K]) -> (int8 [R, K], fp32 [R, K//32])` quantises the activation rows. `int4_b32.reduce_partials(part, sk, R, N)` does the split-K reduce and the bf16 cast in one launch.
- **CUDA-graph capture.** `gemv_int4_b32(..., part=None)` accepts a preallocated partials buffer. For batched decode inside a captured graph, `int4_b32.gemm_int4_b32_grouped_captured(aq_sorted, as_sorted, packed, scales, t_row0, t_rows, t_group)` runs over tiles from `nf4_grouped.build_group_tiles_device`. Rows return sorted, and you scatter them by the inverse of `order`.
- **Calibration.** `gptq_pack.HessianAccumulator(in_features, device=None)` computes each batch's Gram where the activations are. It can keep the Hessian off-device (`device="cpu"`). Pass the Hessian to `gptq_pack_int4_b32(w, hessian, damp=0.01, blocksize=128)`.
- **Small-M GEMM.** `int4_smallm.gemm_int4_b32_smallm(x, packed, scales, ...)` runs `M <= 64` rows of one projection against the same bytes in one launch. The 16-row tile, for up to 16 rows, is as measured. The 32- and 64-row tiles above that are unmeasured here. Nothing in this package routes to it on its own.
- **Two opt-in variants, off by default.** `gemv_int4_b32(..., fused_reduce=True)` folds the split-K reduce into the GEMV's own launch. `int4_b32.gemv_int4_b32_grouped` serves several rows of one expert per program. Both are bitwise identical to the served GEMV. The first is not faster, and the second measured slower.
- **Decode glue kernels** also live in `int4_b32`. See [`fp8-paged-attention-for-moe-serving.md`](fp8-paged-attention-for-moe-serving.md).

## Limitations

- **Decode only.** Rows are single tokens. Prefill and training stay on the NF4 and MXFP4 paths.
- **Not for every projection.** The format stays off the `lm_head`. Dense attention shapes lose to bf16 in both the GEMV and small-M GEMM regimes.
- **Calibrated packing is a Qwen3-30B-A3B result.** The gate in experts4bit-qlora refused it on Mixtral and OLMoE.
- **Some results are private.** The served GEMV's throughput and the calibrated pack's quality were measured in real runs, but the records are private. The two findings above are notes on those private results. You cannot check any of them here. The small-M GEMM, the two opt-in variants and row invariance have public results (see Evidence).
- **Pack from source weights only.** Quantising onto an already-quantised grid compounds the cost.
- **Time under CUDA-graph replay, never eager.** Eager sweeps select against split-K.
- **Split-K is planned from (N, K) alone.** The planner's row-count term is off on every card (`SPLITK_R_TERM_MAX_SMS = 0`). Two cards plan the same split-K for the same call.
- **`int4_b32` cannot be imported without triton.** ROCm and XPU are not supported ([`PORTABILITY.md`](../PORTABILITY.md)).

## Related

[`STATUS.md`](../STATUS.md) · [`claims.json`](../claims.json) · [`nf4-grouped-gemm-without-bf16-materialization.md`](nf4-grouped-gemm-without-bf16-materialization.md) · [`native-mxfp4-moe-inference.md`](native-mxfp4-moe-inference.md) (`gemv_mxfp4_b32` shares this GEMV's plan) · `kernel/test_int4_b32.py` · `kernel/test_gptq_pack.py`

## Evidence

Register: [`claims.json`](../claims.json). Measured-private, labelled as such: claim `gnf4.serve.int4-b32-gemv` (dense and grouped decode cells, plus the M-tile GEMM), claim `gnf4.serve.gptq-pack-int4-b32` (calibrated attention packs on Qwen3-30B-A3B). Measured: claim `gnf4.kernel.k16-smallm-int4-gemm.5090.2026-09-19` (the small-M GEMM), claims `gnf4.kernel.k17-fused-splitk-gemv.5090.2026-09-21` and `gnf4.kernel.k18-grouped-expert-gemv.5090.2026-09-22` (the two opt-in variants), claims `gnf4.kernel.int4-gemv-row-invariant.5090.2026-09-24` and `gnf4.kernel.int4-grouped-gemm-reorder.5090.2026-09-24` (row-count invariance, `kernel/test_row_invariance_gpu.py`); the K14 refutation and the K15 comparator are claims `gnf4.kernel.k14-smallm-int4-gemm-refuted.5090.2026-09-11` and `gnf4.kernel.k15-marlin-comparator.5090.2026-09-11`. Retired: claim `gnf4.serve.int4-b32-splitk-row-term.a2000.2026-09-10` (the split-K planner takes the row count and SM count) is retired, because its numbers are A2000 timings and the A2000 is a correctness-only testbed. Measured: claim `gnf4.kernel.k30-splitk-r-term.l4.2026-10-05` (K30, one rented NVIDIA L4: the row-count term reads OFF, so it is off on every part). Nothing on this page is at the confirmed tier. What is checkable here is correctness: `kernel/test_int4_b32.py` pins the GEMV and grouped GEMM against `dequant_int4_ref`; `kernel/test_gptq_pack.py` pins format identity and the calibrated-versus-rounding margin on CPU.
