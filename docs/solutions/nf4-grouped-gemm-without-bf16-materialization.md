# How do I run a grouped GEMM directly on NF4 packed MoE expert weights, without dequantizing to bf16 first?
<!-- summary: gemm_4bit_grouped runs the routed MoE expert GEMM on bitsandbytes NF4 packed weights in one Triton launch, decoding nibbles in registers with fp32 accumulation and no bf16 expert tensor. -->

Use `nf4_grouped.gemm_4bit_grouped` from `grouped-nf4-gemm`. It is a grouped NF4 GEMM for the routed experts of a Mixture-of-Experts (MoE) model. It works directly on packed weights in the bitsandbytes `gemm_4bit` layout, and one Triton launch computes the routed expert GEMM for all groups. The kernel decodes each nibble to fp32 in registers and accumulates in fp32, so no bf16 copy of any expert is written to memory.

To check it on CPU, use `nf4_grouped.dequant_ref`. It is the pure-torch reference decode that the kernel is tested against.

## Measured boundaries

The table shows where the grouped GEMM wins and where it loses. Each result holds only under the conditions in its row, and each ID points to the full entry in [`claims.json`](../claims.json).

| what was measured | result | claim ID | tier |
|---|---|---|---|
| Batch-1 decode on sm_86, census MoE shapes (OLMoE, Qwen3-30B, Gemma-4, gpt-oss-120b) vs the registered dequant comparator | 1.16–2.73× at median; **loses:** `top_k=1` cells (instance-unstable) and tiny shapes under about 5 M weight elements | `gnf4.kernel.decode-speed-census` | confirmed |
| A real OLMoE QLoRA finetune on prose, fused vs the per-expert loop | 4.50× (RTX 4090), 4.75× (H100) | `gnf4.kernel.e2e-training-real-prose` | confirmed |
| Head-to-head against Unsloth's own kernel, 4-bit-storage regime, decode | 1.70× (H100), 2.79× (RTX 4090); **loses:** Unsloth is 2.6–5.3× faster at prefill in its own bf16-resident H100 regime | `gnf4.kernel.h2h-unsloth` | confirmed |
| Fidelity vs the dequantize-to-bf16-then-GEMM comparator | has not measured less accurate in any registered confirmatory cell (fp32 accumulation, bf16 epilogue); a CUDA tensor-core statement, not a universal proof | `gnf4.kernel.fused-more-accurate-than-dequant-bf16` | confirmed |

In the first and last rows, the comparator is this repository's own per-expert loop: bitsandbytes `dequantize_4bit` for each active expert, then a bf16 matmul.

## Symptoms

- A 4-bit MoE (bitsandbytes NF4, `load_in_4bit`) runs its experts as a per-expert loop, one launch per active expert per projection, and wherever that loop dequantizes (bitsandbytes releases before 0.50.0, cells outside its packed `gemm_4bit` inference forward, the conventional 4-bit backward) every active expert is decoded to a bf16 `[N, K]` tensor, multiplied, and discarded.
- Transient memory is dominated by bf16 expert materialization, not by the packed weights.
- The expert loop is a per-expert `dequantize_4bit` + `bmm` pair, and top-k routing over many experts makes launch count the bottleneck.
- You want a W4A16 grouped GEMM that takes NF4 packed weights as stored.

## Why it happens

bitsandbytes stores NF4 as a 16-entry codebook index per weight, plus one fp32 absmax per block. What its forward pass does with those bytes depends on the release, the workload and the shape.

- **Ordinary 2-D inference, bitsandbytes 0.50.0 and later.** bitsandbytes CUDA inference paths can compute directly from packed 4-bit weights, for supported ordinary 2-D matrices. `torch.ops.bitsandbytes.gemm_4bit` does this, and 0.50.0 is the first stable release that contains it. Full bf16 materialization is no longer inherent to every `Linear4bit` forward.
- **Older releases and unsupported cases.** Releases before 0.50.0 may still dequantize. So may shapes, devices or configurations that the packed kernel does not cover. The weight is materialized in bf16, and the GEMM runs on that copy. That round trip is the dequant tax.
- **Fused MoE experts.** Routed tokens address many expert matrices, in groups of very different sizes. Upstream bitsandbytes has no grouped operation for this. A naive implementation runs one operation per active expert, per projection, per layer, whether or not each one dequantizes.
- **Training.** The conventional 4-bit backward dequantizes the weight to compute the input gradient, dX. A QLoRA step over fused experts pays the bf16 round trip there, even where the forward does not.

`grouped-nf4-gemm` keeps the experts packed and does the routed work in one grouped call, with no bf16 expert tensor. `dgrad_4bit_grouped` does the same for dX. The op contract is [`KERNEL_CONTRACT.md`](../KERNEL_CONTRACT.md).

| Path | Workload | Packed forward | Grouped routing | Training dgrad |
|---|---|---|---|---|
| bitsandbytes ≥ 0.50 supported CUDA path (`torch.ops.bitsandbytes.gemm_4bit`) | ordinary 2-D inference matrix, on supported shapes/devices/configs, inference (no-grad) | yes | no | backward dequantizes |
| naive fused-MoE loop | per-expert operations, one per active expert | path-dependent (release and cell) | no | path-dependent |
| grouped-nf4-gemm (`gemm_4bit_grouped`) | expert-major stack + routed groups | yes | yes | one-launch path available (`dgrad_4bit_grouped`) |

The data flow, for one projection of one layer:

```text
per-expert materializing loop                grouped packed path (this package)
-----------------------------                ----------------------------------
for each active expert e:                    packed B [E, N, K/2] u8 + absmax [E, N, K/64] f32
    W_e = dequant(B[e]) -> bf16 [N, K]       routed groups: a_cat [T, K] sorted by expert,
    out_e = a_e @ W_e.T                      sizes + expert_ids
    (write W_e, read W_e, discard)                   |
                                                     v
                                             one grouped kernel dispatch:
                                               nibble -> LUT decode in registers,
                                               absmax scale, fp32 accumulate,
                                               bf16 epilogue
                                                     |
                                                     v
                                             output [T, N] in group order
```

You sort the tokens by expert before the call and scatter the output back after it. As with every grouped GEMM, the kernel does neither.

## Which project solves it

`grouped-nf4-gemm` is the kernel package. It has the grouped kernel, a variant for CUDA graph capture, the one-launch backward, the packers with their reference decode, and the repack from bitsandbytes state. It does not load models or route tokens.

[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora) ([PyPI](https://pypi.org/project/experts4bit-qlora/)) is the model package. It handles model loading, quantization, adapters, QLoRA training, residency integration and serving, and it calls these kernels through `enable_fast()` / `enable_fast_train()`. For a model-level problem, such as "bitsandbytes MoE still OOMs after `load_in_4bit`", start there.

## Install

The kernel package alone is the minimum:

```bash
pip install grouped-nf4-gemm
```

Linux, NVIDIA GPU of compute capability sm_80 or newer (sm_120 is the primary serving target), `triton>=3.4` (Linux-only distribution), `torch>=2.8` (pre-releases accepted); CI tests Python 3.11. `nf4gemm`, `gnf4` and `grouped-mxfp4-gemm` are lookup aliases, not separate packages. Through the model consumer:

```bash
pip install "experts4bit-qlora[fast]"
```

## Smallest correct example

On CPU, pack one expert and decode it with the reference:

```python
# CPU-only (pure torch; no GPU, no triton launch)
import torch
from nf4_pack_ref import quantize_pack_nf4
from nf4_grouped import dequant_ref

N, K = 256, 512                                  # K % 64 == 0
w = torch.randn(N, K)
packed, absmax = quantize_pack_nf4(w)            # [N, K//2] uint8, [N, K//64] fp32
wq = dequant_ref(packed, absmax, N, K)           # [N, K] fp32
assert wq.shape == (N, K)
assert torch.equal(quantize_pack_nf4(wq)[0], packed)   # re-pack is idempotent
```

On a GPU, run the grouped kernel and compare each group with the reference decode:

```python
# GPU (sm_80+) + triton
import torch
from nf4_pack_ref import make_stack
from nf4_grouped import gemm_4bit_grouped, dequant_ref

E, N, K = 8, 256, 512
B, absmax = make_stack(E, N, K, device="cuda")   # [E, N, K//2] u8, [E, N, K//64] f32
sizes, expert_ids = [3, 1, 4], [5, 0, 2]         # group-sorted tokens per active expert
a_cat = torch.randn(sum(sizes), K, device="cuda", dtype=torch.bfloat16)

out = gemm_4bit_grouped(a_cat, B, absmax, sizes, expert_ids)     # [T, N] bf16

row, num, den = 0, 0.0, 0.0
for m, e in zip(sizes, expert_ids):
    ref = a_cat[row:row + m].double() @ dequant_ref(B[e], absmax[e], N, K).double().t()
    num += (out[row:row + m].double() - ref).norm().item() ** 2
    den += ref.norm().item() ** 2
    row += m
assert (num ** 0.5) / (den ** 0.5) <= 1e-2       # B-abs bound, docs/TOLERANCE_CONTRACT.md
```

`gemm_4bit_grouped` does not accept CPU tensors. It raises an error that names `dequant_ref`, and nothing falls back silently.

## Expected result

Both blocks finish without an assertion error. The GPU block returns a bf16 tensor of shape `[T, N]`, in the group order of `a_cat`. Its relative Frobenius error against the reference decode stays inside the bound in [`TOLERANCE_CONTRACT.md`](../TOLERANCE_CONTRACT.md).

The output is not bit-identical to dequantize-then-`matmul`. The per-element decode is identical, but the fp32 reduction order is not.

## Supported scope

- **Weight layout.** bitsandbytes `gemm_4bit` NF4, blocksize 64, with `K % 64 == 0`. The experts are stacked as `B [E, N, K//2]` uint8 and `absmax [E, N, K//64]` fp32. `nf4_grouped.repack_from_bnb(packed_list, states, N, K)` builds both from per-expert `quantize_4bit` output, and de-nests `compress_statistics`.
- **Inputs.** `a_cat [T, K]` is bf16 or fp16, sorted by group. Every entry of `sizes` is `> 0`. `expert_ids` is a list or an int32 tensor.
- **Decode.** If every group has one token, the call takes a GEMV path. Otherwise every group takes the M-tile path.
- **Bandwidth GEMV.** `GNF4_GEMV_BW` sends one-token groups through a bandwidth-targeted GEMV that decodes the fp32 codebook exactly. By default (`auto`) it runs at the expert shapes of Qwen3-30B-A3B, Granite-3.1-3b-a800m, OLMoE-1B-7B and Mixtral-8x7B on GPUs with at least 160 SMs. It also runs at Qwen3-30B-A3B's shapes on the RTX 4090. With `1` it runs everywhere, and with `0` nowhere. Where it does not run, the scalar GEMV runs.
- **One served measurement.** In experts4bit-qlora's default `serve_paged` server, on an RTX 5090 with Qwen3-30B-A3B, one request decoded 1.24× as fast with the bandwidth GEMV. 16 requests were unchanged.
- **Dot-pad GEMV.** `GNF4_GEMV_DOTPAD` covers Qwen3-30B-A3B's two shapes on GPUs with at least 160 SMs. Since 0.43.0 it runs only with `GNF4_GEMV_BW=0`. It rounds both operands to bf16, and it passed a quality test, not a bitwise one.
- **CUDA graph capture.** Build static tiles with `nf4_grouped.build_group_tiles_device(expert_ids, n_experts, block_m)`. Then call `nf4_grouped.gemm_4bit_grouped_captured(a_sorted, B, absmax, t_row0, t_rows, t_group, block_m)`.
- **Training.** For QLoRA over fused MoE experts, `nf4_grouped.dgrad_4bit_grouped(grad_out, B, absmax, sizes, expert_ids)` computes the input gradient in one launch. `nf4_qlora.gemm_4bit_grouped_train` and `nf4_qlora.fused_grouped_lora` wrap it in autograd. The second also adds the LoRA delta.
- **Timing on your GPU.** [`examples/dequant_tax.py`](../../examples/dequant_tax.py) times the dequantize round trip against the fused path.

## Reordered frozen bases

You can pack the frozen expert weights in a different order from the logical expert IDs.

- `ExpertRowOrder.from_counts(tokens, hits)` builds the order. It ranks experts by decreasing window hits, then token counts and finally increasing logical ID. Give both arrays an entry for every expert, including zeros.
- Pack every frozen weight and scale with `layout.order`.
- Pass `frozen_expert_ids=layout.slots(expert_ids)` to `nf4_qlora.fused_grouped_lora`.

The LoRA pair keeps its original ordering. If you omit the pair, gradients still propagate to the input. Use the same physical mapping when restaging in backward. The paired experts4bit-qlora training context handles this for ordinary host-offloaded NF4 layers.

## Limitations

- **Decode can lose.** Against a per-expert baseline that runs under a CUDA graph, the fused path loses at decode. The memory-traffic win survives at training shape on bandwidth-limited cards. Read [`STATUS.md`](../STATUS.md) before you quote a decode win.
- **Speed figures are per card.** None is an architecture-wide statement, and no figure here is a measurement of bitsandbytes' own packed 2-D inference forward.
- **Small shapes lose outright.** Under a weight-byte floor, `nf4_grouped.decode_dispatch(N, K, T, sm_count)` returns `("dequant",)`, and the caller routes those shapes back to the dequant path. The op itself never switches algorithm.
- **`top_k=1` shapes lose.** The table lists them as instance-unstable.
- **Peak VRAM does not improve.** Only the transient between forward and backward shrinks ([`STATUS.md`](../STATUS.md)).
- **The fidelity result holds for CUDA tensor cores.** Other backends must measure it again.
- **CUDA and Triton only.** The Triton kernels need a CUDA GPU. ROCm and XPU are not supported ([`PORTABILITY.md`](../PORTABILITY.md)), and macOS and Windows are not exercised by CI. The pure-torch parts run without triton: the pack references, `dequant_ref`, provenance, and the arena bake and verify.
- **Expert stacks past 2 GiB.** Every base offset is int64. The bandwidth GEMV (`_gemv_nf4_bw`) carries the int64 promotion but has no boundary test yet. See "Boundaries" in [`KERNEL_CONTRACT.md`](../KERNEL_CONTRACT.md).

## Related

[`KERNEL_CONTRACT.md`](../KERNEL_CONTRACT.md) · [`TOLERANCE_CONTRACT.md`](../TOLERANCE_CONTRACT.md) · [`STATUS.md`](../STATUS.md) · [`claims.json`](../claims.json) · [`REPRO.md`](../../REPRO.md) · [`native-mxfp4-moe-inference.md`](native-mxfp4-moe-inference.md) · [`int4-decode-gemv.md`](int4-decode-gemv.md) · [`stream-moe-experts-from-host-or-nvme.md`](stream-moe-experts-from-host-or-nvme.md)

## Evidence

Register: [`claims.json`](../claims.json). K33 (the bandwidth decode GEMV, kernel level; read served by experts4bit-qlora P116): `gnf4.kernel.k33-nf4-decode-gemv-bw.5090.2026-10-07`. Confirmed: claim `gnf4.kernel.fused-more-accurate-than-dequant-bf16` (has not measured less accurate than the dequantize-to-bf16-then-GEMM comparator in any registered confirmatory cell), claim `gnf4.kernel.decode-speed-census`, claim `gnf4.kernel.energy-104-of-112`, claim `gnf4.kernel.e2e-training-real-prose`, claim `gnf4.kernel.h2h-unsloth` (4-bit-storage regime; Unsloth wins its own bf16-resident regime), claim `gnf4.kernel.graphed-baseline-decode-loses`. Measured: claim `gnf4.kernel.sm120-census-vs-grouped-mm`, claim `gnf4.kernel.dgrad`, claim `gnf4.kernel.expert-offset-boundary.5090.2026-09-05` (the 2^31 offset boundary, every carrier). Receipts under `kernel/RESULTS-*.md` with their `prereg_*.json`; property suite `kernel/test_nf4_grouped.py`.
