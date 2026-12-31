# grouped-nf4-gemm

### Run MoE expert math directly on 4-bit weights.

[![PyPI](https://img.shields.io/pypi/v/grouped-nf4-gemm)](https://pypi.org/project/grouped-nf4-gemm/)
[![CI](https://github.com/pjordanandrsn/grouped-nf4-gemm/actions/workflows/ci.yml/badge.svg)](https://github.com/pjordanandrsn/grouped-nf4-gemm/actions/workflows/ci.yml)

grouped-nf4-gemm is a set of GPU kernels for Mixture-of-Experts (MoE) models whose expert weights are stored in 4 bits.
The kernels compute on the packed weights directly, for training and for inference.
**In the fused kernels, one GPU launch covers the active experts, and no full-size bf16 copy of the weights is made.**

The package holds Triton kernels for grouped **NF4 and native MXFP4** matrix multiplication, training gradients,
INT4 decode and FP8 attention. It also streams expert weights from RAM or SSD.
The packers, reference implementations and byte-level checks ship with the kernels.

**Where to start**

- **To train a model,** [start with Loggetta](https://github.com/pjordanandrsn/loggetta).
  It installs this package through the [experts4bit-qlora runtime](https://github.com/pjordanandrsn/experts4bit-qlora).
- **To load or serve a model,** start with experts4bit-qlora.
- **To build or tune a kernel integration,** use grouped-nf4-gemm directly. It is a kernel package, not a serving engine.

**What it needs.** The GPU kernels need Linux and an NVIDIA GPU of compute capability 8.0 or newer (sm_80+). The packers and byte-level checks work without CUDA.
[Install](#install) lists the versions.

> **Where it loses.** A per-expert baseline can be faster at small shapes and in some graphed decode workloads. With
> weights already resident in bf16, Unsloth's H100 prefill kernel won by 2.6–5.3×. A faster kernel can leave training
> time unchanged. [Details](#where-it-loses).

[Install](#install) · [Results](#what-is-measured) · [Kernel API](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/KERNEL_CONTRACT.md) · [Task guides](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/SOLUTIONS.md) · [Hugging Face](https://huggingface.co/spaces/pjordanandrsn/research)

![grouped-nf4-gemm against Unsloth's MoE kernel: faster decode with weights stored in 4-bit on RTX 4090 and H100; Unsloth faster at H100 prefill with weights resident in bf16. OLMoE QLoRA on real prose against this project's per-expert loop.](https://raw.githubusercontent.com/pjordanandrsn/grouped-nf4-gemm/main/docs/assets/speed-vs-unsloth-rtx4090-h100.svg)

Measured on one RTX 4090 and one H100. Clock locking, ECC state and the Triton version were not recorded.
See [How these were measured](#what-is-measured) for what each run did record.

## Install

```bash
pip install grouped-nf4-gemm
```

The GPU kernels need **Linux, an NVIDIA sm_80+ GPU, torch ≥ 2.8 and Triton ≥ 3.4**.
CI tests Python 3.11.

The CPU tools for packing, decoding and provenance checks work without CUDA.
CI does not test macOS or Windows. The GPU kernels are CUDA-only; ROCm and XPU are port targets.

**New in 0.54.0:**

- **Fused forward on the RTX 5090.** At Qwen3-30B-A3B's expert shapes, it now cuts tiles of at most 64 rows.
  With bf16 adapters, a training step took 0.958 of the time it took before at 4,096 tokens, and 0.921 at 2,048.
  Set `GNF4_PREFILL_TILE_MAX=128` to turn this off.
- **Less copying in big adapter calls.** An adapter call too big to pad no longer copies its whole block for every expert.
  A pooled step took 0.456 of the time it took before at 4,096 tokens a micro-batch, and 0.752 at 2,048.
  One micro-batch at a time is still faster there.
- **Triton 3.8 and 3.9.** The training kernels skip Triton's per-call argument binding. This shortcut now also covers
  Triton 3.8 and 3.9, the versions a fresh install brings. The results are the same, and each launch takes less host time.
- **Decode once in long training calls (off by default).** `GNF4_DECODED_FROM_ROWS=on` decodes each expert once in long
  training calls. Micro-batches of about 3,800 positions took 17 % less time.
  This route rounds differently: gradients were about 7 % further from fp32.
- **Second gradients.** Second gradients (`create_graph=True`) through fused training were wrong, and no error was raised.
  Now they are right, or the call raises. Ordinary training never asks for one.

Each time in this list was measured on one RTX 5090, for forward and backward without the optimizer update.
0.53.0 was never published on PyPI; its changes are in this release too.
See the [release notes](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/CHANGELOG.md) for details.

## Try it on your GPU

Run this from a checkout of this repository. It takes about one minute and downloads no model.

```bash
pip install grouped-nf4-gemm bitsandbytes
python examples/dequant_tax.py
```

The [example](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/examples/dequant_tax.py)
compares compute on packed weights with dequantize-then-GEMM at three workload sizes.
It also prints a control that repeats the baseline.
On CPU it explains which GPU measurement is unavailable.

## Which entry point?

Find your task in the left column. The right column names the function or setting to use, or the guide to read.

| Task | API or guide |
| :--- | :--- |
| Grouped NF4 forward and backward | `nf4_grouped.gemm_4bit_grouped`, `dgrad_4bit_grouped` |
| Logical expert LoRA with a reordered frozen base | `nf4_qlora.ExpertRowOrder`, `nf4_qlora.fused_grouped_lora` |
| NF4 single-row decode, bandwidth route (default at Qwen3-30B-A3B's, Granite-3.1-3b-a800m's, OLMoE-1B-7B's and Mixtral-8x7B's expert shapes on >= 160-SM parts; Qwen3's also on the RTX 4090: sm_89, 128 SMs) | `GNF4_GEMV_BW` (`auto`; `1` everywhere, `0` off) with `gemm_4bit_grouped`; [NF4 guide](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/nf4-grouped-gemm-without-bf16-materialization.md) |
| NF4 forward, tiles of at most 64 rows (default on the RTX 5090, at Qwen3-30B-A3B's expert shapes and 12,288 to 65,536 routed rows). **When you compare two versions of the kernels there, set it by hand in both** | `GNF4_PREFILL_TILE_MAX` (`auto`; `128` off; `16`, `32` or `64` everywhere) with `gemm_4bit_grouped` |
| Dense bf16 single-row decode GEMV (lane K35; an API only: it routes nothing, and its consumer's served read is the timing of record) | `dense_gemv.gemv_bf16_bw` |
| Int8-weight single-row decode GEMV for an int8 lm_head (lane K36; an API only, as K35's) | `dense_gemv.gemv_i8_bw`, `dense_gemv.quantize_rows_int8` |
| Int8-weight projections at decode, 1 to 16 rows, for Mixtral-8x7B's attention (lane K37; an API only, as K35's) | `dense_i8.linear_i8` |
| Native MXFP4 expert math | `mxfp4_grouped.gemm_mxfp4_grouped` |
| INT4 decode | [INT4 guide](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/int4-decode-gemv.md) |
| FP8 paged attention | [Attention guide](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/fp8-paged-attention-for-moe-serving.md) |
| Stream experts from RAM or NVMe | [Streaming guide](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md) |
| Check checkpoint bytes | [Provenance guide](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/verify-quantized-checkpoint-provenance.md) |

[Layouts and signatures](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/KERNEL_CONTRACT.md) ·
[All supported entry points](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/capabilities.json)

<details>
<summary><strong>Try the packers and byte checks on CPU</strong></summary>

CI runs these examples on Linux. They use only PyTorch; the GPU kernels remain CUDA-only.

<!-- CPU-QUICKSTART-START -->
**1. NF4 round-trip** — pack a weight, decode it back, check the error:

```python
import torch
from nf4_pack_ref import quantize_pack_nf4
from nf4_grouped import dequant_ref

w = torch.randn(256, 512)                      # a per-expert weight [N, K]
packed, absmax = quantize_pack_nf4(w)          # [256, 256] uint8, [256, 8] fp32
wq = dequant_ref(packed, absmax, 256, 512)     # decode back to [N, K]
print("nf4 rel-err:", round(((wq - w).norm() / w.norm()).item(), 3))     # ~0.09
print("nf4 re-pack idempotent:", torch.equal(quantize_pack_nf4(wq)[0], packed))  # True
```

**2. MXFP4 round-trip** — the gpt-oss expert format, same shape story:

```python
import torch
from mxfp4_pack_ref import quantize_pack_mxfp4, dequant_mxfp4

w = torch.randn(128, 256)                      # [.., K], K a multiple of 32
blocks, scales = quantize_pack_mxfp4(w)        # [128, 8, 16] u8, [128, 8] u8 (e8m0)
wq = dequant_mxfp4(blocks, scales)             # [128, 256]
print("mxfp4 rel-err:", round(((wq - w).norm() / w.norm()).item(), 3))   # ~0.12
```

**3. Provenance in four lines** — hash on-disk bytes, catch a tampered one:

```python
import torch, json, struct, tempfile, os
from mxfp4_loader import file_tensor_sha256, tensor_sha256

t = torch.arange(64, dtype=torch.uint8)        # stand-in for an expert's packed bytes
hdr = json.dumps({"w": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}).encode()
path = tempfile.mktemp(suffix=".safetensors")
with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hdr))); f.write(hdr); f.write(t.numpy().tobytes())
print("prov bytes match:", file_tensor_sha256(path, "w") == tensor_sha256(t))    # True
b = bytearray(open(path, "rb").read()); b[-1] ^= 0xFF; open(path, "wb").write(bytes(b))
print("prov tamper detected:", file_tensor_sha256(path, "w") != tensor_sha256(t))  # True
os.remove(path)
```

The 144/144 hash check in the gpt-oss-120b training result used the same tool.
<!-- CPU-QUICKSTART-END -->

</details>

## What is measured

Each result in the table is **confirmed**: the test was written down before the run, and the evidence is public.
CI checks the values against [claims.json](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/claims.json).

| Experiment | Result | Tier | Claim ID |
| :--- | :--- | :--- | :--- |
| OLMoE QLoRA on real prose, fused vs this project's per-expert loop | **4.50×** on RTX 4090; **4.75×** on H100 | confirmed | `gnf4.kernel.e2e-training-real-prose` |
| Decode vs Unsloth's kernel, with weights stored in 4-bit | **1.70×** on H100; **2.79×** on RTX 4090 | confirmed | `gnf4.kernel.h2h-unsloth` |
| gpt-oss-120b native-MXFP4 QLoRA experiment, L40S | **9.82 GB** peak VRAM; **144/144** frozen expert tensors hash-identical after training | confirmed | `gnf4.mxfp4.train-9.82gb` |

[OLMoE training](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/bench/phase1/results/dequant_forward/RESULTS-e2e-training.md) ·
[Unsloth kernel comparison](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/kernel/RESULTS-unsloth-head-to-head.md) ·
[120B experiment](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/mxfp4/RESULTS-mxfp4-train.md)

<details>
<summary>How these were measured</summary>

- **Unsloth comparison:** same pod and process, three repetitions per GPU. The result files record the GPU and compute capability, torch 2.8.0+cu128, the
  NVIDIA driver (570.195.03 on the RTX 4090, 580.159.03 on the H100), bitsandbytes 0.50.0, Unsloth 2026.8.15, and whether
  Unsloth's TMA path was available (no on the RTX 4090, yes on the H100). [Result files](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/bench/phase1/results/unsloth_h2h/)
- **OLMoE training:** the result files record the GPU, compute capability, VRAM, torch 2.8.0+cu128 and experts4bit-qlora
  0.17.5 from published wheels; the grouped-nf4-gemm version was not recorded. [Result files](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/bench/phase1/results/dequant_forward/leg-e2e/)
- **Not recorded in either:** clock locking, ECC state, the Triton version.
- **Analytic ceiling, not a measurement:** at the design stage, batch-1 decode was estimated memory-bound with a ceiling of
  about 8.1× over the two-pass dequant path ([phase 1 notes](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/bench/phase1/README.md)).
- **The chart** is generated from `docs/claims.json` by `scripts/build_readme_chart.py`; CI fails when it is stale.

</details>

The first row compares against this project's own per-expert loop, which dequantizes to bf16 and uses no CUDA graphs.
The Unsloth row is a kernel comparison, not end-to-end training.
The 120B row is an experiment that uses host memory.
It does not mean the whole model fits in 9.82 GB, or that Loggetta runs this path.

## Where it loses

These kernels are not always the faster choice.

- **Small shapes and some graphed decode workloads:** a per-expert baseline can be faster.
- **Weights already resident in bf16:** Unsloth's H100 prefill kernel won that comparison, by 2.6–5.3×.
- **Kernel speed is not whole-model speed:** a faster kernel can leave training time unchanged. The decoded training route
  (`GNF4_TRAIN_GEMM=decoded`) stays opt-in: measured over a whole training step, it saved no measurable time.

Use the [current status](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/STATUS.md) page
to choose a route. Benchmark on real text, not on random token IDs.

## Documentation and machine-readable data

**Documentation**

- [Task guides](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/SOLUTIONS.md): one page per problem
- [Kernel API](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/KERNEL_CONTRACT.md): layouts and signatures
- [Current status](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/STATUS.md)
- [Reproduce the benchmarks](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/REPRO.md)
- [Release notes](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/AGENTS.md)

**Machine-readable data**

- [Capabilities](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/capabilities.json): all supported entry points
- [Results and evidence](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/claims.json)
- [Package compatibility](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/system-manifest.json)
- [llms.txt](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/llms.txt)

## License & attribution

grouped-nf4-gemm is released under the MIT license.
It was developed with AI assistance, under the author's direction and review;
see the [attribution](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/ATTRIBUTION.md) file.
For ports, integration or research work, see [jordananderson.work](https://jordananderson.work).
