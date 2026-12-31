# How do I run a MoE whose experts do not fit in VRAM, streaming them from pinned host RAM or an NVMe arena?
<!-- summary: The kernel-side storage primitives for experts that do not fit VRAM: the NVMe arena bake and O_DIRECT reader, the pinned-DRAM row tier and low-level residency, and the GPU-driven host gather. -->

This page covers the storage primitives in `grouped-nf4-gemm` for a MoE larger than VRAM: stream expert rows from pinned host memory, or bake them into an NVMe arena and read them from disk. The arena is expert-major: one expert's bytes form one row.

**Use this page when…** you build or debug that storage layer itself. An NVMe primitive (arena, reader, residency engine) belongs here. Model-level NVMe integration belongs to [experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora), which decides which bytes live where. Start there when your question starts from a model:

- **Should this MoE stream at all, and from where?** See the decision page, [run-moe-larger-than-vram.md](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/docs/solutions/run-moe-larger-than-vram.md).
- **Offload a loaded model's experts to CPU RAM or NVMe and serve or train it.** See the model-level integration page, [offload-moe-experts-to-cpu-or-nvme.md](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/docs/solutions/offload-moe-experts-to-cpu-or-nvme.md).

## Symptoms

- The routed experts exceed the card: the model runs only if experts stream from host RAM per token.
- The experts exceed host RAM too (Kimi-K3-class), so a subset must come from disk on demand.
- A per-expert-tensor checkpoint (safetensors shards, tensor-major) makes one expert several seeks; you need an expert-major layout on NVMe and proof the relocation kept the bytes.
- Pinned host allocations OOM at a capacity that fits on paper.

## Why it happens

Top-k routing means each token touches a small fraction of the expert bytes. So residency, not capacity, is the limit. A serving loop needs those bytes as one aligned request, landing where the kernel will read them. Three things get in the way:

- Safetensors is tensor-major: its bytes are grouped by tensor, not by expert.
- The page cache duplicates rows already held in RAM and leaves eviction to the OS.
- PyTorch rounds every pinned request up to a power of two, so pinned memory costs more than its rows.

The arena fixes the layout at bake time. A row is never copied more than the link requires.

## Which project solves it

`grouped-nf4-gemm` provides the primitives: bake, verify, read, residency and gather.

[experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora) ([PyPI](https://pypi.org/project/experts4bit-qlora/)) handles their integration into a model, and serving. Its NF4 offload path serves a checkpoint from pinned host RAM on a small-VRAM card. To run a MoE larger than VRAM end to end, install experts4bit-qlora.

## Install

Install the kernel package:

```bash
pip install grouped-nf4-gemm
```

The relocation bake and verifier are stdlib plus the byte-range hasher and run on any host; the reader and `ColdTier(pinned=False)` are CPU-only. Pinned buffers, the gather and the engines need Linux with an NVIDIA GPU (sm_80+), `triton>=3.4` (Linux-only), `torch>=2.8` (pre-releases accepted); CI tests Python 3.11. `nvme_bake_nf4` needs bitsandbytes and CUDA to quantize. Through the model consumer:

```bash
pip install "experts4bit-qlora[fast]"
```

## Smallest correct example

This block runs on CPU. It bakes a toy gpt-oss-shaped checkpoint into an arena, verifies it against the source, makes two experts resident and checks the bytes.

```python
# CPU-only (stdlib + torch import chain; no GPU, no triton). O_DIRECT falls back to
# buffered reads with a one-time warning on filesystems that refuse it.
import json, os, struct, tempfile
from mxfp4_loader import EXPERT_SUFFIXES
from nvme_arena import bake, verify, load_index
from nvme_residency import ColdTier, capacity_for_bytes

E, L = 4, 2
shapes = {EXPERT_SUFFIXES[0]: (8, 16), EXPERT_SUFFIXES[1]: (8, 4),   # gate_up blocks / scales
          EXPERT_SUFFIXES[2]: (6, 8), EXPERT_SUFFIXES[3]: (6, 2)}    # down blocks / scales
snap = tempfile.mkdtemp()
src, hdr, blobs, off = {}, {}, [], 0
for layer in range(L):
    for suf, (n, w) in shapes.items():
        name, data = f"model.layers.{layer}.{suf}", os.urandom(E * n * w)
        src[name] = data
        hdr[name] = {"dtype": "U8", "shape": [E, n, w], "data_offsets": [off, off + len(data)]}
        blobs.append(data); off += len(data)
hj = json.dumps(hdr).encode()
with open(os.path.join(snap, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hj))); f.write(hj); f.write(b"".join(blobs))

arena = os.path.join(snap, "toy.arena")
bake(snap, arena, log=lambda *a: None)             # + toy.arena.index.json, toy.arena.manifest.json
assert verify(arena, against_source=snap, log=lambda *a: None)["ok"]

index = load_index(arena)
stride = index["row_stride"]
tier = ColdTier(arena, hot_rows=capacity_for_bytes(8 * stride, stride, pinned=False), pinned=False)
slots = tier.ensure(1, [3, 0])                     # layer 1, experts 3 and 0 -> slot indices
assert len(slots) == 2 and tier.resident(1, 3)
row = tier.row(1, 3)                               # the row's bytes, one memoryview
seg = {g["suffix"]: g for g in index["segments"]}[EXPERT_SUFFIXES[0]]
n, w = shapes[EXPERT_SUFFIXES[0]]
assert bytes(row[seg["seg_off"]:seg["seg_off"] + seg["length"]]) == src["model.layers.1." + EXPERT_SUFFIXES[0]][3 * n * w:4 * n * w]
tier.close()
```

The host-RAM primitive needs a GPU. It gathers rows on the device from a pinned expert stack.

```python
# GPU (sm_80+) + triton
import torch
from host_gather import gather_expert_rows

E, ROW = 64, 4096                                          # 64 expert rows of 4 KiB
host = torch.randint(0, 256, (E, ROW), dtype=torch.uint8).pin_memory()   # pinned host RAM
ids = torch.tensor([9, 3, 9, 41], dtype=torch.int32, device="cuda")
dst = torch.empty(ids.numel(), ROW, dtype=torch.uint8, device="cuda")
gather_expert_rows(dst, host, ids)                          # the GPU reads host memory over UVA
torch.cuda.synchronize()
assert torch.equal(dst.cpu(), host[ids.cpu().long()])
```

## Expected result

The CPU block verifies the full chain: source range hash, manifest and arena bytes. It returns a row whose segment equals the source slice.

The GPU block copies exactly the requested rows. The CPU takes no part in choosing them.

## Supported scope

- **Gather.** `host_gather.gather_expert_rows` reads expert rows from pinned host memory on the GPU.
- **Bake.** `nvme_arena` relocates gpt-oss-style fused expert tensors, as in the example. For per-expert tensors (K3, DeepSeek lineage), use `nvme_arena.bake_expert_tensors(snapshot, out, name_template=..., kinds=...)`. `nvme_bake_nf4.bake_nf4(snapshot, out, ...)` quantizes a bf16 checkpoint to NF4 at bake time.
- **Bake order for per-expert tensors** (K3, DeepSeek lineage). If the residency engine will read the arena, bake them in `mxfp4_residency.K3_RESIDENCY_KINDS` order.
- **Command line.** `python -m nvme_arena bake|bake-experts|verify ...` and `python -m nvme_bake_nf4 --snapshot ... --out ... [--layers 0-93] [--prefix ...] [--moe mlp] [--absmax-dtype f32|bf16|auto]`.
- **Read.** `nvme_reader.ArenaReader(arena_path, qd=None)` reads with a thread pool, using O_DIRECT where available.
- **Residency.** `ColdTier(arena, hot_rows=..., pinned=True)` makes rows resident with `ensure(layer, experts)`. Size `hot_rows` from measured free RAM with `capacity_for_bytes(usable_bytes, row_stride, pinned=True)`, which models the power-of-two rounding.
- **Compute.** `arena_experts.ArenaExpertSource(arena, qd=16, device="cuda")` returns kernel-shaped blocks and scales. `Mxfp4PipelinedGptOss` (all rows pinned) and `Mxfp4NvmeResidency` (rows from a `ColdTier`) run the fused MXFP4 forward. `cpu_grouped` is the hybrid CPU path over the same packed bytes.

## Limitations

- **The NVMe path is a batch path.** At the read cost measured on each machine, a fully cold large model takes seconds per token. It lets you reach and verify a model that would not fit. It does not give low latency ([`nvme-ceilings.md`](../nvme-ceilings.md)).
- **Expert prefetch gave a negative result.** We tried it in four sets of experiments and closed the work. Use the GPU-side gather, not speculation.
- **Time per token from host RAM depends on the machine.** It is a constant per machine plus the bytes divided by the link speed: `t ≈ c_box + bytes/link` ([`STATUS.md`](../STATUS.md)).
- `Mxfp4NvmeResidency` cannot be captured in a CUDA graph, because a miss is a disk read on the host.
- If a checkpoint already ships MXFP4, relocate it. Do not quantize-bake it ([why](native-mxfp4-moe-inference.md)).
- Arena staging is an open item in [`STATUS.md`](../STATUS.md).
- No ROCm or XPU.

## Related

[`nvme-ceilings.md`](../nvme-ceilings.md) · [`K3-PROVENANCE-CHAIN.md`](../K3-PROVENANCE-CHAIN.md) · [`RESULTS-nvme-determinism.md`](../RESULTS-nvme-determinism.md) · [`STATUS.md`](../STATUS.md) · [`claims.json`](../claims.json) · [`native-mxfp4-moe-inference.md`](native-mxfp4-moe-inference.md) · [`verify-quantized-checkpoint-provenance.md`](verify-quantized-checkpoint-provenance.md)

## Evidence

Register: [`claims.json`](../claims.json). Confirmed: claim `gnf4.flagship.235b-phaseA` (synthetic-weight offload at the link's waterfall ceiling), claim `gnf4.flagship.235b-phaseB` (the real checkpoint served from pinned host RAM across five pods, with the additive per-box law), claim `gnf4.flagship.prefetch-closed-negative`. Measured: claim `gnf4.nvme.tier-batch-only`, claim `gnf4.k3.oracle-exact` (arena round trip on a byte-verified store), claim `gnf4.cold-engine.phase0-premise-refuted`. Receipts: `bench/phase3/flagship/RESULTS-flagship-phaseB.md`, `bench/phase3/flagship/RESULTS-flagship-offload.md`, [`RESULTS-k3-slice-roundtrip.md`](../RESULTS-k3-slice-roundtrip.md).
