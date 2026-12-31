# Status — what this kernel does, what changed, what is open

**As of 2026-12-25, `grouped-nf4-gemm` version 0.54.0.** This page is the release status report. It says what the
kernels do today, which defaults are on, what changed and what is still open. Each number comes with the claim id
behind it. [`docs/claims.json`](claims.json) holds every claim's full text and evidence. The dated history behind
these positions is in [`STATUS-RECORD.md`](STATUS-RECORD.md), with the earlier readings and why they were replaced.

Every claim has a status. In the tables it is the tier column.

- **confirmed**: a blind confirmatory run, pre-registered and timestamped.
- **measured**: a run with a committed result file.
- **measured-private**: a real run whose result file is in a private tree, so you cannot check it from here.
- **projected**: arithmetic, not a run.
- **retired**: the claim was published and is now known to be wrong.
- **superseded**: the claim is true as measured, but a later row is the one to quote.
- **open**: a question these pages raise that has no evidence either way.

To check whether a benchmark claim has been superseded or retired, read its `status` in [`claims.json`](claims.json).

Two kinds of short names appear below. A K-number such as K33 is one of this package's kernel experiments, and
sometimes the kernel that came out of it. A P-number such as P133 is one of experts4bit-qlora's benchmarks.

---

## What it does today

This section gives the current position area by area: the headline results, where the kernel loses, decode and
serving, training, correctness contracts, and models larger than VRAM.

**The kernel.** One Triton launch runs the grouped expert GEMM directly on 4-bit-packed weights. It handles two
formats: NF4 on the bitsandbytes layout, and native MXFP4 (OCP e2m1 + e8m0) on a checkpoint's exact released bytes.
With fp32 accumulation it has never measured less accurate than dequantise-to-bf16-then-GEMM in any registered
confirmatory cell
(`gnf4.kernel.fused-more-accurate-than-dequant-bf16`; [confirmatories](../kernel/RESULTS-v6-confirmatory.md)).

The table lists the headline results. In it, census shapes are the expert shapes of the MoE models in the benchmark
set, and a cell is one tested configuration.

| | measured | tier | claim ID |
|---|---|---|---|
| Decode, census MoE shapes vs the dequant path (sm_86) | 1.16–2.73× median | confirmed | `gnf4.kernel.decode-speed-census` |
| Energy, J/token below baseline | 104 of 112 cells | confirmed | `gnf4.kernel.energy-104-of-112` |
| Real OLMoE QLoRA finetune, fused vs per-expert loop (prose) | 4.50× (4090), 4.75× (H100) | confirmed | `gnf4.kernel.e2e-training-real-prose` |
| vs Unsloth's own kernel, 4-bit-storage regime, decode | 1.70× (H100), 2.79× (4090) | confirmed | `gnf4.kernel.h2h-unsloth` |
| vs `torch._grouped_mm` on bf16, Qwen3-30B cell (RTX 5090) | 2.1–6.0×, on 3.56× fewer weight bytes | measured | `gnf4.kernel.sm120-census-vs-grouped-mm` |
| Training backward, one launch: gradient vs the exact per-expert loop (A2000, a correctness read) | ~0.0029 relative, inside the bf16 budget | measured | `gnf4.kernel.dgrad` |
| Fused training step with it vs the per-expert loop, Qwen3-30B-A3B, 48 layers (rented RTX A6000; experts4bit-qlora's receipt) | 2.52× (1.72× without it) | measured | `gnf4.kernel.dgrad-step.a6000.2026-08-06` |

**Where it loses.** Three limits apply to every number above:
1. **Against a CUDA-graphed baseline the fused path loses at decode:** 0.949× on a 4090, 0.858× on an H100. What
   survives is the memory-traffic win at training shape on bandwidth-limited cards
   (`gnf4.kernel.graphed-baseline-decode-loses`).
2. **Unsloth wins its own regime:** 2.6–5.3× faster at prefill on an H100 with their bf16-resident kernel. The margin
   above is the 4-bit-storage regime (`gnf4.kernel.h2h-unsloth`).
3. **Known losers:** `top_k=1` configurations are unstable from one instance to another, and shapes under about 5 M
   weight elements lose outright. A dispatch floor routes those small shapes back to the dequant path
   (`gnf4.kernel.decode-speed-census`).

### Decode and serving (the RTX 5090 is the primary target)

This section lists the decode kernels, the routes that are on by default and what each one measured. A "served" result
was measured in experts4bit-qlora's serving path.

**Single-row NF4 decode.** Since 0.43.0 the bandwidth-targeted GEMV (`GNF4_GEMV_BW=auto`) serves Qwen3-30B-A3B's two
expert shapes on GPUs with at least 160 SMs.

- **Kernel time.** In kernel experiment K33 its kernel time was 0.341× the dot-pad route's
  (`gnf4.kernel.k33-nf4-decode-gemv-bw.5090.2026-10-07`; [results](../kernel/RESULTS-k33-nf4-decode-gemv-bw.md)).
- **Served.** One request decodes 1.2417× as fast, and 16 requests are unchanged
  (`e4b.serve.p116.gemv-bw.qwen3.5090.2026-10-07`).

The dot-pad GEMV, the earlier default route, covers the same two shapes, so it now runs only with `GNF4_GEMV_BW=0`.
Every other shape takes the scalar GEMV.

The bandwidth-targeted GEMV also serves one smaller card and three more model families:

- **RTX 4090 (sm_89, 128 SMs), at Qwen3-30B-A3B's two shapes only.** experts4bit-qlora's P133 measured one
  request 1.5145× as fast and 16 unchanged, within the quality bar of its benchmark P110. Dot-pad stays off there
  (`e4b.serve.p133.gemv-bw.qwen3.4090.2026-10-18`, run `p133-4090-2`).
- **Granite-3.1-3b-a800m and OLMoE-1B-7B.** Since P134 it also serves their expert shapes on >= 160-SM parts. On an
  RTX 5090 one request decoded 1.3979× and 1.5011× as fast, 16 unchanged, within P110's bar, on a 400 W card
  (`e4b.serve.p134.gemv-bw.granite.5090.2026-10-18`, `e4b.serve.p134.gemv-bw.olmoe.5090.2026-10-18`, run
  `p134-5090-1`).
- **Mixtral-8x7B.** Since P141 it serves Mixtral-8x7B's expert shapes too, at the plans P141's phase 1 selected on the
  card. One request decoded 2.4075× as fast (19.53 → 8.11 ms a step), 16 unchanged (0.9964), within P110's bar
  (`e4b.serve.p141.gemv-bw.mixtral.5090.2026-10-18`, experts4bit-qlora#1754, run `p141-5090-2`).

**Reference decode time.** The decode anchor for Qwen3-30B-A3B on the RTX 5090 class is 7.37 ms/step ±4.2%
(≈130–142 tok/s). Quote the range, not a point (`gnf4.serve.decode-anchor-5090`).

**Paged attention.** It computes in fp8 where fp8 can run (sm_89+) and in f32 otherwise. It never downgrades an
explicit request. Both paths are supported (`gnf4.serve.m3-defaults-on`, `gnf4.serve.f32-arms-ran-fp8`). Windows,
sinks, a custom scale and stride overrides serve Granite, Gemma-4 and gpt-oss
(`gnf4.serve.fp8-paged-attn-windows-sinks-scale`).

**Programmatic dependent launch.** It is on for launches of at most 8 rows
(`gnf4.kernel.k28-pdl-decode-chain.5090.2026-10-04`). Served, it measured 1.0404× at one request
(`e4b.serve.p113.gnf4-pdl-capped.qwen3-int4.5090.2026-10-04`).

**int4-b32.** The kernels for this format:

- The decode GEMV (`gnf4.serve.int4-b32-gemv`, measured-private).
- K16's small-M GEMM: 2.91× the bf16 dequant path on o_proj at M=16. It is experts4bit-qlora's default for the
  attention projections (`gnf4.kernel.k16-smallm-int4-gemm.5090.2026-09-19`).
- K19's grouped small-M GEMM: 0.736× the served GEMV route at B=16
  (`gnf4.kernel.k20-k19-plan-sweep.5090.2026-10-01`).

**NF4's K25 kernel.** It decodes with an exact select tree (`gnf4.kernel.k26-nf4-decode-ablation.5090.2026-10-01`).
With `lut="prmt"` it decodes through byte-permute table lookups instead, bit-identical to the tree. That option is
K39. It is available from 0.50.0 and is opt-in here. experts4bit-qlora serves `prmt` by default on `qwen3_moe` since
its benchmark P158. P158 measured sixteen requests 1.0925× as fast and one unchanged, on Qwen3-30B-A3B on an RTX 5090
(`e4b.serve.p158.k25-prmt.qwen3.5090.2026-10-20`).

**K16's 32- and 64-row tiles.** These tiles (#522) serve experts4bit-qlora's attention projections of 17–64 rows by
default, since its benchmark P124. K34, a sweep of 48 plans, kept the shipped plan: it is the fastest at `qkv`. One
case was faster: `o` at 64 rows, at 0.794× with BLOCK_N 32, a grid-fill effect. That case is about 1 % of the served
step, so no default changes because of it
(`gnf4.kernel.k34-k16-wide-plan-census.5090.2026-10-09`; [results](../kernel/RESULTS-k34-k16-wide-plan-census.md)).

**Row-count invariance.** A token decoded alone and inside a 16-, 17- or 160-token call gets the same bits from three
kernels:

- `gemv_int4_b32` (`gnf4.kernel.int4-gemv-row-invariant.5090.2026-09-24`)
- the NF4 dot-pad GEMV (`gnf4.kernel.nf4-dotpad-gemv-row-invariant.5090.2026-09-24`)
- `combine_rows` (`gnf4.kernel.combine-rows-row-invariant.5090.2026-09-24`)

Two kernels differ only in summation order:

- the grouped int4 GEMM (`gnf4.kernel.int4-grouped-gemm-reorder.5090.2026-09-24`)
- the scalar NF4 GEMV (`gnf4.kernel.nf4-scalar-gemv-splitk-reorder.5090.2026-09-24`)

### Training

This section covers the training path: the backward, the grouped-LoRA delta and the GEMM route.

**The backward is one launch** over the packed bytes. It is on by default (`gnf4.kernel.dgrad`). The table above has
the training step measured with it.

**The grouped-LoRA delta pads by default.** Calls of at least 16,384 routed rows are bucketed (since 0.42.0) and run
as one compact autograd node (since 0.43.0). Shorter calls keep the single padded block. The field recipe of
experts4bit-qlora's training benchmark TC1 is among them. Measured on Qwen3-30B-A3B and one RTX 5090 under torch 2.12
and 2.8 (`e4b.train.pad-buckets.torch28.qwen3.5090.2026-10-06`).

**A delta call too big to pad runs one expert at a time.** A call is too big when its block would pass 2 GiB.
Since #623, that loop is one autograd node, with the old loop's bits. On one RTX 5090 a pooled Qwen3-30B-A3B step,
without its optimizer update, took 0.456 of the old loop's time at 4,096 tokens a micro-batch and 0.752 at 2,048. One
micro-batch at a time is still faster there (`gnf4.kernel.loop-one-node.step.5090.2026-12-24`).

**The single-block ladder is on by default for fp32 adapters.** `NF4_QLORA_SINGLE_LADDER` (#513, #514) puts the single
block's shape on the steps of a ladder, so cuBLAS stops paying a new-shape host cost on nearly every call. Unset is
`auto`: the ladder exactly when the adapters are fp32. `0` turns it off; `1` takes it for any adapter dtype. Measured
with fp32 adapters:

- On a host-bound machine a step took 0.797 of the time (`e4b.train.single-ladder.field.5090.2026-10-08.am81`).
- On a GPU-bound machine it took 1.031, within the registered 1.05
  (`e4b.train.single-ladder-auto.gpu-bound.5090.2026-10-08.am81`).

bf16 adapters, experts4bit-qlora's default, are untouched (1.002).

**The training GEMM route** (`GNF4_TRAIN_GEMM=auto`) is grouped_mm on sm_90, dense off sm_90 for calls with at
most 16 present experts, and the fused kernels everywhere else.

### Correctness contracts

These are the correctness properties the kernels are tested for.

**Offsets are int64.** Every code path that carries the int64 expert-base offset has been tested past its own 2^31
boundary (#87, #374, #386):

- expert offsets, on an RTX 5090 (`gnf4.kernel.expert-offset-boundary.5090.2026-09-05`)
- word offsets on the wide-load and dot-pad routes, on an RTX 5090
  (`gnf4.kernel.word-boundary-wide-dotpad.5090.2026-09-23`)
- the gathers and appenders, under the Triton interpreter
  (`gnf4.kernel.boundary-gathers-appenders.interp.2026-09-23`)

**`combine_rows` and `reduce_partials`** carry an accuracy contract, not a bitwise one. `reduce_partials` is bitwise
the slot-order sum (#393; `gnf4.kernel.combine-rows-accuracy.5090.2026-09-23`,
`gnf4.kernel.reduce-partials-slot-order.5090.2026-09-23`;
[results](../kernel/RESULTS-b393-combine-reduce-bitwise.md)).

**The MXFP4 prefill combine** returns the same bits on every call: 1 distinct output in 50 identical calls (#408;
`gnf4.kernel.mxfp4-prefill-combine-ordered.a2000.2026-09-28`). The QLoRA fused combine was fixed the same way (#409).

### Past VRAM, and provenance

These results cover models larger than VRAM, and the provenance of the bytes that are served and trained.

- **Qwen3-235B-A22B** decodes at 4.3–4.4 tok/s on 15.2 GB of VRAM from a 438 GB checkpoint. Time per token is a
  constant per machine plus the bytes divided by the link speed: `t_token ≈ c_box + bytes/link`. The constant `c_box`
  is 53.5–114.0 ms across seven hosts
  (`gnf4.flagship.235b-phaseB`; [results](../bench/phase3/flagship/RESULTS-flagship-phaseB.md)).
- **The NVMe path is a batch path.** At `S ≈ 3.45 GB/s` a fully cold 235B is ~2.3 s/token. It buys reachability and
  provenance, not latency (`gnf4.nvme.tier-batch-only`).
- **Sizing of pinned host memory** models PyTorch's power-of-two pinned allocator (#71 closed;
  `gnf4.kernel.k29-pinned-charge-cgroup-v2.5090.2026-10-04`).
- **The cold cost model's `link_eff`** is measured per host (`gnf4.calib.link-efficiency.5090.2026-09-24`).
- **Provenance, serving.** gpt-oss-120b serves on its exact released MXFP4 bytes at ppl 26.72 against the
  shipped-precision reference 26.75 (`gnf4.mxfp4.serve-tax-deleted`).
- **Provenance, training.** gpt-oss-120b QLoRA-trains at 9.82 GB peak with its frozen expert bytes hash-identical
  after training (`gnf4.mxfp4.train-9.82gb`).
- **Provenance, reference decode.** The reference MXFP4 decode reproduces Kimi K3's declared reference exactly
  (`gnf4.k3.oracle-exact`).

---

## Defaults and the reads behind them

The table lists each default, where it applies, the setting that switches it back and the measurement behind it. In
the table a read is a registered measurement and a lane is a named benchmark. Each default moved after a registered
read; most reads are experts4bit-qlora's, on Qwen3-30B-A3B and one RTX 5090.

| default | where | way back | read |
|---|---|---|---|
| fp8 compute where fp8 can run (sm_89+), f32 otherwise | paged decode attention | `GNF4_ATTN_COMPUTE=f32` | `gnf4.serve.m3-defaults-on` |
| dot-pad NF4 GEMV at its census shapes, ≥ 160 SMs; since 0.43.0 only under `GNF4_GEMV_BW=0` (the BW GEMV takes the same shapes first) | NF4 decode | `GNF4_GEMV_DOTPAD=0` | `gnf4.serve.m3-defaults-on` |
| bandwidth-targeted NF4 GEMV at Qwen3-30B-A3B's two shapes (≥ 160 SMs, and on 128-SM sm_89 parts: the RTX 4090) and at Granite-3.1-3b-a800m's, OLMoE-1B-7B's and Mixtral-8x7B's (≥ 160 SMs) | NF4 decode | `GNF4_GEMV_BW=0` (`1` forces it everywhere) | `e4b.serve.p116.gemv-bw.qwen3.5090.2026-10-07`; the RTX 4090: experts4bit-qlora P133 (#1695); Granite and OLMoE: experts4bit-qlora P134 (#1697); Mixtral: experts4bit-qlora P141 (#1754) |
| programmatic dependent launch, at most 8 rows | decode kernels | `GNF4_PDL=0`; `GNF4_PDL_MAX_ROWS=0` lifts the cap | `e4b.serve.p113.gnf4-pdl-capped.qwen3-int4.5090.2026-10-04` |
| int4-b32 split-K planned from N alone on every part | `int4_b32._plan` | none (a constant, `SPLITK_R_TERM_MAX_SMS`) | `gnf4.kernel.k30-splitk-r-term.l4.2026-10-05`, `gnf4.kernel.k32-splitk-r-term.a4000.2026-10-05` |
| grouped_mm on sm_90; dense off sm_90 at ≤ 16 present experts | training GEMMs | `GNF4_TRAIN_GEMM=fused` | `e4b.train.h2h.unsloth.qwen3.h100.2026-10-04.route-v2.am81`, `e4b.train.dense-route.mixtral.5090.2026-10-04` |
| prebound Triton launches; since 0.54.0 on Triton 3.8 and 3.9 too | training GEMMs | `GNF4_TRITON_PREBIND=0` | `e4b.train.prebind.qwen3.5090.2026-10-05` (Triton 3.4). On 3.8 and 3.9 the results are the same; no step was timed there |
| a grouping's tables sent to the card once, and compact padded blocks written once, on the RTX 5090 | fused training | `GNF4_ONE_UPLOAD=0`, `NF4_QLORA_ONE_WRITE=0` | same bytes, no speed claimed. In experts4bit-qlora's lane KBR ([results](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/kbr/RESULTS-kbr.md)) the first acted in both arms and the second only in the faster one, among other changes; it does not say what either is worth |
| one grouping per MoE layer pass | grouping | `GNF4_HOST_REUSE=0` | `e4b.train.host-reuse.qwen3.5090.2026-10-04` |
| pinned index ring outside capture | index transfers | `GNF4_PINNED_RING=0` | `e4b.train.host-syncs.qwen3.5090.2026-10-03` |
| prefill M-tile height from the group sizes | NF4 prefill | `GNF4_PREFILL_TILE_RULE=max` | `e4b.train.prefill-tile-rule.qwen3.5090.2026-10-03` |
| forward tiles of at most 64 rows on the RTX 5090 (sm_120, 170 SMs), at Qwen3-30B-A3B's two shapes, for 12,288 to 65,536 routed rows | NF4 prefill | `GNF4_PREFILL_TILE_MAX=128` | `gnf4.kernel.prefill-tile-cap.step.5090.2026-12-24` ([lane TRS](../bench/real-tiles/RESULTS-trs.md)): a training step at 0.921 to 0.971 of the time |
| lean padded LoRA delta | grouped-LoRA delta | `NF4_QLORA_LEAN_DELTA=0` | `e4b.train.lora-delta-lean.qwen3.5090.2026-10-03` |
| bucketed padding at ≥ 16,384 routed rows (`auto`) | grouped-LoRA delta | `NF4_QLORA_PAD_BUCKETS=0` | `e4b.train.pad-buckets.auto.default-decision.5090.2026-10-06` |
| bucketed calls as one compact autograd node | grouped-LoRA delta | `NF4_QLORA_COMPACT_BUCKETS=0` | `e4b.train.compact-buckets.packed-4k.5090.2026-10-07` |
| the single-block ladder for fp32 adapters (`auto`, since 0.44.0) | grouped-LoRA delta | `NF4_QLORA_SINGLE_LADDER=0` (`1` for any dtype) | `e4b.train.single-ladder.field.5090.2026-10-08.am81`, `e4b.train.single-ladder-auto.gpu-bound.5090.2026-10-08.am81` |

---

## What changed — retired, superseded, corrected

This section lists the retired and superseded claims that readers meet most often. The claim register ([`claims.json`](claims.json)) keeps every retired
and superseded claim with its reason or successor. The dated account is under
[What changed](STATUS-RECORD.md#what-changed--retired-superseded-corrected) in `STATUS-RECORD.md`.

- **sm_120 is not "parked".** That roadmap line is retired (`gnf4.retired.sm120-parked`).
- **"4.67× vs the grouped-bf16 execution class" is superseded** (`gnf4.kernel.comparators-v6-execution-class`): that
  backend never ran Unsloth's own kernel; quote the head-to-head.
- **#319 was a mislabelled test case, not an f32 kernel defect.**
  Its open row is retired (`gnf4.open.f32-compute-modes-triton34`).
  The old advice to filter test runs with `-k "f8dot or pf8"` excluded exactly the mislabelled cases.
- **Split-K on the NF4 dot-pad decode GEMV is refuted** by kernel experiment K7.
  Its claim is retired (`gnf4.retired.splitk-gemv`).
- **The int4-b32 split-K R term is off on every part.**
  Its A2000 sweep is retired (`gnf4.serve.int4-b32-splitk-row-term.a2000.2026-09-10`).
  K30 (on an L4) and K32 (on an RTX A4000) both gave the verdict OFF.

**Refuted designs stay closed:**

- a fixed fraction-of-waterfall as a law
- the cold-engine "free floor" premise (`gnf4.cold-engine.phase0-premise-refuted`)
- expert prefetch (`gnf4.flagship.prefetch-closed-negative`)

**Exact, but not levers.** These three give exact results but no gain to act on. They ship opt-in or dormant, never as
defaults:

- K14 (`gnf4.kernel.k14-smallm-int4-gemm-refuted.5090.2026-09-11`)
- K17's fused split-K reduce (`gnf4.kernel.k17-fused-splitk-gemv.5090.2026-09-21`)
- K18's grouped expert GEMV (`gnf4.kernel.k18-grouped-expert-gemv.5090.2026-09-22`)

---

## What is open

This section lists what is still open: known issues, things measured only in part, and corrections that are pending.

- **Arena staging (#60).** Arena staging blocks ~30% of a training step. The next layer's rows are prefetchable
  (`gnf4.open.issues`).
- **The chunked tile table** is measured at 128 experts × 512 rows only, in experts4bit-qlora's benchmark P122. Larger
  tables stay opt-in in experts4bit-qlora.
- **The decode options of 0.45.0** were measured together with experts4bit-qlora's launch-bound glue changes, not
  alone, in its benchmark P127. One request ran 1.1321× as fast and sixteen ran 1.0156×, with bitwise-identical tokens
  (`e4b.serve.p127.launch-bound-glue.qwen3.5090.2026-10-09`). Each option's own share is not measured.
- **The multi-program tile table** is measured at 4 programs on Qwen3-30B-A3B int4 only. With 8 programs it was not
  approved (`e4b.serve.p126.tile-programs.qwen3-int4.5090.2026-10-09`).
- **A per-shape plan for the small-M GEMM** would choose BLOCK_N so the grid fills the card. It is not measured in the
  server. K34 put it at 0.794× for one case, about 1 % of the step.
- **The bandwidth GEMV** is measured at four families' expert shapes on an RTX 5090: Qwen3-30B-A3B,
  Granite-3.1-3b-a800m, OLMoE-1B-7B and Mixtral-8x7B. On an RTX 4090 it is measured at Qwen3-30B-A3B's only. Other
  families, shapes and cards are not measured.
- **The cold cost model** has two gaps. The reason two gen 4 x16 hosts measured different `link_eff` is unmeasured.
  And `cold_dest="deadline"` still omits the hybrid tier's mixed-layer dispatch term.
- **`docs/context-budgets.md` is measured at the first stage only.** Full-depth confirmation is pending
  (`gnf4.open.context-budgets-rung-two`).
- **`docs/cold-engine/STAGE3-SYNTHESIS.md`** has one outstanding correction. Quote no read count from it until gate 1
  is re-run.
- **Every non-CUDA row is a port target.** `PROJECTIONS-multiarch.md` is arithmetic, timestamped before any hardware
  run (`gnf4.projection.multiarch`, projected).

---

## Reading the numbers without getting them wrong

Four rules for quoting a number from this page:

- **Quote the hardware and the baseline.** Ratios move with the card, and almost every ratio here is against this
  project's own per-expert loop or the dequant path (bitsandbytes `dequantize_4bit` per active expert, then a bf16
  matmul), not a third party's kernel, except the head-to-head that says so.
- **Benchmark on real text.** Random token ids understate this kernel: 2.75× against 4.50× on prose, on a 4090
  (`gnf4.kernel.e2e-training-real-prose`).
- **Peak VRAM does not improve.** The fused runs peak higher. Only the transient memory held from forward to backward
  shrinks.
- **Quote the register that owns the number.** A model-level figure is registered in
  [experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora)'s `docs/claims.json`. Examples are tok/s for
  a named model on a named card, and a perplexity-gate verdict. Quote such a result with that register's claim ID and
  status. A `measured-private` status there means not publicly reproducible, exactly as here. Three rows here have
  that status: `gnf4.serve.int4-b32-gemv`, `gnf4.serve.gptq-pack-int4-b32`, `gnf4.serve.decode-glue-kernels`.

---

## Where the detail is

Each kind of detail has its own place:

- [`STATUS-RECORD.md`](STATUS-RECORD.md): the dated history up to 0.43.0, with every superseded reading and its
  reason. It is frozen and is not appended to.
- [`claims.json`](claims.json) ([schema](claims-schema.md)): every claim's full text, conditions, status and evidence.
- [`CHANGELOG.md`](../CHANGELOG.md): each release and the measurements behind it. [`changelog.d/`](../changelog.d/)
  holds what has merged since 0.43.0.
- `kernel/RESULTS-*.md` and the `RESULTS-*.md` under `bench/`: the results and verdict of each benchmark.
- [`capabilities.json`](capabilities.json), [`SOLUTIONS.md`](SOLUTIONS.md), [`KERNEL_CONTRACT.md`](KERNEL_CONTRACT.md)
  and [`TOLERANCE_CONTRACT.md`](TOLERANCE_CONTRACT.md): entry points, layouts and the fidelity bound.
