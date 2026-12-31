# Kernel contract — grouped W4A16 GEMM over fused NF4 expert stacks

*Phase 0 deliverable (Gate 0). This document is the successor to the
referenced-but-absent `kbit_gemm_context.md` (see Deviations) and is written against the two
sources that actually exist: the locked Experts4bit design (bnb #1849 discussion / #1965 PR)
and the **merged** #1949 `gemm_4bit` kernel family (bnb main, milestone v0.50.0, merged
2026-05-21).*

> **Status note (2026-09-04).** This contract is the Gate-0 design record of
> the NF4 kernel and is kept as written: "Phase 4" for sm_120 below is that
> schedule (sm_120 shipped in 0.15.0 and is the primary serving target, per
> `docs/STATUS.md`), and the "storage-only asterisk" framing is version-aware
> on `docs/solutions/nf4-grouped-gemm-without-bf16-materialization.md`. The
> next section is the current layout summary for every shipped format; the
> consumer's stores are built to it, and moving a layout is a
> `public-api-change` under `docs/change-impact.json`.
>
> Three more places where the record below is the design, not the shipped
> code: (1) the *Inputs* table and *Op naming* — the shipped entry point is
> `nf4_grouped.gemm_4bit_grouped(a_cat, B, absmax, sizes, expert_ids, ...)` in
> this package, with `absmax [E, N, K//64]` fp32 and `sizes` the per-group
> token counts (no `group_offsets`, `shapeB`, `quant_type` or `bias`
> arguments, and no `bitsandbytes::` op); its docstring is the signature of
> record. (2) *Regimes*: the backward did not stay on the dequant path — it
> ships in one launch as `dgrad_4bit_grouped`, the `nf4_qlora` default since
> the 0.10.0 release (`gnf4.kernel.dgrad`). (3) *Fallback contract*: what
> ships is a floor, not a ceiling — `nf4_grouped.decode_dispatch` sends a
> decode call under `DECODE_MIN_FUSED_BYTES` of weight+absmax traffic to the
> dequant path, and integrations route it there; the op itself always runs
> fused (`gnf4.kernel.decode-speed-census`).

## Layouts at a glance (current)

| format (module) | packed | scales | notes |
|---|---|---|---|
| NF4 (`nf4_grouped`) | `[E, N, K//2]` uint8, high nibble first (even `k` in the high nibble, odd in the low) — the bitsandbytes `gemm_4bit` layout | absmax `[E, N, K//64]` fp32 | `K % 64 == 0`; `nf4_grouped.repack_from_bnb` builds these from per-expert `quantize_4bit` state and de-nests `compress_statistics` |
| MXFP4 (`mxfp4_grouped`) | blocks `[E, N, K//2]` uint8, low nibble first (even element) | e8m0 `[E, N, K//32]` uint8 | `K % 32 == 0`; gpt-oss `[E, N, K//32, 16]` blocks flatten to that width as a contiguous view (`mxfp4_loader.to_kernel_shapes`) |
| int4-b32 (`int4_b32`) | `[E, N, K//2]` uint8, levels -8..7 stored offset-binary, even `k` in the low nibble | `[E, N, K//32]` fp16 | `K % 32 == 0`; `int4_pack_ref.pack_int4_b32` (round-to-nearest) and `gptq_pack.gptq_pack_int4_b32` (calibrated) emit the same bytes |
| fp8 KV (`fp8_kv`) | 16-token packed rows, e4m3 payload plus fp32 scales (`pack_kv_block`, `kv_block_bytes`) | per-(token, head), or `k_groups` sub-row groups | `fp8_paged_attn.fp8_paged_decode_attention` reads them through a block table; `k_row_bytes` / `v_row_bytes` override the stride per layer |

## Boundaries (2026-09-05)

Two limits every shipped kernel now states rather than discovers at run time.

**Offset arithmetic is int64 for every expert base.** A Triton kernel that
loads an expert id (or a block-table row) from an int32 tensor and multiplies
it by a stride evaluates the product in int32 unless the index is widened
first, so a stack whose highest base offset reaches 2^31 bytes wrapped to a
negative offset and faulted (#87, measured at exactly `max(expert_ids) *
stride_be == 2**31`: 256 experts of 8 MiB pass, 257 fault). The rule, in
every kernel that carries the pattern: the expert id is cast to int64 at its
load (`eid = tl.load(...).to(tl.int64)`) *before* any stride product, so the
whole base expression promotes; a stride that itself exceeds 2^31 is passed
as an i64 argument by Triton's specialization. Carriers: `nf4_grouped`
(`_gemm_nf4_grouped`, `_gemv_nf4_grouped`, `_gemv_nf4_grouped_splitk`,
`_gemv_nf4_dotpad`, `_gemv_nf4_dotpad_splitk`, `_gemv_nf4_bw`, `_dgrad_nf4_grouped`),
`mxfp4_grouped` (`_gemm_mxfp4_grouped`, `_gemv_mxfp4_grouped`,
`_gemv_mxfp4_b32`), `int4_b32` (`_gemv_int4_b32`, `_gemv_int4_b32_grouped`, `_gemm_int4_b32_grouped`),
`host_gather._gather_rows`, the `mxfp4_pipelined` / `mxfp4_residency` gathers
(slot × row words), the `fp8_kv` appenders (block-table row × row bytes) and,
from this date, the four `fp8_paged_attn` decode kernels, whose block-table
row was still scaled by `k_row_bytes` / `v_row_bytes` in int32 (a pool past
2^31 bytes wrapped on the reader while the writer was already widened). The
M-tile kernels also widen the tile's `row0`, so activation and output row
offsets (`(row0 + offs_m) * K`, `* N`) cannot wrap at `T * max(K, N) >= 2^31`
elements; the decode GEMVs index their rows by program id and are bounded by
their contract (one token per group, `T` in the hundreds), which keeps
`T * max(K, N)` far below 2^31 without a cast. Pack and reference ops are
pure torch and index in int64. The straddling regression is
`kernel/test_expert_offset_boundary.py`: for each kernel carrier except the
gathers and the `fp8_kv` appenders (those are covered on CPU only, by the
interpreter suite below: #386) and `_gemv_nf4_bw` (below), the experts (or
pool rows) whose base offsets sit just below and just above 2^31 are compared
with the pure-torch reference, every above-boundary case in its own process
(an illegal access poisons the CUDA context). `kernel/test_offsets_2gib.py`
keeps the original 258 x 8 MiB reproduction.

Both of those need CUDA and about 2.3 GiB of free device memory, so on every
runner this project has they skip in full: until 2026-09-21 nothing CI could
run failed when the promotion was dropped, which is how the MXFP4 port shipped
without it (#205). `kernel/test_offset_boundary_interp.py` closes that on CPU
under `TRITON_INTERPRET=1`. Each case maps ~4 GiB of address space with
`torch.empty` and writes three small tiles into it; Linux commits on touch, so
resident memory stays about 0.5 GiB. The stack's base sits at the boundary, so
the correct offset and the wrapped one are **both inside the mapping** and a
kernel that wraps misreads a decoy tile instead of faulting -- an assertion
rather than a crash. Every case also asserts the decoy is distinguishable, so a
geometry that stopped straddling fails instead of passing quietly.

Since 2026-09-23 the interpreter suite also covers the carriers the GPU suite
never calls (#386):
- **The int64-word gathers.** These are `host_gather`, `mxfp4_pipelined` and
  `mxfp4_residency`. They multiply an int32 id or slot by `row_words`, so they
  wrap at 2^31 words = 16 GiB. An int32 wrap moves an address by 2^32 words, so
  each case needs ~32 GiB of address space. That is mapped `MAP_NORESERVE`,
  because the heuristic overcommit check refuses a `torch.empty` larger than
  RAM + swap and does not charge this mapping.
- **The `fp8_kv` appenders.** These are byte-addressed, and a case checks WHERE
  their bytes land: the true row holds the token and the wrapped row keeps its
  decoy. Their e4m3 rounding stays `test_fp8_kv_append.py`'s GPU-only bitwise
  gate.

Calibrated against a copy with the five straddling promotions removed: every
case fails at the wrapped address (`kernel/receipts-386/interp/`, claim
`gnf4.kernel.boundary-gathers-appenders.interp.2026-09-23`).

Two things that make such a test vacuous if missed, both learned by writing one:

- **A stride must itself fit in int32.** Triton specialises integer arguments,
  so a stride >= 2^31 is passed as i64 and the product cannot wrap whatever the
  index dtype is. A first draft using `stride = 2**31` passed against a
  deliberately unpromoted kernel.
- **The wide-load and dot-pad decode routes are word-addressed.** The wrapper
  hands them `B.view(torch.int32)`, so the kernel multiplies the expert id by a
  stride counted in 32-bit words and their wrap is at 2^31 **words** = 8 GiB of
  packed bytes, four times further out than every byte-addressed route. A
  fixture built on the 2 GiB byte boundary gives them a product of 2^29, which
  does not wrap, so those arms pass with the promotion removed. The CPU suite
  gives the wide route its own 16 GiB-of-address-space case;
  **the wide and dot-pad arms of `test_expert_offset_boundary.py` are built on
  the byte geometry and therefore do not straddle their own boundary** -- the
  0.30.1 note, which counts the wide-load and dot-pad forms among the routes
  its boundary file samples above 2^31, holds for the scalar, split-K and vec
  routes only. The bandwidth-targeted route (`_gemv_nf4_bw`, `GNF4_GEMV_BW`; the
  default at its eight licensed shapes on >= 160-SM parts and Qwen3's two on 128-SM sm_89 parts) is word-addressed the same way and promotes the expert id
  to int64 before any stride product, but **no boundary test has an arm for it
  yet**: it is not observed past its 2^31-word boundary. The wide and dot-pad
  routes' own
  boundary is covered on a GPU by `kernel/test_offset_boundary_words_gpu.py`:
  a real 16 GiB buffer puts the target expert past 2^31 words with a decoy at
  the wrapped address. Lane B374 observed it on an RTX 5090 on 2026-09-23,
  with 4/4 cases passing on the shipped kernels and 4/4 reading the decoy with
  the six promotions stripped (`kernel/RESULTS-b374-word-boundary-gpu.md`,
  claim `gnf4.kernel.word-boundary-wide-dotpad.5090.2026-09-23`).

**The Triton interpreter does wrap int32 offset arithmetic.** The 0.14.0
CHANGELOG states that `TRITON_INTERPRET=1` "evaluates offsets with int64
semantics and the overflow cannot manifest there". Measured on triton 3.4.0 /
torch 2.8.0 / numpy 2.3.2 that is false: the interpreter evaluates
`int32_tensor * python_int` under NEP 50, where the Python int is weak, so the
product stays int32 and wraps (expert 256 x 8 MiB -> -2147483648). That entry is
superseded by this paragraph. The property is pinned by
`test_interpreter_arithmetic_still_wraps`, so if a future triton or numpy
widens it the suite says so rather than silently losing its power.

**Shared-memory feasibility is decided before the launch.** A tile
configuration whose shared-memory need exceeds the device's limit is refused
or re-dispatched *before* the launch, never surfaced as Triton's
`OutOfResources` (#324). The limit is queried once per device
(`_triton_shim.device_shared_mem_limit`; 0 when unqueryable — no triton, no
device, interpreter mode — and 0 never refuses). Rules by kernel:

| kernel | tile term that scales | rule |
|---|---|---|
| NF4 M-tile (`_gemm_nf4_grouped`) | `stages * (BLOCK_M*BLOCK_K*2 + B tile)` | `nf4_grouped.prefill_fit` steps stages, then `BLOCK_M`, then stages again to the largest configuration that fits under the limit minus `PREFILL_SMEM_HEADROOM`; the smallest configuration still over the limit raises `UnsupportedShapeError` (an explicit `prefill_config=` is launched as given) |
| fp8 paged decode, packed fp8 (`_fp8_paged_decode_packed_f8`) | `(stages-1) * (2*BT*H_kv*D + BT*H_kv*D/k_groups + BT*H_kv*4)` | `fp8_paged_attn.packed_unsupported`: above the limit, the split fp8 kernel serves the call with one `RuntimeWarning` per geometry; the model reproduces the one measured overflow (148 480 B at D=256, 8 kv heads) and admits every packed geometry the suite runs on a 101 376 B card; the launch keeps its overflow catch for what the model misses |
| fp8 paged decode, packed f32 | no calibrated model | an overflow at the launch falls back to the split f32 kernel the same way |
| fp8 paged decode, split (f32 and fp8) | `KTILE * D` per K and V | an overflow at the launch is raised as `UnsupportedShapeError` naming the geometry, Triton's required bytes and the limit (reduce `ktile` or `num_stages`) |
| MXFP4 M-tile / GEMV, int4-b32 GEMV / M-tile, NF4 scalar / wide / dot-pad decode GEMVs | fixed tiles (`BLOCK_K` 32 or 64, `BLOCK_N` ≤ 128) | no runtime dimension scales the tile; every configuration fits a 64 KB LDS |
| NF4 bandwidth-targeted decode GEMV (`_gemv_nf4_bw`, default at its licensed shapes on >= 160-SM parts; Qwen3's on 128-SM sm_89 parts) | a `[BLOCK_N, KC/64, 8]` int32 tile per K-step; `BLOCK_N` and `KC` come from the plan (`GNF4_GEMV_BW_PLAN` / `bw_config`, else K33's table `_BW_PLANS`, else 16 x 256) | `_bw_check_plan` checks only that they are powers of two: there is no feasibility check before launch, so an oversized caller plan fails at the launch |
| dense bf16 single-row decode GEMV (`dense_gemv._gemv_bf16_kernel`, K35) | a `[BLOCK_N, KC]` bf16 weight tile per K-step; `BLOCK_N` and `KC` come from the frozen plan (`dense_gemv.PLANS`, else 2 x 1024, untimed) | no runtime dimension scales the tile: the plan is fixed, so nothing is checked before the launch |
| int8-weight single-row decode GEMV (`dense_gemv._gemv_i8_kernel`, K36) | a `[BLOCK_N, KC]` int8 weight tile per K-step, widened to fp32 in registers; `BLOCK_N` and `KC` come from the frozen plan (`dense_gemv.PLANS_I8`, else 4 x 1024, untimed) | no runtime dimension scales the tile: the plan is fixed, so nothing is checked before the launch |
| int8-weight projection, one row (`dense_i8._gemv_i8_kernel`, K37) | a `[BLOCK_N, KC]` int8 weight tile per K-step, widened to fp32 in registers; `BLOCK_N` and `KC` come from the frozen plan (`dense_i8.PLANS_GEMV`, else 4 x 512, untimed) | no runtime dimension scales the tile: the plan is fixed, so nothing is checked before the launch |
| int8-weight projection, 2 to 16 rows (`dense_i8._gemm_i8_small_kernel`, K37) | a `[16, BK]` bf16 activation tile beside a `[BLOCK_N, BK]` int8 weight tile dequantized to bf16 in registers; `BLOCK_N` and `BK` come from the frozen plan (`dense_i8.PLANS_SMALL`, else 32 x 256, untimed) | no runtime dimension scales the tile: the plan is fixed and the row tile is 16 (M > 16 is refused before the launch) |
| int4-b32 grouped GEMV (`_gemv_int4_b32_grouped`, K18) | the expert-id histogram, `next_pow2(E + 1)` int32 bins, beside the served GEMV's fixed tile (`int4_b32.GROUPED_MT_DEFAULT` = 4 rows per program) | `gemv_int4_b32_grouped` refuses `E > int4_b32.GROUPED_E_MAX` (4095: a 16 KiB histogram, so every admitted configuration fits a 64 KB LDS) with `UnsupportedShapeError` before the launch; the refusal names `gemv_int4_b32`, which serves any `E` |
| int4-b32 small-M GEMM (`_gemm_int4_b32_smallm`, K16) | the `[BLOCK_M, KC]` bf16 activation tile beside the `[BLOCK_N, KC]` dequantised weight tile; `BLOCK_M` is 16, 32 or 64 by row count (`int4_smallm.smallm_block_m`) | no feasibility check before launch: the largest tile the suite runs (64 rows, `BLOCK_N` 64, `KC` 256, 2 stages) compiles and passes on a 101 376 B sm_86 card (A2000); `gemm_int4_b32_smallm` refuses more than `int4_smallm.SMALLM_ROWS_MAX` (64) rows, and an explicit `block_m` that cannot hold them, with `ValueError` before the launch |
| int4-b32 grouped small-M GEMM (`_gemm_int4_b32_grouped_smallm`, K19) | the `[BLOCK_M, KC]` bf16 activation tile beside the `[BLOCK_N, KC]` dequantised weight tile, one expert per tile; `BLOCK_M` is 16 (the default) or, over a split table (`nf4_grouped.build_group_tiles_split`), 32 or 64 for the full tiles (`int4_smallm.GROUPED_BLOCK_M`) | no feasibility check before launch: the largest tile the suite runs (64 rows, K19's default `BLOCK_N` 32, `KC` 256, 2 stages) compiles and passes on a 101 376 B sm_86 card (A2000); a `block_m` outside `GROUPED_BLOCK_M` is refused with `ValueError` before the launch, and every tile of the table must hold at most `block_m` rows (the split builder's do) |

`UnsupportedShapeError` is a `ValueError` carrying `kernel`, `shape`,
`need_bytes`, `limit_bytes`; the CPU unit test
(`kernel/test_shape_feasibility.py`) drives every selection rule with mocked
limits and, under `TRITON_INTERPRET=1`, checks that a fit-down still matches
`dequant_ref`.

## What the kernel computes

For each MoE block projection (`gate_up`, `down`) and a batch of routed tokens:

```
out[t, :] = act[t, :] @ dequant_nf4(B[e(t)]).T          for every token t routed to expert e(t)
```

with the dequantization fused **inside** the GEMM mainloop — the bf16 expert weight is never
materialized in global memory. This deletes the storage-only asterisk: NF4 stops costing a
dequant round-trip per use.

## Inputs (adopting #1949 conventions wherever they are pinned)

| input | shape / dtype | convention source |
|---|---|---|
| `A` (activations, gathered) | `[T_total, K]` bf16 (fp16 accepted) | #1949: `A ∈ {fp16, bf16, fp32}` |
| `B` (packed experts) | `[E, N, K/2]` uint8 (two NF4 nibbles/byte), per-expert canonical `[out, in] = [N, K]` | #1949 canonicalizes packed weights to `[N, K]`; transposed-quantized layout is deprecated there — we require canonical from day one |
| `shapeB` | `[N, K]` per expert | #1949 op arg |
| `absmax` | fp32, `[E, ceil(N·K / blocksize)]` | #1949 op: `absmax must be float32` |
| `blocksize` | 64 default; `K % blocksize == 0` enforced | e4b locked design (maintainer: divisibility enforced so expert slices land on block boundaries) |
| `quant_type` | `"nf4"` (fp4 accepted for parity with #1949) | #1949 |
| nested absmax (optional, v2) | `absmax_8bit` + `absmax_code` + `absmax_offset` | #1949 op signature trio, adopted **by name**; e4b v1 defers `compress_statistics`, so v1 of this kernel does too |
| `group_offsets` | `[E+1]` int32, prefix-sum of tokens-per-expert after token→expert sort | NEW (the grouping dimension) |
| `expert_ids` | `[G]` int32, the experts with ≥1 token (sparse group list) | NEW |
| `bias` | optional `[E, N]` | mirrors #1949's fused bias |

Output: `[T_total, N]` bf16, grouped in sort order; the caller scatters back via the inverse
permutation (sort + scatter live OUTSIDE the kernel, same contract as every grouped-GEMM).

**Op naming:** `bitsandbytes::gemm_4bit_grouped` — the #1949 signature plus
(`group_offsets`, `expert_ids`) and an expert-major leading dim on `B`/`absmax`. Framing for
Phase 5: *the expert-grouped extension of the #1949 kernel family* — same codebook handling,
same absmax conventions, same dispatch philosophy (conservative heuristics, dequant+linear
fallback above a size threshold).

**Convention correction (recorded):** the roadmap shorthand said "E4M4 absmax". The merged
#1949 source contains no E4M4; the pinned convention at the op boundary is **fp32 absmax**
with an optional 8-bit nested trio (`absmax_8bit`/`absmax_code`/`absmax_offset`). We adopt
what is actually in the code.

### Frozen row placement during training

`nf4_qlora.fused_grouped_lora` accepts a keyword-only `frozen_expert_ids`.
Each element is the physical packed-row index for the corresponding logical
group in `expert_ids`. The packed projection, its scales, the input gradient
and any replacement weights returned by `weights_fn` must use the same order.
The token grouping, trainable matrices and their gradients use logical IDs.
Omitting the keyword selects the identity mapping. Supply both LoRA matrices
or omit both when the projection is frozen. An incomplete pair raises.

`nf4_qlora.ExpertRowOrder(order)` requires a complete slot-to-ID permutation.
`slots(ids)` maps the groups to physical slots. `plan(ids, limit)` returns a
minimum-row covering set of at most `limit` half-open ranges. A range can
contain unrequested rows. Keep the mapping and staged buffers alive for every
consumer. The caller orders transfers and verifies actual coverage before reads.

## Kernel tiers (mirroring #1949's structure)

| tier | target | dtype | this project's scope |
|---|---|---|---|
| MMA `m16n8k16` | sm80+ (A2000/3090 = sm_86 dev targets; sm_120 in Phase 4) | bf16/fp16 | **primary** |
| SIMT | sm60+ | any | fallback, correctness reference on-GPU |

NF4 dequant in-loop: 16-entry codebook in registers/constant memory (LUT), blockwise absmax
applied per K-tile, MMA accumulate in **fp32**, single bf16 downcast at epilogue.

## The grouping design center

Fine-grained MoE is the battlefield: per-expert token counts at decode are ~1 (see census).
Launch amortization is therefore the design center, not an optimization:

- token sort + `group_offsets` computed once per layer per step (outside the kernel);
- **persistent-kernel scheduling** over variable-size groups — one launch walks all groups,
  tiles sized from the census (small-M tiles dominate);
- skinny-shape configs autotuned from the census table, not intuition — this is precisely
  Marlin's documented failure mode and the reason a rival kernel doesn't already win here.

## Regimes (the three columns every measurement carries)

| regime | M per active expert (census-derived) |
|---|---|
| decode bs1 | ~1 token/expert, k experts active (k=8 of 64/128; k=4 GPT-OSS) |
| prefill (S=2048, bs1) | mean S·k/E: 256 (OLMoE), 128 (Qwen3/Gemma-4), 64 (GPT-OSS); multinomial spread in census |
| training microbatch (mb=1, seq 2048, packed) | same shape as prefill; backward stays on the dequant path in v1 (scope control) |

## Training route, stated as data (`nf4_route`)

`MIN_CAPABILITY = (8, 0)` is the fused NF4 kernels' documented floor and `GROUPED_MM_CAPABILITY = (9, 0)` the one
capability where `GNF4_TRAIN_GEMM=auto` takes the dequantise + `torch._grouped_mm` route. `route_for(capability, *,
has_grouped_mm, requested, n_groups)` is the decision itself, a pure function (off sm_90, `auto` is `dense` for a call
with 1 to `DENSE_AUTO_MAX_GROUPS` present groups); `train_gemm_route` resolves a live device through it.
Below the floor `route_for` answers `None` with the reason. The launch path did not change: nothing refuses on the floor
at launch time. `GNF4_TRAIN_GEMM=decoded` is opt-in only (`auto` never answers it): per chunk of present groups, one
`dequant_groups` launch and one grouped bf16 GEMM launch, the chunk's bf16 decode capped at `GNF4_DECODED_MAX_BYTES`
(default `DECODED_MAX_BYTES_DEFAULT` = 256 MiB, at least one expert per chunk; `decoded_chunks` is the plan as a pure function).

`GNF4_DECODED_FROM_ROWS` sends only the long calls there: `off` (the default), `on` (`DECODED_FROM_ROWS` = 128) or a whole
number from 2, the mean rows per group a call must carry. `route_by_rows` is the rule. It applies where `auto` answers `fused`,
and reads nothing but the sizes, so a forward, its recompute and its backward take one route. The routes round differently:
with the switch on, a row's last bits depend on how long its call was. experts4bit-qlora's lane DNM timed it on one RTX 5090:
micro-batches of about 3,800 positions took 17 % less time, and gradients were about 7 % further from fp32. Whole trainings ran with it
only beside that package's two padding switches.

## Fallback contract

Above the size threshold where dequant+`grouped_mm` wins (roofline: compute-bound cells),
dispatch falls back exactly as #1949 does. The kernel must never be a regression: dispatch
is conservative, calibrated on the Phase-1 baseline table.

Training (`FusedGroupedNf4`) has its own fallback under `GNF4_TRAIN_GEMM=auto`, each step read on the full training step by
experts4bit-qlora. On sm_90 it is dequant + `torch._grouped_mm` (TC1c amendment 6). Elsewhere a call with at most
`nf4_route.DENSE_AUTO_MAX_GROUPS` present groups dequantizes one expert at a time into `torch.mm` (TC1 amendment 22), and
calls with more groups stay on the fused kernels.

## Deviations from the roadmap (recorded at Gate 0)

1. **`kbit_gemm_context.md` does not exist** — not local, not in any pjordanandrsn repo
   (GitHub code search: 0 hits). This contract is written against DESIGN.md (bnb-moe-4bit
   locked design) + the merged #1949 source, and supersedes the missing reference.
2. **"E4M4 absmax" not found in #1949's merged code** — adopted the actual op-boundary
   convention instead (fp32 absmax + nested 8-bit trio). If E4M4 exists in a later kbit
   iteration, Phase 5's rebase picks it up then.
