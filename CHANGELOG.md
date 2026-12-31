# Changelog

## Unreleased

Changes merged since the last release are one file each in [`changelog.d/`](changelog.d/); the release moves them into its section here. To add an entry, add `changelog.d/<pr-or-slug>.md`; never edit this section by hand.

## 0.54.0 — 2026-12-31 — fused training on the RTX 5090, Triton 3.8 and 3.9, and second gradients

**0.54.0.** Faster fused NF4 training on an RTX 5090 without a setting, the launch shortcut on the Triton that a fresh install brings, and an error or the right number where second gradients were silently wrong. Upgrade if you train through the fused path, or give the CPU kernels `threads=` in a process that also uses PyTorch. Otherwise there is nothing to do. experts4bit-qlora's floor stays at 0.43.0.

**Documentation.** The front page, the six guides under `docs/solutions/`, the feature descriptions in `docs/capabilities.json` and the prose of `docs/STATUS.md` are rewritten in plain language. Commands, code and measured numbers are unchanged.

**What changes without a setting**

| Change | Whom it reaches | What was measured | The old way back |
|---|---|---|---|
| The adapters' per-expert loop copies each row once (#623) | adapter calls whose padded block would pass `NF4_QLORA_PAD_BYTES_LIMIT` (2 GiB), on any card | one RTX 5090, a pooled Qwen3-30B-A3B step: 0.456 of the time at 4,096 tokens a micro-batch, 0.752 at 2,048 | no setting; the bits are the same but for the cases its entry names |
| Forward tiles of at most 64 rows (#627) | the RTX 5090, at Qwen3-30B-A3B's two expert shapes and 12,288 to 65,536 routed rows | one RTX 5090, a Qwen3-30B-A3B step: 0.958 (bf16 adapters) and 0.971 (fp32) at 4,096 tokens, 0.921 and 0.936 at 2,048 | `GNF4_PREFILL_TILE_MAX=128` |
| Padded blocks written once, a grouping's tables sent once (#639) | the RTX 5090, fused training | no speed claimed for the two; same bytes | `NF4_QLORA_ONE_WRITE=0`, `GNF4_ONE_UPLOAD=0` |
| The launch shortcut on Triton 3.8 and 3.9 (#633) | torch 2.14 to 2.16, any NVIDIA card | no speed claimed: the same results, less host time for each launch | `GNF4_TRITON_PREBIND=0` |
| GPT-OSS's fused training copies each expert's adapter once (#612) | `ExpertsMxfp4LoRA(mode="fused")` | no time and no peak; the result is the same to rounding | no setting |
| `threads=` no longer changes PyTorch's thread count (#624) | the grouped CPU kernels | no speed; no output byte changes | no setting |
| Half an adapter pair raises (0.53.0) | `fused_grouped_lora` | | give both matrices or neither |

- **The times are for forward and backward, without the optimizer update,** on one RTX 5090 each. No other card was timed.
- **Don't multiply the gains.** The 64-row times were taken with the old loop.
- **Pooling is still not the faster choice.** On those rows, one micro-batch at a time was faster than the pooled step with the new loop.

**Fixed: wrong second gradients, without an error or a warning (#640).** Only code that asks for a gradient of a gradient (`create_graph=True`) is affected. Ordinary training never does.

| Since | Where | Now |
|---|---|---|
| 0.10.0 | the compiled backward of fused training, with adapters; on by default | an error that names the way out (#641) |
| 0.36.0 | `NF4_QLORA_COMPACT_DELTA=1`, off by default | the right numbers (#639) |

The second one comes on by itself with experts4bit-qlora's `keep_layers_under_gb`, from its 0.61.0 on. The per-expert loop raises for `create_graph=True` too, and says what to set.

**Coming from 0.52.0:** 0.53.0 was tagged but never published on PyPI or as a GitHub release. Its section below is new to you too. One change there can stop code that ran: `fused_grouped_lora` raises when it gets only one of `lora_A` and `lora_B`.

**With experts4bit-qlora 0.60.0 or older:** its option `E4B_DOWN_SKIP=1` (off by default) does not recognise this kernel and leaves the step as it is without the option: the training is right, the option's small memory saving is gone.

**With torch 2.9:** it brings Triton 3.5, which the launch shortcut does not cover. The import says so once; the results are the same.

**New and off by default:** `GNF4_DECODED_FROM_ROWS=on` decodes each expert once in long training calls: 17 % less time for micro-batches of about 3,800 positions on one RTX 5090, with gradients about 7 % further from fp32. `ExpertRowOrder` and `frozen_expert_ids` for a reordered frozen base (0.53.0). `NF4_QLORA_BUCKET_ADMISSION=1` and `GNF4_DGRAD_TILE_RULE=cost` are experiments: each failed a registered bar and stays off.

### Long training calls can decode their weights once (`GNF4_DECODED_FROM_ROWS`, off by default)

- `GNF4_DECODED_FROM_ROWS=on` sends a call with at least 128 rows per expert through the decoded route: weights to bf16
  once per chunk, then one plain product. Shorter calls keep today's kernels. A whole number from 2 sets another limit.
- The sizes alone decide, so forward, recompute and backward agree. An explicit `GNF4_TRAIN_GEMM` still wins.
- The decoded route (`GNF4_TRAIN_GEMM=decoded` too) sends one table per layer. It kept 64, one per projection, so a
  48-layer model built most of them again in every backward. `GNF4_ONE_UPLOAD` now serves this route as well.
- **Speed, one RTX 5090** (experts4bit-qlora, lane DNM, Qwen3-30B-A3B): micro-batches of about 3,800 positions took 17 %
  less time. At 512 and 1,024 positions no call changed. The two routes round differently: gradients were about 7 % further
  from fp32 than with today's kernels.
- **Whole trainings:** with experts4bit-qlora 0.61.0's two padding switches beside it, six trainings took 139 s in place of 302 at
  4,096 tokens a micro-batch and ended at the same held-out loss. What this switch saves alone in a whole training was not measured,
  and at 2,048 tokens it hardly acts. A chunk of decoded weights takes up to 256 MiB more memory (`GNF4_DECODED_MAX_BYTES`).

### The launch shortcut also covers Triton 3.8 and 3.9, and an unknown Triton is named once

The training kernels skip Triton's per-call argument binding, but only on Triton releases whose launch code was read. That list stopped at 3.7, so an install with a newer Triton (3.8 beside
torch 2.14, 3.9 beside torch 2.15 and 2.16) ran without the shortcut and without a word: the same results, more host time for each launch.

- 3.8 and 3.9 are on the list. 3.8 launches as 3.7 does; 3.9 adds one compile setting (`fpsan_homomorphic_casts`) to every launch, and the shortcut's key now carries it.
- A Triton that is not on the list gets one warning when the kernels are imported. That includes 3.5, which torch 2.9 installs. `GNF4_TRITON_PREBIND=0` turns the shortcut off, and the
  warning with it.
- Tested without a card under Triton 3.4.0, 3.8.0 and 3.9.0: for all four training kernels both ways hand the launcher the same compiled kernel, grid, stream and arguments.
- Tested on an RTX 5090 with Triton 3.8.0 beside torch 2.14.1 and 3.9.0 beside torch 2.15.0: all 29 tests of the shortcut passed under each, none skipped, with outputs
  exactly equal in value to those of Triton's own launch. No speed is claimed: no training step was timed, and a sequence of launches that waits on the card ran no faster with the shortcut.

### Second gradients through fused training are refused where they were wrong

With `create_graph=True` the compiled backward of the frozen projection (routes `fused` and `decoded`, the default since v0.10.0) was missing from the second gradient. With adapters
nothing said so (#640). It now raises, and the message names `dgrad_kernel=False`, whose per-expert loop gives the right one for this part. **Ordinary training is not touched**: it never asks for a second
gradient, and no gradient changes.

- The projection raises only where something would be lost: a loss that is linear in its output still runs.
- The LoRA delta's compact buckets and the device-routes prototype (`GNF4_DEVICE_ROUTES=1`) refuse every `create_graph=True`. The buckets raised before as well; the message now names `NF4_QLORA_COMPACT_BUCKETS=0`.
- In a whole experts4bit-qlora model, call `disable_fast_train(model)` instead, with eager attention and, if layers are checkpointed, `use_reentrant=False`.
- Tested on a CPU, with stand-ins for the compiled kernels (`kernel/test_nf4_qlora_grad.py`, `kernel/test_device_routes.py`). Not run on a card; the routes `dense` and `grouped_mm` need one and are untested here.

### On the RTX 5090 the compact LoRA delta writes its padded blocks once (`NF4_QLORA_ONE_WRITE`, default)

With `NF4_QLORA_COMPACT_DELTA=1` the padded delta filled each block with zeros and then copied the real rows in. With `NF4_QLORA_ONE_WRITE=1` one PyTorch operation writes every slot once: three launches fewer a forward and backward.
`2` also takes the real rows out by the groups' start positions, so the row index is not built: at least eleven launches fewer for each new grouping, and for a moment one more buffer of the real rows.
The default, `auto`, is `2` on the RTX 5090 and off on every other card and where torch lacks the operation. It acts only where the compact form is on (`NF4_QLORA_COMPACT_DELTA=1`). experts4bit-qlora from 0.61.0 turns that on by itself in the layers that `keep_layers_under_gb` keeps; its own documentation says when it does so in the recomputed ones. `0` is the way back. `ONE_WRITE_STATS["auto"]` counts the calls the default served. Output and gradients have the same bytes (`kernel/test_one_write.py`). Change the setting between steps only.
No speed is claimed for this setting or for `GNF4_ONE_UPLOAD`. An unregistered look on one RTX 5090 chose the two defaults. The registered test (experts4bit-qlora lane KBR) runs the whole training step with both on by default, among other changes, and does not say what they are worth alone.

### `GNF4_ONE_UPLOAD`: one grouping's tables in one upload (on by default on the RTX 5090)

The fused training projection walked its groups in Python once for the forward's tile table and once for the backward's, and sent tables, expert ids and row counts in five uploads. With `GNF4_ONE_UPLOAD=1` array operations build all of it, one upload sends it, and the backward keeps what its forward made.
Every launch gets the same arguments, and output and gradients have the same bytes (`kernel/test_one_upload.py`).
The default, `auto`, is on for the RTX 5090, and off while experts4bit-qlora's `E4B_BACKWARD_INDEX_CACHE` runs (offloaded experts): a recompute would send again what that cache keeps. `0` is the way back. `ONE_UPLOAD_STATS` counts the groupings built, found again and not served (an empty expert, for one), and the backwards that read their tables. Its `auto` counts the calls the default switched on, served or not.
`gemm_4bit_grouped` takes a prebuilt table as `tiles=`, as `dgrad_4bit_grouped` does.
No speed is claimed: see `NF4_QLORA_ONE_WRITE`.

### The compact LoRA delta gives the right second gradients

With `NF4_QLORA_COMPACT_DELTA=1` (off by default), `create_graph=True` gave right first gradients and wrong second ones, without an error (#640; since v0.36.0): the node treated a saved product as a constant. It now makes that product again in this case. First gradients and ordinary training keep their bytes (`kernel/test_one_write.py`).

experts4bit-qlora from 0.61.0 turns the compact form on by itself with `keep_layers_under_gb`. With an older grouped-nf4-gemm the second gradients are wrong there without any variable set.

### On the RTX 5090 the fused forward cuts tiles of at most 64 rows (default)

A Qwen3-30B-A3B training step (forward and backward, without the optimizer update) takes 0.958 (bf16 adapters) and 0.971 (fp32) of the time at 4,096 tokens, and 0.921 and 0.936 at 2,048 (lane TRS, #625, `bench/real-tiles/RESULTS-trs.md`, `gnf4.kernel.prefill-tile-cap.step.5090.2026-12-24`). The output keeps every bit.

- **Where:** compute capability 12.0 with 170 SMs, this model's two expert shapes, 12,288 to 65,536 routed rows. At 1,536 and 8,192 tokens it rests on lane FTH's stand-in layers. Everything else keeps tiles of up to 128 rows.
- **Way back:** `GNF4_PREFILL_TILE_MAX=128`. Unset now means `auto`; a number holds on every card, as before.

### The LoRA delta's per-expert loop no longer copies the whole block for every expert

A call whose padded block would pass `NF4_QLORA_PAD_BYTES_LIMIT` runs one expert at a time. Its backward copied the whole block once per expert; it is now one autograd node that
writes each expert's rows once. The output and all three gradients are the same **bits** as before (`kernel/test_lora_delta_loop.py`). No new setting, and the same calls take the loop.
The backward's peak on a CPU falls from 116.7 to 60.8 MiB with bf16 adapters and from 248.5 to 90.5 MiB with fp32 ones (8,192 rows, 32 even groups, rank 16).
**On one RTX 5090** a pooled Qwen3-30B-A3B step (forward and backward, without the optimizer update) takes 0.456 of its time at 4,096 tokens a micro-batch (27.94 → 12.36 s) and 0.752 at 2,048 (7.92 → 6.02 s), with the same bits and the same peak. All nine bars HELD
(`bench/loop-node/RESULTS-oln.md`, `gnf4.kernel.loop-one-node.step.5090.2026-12-24`). It repairs a slowdown: on these rows one micro-batch at a time is still faster.

- **What no longer works on this path:** `create_graph=True` raises, and the message names the way out. So do `torch.func` transforms, forward-mode gradients, calling `out.grad_fn` by hand, and a
  backward after `a_cat` was changed in place when it and the adapters differ in dtype. Only calls too big to pad take the loop, so whether you meet this depends on the batch.
- **Can differ:** with uneven groups the forward can peak higher, by rows x rank values at most; on a CPU that needs a buffer for bf16 products, by the output block too, and
  the backward by rows x rank values. Transposed views (of the adapters or of `a_cat`) and widths of 1 can differ in the last bit.
- The old body stays as `_lora_delta_loop_reference`: the tests' oracle, what a tensor `scaling` still runs, and the loop arm of lane BEX's kit.

### Lane TRS: 64-row tiles make a real Qwen3-30B-A3B training step faster on an RTX 5090 (bench only; no default changes)

With `GNF4_PREFILL_TILE_MAX=64` a training step took 0.958 (bf16 adapters) and 0.971 (fp32) of the shipped one's time at 4,096 tokens, and 0.921 and 0.936 at 2,048, on new rows. The loss was the same number, and the peak rose by at most
9 KiB. All four registered bars HELD (#625, `bench/real-tiles/RESULTS-trs.md`). The kernels ran the loop from before #623.

- **It licenses one proposal,** 64 rows as the default on the RTX 5090 only. The switch stays unset until then.
- **It took a second box.** The first one's driver made the clock rule refuse its times. They are on the page and count for nothing.
- `bench/real-tiles/` holds the plan, the box kit and the receipts. The backward rule `GNF4_DGRAD_TILE_RULE=cost` is not in this lane: lane DTH's failed bar for it stays failed.

### `GNF4_PREFILL_TILE_MAX`: a cap on the forward's tile height, for the RTX 5090 (opt-in; no default changes)

The fused forward takes tiles of up to 128 rows. With `GNF4_PREFILL_TILE_MAX=64` the `cost` rule loses its tallest choice; 128, the default, changes nothing. In July 2026's sweep a
128-row tile costs an RTX 5090 1.9 to 2.1 times a 64-row one, a B200 or H200 only 1.1 to 1.4 times, so a cap can only ever be right for some cards.
Lane FTH read it on one RTX 5090 (`bench/fwd-tiles/RESULTS-fth.md`), on a synthetic stack of layers and not a training step. The forward's output kept every bit. Capped at 64 rows, a step took
0.931 to 0.977 of the shipped time with bf16 adapters and 0.945 to 0.981 with fp32 ones, at 1,536 to 8,192 tokens; every registered bar held. With the cost of a new routing in both arms, fp32 reads up to 0.985.

### CPU kernels: a call's `threads` no longer changes the process's OpenMP thread count

`gemv_nf4_grouped_cpu(..., threads=n)` and the other four grouped CPU kernels called `omp_set_num_threads(n)` and never put it back. PyTorch's
Linux CPU wheel (read on 2.8.0) shares its OpenMP library with them. So one call with `threads=1` left PyTorch's own CPU work, and every later kernel call with `threads=0`, on one thread
until the process ended. To see whether a program was hit, compare `torch.get_num_threads()` before and after the call on the old version. A call
without `threads`, or under the worker pool, never did this.
The count is now a `num_threads` clause on the kernel's own parallel region, and `threads=0` still means the caller's count. No output byte changes.
Speed was not measured.

### `GNF4_DGRAD_TILE_RULE=cost`: the input gradient's tile height follows the group sizes (an experiment, off; its bar failed)

`dgrad_4bit_grouped` always runs in tiles of 32 rows. With `cost` it takes 64 where those tiles cost less in total by a count of the compiled kernel's instructions (#596).
Lane DTH read it on one RTX 5090 (`bench/dgrad-tiles/RESULTS-dth.md`). No bit of the gradient changed. The bar at 4,096 tokens **failed**: 0.954 of a synthetic step's time with bf16
adapters, 0.982 with fp32 ones, against 0.97 for both. 2,048 and 1,024 tokens held (0.966 to 0.979), 512 has no answer. So the default stays at 32 rows and nothing is proposed.
`DGRAD_BM_STATS` counts launches by height.

### Bucket-aware admission measured against exact gradients: it stays opt-in (#609)

One RTX 5090, Qwen3-30B-A3B, registered before the run (lane BEX, `bench/bucket-admission/RESULTS-exact.md`). The buckets' gradient was compared with one whose refused delta calls
ran in float64. With bf16 adapters the buckets were no farther from it than the per-expert loop (median ratio 0.96). With fp32 adapters they were (1.28, bar 1.25; farther in 13 of 16 rows, bar 12).
The bar needed both, so it is FALSIFIED. `NF4_QLORA_BUCKET_ADMISSION` stays off by default, and lane BKA's failed gradient bar stands beside it.

### Prototype, off by default: fused NF4 training without reading the group sizes back to the host

`kernel/nf4_device_routes.py` runs the fused training call with the per-expert counts kept on the device (#596): the tile table, the launch
grids and the LoRA delta's buffers take a fixed size from the routed rows and the number of experts. It is not in the wheel, no shipped
code calls it, and it refuses without `GNF4_DEVICE_ROUTES=1`. The one shipped change is that `dgrad_4bit_grouped` accepts a prebuilt tile
table (`tiles=`); without it every call is unchanged.

One RTX 5090 reading on eight layers with no model (`bench/device-routes/RESULTS-grt.md`). Against route-plan reuse, a step takes 0.92 of the time
at 4,096 tokens, with a peak at most 9.4 MiB higher. At 512 tokens it takes 1.10 of the time with bf16 adapters and 1.00 with fp32. The host read it
removes is worth 0.1 to 0.2 % of a step at 4,096 tokens; what brings the rest was not separated. It stays a prototype: experts4bit-qlora does not use
it, and nothing is claimed about a real step.

### A CPU check found no error in the per-expert loop or the bucketed delta at a skewed call (#609)

`bench/bucket-admission/acc.py` compares both paths of `lora_delta_grouped` with float64, expert by expert, for single calls at lane BKA's sizes. No
expert's error was above 1 % (bf16) or 0.001 % (fp32) on either path; the largest were 0.25 % and 0.00004 %. The inputs are random and there is one call at a
time, so it does not explain BKA's whole-model gradient gap and changes no default. `bench/bucket-admission/RESULTS-acc.md` has the limits.

### GPT-OSS training: the fused path copies each expert's adapter once, not once per row

`ExpertsMxfp4LoRA(mode="fused")` gathered `A[e]` and `B[e]` for every routed row. It now calls `lora_delta_grouped`, the NF4 path's
batched delta, which copies each present expert's matrices once (#598, arm 2). At GPT-OSS-20B's `gate_up` widths, rank 16, fp32
adapters and 8,192 rows, that is 17 MiB of matrix copies instead of 4.2 GiB, by arithmetic. The delta pads its rows instead. The
result is the same to rounding. The group sizes and expert ids now come to the host in one read, where the sizes took one read per
expert.

On one RTX 5090, `test_mxfp4_lora_grouped.py` and `test_mxfp4_qlora.py` passed (30 tests, none skipped), with the compiled path against the
per-expert loop at a nonzero adapter B. No step time or peak was measured.

### A CPU reference for an unpadded, segmented grouped-LoRA delta (tests only; nothing shipped changes)

`kernel/lora_delta_segmented_ref.py` states what a segmented delta must compute, forward and backward: one expert's rows are one
segment, no row is padded, and an expert's gradient may be summed from tiles (#595, #598). It is not in the wheel and no path calls it.

On small-integer inputs, where every sum is exact, it equals the compact bucketed path and GPT-OSS's former per-row gather exactly in value
at ranks 2, 4 and 8, on Zipf-skewed, single-hot-expert, singleton and empty occupancies. On random floats both stay within the
rounding bound of their own sums against fp64. CPU only; no speed is claimed.

### `NF4_QLORA_BUCKET_ADMISSION=1`: size the bucketed block before a skewed call falls back to the per-expert loop (opt-in; default unchanged)

The grouped-LoRA delta's `auto` rule sizes the SINGLE padded block, `G * max(rows)`. A call past the bucket gate never allocates
that block. It allocates `sum(G_b * W_b)` rows, at most twice the real ones. So a call with one hot expert went to the per-expert
loop because of a block it would not have built.

- **What.** With the flag set, a call the byte limit refuses as a single block is sized as buckets, in the dtype the block is
  allocated in, and takes the bucketed delta when that fits `NF4_QLORA_PAD_BYTES_LIMIT`. It keeps the loop when it does not fit, when
  the call is under the bucket gate, when a path is forced, or when `NF4_QLORA_PAD_WASTE_LIMIT` refuses it.
- **Record.** `BUCKET_ADMISSION_STATS`: `byte_refused` counts every such call with the flag on or off, `admitted` and `too_big` split
  them with it on. `LORA_PAD_WASTE["last_bytes_bucketed"]` is the size used.
- **Tested** (#609). The admitted call's values are exactly the bucketed delta's, and it equals the loop to the existing tests' bound, on a CPU and on
  an RTX 5090.
- **The A/B ran** on one RTX 5090, Qwen3-30B-A3B, registered before the run (lane BKA, `bench/bucket-admission/RESULTS-bka.md`). Packed steps
  took 0.908 (bf16 adapters) and 0.901 (fp32) of their time and no peak rose. The gradients' cosine against the per-expert loop fell to 0.9982,
  under the registered 0.999, so the flag stays opt-in. Which path is nearer the exact gradient was not measured.
- **`AGENTS.md`:** code and its receipts now ship in one pull request.

## 0.53.0 — 2026-12-22 — independent frozen and trainable NF4 expert layouts

**0.53.0.** A training runtime can reorder packed NF4 rows while keeping the adapters in their original expert order, including during backward. This affects grouped NF4 training with host offload. Upgrade if you use profiled row placement or want the runtime to recognize the compact backward memory lifetime. Existing calls that supply both adapter matrices or omit both keep their current behavior. Callers that supplied only one must now supply the pair or omit both. Inference dispatch is unchanged.

### Separate packed base placement from logical adapter order

The optional frozen expert ID list addresses both the frozen projection and its input gradient. A row planner computes a minimum-row cover for a bounded number of contiguous transfers.

### Expose the lifetime of compact bucket gradients

The runtime planner can detect that the compact backward releases its output gradient before rebuilding the input.

### Guard missing low-rank projection weights

A grouped training call accepts an A/B pair or no adapter. An incomplete pair now raises before launching the base projection.

## 0.52.0 — 2026-12-20 — the tile memo is per stream and never used under capture

**0.52.0.** `build_group_tiles` no longer hands a tile table built on one CUDA stream to another stream, and a CUDA
graph capture neither reads nor fills its memo (#602). Before, a caller that built tiles for the same sizes on two
streams without ordering them could read the table before its upload landed, and a capture after an eager warm-up with
the same sizes took the eager table. This reaches the grouped NF4 and MXFP4 GEMMs when they are given host (list) group
sizes on CUDA; the gate_up -> down twin on one stream still reuses its table, and tile values are unchanged. Also in
this release: `ColdTier.ensure` resolves a request's resident rows before any of its misses picks a victim, so page-ins
equal misses; the bucketed compact delta's backward frees its padded output grad before the block is rebuilt, with every
output and gradient the same bytes; and the claims register's `evidence_private` refuses absolute and checkout paths.
Upgrade if you call the grouped GEMMs from more than one stream or under graph capture, serve through `ColdTier`, or
train through the bucketed compact delta; single-stream callers see the same values either way. The memo key now reads
the current stream on every list call, a small host cost; no timing is claimed. No floor on experts4bit-qlora changes.

### build_group_tiles: the twin memo is per device and current stream, and a capture never uses it

`build_group_tiles` memoizes its last list call so the down GEMM reuses the gate_up GEMM's tile table (#297). A memoized
table is the result of an upload queued on the stream that built it, but the memo keyed on `(sizes, block_m, device)`
only: a caller on a second stream with the same sizes got those tensors back with no dependency on that copy, and could
read the table before it landed. A capture also took a hit on a table built eagerly, and an eager caller could be handed
a table a capture had staged. The key now carries the device index and the raw current-stream handle, the context
`to_device_i32`'s upload memo (#444) already keys on, and a capture neither reads nor fills the memo. The gate_up -> down
twin runs on one stream and still hits; `"cuda"` and `cuda:<current>` now name one entry. Tile values, tensor `sizes`
(which never used the memo) and CPU callers are unchanged. The key is built on every list call, hits included, so it
calls the CUDA bindings directly: a `torch.device` argument is not rebuilt, and there is no `torch.cuda.is_available()`
probe per call (a torch build without CUDA, read once at import, keeps the string key).

- `kernel/test_group_tiles_readonly.py` adds five CPU tests that drive the key with the CUDA queries and the upload
  stubbed: the same-stream twin hits; another stream builds its own table; the device index is resolved; a capture
  neither reads nor fills the memo; a torch build without CUDA never queries a stream. Three of them fail on the
  previous key.
- `kernel/test_host_reuse.py` adds the CUDA run of the same contract: stream A's queue is held by a sleep so its upload
  lands late, stream B builds the same sizes and must get its own correct table, and a captured build stages its own
  copy, replays the right values and leaves the eager entry in place.

### Compact bucketed delta: the backward frees the padded output grad before the block is rebuilt

`_CompactBucketedDelta.backward` (the bucketed delta's node, on by default; `NF4_QLORA_COMPACT_BUCKETS=0` off) left each bucket
loop's variable bound after its loop. That variable is a view of the buffer the loop walked, so `del gd` freed nothing: the padded
output grad `gd`, `[P, N]` in the adapters' dtype, stayed allocated while the block `x` and its grad `gx` (each `[P, K]`) were
rebuilt, and on to the return. `gh` (`[P, r]`) was held the same way after the second loop. Each view is now dropped with its buffer,
so `gd` is freed before `x` is rebuilt and `gh` once the second loop is done. Every op, operand, layout and dtype is unchanged, so
every output and gradient is the same bytes. No memory figure is measured here: from the rebuild of `x` to the return, the backward
simply holds one `[P, N]` buffer fewer.

- `kernel/test_compact_buckets.py` adds two tests. The first checks bit-identity of the output and every gradient with the old
  backward, kept as a test-local reference, on every bucket case and dtype pair of `test_lora_delta_pad_buckets.py` (unique and
  repeated ids, fp32 and bf16 adapters, scaling 1 and 0.5). The second is a `TorchDispatchMode` census that follows each buffer's
  storage: `gd` is not live when `x` is rebuilt and `gh` is not live when the input's grad is gathered. It sees both live under the
  old backward, and fails if either `del` leaves its view behind.

### ColdTier: a request's resident rows resolve before any of its misses picks a victim

`ColdTier.ensure` resolved a request's keys in request order, so a miss could choose as its victim a slot holding a row
the same request reached later. That row was then read back from disk: two page-ins for one miss, and an unrelated row
evicted to hold the second. Every already-resident row of the request is now resolved first (the hit counted, a
reclaimable row resurrected, the slot protected), then the misses claim slots. Page-ins now equal misses on every
request. Served bytes, the speculative path, reservations and in-flight fills, the lock discipline and the
`hot_rows too small` refusal are unchanged. One accounting difference: a speculative ensure that stops early for lack of
an evictable slot now counts hits for the resident rows after the point where it stopped.

### Claims register: `evidence_private` names a private receipt the way a public reader may see it

`scripts/check_claims_register.py` (shared with experts4bit-qlora, byte-identical) now refuses an `evidence_private`
string that carries an absolute path, a URI, a receipts path under a checkout directory, a 7+ digit id, a UUID or a
public IPv4 address (`docs/claims-schema.md`, Private runs). Two rows here named their receipt under the receipt
store's checkout directory; they now name it by its run, `receipts/<repo>/<date>/<run>/`. The receipt's location is
unchanged and every other field of every row is byte-equal.

## 0.51.0 — 2026-10-24 — the compact delta holds one padded block fewer in its forward and its backward

### Compact delta: free the padded block in the forward before the delta is built

`_CompactPaddedDelta.forward` (`NF4_QLORA_COMPACT_DELTA=1`) frees the zero-padded `[G * W, K]` block, and the gathered `A`, right after
the first product, and the gathered `B` after the second. The block is not saved for backward (backward rebuilds it), so freeing it
early changes no value. The block and the `[G, W, N]` delta are no longer live together, which takes the smaller of the two off the
forward's transient: about 0.47 GB at the gate_up site where Qwen3-30B-A3B's field recipe (fp32 adapters) peaked on an RTX 4090, where
the delta is the smaller. This is the forward twin of the backward's order (#584).

- Tests: byte-equality of every output and gradient against the old forward (distinct and repeated ids, bf16 and fp32 adapters,
  scaling 1 and 2, host reuse on and off); a TorchDispatchMode census showing the block and the delta are never live together, where
  the old forward holds both; and on CUDA, the forward's peak drops by at least 0.9 × the smaller of the two.

### `NF4_QLORA_COMPACT_DELTA=1`: the backward never holds the rebuilt block and its grad together

`_CompactPaddedDelta.backward` now computes the adapters' product (`gAt = x^T @ gh`) before the block's grad (`gx = gh @ A`), and frees
the rebuilt zero-padded block `x` between them. The two `[G * W, K]` buffers, in the adapter dtype, are never live together, so the
backward's transient is one block smaller. Every op, operand, layout and dtype is unchanged, so every output and gradient is the same
bytes. The test pins this against the old order, for fp32 and bf16 adapters. With fp32 adapters at Qwen3-30B-A3B's field recipe the two
were 0.811 GB each and set experts4bit-qlora's training peak once the padded delta and the LM loss were lean (TC1 amendment 75).
- `kernel/test_compact_delta.py` adds three tests. The first checks bit-identity with the old order, kept as a test-local reference. The
  second is a `TorchDispatchMode` census that the old order holds two `[G * W, K]` buffers and the new order one; it fails when the
  order is reverted. The third, CUDA-only, checks that the backward peak drops by about a block.

### Claims register: retired rows can say when the claim was published

A `retired` row may now carry `published_on: {date, evidence}`, the first public appearance of the claim it retracts,
so `published_on` to `retired_on` is how long a wrong claim stood. The evidence is `<commit>:<path>`, which the check
resolves: the commit is in this repository's history, the path is in its tree, and the date is its committer date in
UTC. A commit date is only a lower bound on first publication (git does not record the push), so a lifetime read from
it is an upper bound. A URL is also accepted; it is listed and never resolved. The field is refused on any other
status and on a date after `retired_on`. No row here is backfilled; it is unset unless known. `docs/claims-schema.md`,
`scripts/check_claims_register.py` and its test change in lockstep with experts4bit-qlora.

### Tooling: every SHA256SUMS line is tracked or named at the same sha by STORE-ONLY.sha256

`kernel/test_receipt_sums.py` reads every tracked `SHA256SUMS` in the repository: each line must be a file git tracks
(the index, so a log ignored by `*.log` but present on disk fails) or a line of the `STORE-ONLY.sha256` beside it at
the same sha256. One directory is excluded by name, `docs/artifacts/pypi-family-20260718/`: an ops prep manifest of
pre-upload builds, which a new `README.md` there describes. No existing file changes.

### CI: a pull request's superseded run is cancelled; publishing needs a green CI run at the tagged commit

`ci.yml` cancels a pull request's superseded run; push runs keep one group each, so every main commit keeps its own
run. The conflict-marker guard runs on pushes to `main` and on every pull request head. `publish.yml` refuses to upload
unless `ci.yml` has a successful push or dispatch run at the tagged commit, read from the checkout, so a manual
dispatch checks the tag and not the branch it was started from. It fails closed: a `gh` failure or a count
that isn't an integer refuses. `kernel/test_ci_workflow_shape.py` pins all of it.

### Docs: the sm_120 census's byte ratio is 3.56x, not 2x

`gnf4.kernel.sm120-census-vs-grouped-mm`'s text, STATUS and the census RESULTS said the bf16 comparator ran on "half the
bytes" / "2x the bytes". The receipt's own `nf4_gb` counts 4.5 bits a weight (4-bit codes plus one fp32 absmax per 64)
against bf16's 16, so the NF4 arm reads 3.56x fewer weight bytes. Text only: the 2.1-6.0x speed value is unchanged.

### Tooling: `check_change_impact.py` no longer passes when it checked nothing

Without `--base` it used to print SKIP and exit 0, so a local review that ran it bare read as clean while CI, which
passes the pull request's base, failed the same diff. It now diffs against `origin/main` by default and says so. When
that ref does not resolve, or `--base` is given empty, it FAILs with exit 2 and says what to pass. CI is unchanged: it
always passes the pull request's base sha. A shared script: experts4bit-qlora syncs it byte for byte.

### Docs: the required guard checks by their new names

AGENTS.md and CONTRIBUTING.md now name the two required guard checks, `private-marker-guard` and
`conflict-marker-guard`, in place of `guard`. Each runs on every push and pull-request event, not on a label, and
push-scan runs ("(push scan)") are not required. They also say that a label event on a pull request that does not carry
`ready-to-merge` now fails the required `ci` jobs instead of skipping them, while on one that does, any label re-runs
CI on its head.

### Docs: consumer defaults and the bandwidth GEMV's scope, current at 0.50.0

- **K25, K21 and K19:** `docs/capabilities.json` no longer calls them opt-in in experts4bit-qlora. Each is its
  default for decode-batch rows: K25 since its P96, K21 since its P90 and K19 since its P88, each cited by claim id.
- **K39 (`lut="prmt"`):** it stays opt-in in this package. The README, STATUS, PORTABILITY and capabilities now add that
  experts4bit-qlora serves it by default on `qwen3_moe` from 0.56.0 (its P158).
- **The bandwidth GEMV's `auto` scope** is stated as shipped: Qwen3-30B-A3B, Granite-3.1-3b-a800m, OLMoE-1B-7B and
  Mixtral-8x7B on >= 160-SM parts, and Qwen3-30B-A3B on the RTX 4090. Dot-pad runs only with `GNF4_GEMV_BW=0`.
- **P133's and P134's figures** cite their claims (`e4b.serve.p133.gemv-bw.qwen3.4090.2026-10-18`,
  `e4b.serve.p134.gemv-bw.{granite,olmoe}.5090.2026-10-18`). P141 cites its claim id. P127's read is cited, and the line
  saying it was unread is gone.
- **Two dot-pad claims:** their text now says dot-pad was the default when measured. Their values are unchanged.

### The llms bundle writes every URL in a plain-text-safe form

`llms-full.txt` is read as plain text by language-model tools, and their autolinkers take a URL up to the next
whitespace. So a markdown link inside parentheses, such as `([notes](https://.../README.md)).`, was requested as
`.../README.md)).`. GitHub's traffic showed those 404s.

`scripts/build_llms_bundle.py` now makes every URL safe:
- **A markdown link:** `[text](url)` becomes `text <url>`, and a badge becomes its alt text and link.
- **A bare URL:** one that ends in `)` or `.` becomes `<url>`, with the punctuation outside it. Any other bare URL is
  left byte-identical, including one inside a JSON string.
- **Section headings:** each heading's source URL is in angle brackets.
- **The check:** the build and `--check` refuse a bundle in which a URL is still directly followed by `)` or `.`.

The READMEs are unchanged. This is shared tooling, and experts4bit-qlora takes the same bytes next.

## 0.50.0 — 2026-10-20 — a byte-permute NF4 decode for K25, bit-identical to the select tree (K39, opt-in)

### `bench/sass_count`: a load-keyed loop finder, for kernel variants with no MMA

- **The key:** `inner_loop(rows, key="load")` (CLI `--loop-key load`) finds the weight stream in a variant with no MMA,
  such as an ablation that removes it. It takes the loop whose own load bytes per iteration (less those of the loops
  nested inside it) are the most, not the smallest: a small loop that loads indices also holds a load. The pick lists
  the loops it passed over, the runner-up with its loads, and how many loops sit inside it.
- **The unroll guard for a loop with no MMA:** ptxas unrolls such loops when the trip count is a compile-time constant.
  `bytes_per_iteration` (CLI `--bytes-per-iteration`) gives k = load bytes x lanes / the stated stream, refused unless
  whole; `stream_bytes(rec)` takes that stream from a checked control. Every record names its `unroll_guard` (`"mma"`,
  `"bytes"`, or None for unchecked).
- **The loads:** every record carries `loads_per_weight` (each global-load opcode, so its width too), and
  `same_loads(a, b)` says whether a variant keeps every load of its control. It refuses across toolchains and targets,
  and where an unchecked side reads a whole k times the other, it names k instead of answering False.
  `loads_in_function` and `loads_outside_loop` give raw totals, for a loop unrolled away entirely. `shared_per_weight`
  and `same_shared(a, b)` do the same for the shared-memory traffic (LDSM / LDS / STS), the operand staging.
  `same_signature(a, b, classes=..., prefixes=...)` compares a named opcode set per weight (a math-parity check).
- **The control:** on served K25 both keys take the same loop, at triton 3.4.0 and 3.8.0, on sm_86 and sm_120. The
  fixtures (an index loop beside the weight loop, and inside it) and two compiled no-MMA kernels, one that ptxas
  unrolls 4-fold, pin the key and the guard.
- **The CLI:** `--fn` names the jit kernel in `--module`.
- **No change to any kernel.**

### K39: `lut="prmt"`, a byte-permute codebook decode for K25 (opt-in, bit-identical, no speed claim)

`gemm_nf4_grouped_smallm` gains `lut="prmt"`: NF4 nibbles decode through byte-permute (`prmt`) table lookups in
inline PTX instead of the select tree. It is off by default.

- **Bit-identical to `lut="tree"`:** it decodes the packed BYTES (K25's own load), so the dot's operand layout and
  accumulation order are K25's.
  - On an RTX A2000 under triton 3.4.0 it matched the tree bit for bit in 394 of 394 cases: real W16 routing for
    gate_up (lean route) and down, an 8-tile expert, masked columns, a masked K tail, the bf16 path, no gather,
    determinism, and CUDA-graph replay.
  - The merged kernel compiles to the same machine code as the build that was read, at every configuration the
    suite ran.
  - A K25 built on `nf4_grouped._nf4_prmt32` (int32 words) was NOT bit-identical (~1 bf16 ulp on most calls), which
    is why the byte path is used.
- **Fewer instructions (static, no timing):** `bench/sass_count` at experts4bit-qlora's served plan counts 17.0 lane
  instructions per weight on sm_120, against the tree's 24.1. It also uses 64 registers against 80 (theoretical
  occupancy 67 % against 50 %).
- **The same table words** as K33's GEMV decode: `nf4_grouped._bw_table_words()`.
- **NVIDIA only:** refused on ROCm; under the interpreter it decodes through the tree.
- **Tests:**
  - `test_nf4_smallm_prmt.py` executes the shipped PTX on the CPU, over every 16-bit chunk.
  - `test_nf4_smallm_prmt_gpu.py` checks bit-identity on CUDA.
  - `test_nf4_grouped_smallm_interp.py` adds `prmt` to its decode modes.

### `bench/sass_count`: a static instructions-per-weight instrument for kernel PRs

- **What it is:** `bench/sass_count/sass_count.py` compiles a Triton kernel as a served launch would, for a named GPU
  target, with no GPU. It disassembles the result and reports the inner K loop's lane instructions per weight, by
  class. A kernel PR that changes a decode or a load path can quote one number per target.
- **The JIT's specialization is built in:** every 16-aligned tensor and every int divisible by 16 is marked
  `tt.divisibility = 16`. A count compiled without those hints is inflated, because loads scalarize and per-element
  address arithmetic enters the loop. The test fails if the hints go missing.
- **Recorded counts:** K25 at experts4bit-qlora's served plan reads 24.1 lane instructions per weight on sm_120 and
  25.1 on sm_86 (triton 3.4.0). The select-tree decode is 10.3 of the 24.1.
- **The toolchain is part of the count:** every record names its triton and bundled ptxas, and `compare` refuses a
  ratio across two toolchains. Under triton 3.8.0 (ptxas 12.9.86), K25's served loop reads 36.2 on sm_120 and 37.9
  on sm_86, about 50 % above 3.4.0, and the hints no longer lower it. CI checks the structure on the latest triton
  and pins the counts at 3.4.0, the served stack's.
- **Newer ptxas's loop branch:** a backward `BRA.U UP0, <target>`, with the predicate as an operand, now closes a
  loop. Without it, the counter found no loop on sm_120 under triton 3.8.0.
- **No change to any kernel.**

## 0.49.0 — 2026-10-19 — int8-weight decode projections for 1 to 16 rows (K37)

### `dense_i8.linear_i8` (K37): int8-weight projections at decode, one row and 2 to 16 rows, shipped verbatim under a tolerance contract

A new module, `dense_i8`, adds `linear_i8(x, q, s, out=None)`. It computes `x @ (q * s[:, None]).T` for 1 to 16 bf16
activation rows over an int8 `[N, K]` weight with an fp32 per-row scale, with fp32 accumulation and a bf16 output. That
is W8A16 for Mixtral-8x7B's attention projections, whose int8 copies have half the bf16 bytes.
- **Provenance:** both kernels, a one-row GEMV and a 2-to-16-row small-M kernel, are experts4bit-qlora's P149
  prototypes verbatim. Tests pin both sources' sha256.
  - P149's box K timed them against cuBLAS on an RTX 5090 at Mixtral's shapes and read K_GO, a microbench premise.
  - experts4bit-qlora P147 ruled the int8 grid GO on quality.
- **The grid** is K36's `dense_gemv.quantize_rows_int8`, re-exported rather than redefined. It is P149's quantizer to
  the bit.
- **The plans** are frozen to box K's choices at the two shapes (q/o 4096 x 4096, k/v 1024 x 4096). Any other shape runs
  the defaults, untimed, and no plan splits K.
- **Refusals:** more than 16 rows (a prefill-sized call keeps the caller's path), zero rows, a dtype other than bf16 `x`
  / int8 `q` / fp32 `s`, a K mismatch, and non-contiguous weight rows, activation rows or scales.
- **No speed is claimed:** nothing routes a model call; a consumer's served read is the timing of record.

## 0.48.0 — 2026-10-19 — two single-row decode GEMVs: dense bf16 (K35) and an int8 lm_head (K36)

### `dense_gemv.gemv_i8_bw` (K36): an int8-weight single-row decode GEMV for an int8 lm_head, shipped verbatim under a tolerance contract

`dense_gemv` adds `gemv_i8_bw(x, q, s, out=None)` and `quantize_rows_int8(w)`. Together they make a GEMV for one bf16
activation row over an int8 `[N, K]` weight with an fp32 per-row scale: `out[n] = s[n] * sum_k q[n, k] * x[k]`, with
fp32 accumulation and a bf16 output. It suits an int8 lm_head, which has half the bf16 bytes.
- **Provenance:** the kernel and the quantizer (symmetric per-row absmax, `s = absmax / 127`) are experts4bit-qlora's
  P148 prototypes verbatim, and tests pin both sources' sha256.
  - P148 timed that kernel against cuBLAS on an RTX 5090, at Qwen3-30B-A3B's 151936 x 2048 head.
  - experts4bit-qlora P150 ruled the quantizer's grid GO on quality.
- **The plan** is frozen to P148's winner at the head. Any other shape runs on `PLAN_I8_DEFAULT` (4, 1024, 4), untimed.
- **Refusals:** a multi-row call, a dtype other than bf16 `x` / int8 `q` / fp32 `s`, and non-contiguous weight rows or
  scales.
- **The tolerance contract** is checked compiled on a CUDA card, as P148's was:
  - at the head, relative RMS against the dequantized weights at most 1.05 x cuBLAS's on the bf16 head;
  - one-hot readback exact, and bitwise run to run;
  - every output within bf16's rounding.

  The interpreter suite runs in CI.

Nothing routes through it and nothing is quantized by default. No speed is claimed here: the consumer's served read is
the timing of record (`kernel/PREREG-k36-int8-head-gemv.md`).

### `dense_gemv.gemv_bf16_bw` (K35): a dense bf16 single-row decode GEMV, shipped verbatim under a tolerance contract

A new module, `dense_gemv`, ships `gemv_bf16_bw(x, w, out=None)`. It is a bf16 GEMV for one activation row (a decode
step at T == 1), with fp32 accumulation, a bf16 output and no split-K.
- Its kernel body is experts4bit-qlora's P148 prototype verbatim; a test pins the source's sha256. That prototype was
  timed against cuBLAS on an RTX 5090 at Qwen3-30B-A3B's attention-projection shapes.
- The launch plan is frozen to P148's measured winners. Any other shape runs on `PLAN_DEFAULT` (2, 1024, 4), untimed.
- A multi-row call is refused (the caller keeps cuBLAS).
- The tolerance contract is checked compiled on a CUDA card: relative RMS at most 1.05 x cuBLAS's own, one-hot
  readback exact, bitwise run to run. The interpreter suite runs in CI.

Nothing routes through it by default, and no speed is claimed here: the consumer's served read is the timing of record
(`kernel/PREREG-k35-dense-bf16-decode-gemv.md`).

### Changed

- `docs/system-manifest.json`: both experts4bit-qlora compatibility records now say the consumer's CI installs the
  kernel from the v0.47.1 release commit (they said v0.45.0). experts4bit-qlora#1768 moved its CI pin to v0.47.1
  (`decode_split_plan` and `split_cap`, #558). Prose only: no floor, record or kernel changes. The same bytes land in
  experts4bit-qlora's copy once a release carries this one (its CI compares against this repository's latest tag).

## 0.47.1 — 2026-10-18 — the paged decode's split planner as a pure function, with an optional split cap

### `decode_split_plan` and `split_cap`: the paged decode's split planner as a pure function (experts4bit-qlora#1313)

- `fp8_paged_attn.decode_split_plan(B, n_kv_heads, table_cols, *, block_tokens, ktile, compute, pack_heads, sms,
  split_cap=None)` is the split count `fp8_paged_decode_attention` plans when no `n_split` is passed. It was an inline
  block in the kernel's wrapper; the wrapper now calls the function, so a consumer can read the plan without a GPU.
  `kernel/decode_split_plan_table.json` freezes the pre-refactor plan, executed from commit `8060ed74`. It covers B
  1..64 × SMs {128, 170, 188} × three table widths × pack × compute × KV heads {4, 8} × default and explicit ktile:
  9216 values, all unchanged.
- `split_cap` (default None: the plan as before) plans `min(split_cap, plan)`; a cap at or above the plan changes
  nothing. A smaller split count regroups the fp32 log-sum-exp combine, so results agree within tolerance, not bit for
  bit. `fp8_paged_decode_attention(..., split_cap=None)` passes it through; an explicit `n_split` is used as given.
- Why: experts4bit-qlora's P143 microbench timed 16 splits faster than the planned 32 at B=1 on an RTX 5090. Its
  served read passes `split_cap=16` for one family; every other caller keeps today's plan.

## 0.47.0 — 2026-10-18 — the bandwidth GEMV by default at Granite, OLMoE and Mixtral shapes and on the RTX 4090

### `GNF4_GEMV_BW=auto` also engages at Mixtral-8x7B's expert shapes on ≥ 160-SM parts (experts4bit-qlora P141)

- experts4bit-qlora's served lane P141 read LICENSED on an RTX 5090 (experts4bit-qlora#1754, run `p141-5090-2`). Its
  phase 1 chose each shape's plan on the card by K33's rule: every one of the twelve plans meets the contract first, then
  the lowest median over 40 rounds wins. At those plans, on the default `serve_paged` server, one request decoded
  2.4075× as fast (19.53 → 8.11 ms a step). Sixteen requests were unchanged (0.9964), within P110's quality bar.
- `_BW_SHAPES` gains Mixtral's (28672, 4096) and (4096, 14336), under auto's ≥ 160-SM gate.
- `_BW_PLANS` gains their plans, (16, 1024, 4, 1) and (16, 512, 4, 2): the plans P141's served read ran.
- The 128-SM sm_89 path (the RTX 4090) keeps Qwen3-30B-A3B's two shapes only. Dot-pad, every other shape and every other
  sub-160 part are unchanged. `GNF4_GEMV_BW=0` turns it off.
- P141 licenses shapes, not families: any model with these expert shapes takes them.
- Tests:
  - `kernel/test_m3_defaults.py`: P141's two shapes engage at 160, 170 and 188 SMs, take exactly the plans the read ran,
    and keep their route on sub-160 parts and on the RTX 4090; two unread shapes now stand for "every other shape" at
    ≥ 160 SMs, in place of Mixtral's.
  - `kernel/test_nf4_gemv_bw_interp.py`: the shape set and the plan table.
  - `kernel/test_dispatch_counts.py`: the dispatch layer at both shapes, mocked.

### `GNF4_GEMV_BW=auto` also engages at Granite-3.1-3b-a800m's and OLMoE-1B-7B's expert shapes on ≥ 160-SM parts (experts4bit-qlora P134)

- experts4bit-qlora's served lane P134 read each family LICENSED on an RTX 5090 at the shipped plans (experts4bit-qlora#1697,
  run `p134-5090-1`). On the default `serve_paged` server, one request decoded 1.3979× (Granite) and 1.5011× (OLMoE) as fast.
  Sixteen requests were unchanged (0.9992, 0.9954), within P110's quality bar.
- `_BW_SHAPES` gains Granite's (1024, 1536) / (1536, 512) and OLMoE's (2048, 2048) / (2048, 1024), under auto's ≥ 160-SM
  gate. Their plans were already in `_BW_PLANS`.
- The 128-SM sm_89 path (the RTX 4090) keeps Qwen3-30B-A3B's two shapes only (`_BW_SM89_SHAPES`): P134 read the RTX 5090
  alone.
- Dot-pad, every other shape and every other sub-160 part are unchanged. `GNF4_GEMV_BW=0` turns it off.
- P134 licenses shapes, not families: Granite's pair also covers the Granite-4.0-h fixture.
- Tests:
  - `kernel/test_m3_defaults.py`: P134's four shapes engage at 160, 170 and 188 SMs; they keep their route on sub-160 parts
    and on the RTX 4090; Mixtral's expert shapes stand for an unlicensed shape at ≥ 160 SMs; `_BW_SM89_SHAPES` is a
    subset.
  - `kernel/test_dispatch_counts.py`: the dispatch layer at two of P134's shapes, mocked, and unmocked on a real
    ≥ 160-SM card (skipped elsewhere).

### `GNF4_GEMV_BW=auto` also engages on 128-SM sm_89 parts (the RTX 4090), at Qwen3-30B-A3B's two shapes (experts4bit-qlora P133)

- experts4bit-qlora's served lane P133 read LICENSED on an RTX 4090 at the shipped plans: on the default `serve_paged` server,
  one request decoded 1.5145× as fast and 16 requests were unchanged (0.9998), within P110's quality bar
  (experts4bit-qlora#1695, run `p133-4090-2`). Until now auto left the 4090 on the scalar GEMV.
- `_bw_engages` now also engages where the device's compute capability is 8.9 and its SM count is exactly
  `_BW_SM89_SMS` (128). `_capability` reads the capability: None off CUDA and on ROCm.
- Unchanged: other sub-160 parts, other shapes, and dot-pad's gate. `GNF4_GEMV_BW=0` turns it off.
- Tests:
  - `kernel/test_m3_defaults.py`: the licensed part engages at both shapes; seven other sub-160 parts or shapes keep their
    route; `0` stays off; the capability helper ignores ROCm.
  - `kernel/test_dispatch_counts.py`: the dispatch layer on a mocked 128-SM sm_89 part, and unmocked on a real RTX 4090
    (skipped on any other card).

### Shared tooling: check_change_impact accepts a manifest record that landed first (the kernel-first lockstep)

- In the runtime role's dependency-floor class, `docs/system-manifest.json` now counts as satisfied when the diff does
  not touch it but the BASE's manifest already carries the head's record. That record is a compatibility entry for this
  consumer, `grouped-nf4-gemm` and the `fast` extra whose `consumer_versions` contain the head's new version and whose
  `floor` equals its new floor (`lockstep_record`). The report prints it as `landed first`.
- This is the normal shape of a floor move: the record is synced into both repositories before the consumer's
  pyproject moves (experts4bit-qlora#1692, then its 0.55.0 release). Any other missing manifest still FAILs.
- `kernel/test_check_scripts.py` covers the accepted shape and each refusal: a floor mismatch, a range that misses the
  version, no record, no base manifest, another consumer or extra, and an unsupported range.

## 0.46.1 — 2026-10-17 — ieee f32 decode on ROCm, the experts4bit-qlora 0.55 floor record

**0.46.1.** A patch. On a ROCm build, the f32 decode attention path now defaults to `ieee` precision, because `tf32`
does not compile for gfx950 or gfx1100 under triton 3.4; every other build keeps `tf32`. The AMD compile-only CI check
now requires AMD's default attention kernels to compile. The system manifest gains a compatibility record:
experts4bit-qlora 0.55.0 and later floor their `fast` extra at grouped-nf4-gemm 0.43.0, the release that made the
bandwidth-targeted decode GEMV the default. NVIDIA kernels are unchanged, so the upgrade is optional there.

### Changed

- `docs/system-manifest.json`: a compatibility record for experts4bit-qlora 0.55.0 and later, flooring its `fast`
  extra at grouped-nf4-gemm 0.43.0, the release that makes the bandwidth-targeted NF4 decode GEMV the default
  (`GNF4_GEMV_BW=auto`, #509). It is experts4bit-qlora P116's registered consequence. The previous record (floor 0.30.0)
  now covers experts4bit-qlora 0.35.0 to 0.54.x, so it still describes every released consumer. Documentation only:
  no kernel or default changes.

### On a ROCm build, the f32 decode path defaults to ieee precision (tf32 does not compile on gfx950/gfx1100 under triton 3.4)

This is a default change on ROCm only. With `GNF4_ATTN_F32_PRECISION` unset, `fp8_paged_attn._f32_dot_precision` now
returns `ieee` on a ROCm build of torch, and `tf32` everywhere else as before; an explicit value is used as given. The
f32 split decode kernel is the attention path AMD reaches by default, since fp8 compute is refused there. Compiled for
AMD with triton 3.4.0 (the `hip-compile` job), its dots lower `tf32` on gfx942 only, `tf32x3` on none of gfx942,
gfx950 and gfx1100, and `ieee` on all three. `ieee` is exact and leaves the tensor cores; no AMD speed claim is made.

### hip-compile: GPU-recorded specializations, and the AMD default attention kernels are required

`scripts/hip_declared.json` now holds 24 specializations of four kernels the interpreter suites never launch, recorded
at `JITFunction.run` during four GPU suites on an RTX A2000 (sm_86): the f32 decode kernels `_fp8_paged_decode_split`,
`_fp8_paged_decode_packed` and `_fp8_combine`, and `nf4_route._dequant_groups_kernel`. Its `unreached` map names the
launched kernels no recorded run could reach, with the reason: `_gemv_nf4_dotpad` and `_gemv_nf4_dotpad_splitk`
engage only at >= 160 SMs, and the fp8-dot attention variants need sm_89+ and are refused on AMD.
`scripts/hip_required.json` lists the three f32 decode kernels, AMD's default attention path: the job fails if any of
them does not compile for gfx942, gfx950 and gfx1100. `hip_compile_check.py` accepts the declared file as an object
and reports `declared_unreached`.

The head_dim 256/512 shapes of the two f32 decode kernels sit under `slow_specializations` and compile only with
`--include-slow`: their AMD compiles take 160-1780 s each on 4 CPUs. They compiled OK on all three targets once
(2026-10-11, triton 3.4.0); CI compiles the D=64/128 shapes of the same kernels. The check gains `--jobs N` and the job
compiles in 4 worker processes.

## 0.46.0 — 2026-10-11 — GGUF backward reference, an opt-in split tile table, AMD refusals

**0.46.0.** A reference backward through frozen GGUF k-quant weights, an opt-in split tile table for K19's prefill
rows, refusals in words on a ROCm build, and an AMD compile-only CI check. No default changes.

### CI: an AMD compile-only check that fails on assembler errors (no GPU, no AMD support claim)

A new `hip-compile` job compiles the shipped kernels for gfx942, gfx950 and gfx1100 on a CPU runner, with triton
pinned at 3.4.0 and a copy-only stand-in for ROCm's `ld.lld` (`scripts/hip_lld_standin.sh`). The specializations come
from the interpreter suites themselves: `scripts/hip_harvest.py` records every kernel launch they make (argument types,
constexpr values, launch options), and `scripts/hip_compile_check.py` compiles up to eight per kernel, chosen so every
distinct value is compiled once. A compile fails on an exception OR on any `error:` line the AMD assembler writes,
captured at the file-descriptor level, because `triton.compile` returns normally when the assembler rejects an
instruction (PTX inline asm, for one).

Strict: an unlisted failure, a stale entry in `scripts/hip_compile_allow.json` (each entry names the refusal that keeps
that path off AMD; today the fused FP8 KV append on gfx1100, which has no fp8), and a kernel in
`scripts/hip_required.json` that compiled nowhere. Reporting only: shipped `@triton.jit` functions no specialization
reached. `scripts/hip_declared.json` holds specializations of kernels the interpreter suites never launch; it starts
empty. The check proves lowering and assembly, not numerics or that a code object loads.

Not covered here: the NF4/int4 kernels still run on ROCm when called directly; the SM-count `>= 160` launch
heuristics and the missing LDS fit-down are tuned for NVIDIA; the f32 attention's `tf32` input precision is unverified
on HIP.

### GGUF backward: model-level gradcheck

- **`KQuantLinearRef` / `kquant_linear` take `compute_dtype`:** bf16 by default (unchanged); `torch.float64` runs the
  same Function code exactly, for `torch.autograd.gradcheck`.
- **`kernel/test_kquant_gradcheck.py`** checks a tiny 2-layer model over frozen k-quant weights for each type (Q8_0,
  Q2_K–Q6_K):
  - fp64 gradcheck in slow mode (fast mode passed a transposed backward at a square shape);
  - a backward scaled by 1.001, a zeroed one and a transposed one must each fail it;
  - the bf16 path's gradients must equal those of the dense-bf16 model bit for bit.

### K19 over a split tile table: full 32- or 64-row tiles for a heavy expert, 16-row tiles for the rest (opt-in; e4b#846)

On Qwen3-30B-A3B the prefill rows of a MoE layer are bimodal. A shape census on experts4bit-qlora's SC2 prompts found,
per 512-token chunk (4,096 routed rows), one expert taking a median 398 rows and the other ~90 a median 24. On K19's one
16-row table the heavy expert runs as ~25 tiles, and each re-reads and re-dequantises the same weight slice. Uniform
taller tiles would pad the light experts instead: 30 % at 32 rows and 48 % at 64, against 16 % at 16.

- `nf4_grouped.build_group_tiles_split(expert_ids, E, big_m)` builds two tables from one `order`:
  - each expert's `c // big_m` full `big_m`-row tiles;
  - its remainder in 16-row tiles.

  It runs on device like `build_group_tiles_device` (no host sync, static shapes, so it is capture-legal). The padding
  is exactly the 16-row table's. On the census, weight passes per N-block drop from 307 to 204 at `big_m=64` and 212 at
  32.
- `gemm_int4_b32_grouped_smallm` takes `block_m` (16, the default, then 32 or 64) and `out=`, which stores into an
  existing buffer so two launches fill one result. `gemm_int4_b32_grouped_split` launches the full tiles, then the
  remainders. The gather, `scatter` and `gather_div` work as on the 16-row table.
- **Defaults are unchanged.** `block_m=16` with no `out` is K19's launch, bit for bit. Nothing in this package routes to
  the split on its own. Its speed is experts4bit-qlora's to read, on a rented card.
- **Numerics.** The outputs keep K19's contract: within one bf16 ulp of the dequant reference. Whether a row on a tall
  tile is the same bits as on a 16-row tile depends on the card's codegen, so it is tested per target, not assumed.
  Compiled on an RTX A2000 (sm_86), the split equals the 16-row table with `torch.equal` at K 768 and 2048, at
  `big_m` 32 and 64 (correctness only, no timing).

### Backward through a frozen GGUF k-quant weight: reference path, calibrated bars and released-byte fixtures

- **`kquant_ref.KQuantLinearRef` / `kquant_linear`:** y = x · Wᵀ with W decoded from frozen GGUF bytes. The backward
  returns dX = dY · W only (no weight gradient), on the same bf16 decode.
- **`kernel/test_kquant_backward.py`** scores dX against an fp64 oracle decoded independently by gguf-py:
  - the bar e ≤ min(2 · e_ctrl, 1e-2), a live control, the adjoint identity, and LoRA wiring;
  - a decode probe: dY = I must return the reference decode bit for bit;
  - five deliberate decoder faults and a transpose fault, each of which must fail a bar.
  It runs in CI on synthetic blocks; the released-byte arm is gated on `GNF4_GGUF_FIXTURES`.
- **`bench/gguf-backward/CALIBRATION.md`** measured the floor and each fault before the path was scored.
  - The floor is 2.2-2.5e-3; every fault is ≥ 130x the bound on released attention, expert and FFN bytes for Q2_K-Q6_K
    and Q8_0.
  - Super-block scales must stay fp16/fp32. Rounded to bf16 they cost a median 2.1-2.9x the floor on Q2_K/Q4_K/Q5_K,
    and the decode probe pins that.
- **`scripts/fetch_gguf_fixtures.py --ffn`** fetches the expert / FFN fixtures, sha256-pinned at pinned revisions.
  The renamed meta-models source is recorded beside its original URL; its bytes are unchanged.

### On a ROCm build of torch, the capability-gated NVIDIA paths refuse in words that name AMD

ROCm answers `torch.cuda.get_device_capability` with gfx numbers (MI300X / gfx942 is `(9, 4)`), which pass
the sm-number rules these paths were written against. No AMD card has run this package's suites, so each gate now
asks the vendor first (`_triton_shim.rocm_refusal`, keyed on `torch.version.hip`):

- `fp8_paged_attn.fp8_compute_unsupported` returns an AMD reason before any other check, so the unset
  `GNF4_ATTN_COMPUTE` default selects the f32 path, whose e4m3 decode is integer arithmetic. An explicit
  `GNF4_ATTN_COMPUTE=fp8` reaches the same refusal.
- `fp8_kv.fp8_kv_append_t1` / `fp8_kv_append_bt1` raise on ROCm (after argument validation), pointing at the eager
  `quantize_kv_fp8` append.
- The prebound launch path (`_triton_shim.prebind`, `GNF4_TRITON_PREBIND`) stays off on ROCm even when forced: it was
  read against the CUDA launcher only. `prebind_unsupported()` says why.
- `nf4_route.route_for` takes `vendor` (`"nvidia"`, `"amd"`, or `None` for the running torch's). On AMD, `auto` never
  selects `torch._grouped_mm` from a capability tuple, an explicit `grouped_mm` is refused in words, the sm_80
  floor is not applied to an AMD tuple, and a route the caller names otherwise is used as given.

NVIDIA behaviour is unchanged. `kernel/test_rocm_refusals.py` (CPU, mocked ROCm) pairs each refusal with the same
call under an NVIDIA build at the same tuple, and runs in the CPU CI job.

### Design note: backward through a frozen GGUF k-quant weight (zero rental)

`bench/gguf-backward/DESIGN.md` sets out how a backward pass through frozen `kquant_ref` weights (Q8_0, Q2_K–Q6_K)
would be checked once one exists. It covers:
- a reference autograd Function that decodes, then runs a bf16 matmul; this reference is also the bf16 control;
- an fp64 oracle decoded independently with gguf-py, with the bars B-rel ≤ 2× the control and B-abs ≤ 1e-2;
- the adjoint identity, LoRA-wiring checks, and five mutations applied only to the path under test, which must fail a
  bar (`raises=AssertionError`), not crash;
- fixtures from bounded random packed blocks and the existing real-byte files;
- arms: CPU first, then an RTX A2000, correctness only.

No package code changes. The i-quants are out of scope.

### Nearby-token expert reuse, now with Qwen3-30B-A3B (experts4bit-qlora#1469)

`bench/cold-engine/routing-trace` adds Qwen3-30B-A3B's four decode traces from the experts4bit-qlora#1469 item 1
census (read in experts4bit-qlora#1555), byte for byte, as `qwen3_{prose,code,math,dialogue}.jsonl`. It adds the model's shape to `locality_1469.py`
and its Belady/cache/LRU rows to `oracle-headroom.json`. The rows for the other models are unchanged.
- **Results:** at W = 16 a window cache needs 2,479 rows (40% of the arena) for 127.2 rows/token; Belady at that
  capacity is 15.3.
- **Conclusions:** the results document's conclusions and item 3's decision stand.

## 0.45.0 — 2026-10-09 — opt-in bitwise decode options, a multi-program tile table, and two reads

**0.45.0.** Four opt-in kernel options for experts4bit-qlora's decode, plus int64 expert ids passed uncast, each bitwise
the launches it replaces; an opt-in multi-program tile table; and two reads with no code change. No default changes.
- **Decode options (experts4bit-qlora#1313, lane P127).** `gemm_4bit_grouped` takes int64 expert ids uncast and, with
  `gather_div=`, reads the singleton decode's token rows in place. `router_epilogue(weights_dtype=)` stores the routing
  weights in bf16 or fp16. `rope_norm_qk` runs the query's and the key's norm and rotary in one launch.
  `combine_rows(residual=)` adds the decoder layer's residual in the combine. Silicon tests pin each one bitwise to the
  calls it replaces. Their speed is P127's to read.
- **A multi-program tile table.** `build_group_tiles_fused(rank="cumsum", programs=P)` splits the cumsum table over `P`
  programs, with the same integers at every `P`. `programs=1`, the default, is the old launch. experts4bit-qlora's P126
  read 4 programs at about 15.5 % lower captured 64-row decode-step time on Qwen3-30B-A3B int4 (RTX 5090), every token
  identical; its `E4B_INT4_TILE_PROGRAMS=auto` default takes it once this release is installed.
- **Two reads.** K34 (RTX 5090) keeps the shipped small-M int4 plans. Nearby-token expert reuse is measured in bytes on
  the committed routing traces (experts4bit-qlora#1469).
- **Docs.** The README opens with a chart built from the claims register.

Upgrade for the tile table under experts4bit-qlora's int4 serving, or to call the new options. experts4bit-qlora's
`[fast]` floor stays at 0.30.0; a fresh install resolves this release.

### Docs: a first-screen chart generated from the claims register

The README opens with one chart: decode against Unsloth's MoE kernel with weights stored in 4-bit (RTX 4090 and H100),
Unsloth's win at H100 prefill with weights resident in bf16 on the same chart, and OLMoE training against this project's
per-expert loop in its own panel. `scripts/build_readme_chart.py` reads every figure from `docs/claims.json`, and a CI
step fails when the committed chart is stale. A collapsed block under the results states what the receipts recorded
(GPU, torch, driver) and what they did not (clock locking, ECC, Triton version). No code changes.

### Nearby-token expert reuse in bytes, on the committed routing traces (experts4bit-qlora#1469); no code change

`bench/cold-engine/routing-trace/RESULTS-1469-locality-bytes.md`; harness `locality_1469.py`; receipt
`locality-1469.json`. It is in sample, on the 12 committed decode traces of OLMoE-1B-7B, Granite-3.0-3B-A800M and
Qwen1.5-MoE-A2.7B. No box and no GPU.
- **Nearby tokens share experts, but only a cache of most of the arena keeps them.** Churn between consecutive tokens
  is 45–90% of a layer's top-k, and a 16-token window touches 28–36 experts per layer. A cache holding exactly a
  window's experts needs 63–85% of the arena. At that capacity, Belady's optimum moves 8–20× fewer rows per token than
  flushing at the window boundary.
- **So under exact routing, nearby-token reuse is a capacity question.** A persistent, frequency-led cache already
  captures it, which is R4's finding, now in bytes.
- **Bytes and link floors per decoded token,** against measured PCIe (RTX A2000, RTX 5090) and NAS NVMe throughput,
  for no reuse, the shipped cache, LRU and Belady.
- **Slice-granular exact caching moves the same bytes** and changes only how capacity packs.
- **loggetta's offload cost model gets no locality input now.** Training offload moves the whole slab, and serving
  predicts no transfer time.

### `combine_rows(..., residual=)` adds the decoder layer's residual in the combine's epilogue (experts4bit-qlora#1313)

- **What.** `int4_b32.combine_rows` takes an optional `residual` (bf16, `[T, H]`). It rounds the combine to bf16,
  widens both, adds them in fp32 and rounds to nearest even, which is how torch adds two bf16 tensors. Without
  `residual` nothing changes.
- **Why.** experts4bit-qlora's decoder layer adds the MoE output to its residual in a separate launch each layer. With
  `residual=` the combine does it. This is lane P127's Phase 2 (item c), the layer-local form.
- **Bitwise.** The result is bitwise `combine_rows(dn, w, k) + residual`. A silicon test checks this at 1 and 16 rows,
  three widths (one not a multiple of the block) and two residual scales. The interpreter skips it, because its bf16
  cast does not round to nearest. A second test checks the residual's shape and dtype.

### `gemm_4bit_grouped(..., gather_div=)`: the singleton decode reads the token rows where they are (experts4bit-qlora#1313)

- **What.** With `gather_div=k`, `a_cat` holds token rows and row `r` of the call reads token `r // k`. These are a
  top-k MoE's (token, slot) rows, token-major. The option serves the singleton decode only (every group one row) and is
  refused elsewhere.
- **Bandwidth GEMV.** `_gemv_nf4_bw` takes a `GATHER_DIV` constexpr and reads the token rows in place, in one pass and
  in split-K.
- **Other single-row routes.** They make the expansion in the wrapper.
- **Why.** experts4bit-qlora copies each decode token's row k times (an `index_select`) before the gate_up GEMV. Under
  the bandwidth GEMV that copy's launch goes. This is lane P127's Phase 2 (item b2).
- **Bitwise.** Every route's output is bitwise the expanded call's:
  - under the interpreter: the bandwidth GEMV (one pass and split-K) and the scalar route;
  - on the card: both decodes, one pass and split-K, at Qwen3's gate_up and down shapes.

### `gemm_4bit_grouped` takes int64 expert ids as they are (experts4bit-qlora#1313)

- **What.** A CUDA `expert_ids` tensor in `nf4_grouped.EXPERT_ID_DTYPES` (int32 or int64) reaches the kernels
  uncast. Any other dtype, and a host list or CPU tensor, is converted as before. `dgrad_4bit_grouped` is
  unchanged.
- **Why.** torch's top-k indices are int64, so a caller handing them over paid a cast launch on every call.
  experts4bit-qlora's NF4 route makes two calls per MoE layer. This is lane P127's Phase 2 (item a1).
- **Why it is value-identical.** Every grouped NF4 kernel already loads its id and widens it to int64 before any
  stride product. That covers the bandwidth GEMV, dot-pad and its split-K, the scalar decode and the M-tile. A
  silicon test checks that int64 ids give bitwise int32's output at each route, and that the bandwidth route is
  handed the caller's tensor itself. `Prebound` keys on dtype, so int64 ids get their own specialization.

### `rope_norm_qk`: the query's and the key's per-head norm and rotary in one launch (experts4bit-qlora#1313)

- **What.** `int4_b32.rope_norm_qk(q, k, q_weight, k_weight, cos, sin, q_eps, k_eps)` is `rope_norm_heads` on q and on k
  in one launch. The grid is (rows, HQ + HK), and each head takes its own projection's input, weight and eps.
- **Why.** experts4bit-qlora's attention fold calls `rope_norm_heads` twice per layer. This is lane P127's Phase 2
  (item d).
- **Bitwise.** Both forms run one `@triton.jit` helper, `_rope_norm_head`, which holds the arithmetic
  `_rope_norm_heads` ran inline, statement for statement. A test checks the outputs are bitwise the two calls', at 1
  and 16 rows and three head layouts, with distinct weights and eps; it holds under the interpreter too.
  `test_pdl`'s kernel list and launch count include the new kernel.

### K34 read (RTX 5090): NONE — the shipped K16 plan stays at the 32- and 64-row tiles; one cell (`o`, 64 rows) runs at 0.794× with BLOCK_N 32, about 1 % of the served step

Register: `gnf4.kernel.k34-k16-wide-plan-census.5090.2026-10-09`; `kernel/RESULTS-k34-k16-wide-plan-census.md`.
- **The reading** (`k34-5090-2`, exploratory). 48 plans of `gemm_int4_b32_smallm` were timed at Qwen3-30B-A3B's fused
  `qkv` (5120 × 2048) and `o` (2048 × 4096) projections, 48 layers in CUDA graphs, at the 32- and 64-row tiles.
  - At `qkv` the shipped plan (64, 128, 4, 4, 2) is the fastest of 48 at both tiles.
  - At `o`, 64 rows, BLOCK_N 32 with KC 256 reads 0.794×. The shipped plan launches 128 programs on 170 SMs there, so the
    gain is mostly grid fill.
  - Every tested layer-0 plan passed max absolute error ≤ 2^-7 times the max absolute fp32 reference output (sanity
    gate), and the instrument read 0.998–1.000.
- **The predictions.** The instrument held. The 64-row gain held for `o` and missed for `qkv`. The guessed winner shape
  (8 warps, a smaller split-K) and the predicted CANDIDATE missed.
- **What follows (registered).** Nothing moves. `o`/64's cell is about 1 % of the served 64-row step, so it gets no
  confirmatory read on its own; a per-shape plan in `plan_smallm` would ride with a larger lever.
- **Cost:** $0.074.

### `router_epilogue(..., weights_dtype=)` stores the routing weights in the caller's dtype (experts4bit-qlora#1313)

- **What.** `int4_b32.router_epilogue` takes `weights_dtype` (fp32, bf16 or fp16; default fp32, unchanged). The
  kernel computes the weights in fp32 as before and rounds them on the store, to nearest even.
- **Why.** transformers' Qwen3-MoE router returns its weights in the model's dtype, so experts4bit-qlora casts the
  kernel's fp32 weights to bf16 in a separate launch each layer. With `weights_dtype=torch.bfloat16` the store does
  it. This is lane P127's Phase 2 (item b1).
- **Bitwise.** The stored weights are bitwise torch's `.to(weights_dtype)` of the fp32 weights, and `first` and the
  indices are unchanged. A silicon test checks this at 1 and 16 rows, in both selection modes, for bf16 and fp16.
  The interpreter skips it, because its bf16 cast does not round to nearest.

### `build_group_tiles_fused(..., rank="cumsum", programs=P)` splits the cumsum tile table over P programs (opt-in; e4b#846)

The chunked cumsum table (#519) still runs as one program. At 128 experts and 512 routed rows it walks every row twice in
`[128, 64]` chunks: e4b's P122 read it at 2.51 ms of a 64-row decode step, 52 µs a launch over 48 layers, still 1.75×
the chained builder's named kernels.

`_tile_table_cumsum_mp` gives each of `P` programs a slice of the experts. Each program:
- takes every expert's count from one `tl.histogram` of the ids, with the masked rows' sentinel in a bin of its own, so
  it knows every expert's row and tile offsets without talking to the others;
- ranks and writes only its own experts' rows, in `[EB/P, RCHUNK]` chunks with the per-expert carry.

A row's expert has exactly one owner, so no address is written twice. Program 0 zeroes the padding slots when `lean`.

`programs=None` or `1` (the default) is the one-program kernel, launched exactly as before. `programs > 1` needs
`rank="cumsum"`.

The integers are the same at every `P`:
- the five tables, and the lean variant's six, equal `programs=1`'s, the chained builder's, and the pairwise rank's
  where it applies;
- `order` equals `torch.argsort(expert_ids, stable=True)`;
- every row is written by exactly one program, counted by the kernel's test-only `OWNERS` flag. This holds with more
  programs than experts and with `P` not dividing the padded expert axis.

`kernel/test_tile_table_programs_interp.py` covers 40, 128 and 256 experts, 1 to 1,024 rows and `P` = 2, 3, 8 and 64,
under uniform, skewed and single-expert routing, with both the histogram and the counting pass (202 cases). It passed
under the interpreter and compiled on an RTX A2000 with triton 3.4 (correctness only). The speed is experts4bit-qlora's
to read. This targets the grouped-nf4-gemm release after 0.44.0.

## 0.44.0 — 2026-10-09 — the single-block ladder for fp32 adapters by default, a chunked one-launch tile table, and the small-M int4 GEMM up to 64 rows

**0.44.0.** One default changes and two kernels widen, each read in experts4bit-qlora on Qwen3-30B-A3B and one RTX 5090:
- **The single-block ladder for fp32 adapters, by default.** Training with fp32 adapters steps 0.797 of the time on a
  host-bound box and 1.031 on a GPU-bound one (registered bound 1.05), held-out unchanged. bf16 adapters, experts4bit-qlora's
  default, never take it. `NF4_QLORA_SINGLE_LADDER=0` turns it off.
- **A chunked one-launch tile table.** `build_group_tiles_fused(rank="cumsum")` now builds above 8,192 table elements in
  row chunks. With it, experts4bit-qlora's 64-row decode step is 4.3 % faster (P122), and its `E4B_INT4_WIDE_TILES=auto`
  default takes it once this release is installed.
- **The small-M int4 GEMM up to 64 rows** (`block_m`). Nothing here routes to it; experts4bit-qlora's opt-in
  `E4B_ATTN_INT4_WIDE` does. Up to 16 rows it is 0.43.0's launch, bit for bit.

Upgrade if you train with fp32 adapters or serve Qwen3-30B-A3B int4 batches. experts4bit-qlora's `[fast]` floor stays at
0.30.0; a fresh install resolves this release.

### `NF4_QLORA_SINGLE_LADDER` defaults to `auto` (behaviour change for fp32 adapters)

- **What changed.** Unset (or empty) now means `auto`: the single padded block runs on the ladder's rungs exactly when the
  adapters are fp32. `0` turns it off; `1` takes it for any adapter dtype; other values are off, as before.
- **Why.** experts4bit-qlora TC1 amendments 70–72 read it at TC1's field recipe on Qwen3-30B-A3B and one RTX 5090. With
  fp32 adapters it stepped 0.797 of the time on a host-bound box and 1.031 on a GPU-bound one, within the registered 1.05;
  held-out loss was unchanged. bf16 adapters (e4b's default) are untouched (1.002), so `auto` never engages for them.
- **Who is affected.** Training with fp32 adapters on the lean single block: the batched products run at padded shapes,
  so values match the single block to rounding, not bit for bit. The way back is `NF4_QLORA_SINGLE_LADDER=0`.
- **Tests.** `kernel/test_single_ladder.py` pins unset == `auto` op for op on both dtypes, and empty as unset. The compact,
  lean and pad-bucket bit-identity tests set it to `0`, since they hold other paths to the single block.

### `NF4_QLORA_SINGLE_LADDER=1`: the single padded block's group count and width on the ladder's rungs

Every call below the bucket gate (`NF4_QLORA_PAD_BUCKETS=auto`) takes the single padded block. Its two `bmm`s run at
`[G, widest, K]`, and the router makes nearly every `(G, widest)` new, so cuBLAS pays its per-shape host cost on nearly every
call. At TC1's field recipe on one RTX 5090 (experts4bit-qlora TC1 amendment 69, Qwen3-30B-A3B, torch 2.12), the padded
delta's `aten::bmm` ran about 3,076 calls a step at about 172 us of CPU self time each, above its 120 us of device time. The
step's GPU was busy for 0.49 of it.

With `NF4_QLORA_SINGLE_LADDER=1` the block runs at `[_ladder_up(G), _ladder_up(widest), K]`. The `NF4_QLORA_PAD_BUCKETS_LADDER`
rungs are four per octave, so a rung is at most 25 % above its value and the block holds at most 1.5625× the single block's rows.
The padded groups take zero adapters (`F.pad`) and zero rows, and the output gather never reads them. Every real row gets the
same arithmetic at a repeating shape: values and gradients equal the single block's to rounding (`kernel/test_single_ladder.py`,
CPU and CUDA, unique and repeated ids, three dtype pairs). Over 40 Zipf(1) top-8 routings of 512 tokens, the 24 distinct
shapes become 1.

Scope:
- lean single block only: not `NF4_QLORA_LEAN_DELTA=0`'s body, not `NF4_QLORA_COMPACT_DELTA=1`'s node, not bucketed calls;
- its plans sit under their own memo key;
- `SINGLE_LADDER_STATS` counts calls and laddered rows.

`0` is the single block op for op. Unset is `auto` since this release (above).

### `NF4_QLORA_SINGLE_LADDER=auto`: the single-block ladder exactly when the adapters are fp32

experts4bit-qlora TC1 amendment 70 read `NF4_QLORA_SINGLE_LADDER=1` at TC1's field recipe on a host-bound RTX 5090 box. Its
fp32-adapter arm stepped **0.797** of its time: `aten::bmm`'s CPU self time per call fell from 305 µs to 24.5 µs, for 4.1 % more
device time and 0.33 GB more peak. Its bf16-adapter arm stepped **1.015**: that `bmm` already took about 28 µs a call, so the
padding's 3.2 % of device time bought nothing. The per-new-shape host cost is cuBLAS's fp32 batched product's.

`auto` takes the ladder when the adapters, and so the padded block, are fp32, and is the single block op for op otherwise
(`kernel/test_single_ladder.py`). TC1 amendment 71 held its mechanism on a second host but read no step time there (the host was
loaded); amendment 72 read it on a third (above), so `auto` is now the default.

### `build_group_tiles_fused(..., rank="cumsum")`: the one-launch tile table above 256 routed rows (opt-in)

The one-launch expert-major tile table (`_tile_table_r1`, lane K23's builder) ranked rows by an O(R^2) pairwise compare,
so it took at most 256 routed rows, and anything wider fell back to the chained builder (`nf4_grouped.build_group_tiles_device`:
argsort, scatter, cumsum, searchsorted and index_select, about 16 launches a layer). On experts4bit-qlora's 64-row decode
step (512 routed rows at top-k 8) that chained table costs 2.87 ms of a 15.64 ms step on an RTX 5090, against 0.93 ms for
the one-launch table at 256 rows (experts4bit-qlora lane P119).

`rank="cumsum"` ranks each row by a running count of its expert's rows along the hit matrix the kernel already builds
([E, R] lanes instead of [R, R]), so one program takes R up to 1024. The integers are the same: the permutation equals
`torch.argsort(expert_ids, stable=True)` bit for bit, all five tables (and the lean variant's six) equal the chained
builder's, and at R <= 256 the cumsum and pairwise kernels agree (`kernel/test_tile_table_cumsum_interp.py`, R from 1 to
1024, uniform, skewed and single-expert routing). The default stays `rank="pairwise"` with its 256 cap.

**Measured since: correct but slower at 128 experts.** experts4bit-qlora's P120 read the opt-in on Qwen3-30B-A3B int4
(512 routed rows, 128 experts, RTX 5090): the 64-row decode step took 1.44x as long, because the one-program table costs
about 10.4 ms a step at that size, against 1.4 ms for the chained builder. Tokens were identical. The default stays
`pairwise`. (`e4b.serve.p120.wide-tiles.qwen3-int4.5090.2026-10-08`)

### `build_group_tiles_fused(..., rank="cumsum")` walks the rows in chunks above 8,192 table elements (`rchunk`)

The cumsum rank (#515) built its whole [E, R] hit matrix, the running count and the rank select in one program. At 128
experts and 512 routed rows that is 65,536 lanes per tensor. On an RTX 5090 the launch took 218 µs, against 40 µs at 40
experts, and experts4bit-qlora's 64-row decode step got 1.44× slower with it (lane P120).

`_tile_table_r1` now takes `RCHUNK`. The rows go in chunks: one pass sums each expert's hits, a second ranks each chunk's
rows by its running count plus a per-expert carry of the rows before it. No tile exceeds [E, RCHUNK].

The wrapper's `rchunk=None` (the default) chunks once `next_pow2(E) × next_pow2(R)` exceeds `CUMSUM_TILE_ELEMS` (8,192),
which is 64-row chunks at 128 experts. `rchunk=0` keeps one piece, and a power of two ≥ 16 forces that chunk.

The integers are the same every way:
- the permutation equals `torch.argsort(expert_ids, stable=True)`;
- the five tables equal the chained builder's and the one-piece cumsum's;
- the lean variant's six outputs equal the default's.

`kernel/test_tile_table_cumsum_chunked_interp.py` covers 1 to 1,024 rows at 40, 128 and 256 experts, with chunks of 16,
64 and automatic, under uniform, skewed and single-expert routing. experts4bit-qlora's P122 then read it DEFAULT_ON: the 64-row
decode step 4.3 % faster, tokens identical (`e4b.serve.p122.wide-tiles-chunked.qwen3-int4.5090.2026-10-08`), and its
`E4B_INT4_WIDE_TILES` now defaults to `auto` for tables up to 128 × 512 when this release is installed.

### `gemm_int4_b32_smallm` serves up to 64 rows: a 32- or 64-row M tile above 16 (`block_m`; e4b#846)

The K16 small-M int4 GEMM refused more than 16 rows, so experts4bit-qlora's attention projections fall back to a cached
bf16 copy and cuBLAS once a batched decode step passes 16 rows. On Qwen3-30B-A3B's 64-row step that copy is 1.81 GB a
step, against 510 MB on the int4 grid it is dequantised from.

The kernel was already generic in its M tile, so only the wrapper changes:
- `block_m=None` (the default) launches a 16-row tile up to 16 rows, a 32-row tile up to 32 and a 64-row tile up to
  64 (`smallm_block_m`). More than 64 rows is still refused.
- Up to 16 rows the launch is K16's exactly: the same grid, tile, plan, warps and stages, and the same bits as 0.43.0.
  A test records the launch and compares outputs with `torch.equal`, compiled on a GPU as well as in the interpreter.
- An explicit `block_m` (16, 32 or 64) must hold every row. A workspace built for a tile serves that tile and every
  smaller one.

Above 16 rows the outputs keep K16's contract: within one bf16 ulp of the dequant-then-GEMM reference, deterministic
for a config, and within one ulp across split-K and across tiles. Nothing in this package routes to it on its own. Its
speed is experts4bit-qlora's to read (lane P124).

### `docs/STATUS.md` states the current position; the dated narrative moves to `docs/STATUS-RECORD.md` (docs only)

- `docs/STATUS.md` is cut from about 4,970 words to about 1,900. It states the position in each area with its claim id and
  evidence link, a table of the defaults with their way back and the read behind each, a short list of what changed, and
  what is open, including the single-block ladder's `auto` and the TC1 amendment 71 read that decides it.
- The old text moves verbatim to `docs/STATUS-RECORD.md`, frozen at 0.43.0. The one register row whose `quoted_in` named
  `docs/STATUS.md` for text that now lives only in the record (`gnf4.kernel.k15-marlin-comparator.5090.2026-09-11`)
  points at the record.
- `AGENTS.md`: a moved position replaces its STATUS entry, and the detail goes to the lane's RESULTS file.
  `docs/INDEX.md` lists the record. No number, claim status or default changes.

## 0.43.0 — 2026-10-08 — faster single-request NF4 decode on 160+ SM GPUs and a lighter bucketed LoRA delta, both by default

**0.43.0.** Two defaults change, each licensed by a registered read in experts4bit-qlora on Qwen3-30B-A3B and one RTX 5090:
- **Faster single-request decode.** On GPUs with at least 160 SMs, decode at Qwen3-30B-A3B's expert shapes uses the bandwidth-targeted
  NF4 GEMV (K33): 1.24× as fast at one request, unchanged at 16, quality within its bar (P116). Other shapes and smaller GPUs keep their
  route. `GNF4_GEMV_BW=0` turns it off.
- **Lighter long-row training.** Bucketed LoRA-delta calls run as one compact autograd node with the same bytes: on packed 4,096-token
  rows the training peak falls 0.65 GB and steps run about 2–3 % faster (TC1 amendment 66). `NF4_QLORA_COMPACT_BUCKETS=0` turns it off.

Upgrade if you serve Qwen3-30B-A3B on an RTX 5090-class card or train on long packed rows. Nothing changes elsewhere.
experts4bit-qlora's `[fast]` floor stays at 0.30.0; a fresh install resolves this release.

### `GNF4_GEMV_BW=auto` is the default: the bandwidth-targeted NF4 decode GEMV at Qwen3-30B-A3B's two shapes on ≥ 160-SM parts (experts4bit-qlora P116)

- **Why.** experts4bit-qlora's served lane P116 read DEFAULT_ON on an RTX 5090 (experts4bit-qlora#1336). On the default
  `serve_paged` server, `GNF4_GEMV_BW=1` at K33's plans decoded one request 1.2417× as fast (step 10.22 → 8.22 ms) and 16
  requests were unchanged. It stayed within P110's teacher-forced quality bar on wikitext and c4val1. K33 had read the
  kernel at 0.341× dot-pad (`gnf4.kernel.k33-nf4-decode-gemv-bw.5090.2026-10-07`).
- **What.**
  - Unset or empty `GNF4_GEMV_BW` now reads `auto`.
  - `_BW_SHAPES` names Qwen3-30B-A3B's gate_up (1536 × 2048) and down (2048 × 768).
  - `auto` engages there on ≥ 160-SM parts only. Every other shape and part keeps dot-pad or the scalar GEMV.
  - `_BW_PLANS` carries K33's selected plan per family shape, so `GNF4_GEMV_BW_PLAN` is no longer needed for them.
  - `1` still forces the route everywhere, and `0` turns it off.
- **Tests.**
  - `test_m3_defaults.py` has the defaults trio: unset engages where it was read, keeps the old route elsewhere, and an
    explicit `1` or `0` is never downgraded.
  - `test_dispatch_counts.py` asserts the new default at the dispatch layer: `bw_prmt32` on a 200-SM part, the scalar
    GEMV on a 26-SM one.
  - `test_nf4_gemv_bw_interp.py` pins the switch's parsing and K33's plan table against `receipts-k33/5090/k33.json`.
  - The dot-pad and scalar tests at Qwen3's shapes now pin `GNF4_GEMV_BW=0`, so they keep reading those routes.
- **Not measured.** Served reads on other families (Granite and OLMoE run the scalar GEMV at B=1; K33 read 0.22–0.27×
  there), on other cards, and with P115's fused stack at the same time.

### The compact bucketed delta is the default (`NF4_QLORA_COMPACT_BUCKETS=0` turns it off)

- Licensed by experts4bit-qlora TC1 amendment 66. On Qwen3-30B-A3B, packed 4,096-token rows, one RTX 5090 and torch 2.12, the training
  peak fell 0.654 GB and steps ran 0.972 (matched) and 0.977 (shipped) of the old path, with held-out unchanged.
- Only calls of 16,384 routed rows or more are bucketed, so shorter calls (TC1's field recipe among them) never reach it. The single
  block and the ladder keep their own bodies.

### The bucketed LoRA delta as one autograd node: same bytes, a fraction of the memory it holds (`_CompactBucketedDelta`)

- Bucketed LoRA-delta calls can run as one autograd node instead of the autograd body. It writes each bucket's two `bmm`s into one
  preallocated output, saves only the input, the adapters, the plan and the first `bmm`s' `[P, r]` output, and rebuilds the block in
  backward.
- Output and every gradient are `torch.equal` to the autograd body's, on CPU and on an RTX A2000 (`kernel/test_compact_buckets.py`).
- On the A2000 (64 experts, fp32 adapters) the memory one call holds from forward to backward fell from 188.2 to 1.8 MiB, and the
  backward peak from 432.6 to 357.1 MiB. It is now the default (`NF4_QLORA_COMPACT_BUCKETS=0` turns it off).

### K33 read (RTX 5090): LEVER — the bandwidth-targeted NF4 decode GEMV runs Qwen3-30B-A3B's single-row expert projections at 0.341× the served route

Register: `gnf4.kernel.k33-nf4-decode-gemv-bw.5090.2026-10-07`; `kernel/RESULTS-k33-nf4-decode-gemv-bw.md`.
- **The reading** (`k33-5090-1`). The run covered every layer at each family's served shape: 8 rows, the top-8 experts,
  one CUDA graph per projection.
  - On Qwen3's pair, `GNF4_GEMV_BW=1` (`prmt32`) takes 0.961 ms against dot-pad's 2.818 (gate_up 0.332, down 0.357),
    at 0.74 / 0.63 of the copy floor. This is with K33's swept per-shape plans and `GNF4_PDL=0`; the default plan
    read about 0.37× on the pair, and PDL (on by default for 8-row calls) made the down projection 1.17× slower.
  - `prmt32` is bitwise the exact tree decode, and every decode meets the tolerance contract.
  - Granite and OLMoE read 0.22–0.27× their scalar GEMV.
- **The predictions.** Numerics, the faster decode, the plan shape (BLOCK_N 16, split-K 1), the family ratios, the
  instrument and the verdict held.
  - The Qwen3 ratios came in faster than their bands.
  - The int4-b32 comparator was slower than predicted: int4 / bw 1.03–1.22.
  - PDL slowed Qwen3's and OLMoE's down projections by about 17 %.
- **What follows (registered).** `GNF4_GEMV_BW` stays opt-in here. experts4bit-qlora registers the served lane P116 (W1
  and W16, P110's quality bar). On its DEFAULT read this repository fills `_BW_SHAPES` and makes `auto` the default.
- **Cost:** $0.037.

### `GNF4_GEMV_BW=1`: a bandwidth-targeted NF4 single-row decode GEMV (opt-in; every default unchanged)

- **Why.** At experts4bit-qlora's B=1 decode on Qwen3-30B-A3B the served NF4 expert GEMV (`_gemv_nf4_dotpad`) is
  2.47 ms of a 6.46 ms graphed step at 3.8x its byte floor (e4b SV2's census); the scalar route runs at ~18 % of the
  streaming ceiling. K3 / K4 / K26 put the cost in load-instruction issue and the per-element codebook gather, not in
  bytes; the int4-b32 GEMV reads the same bytes per parameter at ~66 % of the ceiling with an arithmetic decode.
- **What.** `nf4_grouped._gemv_nf4_bw`, reached from `gemm_4bit_grouped`'s single-row branch when `GNF4_GEMV_BW=1`
  (ahead of dot-pad):
  - one `[BLOCK_N, KC/64, 8]` int32 tile per K-step (8 contiguous words per row and absmax block, the int4-b32 tile
    shape), `absmax` applied to each 64-block's sum, fp32 accumulation, optional split-K (fp32 partials, host-reduced in
    split order);
  - the codebook decoded exactly: `prmt32`, PTX byte-permute (`prmt`) lookups of the fp32 codebook's byte planes and
    `lop3` selects, no memory gather, on a compiled NVIDIA target; `tree`, an exact 4-level select tree, under the
    interpreter (`GNF4_GEMV_BW_DECODE` forces one; `prmt32` where PTX cannot run is refused);
  - the PDL preamble, so `GNF4_PDL` / `GNF4_PDL_MAX_ROWS` reach the NF4 route as they reach the int4-b32 kernels;
  - plan `(BLOCK_N, KC, warps, split_k)` = `(16, 256, 4, 1)` by default, `GNF4_GEMV_BW_PLAN` per shape, `bw_config=` on
    `gemm_4bit_grouped` for harness sweeps; the dispatch tally gains `bw_tree`, `bw_prmt32`, `bw_splitk`;
  - `GNF4_GEMV_BW=auto` engages only at `_BW_SHAPES`, which is empty until lane K33 reads.
- **Values.** The two decodes are bitwise equal; one-hot activations read `dequant_ref` exactly; the result never
  depends on the call's row count. Against the scalar and dot-pad routes the reduction tree differs, so the tolerance
  contract applies (no worse than the scalar route's error by more than 5 %).
- **Tests.** `kernel/test_nf4_gemv_bw_interp.py` (interpreter; 28 cases, including the `prmt32` assembly executed by a
  byte-exact model of `prmt` / `lop3` over every byte value in every position, and a mutant selector it must catch);
  `kernel/test_nf4_gemv_bw.py` (compiled: `prmt32` bitwise the tree at every candidate plan and the families' expert
  shapes, one-hot readback, the tolerance contract, the PTX, PDL on sm_90+).
- **Not measured.** No speed is claimed until lane K33's microbench reads on its registered card.

### `NF4_QLORA_PAD_BUCKETS_LADDER=1`: bucket widths and batch counts on a fixed ladder (opt-in)

- The bucketed LoRA delta's per-bucket batched products take a new shape on almost every call, because the router moves every bucket's
  width and group count. A cuBLAS fp32 batched product costs host time per new shape: experts4bit-qlora TC1 amendment 24 measured
  119 µs on a new shape against 38 µs on a repeated one, on an RTX 5090. Amendment 53 profiled the fp32-adapter arm under torch 2.8 at
  about 268 µs of `aten::bmm` CPU self time per call against 86 µs under torch 2.12. That is an upper bound on host work, since self time
  also counts waits on a full launch queue. 59.7 % of torch 2.8's added step was not device time.
- With the flag set, each bucket's width and batch count are rounded up to quarter-octave rungs, at most 25 % over each. The padded groups
  take zero adapters and no rows, so values equal the unladdered buckets' to rounding. Over 40 Zipf(1) routings of 4,096 tokens, the
  distinct bucket shapes fall from 227 to 41.
- Off by default. Laddered and unladdered plans never share a plan-memo entry.
- First training A/B: experts4bit-qlora TC1 amendment 54, on an RTX 5090 in torch 2.8, fp32 adapters, packed rows. The ladder stepped
  1.010 of the default buckets' time on a host where the step was not host-bound (device time 99 % of the step). It cut `aten::bmm`'s
  CPU self time per call about tenfold (~145-150 µs to ~14-17 µs), and the padding added about 2 % of device time and 0.34 GB of
  peak. It stays opt-in: whether it helps where the host is the bottleneck has not been read.

### Make the README easier to use

Lead with installation and a working first step, select current public results, and link detailed API, support, and evidence records. Keep release and development status distinct.

### Docs: the bucketed-padding default is measured under torch 2.12 and torch 2.8

The 0.42.0 `auto` default's (#492) first speed evidence was taken under torch 2.12.1 / triton 3.7.1 only.
experts4bit-qlora's TC1 amendment 51 then read e4b slower than expected under torch 2.8 with the default on (environment
ratio 0.739, against a registered [0.84, 0.98]). For a while `docs/STATUS.md` said the default's torch-2.8 effect was
unmeasured (#494).

Amendment 52 (`e4b.train.pad-buckets.torch28.qwen3.5090.2026-10-06`) has since measured it on packed rows under torch
2.8.0 / triton 3.4.0, and all four of its predictions HELD:
- 0.983 [0.974, 0.993] (matched) and 0.939 (shipped) of the single block's step;
- the matched peak 4.24 GB lower;
- held-out within 0.0002.

The default stands in both measured environments, and amendment 51's slower torch-2.8 e4b is not the buckets' cost.
Reported, not scored: under torch 2.8 the bucketed arms left the GPU idle more of the step (median utilisation 87 %
against 97 %), so host-side time in the bucketed delta is the open lead.

`NF4_QLORA_PAD_BUCKETS=0` restores the single block exactly. Docs only.

## 0.42.0 — 2026-10-06 — bucketed LoRA-delta padding on by default as auto; the int4-b32 split-K R term off on every part (experts4bit-qlora TC1 amendments 47–50; K30/K32)

**0.42.0.** Two defaults change, each by a rule registered and read before it changed:

- **Bucketed LoRA-delta padding is on by default as `auto`** (experts4bit-qlora TC1 amendments 47–50; #490, #491, #492). A
  grouped-LoRA delta call with at least 16,384 routed rows pads each bucket of similar-sized expert groups to its own widest group,
  instead of padding every group to the hottest. Every smaller call keeps the single padded block, op for op.
  - On packed 4,096-token rows (Qwen3-30B-A3B, one RTX 5090) the fp32 adapters' step ran at 0.893× with the peak 4.29 GB lower, and
    the bf16 adapters' at 0.933×, with held-out loss unchanged.
  - At TC1's field recipe the gate never fired.
  - That evidence is one model on one card. Other families' calls that reach the gate change on this package's correctness tests:
    equal within rounding, not bit for bit.
  - `NF4_QLORA_PAD_BUCKETS=0` restores the previous behaviour exactly.
- **The int4-b32 split-K R term is off on every part** (`SPLITK_R_TERM_MAX_SMS = 0`), K30's registered consequence. K30 (an NVIDIA
  L4) and K32 (an RTX A4000) read it OFF, losing at opposite ends of R. Every card plans the split N-only.

Also opt-in, with defaults unchanged:
- the decoded training route (`GNF4_TRAIN_GEMM=decoded`);
- the compact delta's backward freeing intermediates at last use (`NF4_QLORA_COMPACT_DELTA=1`);
- `NF4_QLORA_PAD_BUCKETS=1`.

Plus GraniteMoe's fused expert stack in `bake_nf4`, and the A2000-timing audit's relabels (no output change).

### Bucketed LoRA-delta padding is on by default as `auto` (experts4bit-qlora TC1 amendments 47-50)

- **What changes.** `NF4_QLORA_PAD_BUCKETS` unset now means `auto`: a grouped-LoRA delta call carrying at least 16,384 routed rows pads
  each bucket of similar-sized expert groups to its own widest group, and every smaller call keeps the single padded block, op for op.
  `0` keeps the single block everywhere; `1` buckets every call. `NF4_QLORA_PAD_BUCKETS_MIN_ROWS` still moves the gate.
- **Why, by experts4bit-qlora's registered rule (TC1 amendment 50).**
  - Amendment 47's allocator census put 6.1 GB of e4b's packed-row excess over Unsloth in the single block, which pads every expert to
    the hottest expert's rows (about 11.6x the routed rows at 4,096 tokens).
  - On packed 4,096-token rows, buckets stepped the fp32 arm at 0.893 of the single block's time with 4.29 GB off its peak, and the bf16
    arm at 0.933; held-out unchanged (amendment 48).
  - At the field recipe (calls of at most 9,040 routed rows) the gate never fired: 49,152 single-block calls per arm, with held-out and
    peak unchanged (amendment 50). Amendment 49 could not settle unconditional buckets' speed there, which is why the default is gated.
- **The evidence's scope.** The calls this changes, those with at least 16,384 routed rows, were measured on one model
  (Qwen3-30B-A3B, top-8, packed 4,096-token rows) on one RTX 5090. Other families' calls that reach the gate (gpt-oss at 4,096 tokens
  x top-4 sits exactly at it) change on this package's correctness tests: every bucketed geometry here matches the single block and the
  per-expert loop within rounding, not bit for bit. No speed or memory was measured for them.
- **The way back.** `NF4_QLORA_PAD_BUCKETS=0` restores the previous behaviour exactly: the single block on every call, op for op.
- **Tests.** The bucket test file pins the new default; CI's kernel list reads 548 passed on CPU and 996 passed on an RTX A2000 (CUDA).

### `NF4_QLORA_PAD_BUCKETS=auto`: bucketed padding only where a call carries at least 16,384 routed rows

- **Why.** experts4bit-qlora's TC1 read bucketed padding on packed 4,096-token rows as 0.893 of the single block's step and 4.29 GB
  lighter on the fp32 arm (amendment 48). At the field recipe its two boxes could not settle the speed: the single block's own draws came
  8-21 % apart (amendment 49 and its re-ask). Their census of every delta call put the field recipe's calls at 9,040 routed rows at most
  (median 3,968). Packed rows carry exactly 32,768 a call.
- **What.** `NF4_QLORA_PAD_BUCKETS=auto` buckets a call when its routed rows (the sum of its group sizes) reach `_PAD_BUCKETS_AUTO_MIN_ROWS`
  (16,384; `NF4_QLORA_PAD_BUCKETS_MIN_ROWS` overrides it), and gives every smaller call the single block, op for op. `1` still buckets
  every call; unset or `0` is unchanged. Opt-in.
- **Tests.** `kernel/test_lora_delta_pad_buckets.py`: the gate's boundary, the override and unknown values; end to end, a call under
  the gate is the single block bit for bit, and a call at the gate is bucketed and equal to it to rounding.

### `NF4_QLORA_PAD_BUCKETS=1`: the lean padded LoRA delta pads each bucket of similar-sized groups to its own widest, not every group to the hottest (opt-in; default unchanged)

- **Why.** An allocator census in experts4bit-qlora (TC1 amendment 47, row `e4b.train.memory-census.packed-4k.qwen3.5090.2026-10-06`) on an RTX 5090 (Qwen3-30B-A3B, packed rows of 4,096 real tokens,
  micro-batch 1, top-8 of 128 experts, fp32 adapters) put its training peak 7.47 GB above Unsloth's. 6.1 GB of that was the
  padded LoRA delta: the zero-padded input block `[G * widest, K]` and the `bmm` products.
  - Every non-empty group is padded to the hottest group's rows. At the down projection that is about 380,000 padded rows
    for 32,768 real ones (~11.6x).
  - `NF4_QLORA_COMPACT_DELTA=1` saves less for backward but still allocates the same-width block in its forward.
- **What.** Behind the new flag, the lean padded path (`lora_delta_grouped`'s default body) pads by buckets.
  - **The rule** (`_pad_buckets`, host only): sort the non-empty groups by rows (stable), then cut greedily from the
    narrowest. A bucket takes every next group with at most twice its first group's rows. So in every bucket the widest
    group has at most 2x the narrowest's rows, and the padded rows are at most twice the real rows. The single block's
    `G * max(rows)` is unbounded in the skew.
  - **The delta** (`_lora_delta_bucketed`): one zero-filled buffer of `sum(G_b * W_b)` rows in the adapters' dtype takes
    every real row in one `index_copy_`. It is split into the buckets' `[G_b * W_b, K]` blocks (views). The adapters are
    gathered once in bucket order and split the same way. Each bucket runs the two `bmm`s at its own width. The outputs are
    concatenated, and one `_GatherRows` gather through the flat index puts the real rows back in the caller's order. Only
    standard autograd ops (`index_copy_`, `split`, `bmm`, `cat`, the gathers), so gradients take the single block's route,
    bucket by bucket.
  - **The plan** is built from host facts as the single block's is: one batched `to_device_i32` upload (row counts, ids in
    bucket order, each group's first padded row) and `repeat_interleave(..., output_size=total)`. Nothing reads the device,
    so the path is capture-safe in the same way.
  - **`GNF4_HOST_REUSE`'s plan memo is extended, not bypassed.** A bucketed plan carries its bucket list and is stored under
    the single block's key plus a `"buckets"` tag, so neither path reads the other's plan. The down delta reuses the gate_up
    delta's bucketed plan.
  - **With `NF4_QLORA_COMPACT_DELTA=1` also set, buckets win:** the bucketed path never calls `_CompactPaddedDelta`.
  - **Unchanged:** the `auto` route rule still sizes the single block, so a call it sends to the loop still loops.
    `NF4_QLORA_LEAN_DELTA=0`'s body, the loop and `grouped_mm` are not bucketed.
  - **Counted:** `LORA_PATH_STATS["padded_bucketed"]` counts bucketed calls (instead of `padded`). Each bucketed call
    writes `LORA_PAD_WASTE`'s `last_rows_single` (`G * widest`), `last_rows_bucketed` and `last_buckets`; nothing else
    writes those three keys.
- **Unset or `0` is main, op for op.** A dispatch-mode log of every aten op, forward and backward, with its operands'
  shapes and dtypes, is identical to main's single-block body. Outputs and gradients are `torch.equal`, and the stats are
  the same. Checked against main's module across the padded, auto and loop routes, lean on and off, and compact on and off
  (288 cases), and pinned in the new test against a verbatim copy.
- **Values with the flag on: equal to rounding, not bit for bit.** Each real row gets the same arithmetic, but the `bmm`s
  run at other shapes, and a BLAS can pick its kernel, or split a reduction, by shape. On CPU (torch 2.13, arm64,
  Accelerate) the same rows through `bmm` at M = 60 and at M = 2 already round differently. Over the test's 7 routing cases,
  3 dtype pairs, scaling 1 and 2 and 5 seeds:
  - single-bucket cases are bit-identical;
  - with bf16 adapters, outputs and input gradients are bit-identical. Adapter gradients are too, except where one expert
    id repeats three times (the accumulation runs in bucket order): at most 2^-7.5 of the tensor's largest entry, about one
    bf16 ulp there;
  - with fp32 adapters, every fp32 tensor differs by at most 2^-21.3 of its largest entry (a few fp32 ulps). A bf16 input
    gradient differs by bf16 rounding, at most 2^-15.6 of its largest entry.
- **Padded rows**, from the bucket rule on seeded routings: 4,096 tokens, each sent to 8 distinct experts of 128 with
  Zipf(s) weights. These are row counts, not an allocator read.

  | s | real rows | single block, rows (x real) | bucketed, rows (x real) | buckets | fewer padded rows |
  |---|---|---|---|---|---|
  | 0.8 | 32,768 | 342,144 (10.44x) | 44,067 (1.345x) | 6 | 7.76x |
  | 1.0 | 32,768 | 440,960 (13.46x) | 44,375 (1.354x) | 6 | 9.94x |
  | 1.2 | 32,768 | 499,200 (15.23x) | 43,050 (1.314x) | 7 | 11.60x |

  At the census's shape the rule bounds the bucketed rows at 65,536, at least 5.8x fewer than its ~380,000.
- **Not read here.** No GPU was used. The training step's peak and time with the flag on are open, as is its launch cost:
  about two more `bmm`s per extra bucket, plus a `cat` each way. The CUDA-only tests below did not run.
- **Tests** (`kernel/test_lora_delta_pad_buckets.py`, wired into CI's GPU-labelled step). On CPU: 81 passed, 7 skipped
  (CUDA-only).
  - The plan follows the rule and tiles the padded rows.
  - Output and all three gradients match the single block to rounding: skewed, hot-expert, empty, single-group, and
    distinct and repeated ids; bf16/bf16, bf16/fp32 and fp32/fp32; scaling 1 and 2. They match the per-expert loop to
    the existing tolerance.
  - The Zipf(1) case above runs through both paths, and its padded rows equal the rule's.
  - Unset and `0` are main's single block, op for op.
  - `NF4_QLORA_LEAN_DELTA=0` ignores the flag, and with the compact flag buckets win.
  - CUDA only: device-tensor ids, the plan memo's hit on the gate_up -> down twin, and the bucketed forward and backward
    peaks below the single block's on a hot-expert case.

### The decoded training route's docs cite its training-step read: no measurable saving, so `auto` does not take it (docs only)

- **Where.** `nf4_route`'s module comment, the `grouped-nf4-gemm` capability's limitation, and the README route paragraph now cite
  experts4bit-qlora's TC1 amendment 46 (one RTX 5090, experts4bit-qlora#1221).
- **The read.** Decoded/fused 1.005 [0.979, 1.031] on OLMoE-1B-7B and 1.066 on Qwen3-30B-A3B.
- **Unchanged.** `GNF4_TRAIN_GEMM=decoded` stays opt-in, and "no speed is claimed" stays alongside.

### `bake_nf4(fused_marker=...)`: GraniteMoe's fused expert stack bakes

- The fused layout (one 3-D `[E, 2I, H]` gate-first stack per layer, plus its `[E, H, I]` down partner) was found
  only under names containing `.experts.`, the Gemma-4 spelling.
- GraniteMoe has no `experts` segment: `model.layers.N.block_sparse_moe.input_linear.weight` and
  `...output_linear.weight`. It now bakes with `fused_marker=".block_sparse_moe."` and
  `fused_proj=("input_linear.weight", "output_linear.weight")`.
- The default stays `.experts.`, so nothing else changes.
- When a checkpoint has no `expert` keys but does have `...input_linear.weight`, the no-experts diagnostic now names
  those two arguments.
- Checked end to end on `ibm-granite/granite-3.1-3b-a800m-instruct` (RTX A2000 host):
  - 1,280 rows (1.7 GB) baked in 47 s;
  - experts4bit-qlora's paged server built on the arena and served 4 × 1,024-token prompts;
  - the serve estimate held (allocator peak 1.3% under it).

### The decoded training route, opt-in: `GNF4_TRAIN_GEMM=decoded` (dequant_groups + one grouped bf16 GEMM launch per chunk of groups; `auto` untouched)

- **What it is:** `nf4_route.decoded_forward` / `decoded_dgrad`, also reached through `FusedGroupedNf4` (forward and dgrad):
  - per chunk of present groups, one `dequant_groups` launch decodes the chunk's experts to bf16;
  - then one new Triton kernel, `_grouped_bf16_gemm_kernel`, runs every group of the chunk, with bf16 operands, fp32
    accumulation and one bf16 rounding.
- **The cap:** each chunk's decode transient is at most `GNF4_DECODED_MAX_BYTES` (default 256 MiB, and at least one expert).
  `decoded_chunks` is the plan as a pure function.
- **Origin:** experts4bit-qlora's RD1 probe arm `decoded_cap`, moved here with the arithmetic unchanged.
- **Opt-in only.** `route_for` answers `decoded` only when asked, and `auto` never takes it, on any card or group count.
- **Correctness gate in CI:** RD1's gate, the route's error against an fp32 reference at most 2× the dense route's.
  - It runs in the interpreter on CPU (`kernel/test_nf4_decoded_interp.py`).
  - It also runs compiled, against the real `dense` route and the fused kernels (`kernel/test_nf4_route.py`).
  - Two more checks: a capped call is bit-identical to the uncapped one, and the cap bounds the measured transient.
- **No speed claim.** Whether the route shortens a training step is experts4bit-qlora's TC1 full-step A/B, registered before
  its box.
- **Measured memory:** RD1's per-call reading on one RTX 5090 put the route's peak at 180–448 MiB above its inputs at the
  256 MiB cap. That is a bound measured on one card, not a guarantee.

### Read: K32 — the split-K R term on one rented RTX A4000 reads OFF too, by its worst cell (bench and docs only)

- K30's instrument and rule on the second ≤64-SM architecture (48 SMs, sm_86). The summed time passed (0.9396x the
  N-only pick; KEEP needed <= 0.97) but the worst cell failed (1.0965x at olmoe down R = 16; KEEP needed <= 1.02), so the
  read is OFF. With K30's L4 OFF, the term's OFF stands on both architectures read. As registered, nothing changes.
- `kernel/RESULTS-k32-splitk-r-term-a4000.md`, `kernel/receipts-k32/a4000/`, register row
  `gnf4.kernel.k32-splitk-r-term.a4000.2026-10-05` (measured), `docs/STATUS.md`. Run `k32-a4000-1` cost $0.016.

### K32 registered: K30's split-K R-term sweep on one rented RTX A4000, the second ≤64-SM architecture (bench only)

- `kernel/PREREG-k32-splitk-r-term-a4000.md`: K30's instrument and rule, frozen at its measured cut `aa562718`, on one
  rented RTX A4000 (48 SMs, sm_86) via e4b's `bench/k30/` runner (`K30_CARD=A4000`).
- The lane cannot change the default. K30's OFF stands, since KEEP needs both cards. An A4000 OFF makes that OFF
  two-card; an A4000 KEEP is reported as an sm_86-specific observation.

### K30's OFF, the last three places: the int4 solution page, the row-invariance test's docstring, an erratum on the A2000 sweep (docs and comments only)

- `docs/solutions/int4-decode-gemv.md` still said the split-K row term's gain was unverified and a rented read was open.
  It now says the term is off on every part (`SPLITK_R_TERM_MAX_SMS = 0`) since K30 read it OFF on a rented NVIDIA L4,
  and cites `gnf4.kernel.k30-splitk-r-term.l4.2026-10-05`.
- `kernel/test_row_invariance_gpu.py`'s docstring said a <= 64-SM part's own plan could change the split count with the
  rows. With the gate at 0 no part plans from its SM count. Comment only; the test is unchanged.
- `bench/int4/RESULTS-sk-r-sweep.md`, the A2000 sweep the retired row cites, gains a dated erratum (the
  experts4bit-qlora#1128 pattern) and its record stands. The erratum makes three points:
  - its timings are not speed evidence;
  - its sk = 1 cells skipped the `reduce_partials` launch the served path pays (K30 Amendment 1);
  - K30's rented read turned the term off.

### The int4-b32 split-K R term is off on every part (`SPLITK_R_TERM_MAX_SMS = 0`, K30's registered consequence)

- K30 read the term OFF on a rented NVIDIA L4 (#481). Over the 24 cells at R >= 16 the R-aware pick's summed time was
  1.0101x the N-only pick's, worst cell 1.1781x; KEEP needed <= 0.97 and <= 1.02. Every card now plans split-K from
  (N, K) alone, as the 5090 already did. Outputs on <= 64-SM parts at R >= 16 move within the split-K reorder class.
  B=1 decode is unchanged, since it was below the floor.
- The mechanism stays, and its tests run under a monkeypatched gate. `test_the_r_term_is_off_by_default_on_every_sm_count`
  enforces the default; with the gate set back to 64 it fails 8 of 8.

### Read: K30 — the int4-b32 split-K R term on one rented NVIDIA L4 reads OFF (bench and docs only)

- Over the 24 cells at R >= 16 of the 48-cell `sk_sweep.py` grid, the R-aware pick's summed time is 1.0101x the N-only
  pick's (pass 1 1.0100, pass 2 1.0101), and its worst cell is 1.1781x (qwen3_moe gate_up at R = 128). KEEP needed <= 0.97
  and <= 1.02. It wins 20 of the 24 cells and loses the three largest gate_up cells, where it drops the split to sk 1.
- `kernel/RESULTS-k30-splitk-r-term-l4.md`, `kernel/receipts-k30/l4/`, register row
  `gnf4.kernel.k30-splitk-r-term.l4.2026-10-05` (measured), `docs/STATUS.md`. Run `k30-l4-1` cost $0.030 and the proving
  rental $0.009. The consequence, `SPLITK_R_TERM_MAX_SMS = 0`, is its own PR.

### Changelog entries are one file each in `changelog.d/`; `## Unreleased` is no longer edited by hand (tooling only)

- **The rule** (experts4bit-qlora since #1149): a change adds `changelog.d/<pr-or-slug>.md`, exactly the `### Title` and body
  it would have put under `## Unreleased`. That section's body is now one pointer paragraph. New files never conflict, so
  concurrent pull requests stop going DIRTY on the one hunk they all rewrote.
- **`scripts/changelog_fragments.py` is shared tooling** (added to `SHARED`; this repository is upstream, experts4bit-qlora
  carries the identical file). `--release` writes the fragments into the new version's section, newest first by the
  commit that added each, and deletes them. `--render` previews the section. `--check` runs in CI. It refuses entries
  under `## Unreleased` and malformed fragments. Released history is append-only: the merge base's released sections must
  survive byte for byte as the file's tail, so only a release adds to them, and an unreleased fragment leaves only by
  being released. A deliberate edit to a released section passes with the `changelog-history-edit` label.
- **Migration.** The five sections under `## Unreleased` moved, unchanged, into `changelog.d/<original PR>-<slug>.md`.
  Joined in their old order they reproduce the old section byte for byte. The released sections are byte-identical.
- `kernel/test_changelog_fragments.py` (the same file as experts4bit-qlora's `tests/test_changelog_fragments.py`) is
  wired into CI. CONTRIBUTING.md, AGENTS.md section 8, `docs/RELEASE_NOTES_GUIDE.md` and `docs/change-impact.json`
  state the rule. No package code changes.

### K30 registered: does the int4-b32 split-K R term win on a <=64-SM card? (bench only)

- `kernel/PREREG-k30-splitk-r-term-l4.md`: the 48-cell `bench/int4/sk_sweep.py` (unchanged) twice on one rented NVIDIA
  L4, after the compiled int4_b32 suite, a per-sk agreement check and the rule's self-test. KEEP if the R-aware pick's
  summed time is <= 0.97 of the N-only pick's and no cell is > 1.02 worse; OFF otherwise. No band is borrowed from the
  A2000 sweep that set the term.
- `bench/int4/k30_reduce.py` (the rule, a 6-case self-test, and an on-box cross-check that the installed `_plan` picks
  what it prices) and `bench/int4/k30_sk_check.py` (every swept sk agrees with sk = 1 before any timing). The box
  runner lives in experts4bit-qlora `bench/k30/`.

### Shared tooling: `check_change_impact.py` accepts a `changelog.d/` fragment as the CHANGELOG companion where a repository keeps one (tooling only)

- experts4bit-qlora moves its `## Unreleased` entries to one file per change in `changelog.d/`, because every merge left
  every other open pull request DIRTY on the one hunk they all rewrote. There, a fragment the diff adds or edits satisfies
  a `CHANGELOG.md` companion (public-api-change, new-kernel-capability). A version bump still needs `CHANGELOG.md` itself,
  because the release writes it.
- **Inert here:** this repository has no `changelog.d/`, so every rule reads as before. Shared tooling lands here first,
  then the identical file goes to experts4bit-qlora. Moving this repository's own `## Unreleased` to fragments is a
  separate change. No package code changes.

### A2000-timing audit, the owner's decisions applied: the dgrad row relabelled, the split-K row retired, its timing tests out, four lane errata (no output change)

- **Why.** The maintainer's decisions 1, 2, 3 and 5 on #475, for the items that need no rented compute. The RTX A2000 is a
  correctness-only testbed, so an A2000 timing may not be a headline, a CI gate or a band basis.
- **`gnf4.kernel.dgrad` is no longer a speed row.** Its id stays, and its value is now the correctness result the claim
  already stated: one launch, gradient ~2.9e-3 (relative) from the exact per-expert loop, inside the bf16 budget. The README
  and STATUS tables quote that, and the 0.7.0 entry keeps the A2000 step time as the record.
- **New row `gnf4.kernel.dgrad-step.a6000.2026-08-06`, the rented speed headline.** On a rented RTX A6000 with Qwen3-30B-A3B
  at 48 layers and the published wheels, the fused training step runs 2.52x the reference loop with dgrad and 1.72x without.
  The receipt is in experts4bit-qlora (`bench/dgrad-gate/RESULTS-dgrad-gate.md`), cited as cross-repository evidence. The
  README and STATUS tables quote it.
- **`gnf4.serve.int4-b32-splitk-row-term.a2000.2026-09-10` is retired**, with the reason "an A2000 timing; the A2000 is a
  correctness-only testbed". STATUS, `docs/solutions/int4-decode-gemv.md` and `docs/capabilities.json` no longer cite it as
  current.
  - **The plan is unchanged.** `SPLITK_R_TERM_MAX_SMS` still keeps the R term on for parts with 64 SMs or fewer. A rented
    read on such a card decides whether the term stays; flipping the gate is reorder-class.
- **`kernel/test_int4_b32.py` stops asserting the plan against A2000 timing receipts.**
  - Three tests go, with `SK_R_BOUND`: the worst-cell bound, the summed win over the N-only rule, and the per-cell
    never-slower comparison. The last is the same kind of timing gate, so it went with the other two.
  - The structural tests stay: R < 16 returns the N-only plan on every SM count; sk never grows with R; the grid-full
    collapse to sk = 1; KU divides the k-blocks; the N-only plan above 64 SMs.
  - New: `test_plan_is_a_pure_function_of_n_k_r` pins the property `_plan`'s caveat states.
- **Errata, registrations as stamped** (the experts4bit-qlora#1128 pattern). Each RESULTS gains a dated erratum naming its
  A2000-seeded basis, and says that its verdict rests on the 5090 alone:
  - K14, Amendment 1's redesign;
  - K16, the pilot's go-to-rent call;
  - K26, its DECODE and `tree / pair` bands;
  - K27, its speed band and verdict lean.
- **`prereg_dequant_forward_floorfree.json` is anchored**, so it is not edited. A VOID A2000 smoke motivated where its F1
  band sits; the erratum sits beside it (`kernel/prereg_dequant_forward_floorfree.ERRATUM-2026-10-05.md`), and
  `kernel/ERRATA.md` points there.
- **Not in this change:** the rented reads (the ≤ 64-SM split-K step read), and re-sweeping the speed-only constants.

### Docs: A2000 timings out as speed evidence (testbed-policy audit; docs and comments only)

- **Why.** The RTX A2000 is a correctness-only testbed (experts4bit-qlora's testbed policy, standing since 2026-07-27,
  re-stated 2026-10-05): an A2000 timing may not seed a prediction, filter a candidate, or appear as speed evidence. An
  audit of both repositories found such timings in this package's comments and docs. The findings table, including what is
  left for the owner, is [`docs/audits/a2000-timing-2026-10-05.md`](docs/audits/a2000-timing-2026-10-05.md).
- **Comments** (no behaviour change, no constant moved). `_triton_shim.py`, `cold_deadline.py`, `fp8_paged_attn.py`,
  `int4_b32.py`, `mxfp4_grouped.py`, `nf4_grouped.py`, `nf4_qlora.py`, `nf4_route.py` and `bench/calibrate.py` no longer
  quote A2000 timings, bandwidths or ratios. The dgrad default now cites experts4bit-qlora's rented A6000 dgrad gate (2.52x
  vs 1.72x). `link_eff` cites the two rented 5090 hosts. `fp8_paged_attn`'s precision table keeps its error column only.
- **Comments now say where a shipped choice came from an A2000 timing**, and that it is unverified on a target card. That
  covers the int4-b32 split-K R term and `SPLITK_TARGET_BLOCKS_PER_SM` (still on for parts with 64 SMs or fewer), MXFP4's
  N-only plan, `_TILE_D_DEFAULT = 96`, and `_DGRAD_DEFAULT`. Outputs do not depend on any of them.
- **STATUS, register and docs.** The A2000 `link_eff` of 1.0 leaves `STATUS.md` and `cold-engine/ARCHITECTURE-NOTES.md`.
  Two rows' notes drop A2000 timings: K17's pre-launch pilot and P69's control.
- **Left for the owner** (listed in the audit file): `gnf4.kernel.dgrad` (403.7 -> 26.5 ms, an A2000 timing quoted in the
  README and STATUS tables), `gnf4.serve.int4-b32-splitk-row-term.a2000.2026-09-10` (value 1.011x, A2000), the
  `SK_R_BOUND` test, which pins the plan against A2000 timing receipts, and the PREREG/RESULTS records.

### `NF4_QLORA_COMPACT_DELTA=1`: the compact delta's backward frees each intermediate at its last use (opt-in; default unchanged)

- **Why.** experts4bit-qlora's TC1 amendment 36 measured the flag on an RTX 5090 (box `tc1-5090-80`, whole-layer gradient
  checkpointing). Both arms stepped faster, but the matched arm's peak (fp32 adapters) rose 27.49 → 27.72 GB, **+0.23 GB**; the
  shipped arm's (bf16 adapters) was unchanged. The registration had predicted a lower peak.
  - `_CompactPaddedDelta.backward` held every intermediate until it returned. The padded output grad `gd` `[G, W, N]` was still
    live while the block `x` and its grad `gx` (both `[G, W, K]`) were rebuilt and computed. The autograd path frees its `gd`
    before `gx` exists.
- **What.** The backward drops (`del`) each intermediate after its last use:
  - the gathered `B` after `gh`, and `gd` after `gBt`;
  - the gathered `A` after `gx`, and `x` and `gh` after `gAt`;
  - `gx` once `grad_a` is gathered (before its dtype cast), and `gAt` and `gBt` once the adapter grads are scattered.

  Every op, operand layout and dtype, and the order of the calls, are unchanged. The incoming grad stays held by autograd until
  the node returns, so it is not dropped.
- **Values.** Forward and every gradient stay `torch.equal` to the autograd path, in the existing grid and at every cell below.
- **Allocator peaks, read on an RTX A2000** (torch 2.8.0+cu128; the A2000 is a correctness testbed, and allocator bytes do not
  depend on contention). One `lora_delta_grouped` call per cell: 128 experts, top-8, r=16, gate_up K=2048 → N=1536 and down
  K=768 → N=2048, bf16 activations, `GNF4_HOST_REUSE` on.
  The router has the skew of `bench/host-reuse/` (logits `randn + linspace(1.5, -1.5)` over the experts). Peaks are
  `max_memory_allocated` above what was allocated before the forward, in MiB, and were identical in two runs.

  | projection, tokens, adapters | G × widest | backward peak: autograd / compact before / compact after | forward + backward peak |
  |---|---|---|---|
  | gate_up, 380, fp32 | 106 × 112 | 264.2 / 360.6 / **227.9** | 264.2 / 360.6 / **227.9** |
  | down, 380, fp32 | 106 × 112 | 193.1 / 250.4 / **136.2** | 193.1 / 250.4 / **170.2** |
  | gate_up, 380, bf16 | 106 × 112 | 120.2 / 186.2 / **114.0** | 120.2 / 186.2 / **114.0** |
  | down, 380, bf16 | 106 × 112 | 92.1 / 127.4 / **68.1** | 92.1 / 127.4 / **85.1** |
  | gate_up, 1100, fp32 | 114 × 312 | 717.4 / 973.1 / **636.6** | 717.4 / 973.1 / **636.6** |
  | down, 1100, fp32 | 114 × 312 | 514.8 / 637.2 / **370.6** | 514.8 / 637.2 / **472.6** |
  | gate_up, 1100, bf16 | 114 × 312 | 324.3 / 483.3 / **318.3** | 324.3 / 483.3 / **318.3** |
  | down, 1100, bf16 | 114 × 312 | 244.5 / 323.2 / **185.3** | 244.5 / 323.2 / **236.3** |

  - **Before**, the compact backward peaked 24–55 % above the autograd path's, with every intermediate live at once at the return.
    **After**, it is 2–30 % below in every cell.
  - **Where the peak now sits.** For gate_up it is `x` and `gx` together, the same two blocks the autograd path holds in that
    bmm's backward (read with `torch.cuda.memory._record_memory_history`). For down it is `gd` with the gathered adapters, and the
    forward's peak is the higher one.
  - **A harsher router.** With one expert taking every token (G = 128, widest = tokens), compact after is also at or below the
    autograd path in all eight cells. The closest is gate_up, bf16, 1,100 tokens: 1,152.1 / 1,623.2 / 1,148.4 MiB.
  - **Time is not read here.** The A2000 is a correctness testbed only, so this entry carries no timing. The RTX 5090 reads
    are experts4bit-qlora's TC1 amendments 36 and 37: the full Qwen3-30B-A3B training step with the flag on runs 0.969 / 0.967
    of the flag-off step on the matched arm and 0.970 / 0.948 on the shipped arm, before and after this patch.
- **The training peak, measured since:** experts4bit-qlora's TC1 amendment 37 (`tc1-5090-83`, a second host) read the matched
  arm's peak with the flag on at 27.189 GB against 27.477 GB off, **−0.288 GB**, where amendment 36 had read +0.229 GB without
  this patch. The flag stays opt-in; the default decision is proposed as TC1 amendment 38
  (pjordanandrsn/experts4bit-qlora#1125).
- **Not in this change.** Computing `gAt` before `gx` would free `x` before `gx` exists. In the same cells, gate_up's backward peak
  would fall a further 30–33 % below this patch (227.9 → 158.9 MiB at 380 tokens, fp32), with values bit-identical. The forward
  peak then becomes the binding one (204.0 MiB in that cell). It reorders two calls, so it is left to a separate change.
- **Tests** (`kernel/test_compact_delta.py`). `test_compact_backward_peak_at_most_autograd` is CUDA-only. It runs one forward +
  backward at the hot-expert case, with gate_up-like and down-like widths, bf16 and fp32 adapters, and `GNF4_HOST_REUSE` off and on.
  It asserts `torch.equal` on the output and all three gradients, and that the compact forward, backward and combined peaks are at
  most the autograd path's.
  - Against the unpatched backward it fails 7 of 8 cases under torch 2.8 and all 8 under torch 2.11.
  - On the A2000, with the patch: `test_compact_delta.py` gives 71 passed and 20 skipped (host reuse on CPU), and
    `test_lora_delta_lean.py` 104 passed. With `test_host_reuse.py`, `test_nf4_qlora_grad.py` and `test_eids_forms.py` added, the
    run gives 220 passed and 21 skipped, both with `NF4_QLORA_COMPACT_DELTA` unset and with it set to 1.

## 0.41.0 — 2026-10-05 — GNF4_TRITON_PREBIND on by default (experts4bit-qlora TC1 amendments 26/30: Qwen3-30B-A3B training step 0.973 matched / 0.980 shipped on an RTX 5090, bit-identical); prebound launches cover triton 3.7

**0.41.0.** One default changes, by a rule registered and read in experts4bit-qlora (TC1 amendments 26 and 30):
`GNF4_TRITON_PREBIND` is on.

- **Prebound launches are the default.** The training GEMMs (the fused forward's M-tile, the dgrad, and the route's
  dequant) launch without Triton's per-call argument binding. They run the same compiled kernels, so outputs are
  bit-identical.
  - On an RTX 5090, with e4b's own `E4B_TRITON_PREBIND` on alongside, Qwen3-30B-A3B's training step was **0.973×** on
    the matched arm and **0.980×** [0.957, 1.003] on the shipped arm, with held-out loss unchanged.
  - P53, P54 and P55 HELD (`e4b.train.prebind.qwen3.5090.2026-10-05`). The gain is small, and the shipped interval
    reaches 1.0.
  - `GNF4_TRITON_PREBIND=0` restores Triton's own launch.
- **Triton 3.7 is covered** (#471), alongside 3.4 and 3.6. Any other Triton release keeps Triton's own launch, as do
  launch hooks, callable grids and changed globals.
- `docs/system-manifest.json` is unchanged.

### The training GEMMs' prebound launches (`GNF4_TRITON_PREBIND`) cover triton 3.7

- **Why.** torch 2.12 and Unsloth's environment ship triton 3.7.1, where `prebind` returned the kernel itself: under the default flag
  the value memos engaged there, but the fused forward, the dgrad and the route's dequant kept Triton's own launch.
- **What.** `PREBIND_TRITON` gains `(3, 7)`, with two branches that only 3.7 takes. Nothing changes under 3.4 or 3.6, and no default
  changes.
  - A registered compiler-stages hook (`knobs.runtime.add_stages_inspection_hook`) takes Triton's path: 3.7 adds its pipeline hash to
    the kernel key.
  - A `FutureKernel` is never kept. Under `AsyncCompileMode`, the 3.7 launch that compiles a key returns that proxy rather than the
    `CompiledKernel` (3.6 resolves it first); a later launch keeps the `CompiledKernel` Triton's cache then holds.
- **Read against triton 3.7.1's source.** The launch is the call 3.6 makes.
  - `JITFunction.run` passes `CompiledKernel.run` the same positional list: grid, stream, function, packed metadata, launch metadata,
    the enter and exit hooks, then every parameter in signature order.
  - Unchanged from 3.6.0: the binder, `compute_cache_key`, `CompiledKernel`, and the native specializer (`python/src/specialize.cc`,
    byte-identical). A tensor is still keyed on its dtype and 16-byte alignment, an integer on `== 1`, `% 16` and its width.
  - Unchanged knobs: `runtime.debug` (read once, at import), the launch hook chains' `.calls`, `compilation.instrumentation_mode`.
  - The NVIDIA launcher is now one C entry point instead of a module generated per signature. It takes the same arguments, skips
    constexprs by annotation and calls no hook passed as `None`.
- **Measured** on the RTX A2000 box's host (Xeon W-1250, 12 threads, load average 13–31, the bench at nice 10), torch 2.12.1 /
  triton 3.7.1. Host µs per call, each timed after a synchronize; median of 300 (whole calls) or 1,500 (`dequant_groups`)
  interleaved pairs; three runs. Qwen3-30B-A3B's experts, as in 0.40.0's entry. Flag off → on is the whole flag. Launchers only
  keeps the value memos on in both arms and differs only in the launch: what this adds under triton 3.7.

  | call | flag off → on | launchers only: Triton's → prebound |
  |---|---|---|
  | `FusedGroupedNf4.apply`, fused route, gate_up / down | 439–483 → 334–377 / 489–526 → 372–399 | 380–446 → 363–411 / 376–473 → 350–438 |
  | `FusedGroupedNf4.backward`, dgrad kernel, gate_up / down | 320–384 → 255–295 / 327–396 → 254–300 | 291–348 → 261–313 / 293–352 → 254–323 |
  | `dequant_groups` (launch and allocation, 16 groups), gate_up / down | 68–76 → 57–61 / 63–79 → 51–63 | 64–95 → 53–78 / 56–81 → 47–68 |

  Launchers only, a pair saves 16.5–52.1 µs on the forward, 20.3–39.5 on the dgrad and 9.4–17.6 on `dequant_groups`. Triton
  3.7.1's own launch is cheaper than 3.4's or 3.6's, so the saving is smaller than 0.40.0's (those runs were on another day, at
  another load).
- **Tests** under triton 3.7.1 on that A2000. `kernel/test_triton_prebind.py`: 16 passed. Two new tests cover the 3.7 branches, and
  each fails with its branch removed. The suites over these modules pass the same flag off and on: 489 passed, 25 skipped; 28
  passed in `test_shape_feasibility.py`.

### Default: the training GEMMs' prebound launches (`GNF4_TRITON_PREBIND`) are on; `=0` turns them off

- **Why.** experts4bit-qlora's TC1 amendments 26 and 30 read the prebound launches, together with e4b's own (`E4B_TRITON_PREBIND`),
  against the flags off on one RTX 5090 each, triton 3.4.
  - The training step reads 0.973× on the matched arm (fp32 adapters, `tc1-5090-69`).
  - It reads 0.980× on the shipped arm (bf16 adapters, 60-step runs, `tc1-5090-73`).
  - Held-out moves by 0.0012 or less.

  The registered decision rule (P53, P54, P55 held) makes both defaults on.
- **What.** `prebind_requested()` now reads `GNF4_TRITON_PREBIND` as on unless it is `0`. Values are unchanged: the prebound launch runs
  the same compiled kernel Triton's own lookup returns. A Triton release other than 3.4 or 3.6, a launch hook, a pre-run hook or a
  callable grid still takes Triton's own path.

## 0.40.0 — 2026-10-05 — pinned-slot fence for queued device copies (#60); opt-in GNF4_TRITON_PREBIND for the training GEMMs (bit-identical)

**0.40.0.** No default changes. One correctness fix and one opt-in.

- **Fix: pinned slots are fenced against queued device copies** (`nvme_residency`, #60).
  - A non-blocking copy out of a pinned `ColdTier` slot is queued when `segment_into` returns. A later fill into that
    slot could overwrite bytes the copy had yet to read, delivering another row's bytes under the right row IDs.
  - `segment_into` now records a CUDA event after its non-blocking copies, and a fill waits on its slot's fence.
    `stats()` gains `fence_waits` and `fence_wait_ns`.
  - Shown on an RTX A2000 with a mutation arm: with the stream held, the unfenced refill landed first.
- **Opt-in: `GNF4_TRITON_PREBIND=1`.** The training GEMMs (the fused forward's M-tile, the dgrad, and the route's dequant)
  launch without Triton's per-call argument binding, and their per-call host work is reused by value. Outputs are
  bit-identical.
  - Measured on the A2000 box's host: `FusedGroupedNf4` forward 633–654 → 433–452 µs per call, and dgrad 448 → 320 µs.
  - Not measured on a training step. experts4bit-qlora's TC1 amendment 26 is registered to read it, and the default
    stays off until a registered A/B licenses it.
- `docs/system-manifest.json` is unchanged.

### Opt-in: the training GEMMs launch without Triton's per-call argument binding, and their per-call host work is reused by value (`GNF4_TRITON_PREBIND=1`)

- **Why.** experts4bit-qlora's training step on an H100 is host-bound (device busy 0.46 in its profile). On the host, a
  `FusedGroupedNf4` call pays Triton's launcher, which binds and specializes every argument and formats a string key. It also pays
  per-call work that repeats for one grouping: an int-converted tuple key over 128 expert ids, the M-tile cost rule, and the route's
  capability query and plan (with a cumsum launch).
- **What.** Off by default; the flag is read when the modules are imported.
  - `_triton_shim.prebind(kernel)` lets the first launch of each specialization go through Triton and keeps the compiled kernel it
    returns. Its key is what Triton specializes on: each tensor's dtype and 16-byte alignment, each integer's value, every other
    argument's type and value, the launch options, the device and the debug knobs. Later launches with that key call the kernel's own
    launcher. `_gemm_nf4_grouped` (the training forward's M-tile path), `_dgrad_nf4_grouped` and `nf4_route._dequant_groups_kernel`
    launch through it. Off, `prebind` returns the kernel itself.
  - `nf4_grouped._ValueMemo` keeps recent results keyed on host int lists compared by value (one C-level list `==`). Behind it,
    `to_device_i32`'s upload memo is looked up by value, `_prefill_block_m_cost` runs once per grouping, and the grouped_mm route's
    `_plan` (expert ids and offsets) is shared by a layer's gate_up and down, forward and dgrad.
  - The grouped_mm route reads the device capability once per indexed device.
- **Unchanged values.** Same compiled binaries, arguments and stream; outputs are bit-identical. Triton's own launch serves a Triton
  release other than 3.4 and 3.6, a registered launch or pre-run hook, a callable grid, a changed global the kernel reads, and an
  argument of another type. Under triton 3.4, `TRITON_DEBUG` is read once per kernel rather than at every launch (3.6 itself reads
  it once). The value memo stores only all-int snapshots, so a hit is what the full path would build. It is never used under stream
  capture, and `GNF4_HOST_REUSE=0` turns it off with the existing memo.
- **Measured** on the RTX A2000 box's host: a Xeon W-1250 at load average 18–44 on its 12 threads, the bench at nice 10. Host µs per
  call, each timed after a synchronize; median of 300 (whole calls) or 1,500 (pieces) interleaved off/on pairs; two runs per torch.
  Qwen3-30B-A3B's experts: E=128, top-8 over 4,096 tokens (sequence 2048 × micro-batch 2), so 128 groups and 32,768 rows; gate_up
  N=1536 K=2048, down N=2048 K=768.

  | call | torch 2.8.0 / triton 3.4.0: off → on | torch 2.11.0 / triton 3.6.0: off → on |
  |---|---|---|
  | `FusedGroupedNf4.apply`, fused route, gate_up / down | 633–654 → 433–452 / 582–617 → 408–423 | 621–640 → 460–482 / 602–610 → 437–461 |
  | `FusedGroupedNf4.backward`, dgrad kernel, gate_up / down | 448–450 → 318–322 / 408–437 → 293–310 | 433–470 → 327–356 / 426–430 → 330–334 |
  | grouped_mm route: `_plan`, gate_up / down | 105–112 → 12–13 / 87–90 → 10–11 | 97–112 → 10–13 / 99–104 → 11–12 |
  | grouped_mm route: `_refuse_unless_supported` | 10–13 → 3.5–4.6 | 6–12 → 2.4–4.4 |
  | `dequant_groups` (launch and allocation, 16 groups), gate_up / down | 131–135 → 78–83 / 85–118 → 52–71 | 140–153 → 110–124 / 95–100 → 79 |

  The route's whole call is not timed: torch 2.8 has no `_grouped_mm` kernel for sm_86, and torch 2.11's synchronizes there.
- **Not measured.** No training step, and no H100 or RTX 5090 host. The default stays off until a registered A/B reads it.
- **Tests.** `kernel/test_triton_prebind.py` (wired into CI's GPU-labelled step). Against the flag off, the fused forward, the dgrad
  and the route's dequant match under `torch.equal`: odd N, K at and off 128, few and many groups, misaligned activations. Every
  prebound launch is the very compiled kernel Triton's lookup returns. A launch hook, a callable grid and an unsupported Triton
  release take Triton's path. On CPU, the value memo answers only what the full path would build, the M-tile memo is
  value-identical, and the capability is read once per indexed device. On an RTX A2000 under torch 2.8.0 and 2.11.0, flag off and
  on: 14 passed in it, and the suites over these modules pass the same either way (428 passed, 21 skipped; 28 passed in
  interpreter mode). The shape-feasibility test now also guards the name the forward launches through.

### `nvme_residency`: pinned slots are fenced against queued device copies (#60)

- **The race.** A non-blocking copy out of a pinned slot is queued, not done, when `segment_into` returns. A later fill
  into that slot could start its disk read before the copy ran: another layer's demand `ensure`, or a speculative
  prefetch. The copy then delivered the new row's bytes under the old row's IDs, finite and plausible, and no row-ID
  guard can see it. The routed training stage was ordered implicitly by its routing sync. The bulk fallback, and any
  staging made sync-free, were not.
- **The fix.**
  - `segment_into` records a CUDA event after its non-blocking copies into a CUDA destination, and fences the slots
    they read (`ColdTier.fence`).
  - A fill waits on its slot's fence before the read starts, each event once. `fence_waits` and `fence_wait_ns` in
    `stats()` count it.
  - An already-complete event costs a no-op `synchronize()`.
- **Shown on an RTX A2000.** A sleep kernel held the stream so the copy was still queued, then the same slots were
  refilled with another layer's rows. With the fence, the copy read the right layer; with fills not waiting (the
  mutation arm), it read the refill's bytes. CPU tests pin the ordering and include a mutation arm of their own.
- **Not in this change.** Whole-layer training prefetch, which #60 first proposed, was measured on 2026-08-13 and
  refuted (experts4bit-qlora `bench/host-ram-ceiling/RESULTS-prefetch.md`: 14.4 % slower at 1.9x the bytes). The
  fence was the hazard #60's thread found, and it applies to any non-blocking reader of pinned slots.

## 0.39.0 — 2026-10-04 — `GNF4_TRAIN_GEMM=auto` takes the dense route off sm_90 for training calls with at most 16 present experts (experts4bit-qlora TC1 amendment 22: Mixtral-8x7B's step 0.651x on an RTX 5090; Qwen3-like layers stay fused); `nf4_route.route_for`; engagement accounting for the training path

**0.39.0.** One default changes, by a rule registered and read in experts4bit-qlora: `GNF4_TRAIN_GEMM=auto` now takes
the dense route on cards other than sm_90 for training calls with **at most 16 present experts**. No serving kernel and
no forward output changes.

- **Why.** TC1 amendment 22 read the route on the full QLoRA training step, one RTX 5090 per family.
  - **Mixtral-8x7B** (2 of 8 experts per token): dense/fused **0.651** [0.648, 0.654], 5.52 → 3.59 s/step.
  - **Qwen3-30B-A3B** (up to 128 present experts per call): **2.947**, far slower. Its layers keep the fused kernels.
  - Held-out moved −0.0021 and −0.0001 nats.
- **What changes for you.** Few-large-expert models (Mixtral-like) train with each active expert dequantized and
  multiplied densely, on cards other than H100-class. Their values move within bf16 noise. `GNF4_TRAIN_GEMM=fused`
  restores the fused kernels. sm_90 keeps the grouped_mm route.
- **Also in this release:**
  - `nf4_route.route_for`: the training-route decision as a pure function of a device's facts, usable without a GPU.
  - Engagement accounting for the training path: `DGRAD_STATS` says which dgrad served each call and why the loop did;
    the pinned ring reports its overflow; the padded LoRA block's real bytes are recorded.
  - A docs fix: #71 is no longer described as open.
- `docs/system-manifest.json` is unchanged.

### `nf4_route.route_for`: the training-route decision without a device

- **Why.** `train_gemm_route(dev)` decided the route by asking a live CUDA device for its compute capability. A caller that
  wants the answer before it initialises CUDA, for a device it is not running on, or in a test without a GPU had to restate
  the rule, and the fused kernels' sm_80 floor was written only in the README.
- **What.**
  - `route_for(capability, *, has_grouped_mm, requested="auto", n_groups=None) -> (route, reason)`, a pure function of the
    device's facts.
    `route` is `"fused"`, `"grouped_mm"`, `"dense"`, or `None` when nothing in this module can train there, and `reason` says
    why. `n_groups` (a call's present groups, when known) reproduces #463's rule: `auto` takes `dense` off sm_90 for 1 to
    `DENSE_AUTO_MAX_GROUPS` of them.
  - `MIN_CAPABILITY = (8, 0)` and `GROUPED_MM_CAPABILITY = (9, 0)` as data.
  - `train_gemm_route` and the explicit-`grouped_mm` refusal now call it.
- **Unchanged.** Every live resolution is the same as before. Below sm_80, `auto` still answers `"fused"` and the launch is
  what fails. The refusal for an explicit `grouped_mm` keeps its wording; below sm_80 it now names the floor.
- **Tests.** `kernel/test_nf4_route_decision.py` runs on CPU. On a CUDA box it also checks agreement with the live
  resolution, per group count too: 17 passed on an RTX A2000.

### Docs: the host/NVMe streaming solution page no longer describes #71 as open (docs only)

- `docs/solutions/stream-moe-experts-from-host-or-nvme.md` named `PINNED_ROW_FACTOR` as a pinned row's cost and listed #71
  as open with cgroup v2 unmeasured. Both have been wrong since 0.38.0. The page now names `pinned_request_cost` /
  `capacity_for_bytes` and K29's register row.

### `GNF4_TRAIN_GEMM=auto` takes the dense route off sm_90 for calls with at most 16 present experts

- **Why.** experts4bit-qlora's TC1 amendment 22 read the dense route (#459) against the fused kernels on the full training step, one RTX
  5090 per family:
  - **Mixtral-8x7B** (2 of 8 experts per token): dense/fused **0.651** [0.648, 0.654], 5.52 → 3.59 s/step.
  - **Qwen3-30B-A3B** (up to 128 present experts per call): **2.947** [2.915, 2.979], far slower. The per-expert loop adds a launch per
    expert per projection to a step that is launch-bound.
  - Held-out moved by −0.0021 (Mixtral) and −0.0001 (Qwen3) nats.
- **What.** Its registered rule took the dense route under `auto` on non-sm_90 cards for calls with at most 16 present groups.
  - `train_gemm_route(dev, n_groups)` now takes the call's group count, and `FusedGroupedNf4` passes `len(sizes)`.
  - The threshold is `nf4_route.DENSE_AUTO_MAX_GROUPS`.
  - sm_90 keeps the grouped_mm route, CPU stays fused, and an explicit `GNF4_TRAIN_GEMM` value is used as given.
- **Values change** for training calls with 16 or fewer present groups on cards other than sm_90 (Mixtral-like layers), within bf16
  noise. `GNF4_TRAIN_GEMM=fused` restores the fused kernels.
- **Tested.** `test_route_env` covers the per-call choice; a new test drives `FusedGroupedNf4` with few groups (dense) and with many
  (fused). The two fused-dgrad tests pin `fused`. RTX A2000: 47 passed, 1 skipped.

### Engagement accounting for the training path: which dgrad served each call, ring overflow, the padded block's real bytes

- **`nf4_qlora.DGRAD_STATS`** counts which backward served each frozen-GEMM dgrad: the kernel, the grouped_mm route, the
  `dense` route (#459), or the per-expert decode loop. The loop is counted with its reason: an ineligible grad or shape (the `dgrad_eligible` reason),
  offload-staged storage, or `dgrad_kernel=False`. The loop used to be taken silently, so a run that asked for the kernel could
  not tell it had not had it. experts4bit-qlora's training census reads it (moe-generalize).
- **The pinned staging ring counts its overflow** (`_PinnedRing.overflow`): a call larger than `GNF4_PINNED_RING_SLOT_INTS`
  ints takes the pageable, synchronizing copy, and now says so.
- **`LORA_PAD_WASTE["last_bytes_alloc"]`** records the padded LoRA block at its real allocation itemsize. The block is
  allocated in the adapter dtype, so on fp32 adapters it takes twice the `last_bytes` that the `auto` rule compares against
  its 2 GiB limit. Recorded only: the rule is unchanged until a full-step reading says which accounting it should use.

## 0.38.0 — 2026-10-04 — pinned-tier sizing models PyTorch's power-of-two pinned allocator (`capacity_for_bytes`; #71): exact and never over budget, where the flat 1.9 wasted up to half a budget and could overshoot. Measured on cgroup v1 and v2 (lane K29)

**0.38.0.** One helper's answer changes; no kernel output changes. `capacity_for_bytes(..., pinned=True)`, the function the NVMe and host-RAM tiers tell you to size `hot_rows` with, now models what pinned memory actually costs.
- **What was wrong.** `PINNED_ROW_FACTOR = 1.9` was read as a per-byte premium on pinned memory. It is PyTorch's caching host allocator rounding every pinned request **up to a power of two**, and `alloc_landing` asks for `rows × stride + 4096`. The flat 1.9 wasted up to half a budget, and just above a power of two it could still over-allocate: 2100 MB costs 4096 MB, 1.96×.
- **What it does now.** `pinned_request_cost(n)` is the next power of two of `n + 4096`. `capacity_for_bytes` returns the largest `hot_rows` whose rounded request fits: exact, and never over the budget. At most budgets that is more rows than before.
  - `factor=PINNED_ROW_FACTOR` reproduces the old answer.
  - `pinned=False` is unchanged.
- **Measured in both cgroup regimes.** Every pinned request is charged 0.4–1.0 % over its power of two:
  - **v1** (RTX A2000, `kernel/receipts-71/`): 1.0043–1.005;
  - **v2** (rented RTX 5090, lane K29, `gnf4.kernel.k29-pinned-charge-cgroup-v2.5090.2026-10-04`): 1.0048–1.0103.

  K29 was registered as this release's gate, and it read CONFIRMED.
- **Also in this release (opt-in): `GNF4_TRAIN_GEMM=dense`** (#459). This training route works on any CUDA card. Each present expert is dequantized alone and multiplied with `torch.mm`, keeping the grouped kernels' contracts.
  - In an RTX A2000 replay of Mixtral-8x7B's expert shapes it ran forward 3.4× and dgrad 7.0–7.7× faster than the fused kernels.
  - The default (`auto`) is unchanged. A full-step A/B on an RTX 5090 decides whether `auto` takes it anywhere.
- `docs/system-manifest.json` is unchanged. Its `consumer_ci_pin` prose still trails the consumer's pin.

### K29 read: CONFIRMED. A pinned request costs its power of two on cgroup v2 as well (#71 closes)

- **Run.** `k29-5090-2`, $0.032. A rented RTX 5090 container under cgroup v2 (kernel 6.8.0-138, driver 590.48.01,
  torch 2.8.0+cu128).
- **Result.** 18 pinned rows (9 sizes from 340 MB to 4 GiB, ×2) read charged / pow2ceil(N) = **1.0048–1.0103**
  (median 1.0054). The pageable control slope is 1.0021. CONFIRMED by the registered rule ([0.97, 1.06]).
- **Predictions.** Q1, Q2 and Q4 held. Q3 (every r in [1.00, 1.01]) missed narrowly: one row read 1.0103.
- **Consequence, as registered.** This release ships the power-of-two pinned-tier model below, and #71 closes.
- **Records.** Register row `gnf4.kernel.k29-pinned-charge-cgroup-v2.5090.2026-10-04`; `kernel/RESULTS-k29-…`;
  `kernel/receipts-k29/5090/`.
- **Earlier attempts.** `k29-5090-1` ($0.06) lost its finished data to a single rsync (fixed in experts4bit-qlora#1047).

### `GNF4_TRAIN_GEMM=dense`: a per-expert dequant + `torch.mm` training route on any CUDA card (opt-in)

- **Why.** experts4bit-qlora's TC2 amendment 7 box D (Mixtral-8x7B, an RTX 5090) read e4b's reference loop, which dequantizes each expert
  and runs a dense GEMM, at 4.69 s/step against the fused kernels' 5.52. An RTX A2000 replay of Mixtral's expert shapes (1,024 rows
  per expert) shows the cause:

  | projection | forward, fused → dense | dgrad, fused → dense |
  |---|---|---|
  | gate_up | 127.5 → 37.9 ms | 283.7 → 36.7 ms |
  | down | 64.3 → 18.5 ms | 139.2 → 19.8 ms |

  At Qwen3-30B-A3B's shapes the dense loop is 1.7× forward and 4.6× dgrad at 256 rows per expert, and the fused forward is ahead at
  Qwen3's down projection with 64 rows.
- **What.** `nf4_route.dense_forward` / `dense_dgrad` keep `gemm_4bit_grouped` / `dgrad_4bit_grouped`'s contracts. Each present expert
  is dequantized alone (`dequant_groups`, bit-equal to `dequant_ref` in bf16) and multiplied with `torch.mm`, so one expert's bf16
  weight is the only transient (Mixtral's gate_up: 235 MB). It is selected only by `GNF4_TRAIN_GEMM=dense`; `auto` is unchanged.
  `ROUTE_STATS` gains `dense_fwd` / `dense_dgrad`.
- **Values.** Not bit-identical to the fused kernels (cuBLAS's accumulation order), within bf16 noise: the test bound is 5e-3 relative.
- **Tested.** `kernel/test_nf4_route.py` (dense against fused through `FusedGroupedNf4`, including an empty group, device-side sizes
  and ids, and the env value). RTX A2000: 46 passed, 1 skipped with the qlora-grad and eids-forms tests.
- **Next.** A full-step A/B on Mixtral and Qwen3-30B-A3B on an RTX 5090 decides whether `auto` takes it anywhere.

### K29 registered: what a pinned host byte costs a cgroup v2 container -- the release gate for the power-of-two pinned-tier model (prereg only; #71)

- **Why.** The pinned-tier model (`capacity_for_bytes`, this release's #71 entry below) was measured on cgroup v1. It
  hands back more rows than 1.9, so it ships only after one cgroup **v2** reading, the regime rented boxes run.
- **Method.** One rented RTX 5090. The probe from `kernel/receipts-71/` reads the container cgroup's own
  `memory.current` around fresh-process pinned and pageable allocations at ten sizes. The runner is
  experts4bit-qlora `bench/k29/` (rehearsed on v1; STOP-1 fired as designed).
- **Rule.** `r = charged / pow2ceil(N)`. VOID, then CONFIRMED (every r in [0.97, 1.06]: the model ships, #71 closes),
  then PREMIUM (median r > 1.06: the default is withdrawn before release), then MIXED. Lane ceiling $3.00.

### Pinned-tier sizing models the allocator's power-of-two rounding (`capacity_for_bytes`; #71)

- **Why.** `PINNED_ROW_FACTOR = 1.9` was read as a per-byte premium on pinned memory. It is not one. PyTorch's caching
  host allocator rounds each pinned request up to a power of two, and `alloc_landing` asks for `n + 4096`.
  - Read as the container cgroup's own charge on the stack the constant names (cgroup v1, driver 575.64.05, torch
    2.8.0+cu128, RTX A2000), pinned 340 / 700 / 1359 / 2100 / 3000 MB cost 514.5 / 1028.7 / 2057.1 / 4113.8 /
    4113.8 MB.
  - Power-of-two pinned requests and every pageable size cost ~1.00 per byte (1.0043 and 1.002), agreeing with #71's
    cap ladder (1.004).
  - So the flat 1.9 wasted up to half a budget and, just above a power of two (2100 MB: 1.96×), over-promised.
- **What.**
  - `pinned_request_cost(n)` (the next power of two of `n + PINNED_LANDING_PAD`).
  - `capacity_for_bytes(..., pinned=True)` returns the largest `hot_rows` whose rounded request fits the budget: exact
    and never over it.
  - `factor=` still gives the old flat formula (`factor=PINNED_ROW_FACTOR` reproduces it).
  - `pinned=False` is unchanged.
- **Tests.**
  - The receipts' charges.
  - Never-overshoot and maximality across budgets and strides (the old factor's overshoot is pinned too).
  - A charge test that runs a real pinned `alloc_landing` in a fresh process wherever CUDA and a cgroup charge are
    readable. On the A2000, all 30 tests in `test_nvme_residency.py` passed.
- **Released after K29 CONFIRMED** the model on cgroup v2 (the entry above). #71 is closed.

## 0.37.0 — 2026-10-04 — two defaults: programmatic dependent launch for decode launches of at most 8 rows (`GNF4_PDL`, value-identical; experts4bit-qlora's int4 serving decode 1.0404× at one request and 1.0000× at 16 on an RTX 5090) and the grouped_mm training route on compute capability 9.0 (`GNF4_TRAIN_GEMM=auto`; Unsloth/e4b 1.030 on an H100 NVL, a labelled row)

**0.37.0.** Two defaults change. One never changes values; the other changes them on compute capability 9.0 only.
- **`GNF4_PDL` is on, capped at 8 activation rows** (`GNF4_PDL=0` turns it off; `GNF4_PDL_MAX_ROWS=0` removes the cap).
  - On NVIDIA sm_90+ cards, the twelve decode-row kernels' launches of at most 8 rows become programmatic dependents of the kernel before them. Values never change.
  - experts4bit-qlora's lane P113 read it on SC1's int4 serving configuration (Qwen3-30B-A3B) on an RTX 5090, under decode-only timing. Tokens were identical, decode ran **1.0404×** as fast with one request and **1.0000×** with 16 (`e4b.serve.p113.gnf4-pdl-capped.qwen3-int4.5090.2026-10-04`). Uncapped, it cost 16 requests (0.9787×), which is why the cap is the default.
  - It is inert on CPU, under the interpreter, on ROCm and below sm_90.
- **`GNF4_TRAIN_GEMM=auto`** takes the grouped_mm training route on a compute capability 9.0 card whose torch has `_grouped_mm`, and the fused kernels everywhere else (`GNF4_TRAIN_GEMM=fused` restores the old numerics).
  - experts4bit-qlora's TC1c amendment 6 measured Unsloth/e4b at **1.030** [1.016, 1.045] on the full Qwen3-30B-A3B training step on an H100 NVL with the route on, and **1.325** with MoE activations also kept (`e4b.train.h2h.unsloth.qwen3.h100.2026-10-04.route-v2`, `….moe-keep-route-v2`). Both are LABELLED rows. The H100 position of record stays amendment 1's 0.817 (Unsloth faster) until a default-settings box re-reads it on this release.
  - Values change on sm_90 only: at most 0.0024 relative Frobenius per GEMM in the kernel replay.
- **Also new in this release:** the grouped_mm route itself (`GNF4_TRAIN_GEMM=grouped_mm`, sm_90) with its dequant kernel at bandwidth; the `GNF4_PDL` and `GNF4_PDL_MAX_ROWS` switches the new default is built from; and K28's reading of PDL in the served B=1 decode chain (0.323 µs saved per gnf4 kernel, bit-identically).
- `docs/system-manifest.json` is unchanged. Its `consumer_ci_pin` prose still trails the consumer's pin.

### `GNF4_PDL` is on by default, capped at 8 activation rows (`GNF4_PDL=0` turns it off; `GNF4_PDL_MAX_ROWS=0` removes the cap)

- **Why.** experts4bit-qlora's lane P113 (experts4bit-qlora#1030) registered this as its CAP_DEFAULT consequence and read
  it on an RTX 5090. On SC1's int4 serving configuration (Qwen3-30B-A3B), with decode-only timing, the capped switch
  (`GNF4_PDL=1 GNF4_PDL_MAX_ROWS=8`) decoded identical tokens **1.0404×** as fast with one request (the step 4.381 →
  4.211 ms) and **1.0000×** with 16. Uncapped it read 1.0401× and 0.9787×; the 16-row step went 8.947 → 9.127 ms.
  Register row `e4b.serve.p113.gnf4-pdl-capped.qwen3-int4.5090.2026-10-04` (experts4bit-qlora).
- **What changes.** `PDL_DEFAULT` is `True`, and `GNF4_PDL_MAX_ROWS` defaults to 8: unset or not a non-negative
  integer means 8, and `0` means no cap. Values do not change, because PDL never changes them. On NVIDIA sm_90+ cards,
  the twelve decode-row kernels' launches of at most 8 rows become programmatic dependents of the kernel before them.
- **Where it does nothing.** It is inert on CPU, under the interpreter, on ROCm and below sm_90, as before.
- **Scope.** The speed was read on SC1's int4 serving configuration on one RTX 5090. Elsewhere only exactness is
  established, by construction and by `kernel/test_pdl.py` on the card.
- `kernel/test_pdl.py` pins the new defaults.

### `GNF4_TRAIN_GEMM=auto`, the new default: the grouped_mm training route on compute capability 9.0, the fused kernels elsewhere

- **Why.** experts4bit-qlora's TC1c amendment 6 measured the route, with #452's dequant, on the full Qwen3-30B-A3B training step on
  an H100 NVL. Unsloth/e4b went from 0.817 with the fused kernels (amendment 1) to **1.030** [1.016, 1.045], so e4b is now faster per
  step. With MoE activations kept it went from 1.100 to **1.325** [1.296, 1.356]. The matched set stayed EQUIVALENT on both boxes.
- **The rule held.** Amendment 4 registered three conditions for this default, and all three hold: the numerics (P20), box R at or
  above 0.858, and e4b's held-out loss within 0.005 of amendment 1's (0.8481 against 0.8521 over two draws). That margin is thin:
  two of the four draw-against-draw pairings would miss it.
- **What.** `GNF4_TRAIN_GEMM` gains `auto` and defaults to it. `auto` takes the route on a CUDA device of compute capability 9.0 when
  torch has `_grouped_mm`, and the fused kernels everywhere else, including CPU; it is resolved once per device. `fused` and
  `grouped_mm` still force one, and `grouped_mm` still refuses off sm_90.
- **Values change on sm_90 only.** The route is not bit-identical to the fused kernels (at most 0.0024 relative Frobenius per GEMM in
  the kernel replay). Set `GNF4_TRAIN_GEMM=fused` for the old numerics. Other cards are unchanged.
- **Tested.** `kernel/test_nf4_route.py`'s env test now covers `auto`: the route on sm_90, the fused kernels elsewhere and on CPU.
  `test_fused_backward_matches_dequant_reference` pins `fused`, because it asserts the fused loop's exact backward. On an RTX A2000
  the three training-path files pass (36 passed, 1 skipped).

### `GNF4_PDL_MAX_ROWS=<n>`: keep programmatic dependent launch for small launches only (opt-in, with `GNF4_PDL=1`; default unchanged)

- **Why.** experts4bit-qlora's P112 closed VOID without a reading (#1026). Its first run's arms showed `GNF4_PDL=1`
  helping e4b's int4 serving step with one request (B=1 decode ×1.039 / ×1.037) and costing it with 16 (×0.985 /
  ×0.985), with identical tokens. At B=1 the switched launches carry 1 or 8 activation rows; at B=16 they carry 16 or
  more.
- **What it does.** With `GNF4_PDL=1` and `GNF4_PDL_MAX_ROWS=<n>`, a decode-row launch over at most `n` rows keeps PDL
  and a larger one launches without it. Every wrapper passes its activation rows: `R` for the quantise, GEMV, reduce,
  SwiGLU, rotary, router and norms, and the token count for the combine.
- **When it does nothing.** The cap is read with the switch, once (`pdl_refresh()` re-reads both). Unset, `0` or
  anything that is not a positive integer means no cap. The cap never turns PDL on.
- **Tested.** `kernel/test_pdl.py`, now 25 tests: the cap's parsing and gating on CPU, and an AST check that every
  launch passes its device and its rows. Values cannot change, because PDL never does.
- **No speed is claimed.** A new experts4bit-qlora lane reads PDL off, on everything, and capped, under decode-only
  timing.

### The grouped_mm route's dequant kernel runs at bandwidth (`GNF4_TRAIN_GEMM=grouped_mm`; values unchanged)

- **Why.** experts4bit-qlora's TC1c amendment 4 measured the route on the full Qwen3-30B-A3B training step on an H100 NVL, and it made
  the step **slower**: Unsloth/e4b fell from 0.817 to 0.664, and from 1.100 to 0.934 with MoE activations kept. The profiled arm put
  the route's `_dequant_groups_kernel` at 2,178 ms of device time per step (1.89 ms per call), against the fused kernels' 1,424 ms. The
  kernel gathered the NF4 LUT and the absmax per element.
- **What.** The kernel is rewritten:
  - byte tiles (BLOCK_N 16 × 256 bytes, 8 warps) are loaded coalesced;
  - both nibbles are decoded through a 16-entry register LUT (`tl.gather`) and interleaved with `tl.join`;
  - one absmax per quant block is applied by reshape-broadcast;
  - contiguous bf16 rows are stored.

  Same fp32 multiply and one bf16 rounding, so it stays bit-equal to `dequant_ref(...).to(bfloat16)`.
- **Measured on an RTX A2000** (Qwen3-30B-A3B stacks, 48 experts): gate_up 8.24 → 1.62–1.69 ms (224–233 GB/s), and down 2.64 →
  0.84–0.86 ms. That is 0.76–0.82× and 0.73–0.93× of bitsandbytes' `dequantize_4bit` on the same stacks. Outputs are bit-equal.
- **Next.** The route stays opt-in. Its full-step value on the H100 is re-measured with this kernel (experts4bit-qlora TC1c).
- **Tests.** `test_nf4_route.py` gains non-tile-multiple shapes: (17, 640) and (33, 64).

### K28 read (RTX 5090): LEVER — programmatic dependent launch saves 0.323 µs per gnf4 kernel in the served B=1 decode chain, bit-identically

Register: `gnf4.kernel.k28-pdl-decode-chain.5090.2026-10-04`; `kernel/RESULTS-k28-pdl-decode-chain.md`.
- **The reading** (`k28-5090-1`). 48 layers × 19 gnf4 kernels (912) replay in 2.363 ms with `GNF4_PDL=1` against
  2.658 ms without (×1.125). With the served step's attention and router stand-ins interleaved the
  saving is 0.217 µs per kernel. Every bitwise check held, and the probe's dependent was waiting
  19.4–19.7 µs before its 20 µs primary ended.
- **The predictions.** All seven held; Q4's 0.3–1.2 µs held at its low end.
- **What follows (registered).** `GNF4_PDL` stays off by default here. experts4bit-qlora registers a served lane (B=1 and
  B=16, tokens and tok/s), which also decides whether e4b's own decode kernels take the preamble.
- **Cost:** $0.0237.
### `GNF4_TRAIN_GEMM=grouped_mm`: dequantize the present experts and run the training GEMMs through `torch._grouped_mm` (opt-in, sm_90)

- **Why.** On an H100 NVL, experts4bit-qlora's fused training step is device-bound, at about 1.8× its comparator's device time per
  step. experts4bit-qlora's TC1c amendment 3 (`tc1c-h100-5`, H100 NVL, torch 2.8) replayed the 128 unique fused forward and dgrad
  calls of its Qwen3-30B-A3B training step, recorded through the real router:

  | | fused / dequant / grouped_mm (ms) | (dequant + grouped_mm) / fused | grouped_mm alone / fused |
  |---|---|---|---|
  | forward | 75.11 / 29.45 / 15.29 | **0.596** | 0.204 |
  | dgrad | 89.20 / 29.42 / 14.63 | **0.494** | 0.164 |

  Every call was within 0.0024 relative Frobenius error of the fused output. The registered rule (both ratios ≤ 0.80) is to take the
  route as an sm_90 opt-in.
- **What.** `kernel/nf4_route.py` adds two pieces:
  - one Triton kernel that decodes the present experts' NF4 stacks to a contiguous bf16 `[G, N, K]`, bit-equal to
    `dequant_ref(...).to(bfloat16)`;
  - `torch._grouped_mm` for the forward (`a_cat @ W_e^T`) and the dgrad (`grad_out @ W_e`) over the groups' offsets.

  `FusedGroupedNf4` picks the route at forward and remembers it, so a backward never mixes routes. `dgrad_kernel=False` and
  offload-staged storage keep their own paths. `ROUTE_STATS` counts calls.
- **Refusal.** Off compute capability 9.0 (torch 2.8's only `torch._grouped_mm` target) it refuses with the reason, and never falls
  back silently.
- **Numerics.** Not bit-identical to the fused kernels: bf16 weights, cuBLAS accumulation. It stays opt-in until a training A/B on the
  H100 decides (experts4bit-qlora TC1c amendment 4).
- **Tests** (`kernel/test_nf4_route.py`):
  - dequant bit-equality on four shapes;
  - route vs fused within 5e-3 on forward and dgrad through `FusedGroupedNf4`, with `torch._grouped_mm` stubbed by a per-group loop
    where the card has none;
  - refusal off sm_90;
  - environment parsing.

### K28 registered: does programmatic dependent launch shorten the served B=1 decode layer's gnf4 kernels in a CUDA graph, bit-identically? (bench and prereg)

`kernel/PREREG-k28-pdl-decode-chain.md`, `kernel/k28_bench.py`; tracking issue experts4bit-qlora#1015.
- **The bench.** It runs 48 layers of the served B=1 layer's 19 gnf4 kernels (912) at Qwen3-30B-A3B's shapes in one CUDA
  graph, `GNF4_PDL` off against on, on one RTX 5090. Alongside are an instrument repeat and a glued variant that adds
  the served step's attention and router stand-ins. The checks are bitwise outputs, launch accounting through a Triton
  launch hook, and an engagement probe on the global clock.
- **The rule.** VOID, FUNCTION_FAIL and NOISY come first. **LEVER** if the chain saves ≥ 0.25 µs per gnf4 kernel, which is
  0.23 ms of the served step's 4.08 ms span if it transferred whole; NO_LEVER otherwise. On LEVER, experts4bit-qlora
  registers a served lane; the default stays off here until it reads.
- **Rehearsed on the NAS A2000** (sm_86, not a reading). It read VOID by compute capability, as designed:
  - 912 gnf4 launches per capture, none with PDL;
  - every bitwise check held;
  - instrument 1.0008.

### `GNF4_PDL=1`: the decode-row kernels launch with programmatic dependent launch (opt-in; default unchanged)

- **Why.** experts4bit-qlora's SC1b census (#846) found e4b's B=1 decode step on an RTX 5090 does the same kernel work
  as llama.cpp's, 4.09 against 4.14 ms summed, but overlaps none of its 1,550 in-graph kernels. llama.cpp overlaps 95.5 %
  of consecutive pairs on one stream, which hides about 1.38 ms a step. Same-stream overlap is programmatic dependent
  launch (PDL). 913 of those 1,550 kernels are this module's decode-row kernels (SC1b's node census, `sc1d-5090-3`):
  the int4 trio 576, `_rope_norm_heads` 96, and 49 or 48 each of the norms, the router epilogue, SwiGLU and the combine.
- **What it does.** With `GNF4_PDL=1` on an sm_90+ NVIDIA card, twelve kernels launch as programmatic dependents of
  the kernel before them:
  - `_quant_x_rows`, `_quant_x_rows_gathered`, `_gemv_int4_b32`, `_reduce_partials`;
  - `_rmsnorm_rows`, `_rmsnorm_resid_rows`, `_scaled_resid_add_rows`, `_rope_norm_heads`, `_rope_heads`;
  - `_router_epilogue`, `_swiglu_rows`, `_combine_rows`.

  Each kernel's first statement waits for the previous kernel on the stream to complete, then releases the next one to
  launch. Nothing reads or writes memory before the wait, so PDL hides launch latency and cannot reorder anything.
  The two instructions (`griddepcontrol.wait`, `griddepcontrol.launch_dependents`) are inline PTX. Triton 3.4.0's own
  `tl.extra.cuda.gdc_wait` / `gdc_launch_dependents` wrappers still use the pre-3.4 `_builder` keyword and fail to
  compile.
- **What does not change.** Off (unset or `0`), every launch passes the keywords it passed before. The switch is inert
  even when set on CPU, under the interpreter, on ROCm, on cards below sm_90, and with a Triton that has no
  `launch_pdl`.
- **Read once.** The switch is read at the first launch that asks; `int4_b32.pdl_refresh()` re-reads it. Every launch
  asks, and a per-call environment read measured about 0.6 µs, which an eager decode step would pay about 900 times.
  The cached check costs about 0.06 µs.
- **Tested.** `kernel/test_pdl.py`:
  - on CPU: the parsing, the inert cases, and that every launch of the twelve kernels takes the switch and starts with
    the wait;
  - on an sm_90+ card: every wrapper, eager and captured in a CUDA graph, is `torch.equal` with the switch on and off,
    and a probe shows a dependent kernel starting inside its predecessor and leaving its wait only after it.

  No speed is claimed. Lane K28 (`kernel/PREREG-k28-pdl-decode-chain.md`) reads it on an RTX 5090, and the default
  stays off until then.

## 0.36.0 — 2026-10-04 — one MoE layer pass reuses its grouping instead of re-uploading and re-deriving it (`GNF4_HOST_REUSE`, on by default; value-identical): experts4bit-qlora's fused training step at 0.933 / 0.951 on an RTX 5090; the compact padded LoRA delta (opt-in)

**0.36.0.** One default changes, and no output changes: `GNF4_HOST_REUSE` is on (`GNF4_HOST_REUSE=0` restores the previous behaviour).
- **What it does.** One MoE layer pass stops re-uploading and re-deriving the same grouping:
  - repeat index uploads return the earlier device tensor;
  - the down LoRA delta reuses the gate_up delta's plan;
  - distinct-id adapter gathers take a scatter backward.
- **Measured.** experts4bit-qlora's TC1 amendment 20 measured its fused training step on an RTX 5090 with every other default in force. The step ran at **0.933** (shipped arm) and **0.951** (matched arm) of the flag off, with held-out loss unchanged (`e4b.train.host-reuse.qwen3.5090.2026-10-04`).
- **Also in this release (opt-in):** `NF4_QLORA_COMPACT_DELTA=1`. The padded LoRA delta saves its input instead of its padded block: 133 → 54 MB per layer at Qwen3-30B-A3B's shape with bf16 adapters, with values identical. That is what lets experts4bit-qlora keep MoE activations across a step (`E4B_MOE_KEEP_LAYERS`).
- `docs/system-manifest.json` is unchanged. Its `consumer_ci_pin` prose still trails the consumer's pin, and moves in a release that changes no other compatibility fact.

### `GNF4_HOST_REUSE` is on by default (`GNF4_HOST_REUSE=0` restores the previous behaviour)

- **Why.** experts4bit-qlora's TC1 amendment 20 registered a 5090 A/B of the flag (#444) with a decision rule: if both arms stepped at
  or below 0.99 of the flag off, it would become the default. The box (`tc1-5090-51`, AMD EPYC 7C13, RTX 5090, $0.36) ran e4b
  against itself, with every other current default in force and two draws a side in ABBA order:

  | arm | on / off | cross-draw range | s/step off (d1 / d2) | s/step on (d1 / d2) |
  |---|---|---|---|---|
  | shipped | **0.933** | 0.912 – 0.954 | 3.146 / 3.075 | 2.870 / 2.934 |
  | matched | **0.951** | 0.922 – 0.980 | 3.875 / 4.008 | 3.697 / 3.799 |

  All eight arms were VALID and every pair stable (within 3.4 %). Held-out loss was unchanged: 0.8145 → 0.8154 shipped and
  0.8500 → 0.8481 matched, within the step's existing run-to-run variation. Both predictions held (P33 band 0.92–0.99, P34
  0.93–0.99). Register: `e4b.train.host-reuse.qwen3.5090.2026-10-04`.
- **What changes.** Nothing a kernel reads. Uploads with identical integers on the same device and stream return the earlier device
  tensor. The down LoRA delta reuses the gate_up delta's plan. Distinct-id adapter gathers take the scatter backward. Captures never
  use the memo.
- **Untested.** Serving's eager decode also goes through `to_device_i32` and was not measured. experts4bit-qlora's serving and fused
  test files (76 tests) pass identically with the flag on and off.

### `NF4_QLORA_COMPACT_DELTA=1`: the padded LoRA delta saves its input, not its padded block (opt-in; default unchanged)

- **Why.** Under autograd, the lean padded delta saves the zero-padded input block `[G, widest, K]` for its first bmm, plus the
  per-expert gathered adapters. A hot expert makes the block `G x widest` rows wide however few rows are real. At Qwen3-30B-A3B's
  shape (380 tokens, top-8) one MoE layer saved 133 MB with bf16 adapters and 229 MB with fp32 adapters, 85 MB of that the gate_up
  block alone. That memory is what stops experts4bit-qlora from keeping MoE activations across a step instead of recomputing them
  under gradient checkpointing.
- **What.** `_CompactPaddedDelta` is one autograd node. Its forward runs the same ops. It saves the input (an alias), `eid`, `flat`
  and the first bmm's `[G, widest, r]` output. Its backward re-gathers the adapters, rebuilds the block with the same zero fill
  and `index_copy_`, and issues the calls autograd's own backward makes, on the same operand layouts.
- **Values.** Forward and every gradient are `torch.equal` to the autograd path. This covers distinct and repeated ids, bf16 and
  fp32 adapters, scaling 1 and 2, CPU and CUDA, with and without `GNF4_HOST_REUSE`.
- **Measured on an RTX A2000** (one `ExpertsLoRA` layer at Qwen3-30B-A3B's shape, skewed router, `GNF4_HOST_REUSE=1` in both
  arms, three interleaved pairs of 300 repetitions):
  - **Saved memory per layer:** 133.2 → 54.2 MB with bf16 adapters, and 229.1 → 54.9 MB with fp32.
  - **Forward host median:** 2.915 / 3.194 / 3.014 → 2.689 / 3.166 / 2.805 ms.
  - **Backward host median:** 2.574 / 2.772 / 2.610 → 2.526 / 2.878 / 2.696 ms.
  - **Backward device span:** 19.13 / 19.42 / 19.56 → 19.87 / 20.10 / 20.22 ms. **That is a cost**: rebuilding the block adds
    about 0.7 ms (+3.5 %) to a layer's backward. Under full-layer gradient checkpointing the flag is therefore a small device loss
    for a lower backward peak.
  - Its use is the step it enables. On a 4-layer Qwen3-30B-A3B slice (TC1 rows, mb2 x accum 4), checkpointing only attention and
    keeping the MoE activations took the step from 1.278 s to 0.975 / 0.981 s, with every trainable gradient `torch.equal` under
    deterministic mode. Peak memory rose 0.57 GB with this flag, against 1.39 GB without it.
- **Tests** (`kernel/test_compact_delta.py`): bit-identity across the grid above; at least 8x fewer bytes saved on a hot-expert
  case; off by default.

### `GNF4_HOST_REUSE=1`: one MoE layer pass stops re-uploading and re-deriving the same grouping (opt-in; default unchanged)

- **Why.** experts4bit-qlora's fused training step is host-bound on fast cards: the same RTX 5090 arm steps at very different
  speeds on different host CPUs. Within one MoE layer pass the gate_up and down projections share one grouping, yet each:
  - uploads `expert_ids` for its GEMM;
  - uploads `(rows, ids)` for its LoRA delta, then rebuilds the delta's flat padded-row index (about ten launches);
  - and the backward's dgrad uploads `expert_ids` twice more.

  That is 8 transfers per layer forward + backward, 4 of them repeats. The adapters are also gathered with advanced
  indexing, whose backward sorts its indices (a radix sort plus index arithmetic, about ten launches per adapter).
- **What.** All three changes sit behind the one flag:
  - `to_device_i32` keeps a small LRU (8 entries) keyed on the uploaded integers, the device and the current stream, and returns
    the earlier device tensor on a repeat. It is never consulted or filled under capture.
  - `lora_delta_grouped`'s lean padded path keeps a one-entry memo of its device plan (`eid`, `flat`), so the down delta reuses
    the gate_up delta's.
  - With host-known distinct expert ids, the adapters are gathered through `_GatherRows`, whose backward is a zero fill and
    one `index_copy_` (no sort, no atomics). `index_select`'s own backward, an atomic `index_add_`, measured about 0.4 ms of
    device time slower per layer backward on an A2000, so it is not used.
  - `HOST_REUSE_STATS` counts hits and misses.
- **Measured on an RTX A2000** (`bench/host-reuse/`): one `ExpertsLoRA` layer at Qwen3-30B-A3B's shape (380 tokens, r=16, bf16
  adapters, a skewed router, experts4bit-qlora's `enable_fast_train(dgrad=True)`), three interleaved off/on pairs of 300
  repetitions, on a host shared with other jobs:

  | phase | off, median host ms | on, median host ms |
  |---|---|---|
  | forward | 3.193 / 3.150 / 2.947 | 2.784 / 2.822 / 2.906 |
  | backward | 3.003 / 2.871 / 2.720 | 2.401 / 2.422 / 2.508 |

  The backward's device span also fell slightly: 18.93 / 19.16 / 19.38 ms became 18.77 / 19.01 / 19.17 ms.
- **Values.** The forward output and every adapter gradient are `torch.equal` with the flag off and on. In deterministic mode
  (`torch.use_deterministic_algorithms`) the input gradient is too. Outside it, the input gradient already varies from run to
  run with the flag off, through the atomic `index_add_` behind the caller's token gather.
- **Next.** experts4bit-qlora's TC1 measures the flag on an RTX 5090 before the default changes.
- **Tests** (`kernel/test_host_reuse.py`):
  - `torch.equal` on the forward and all gradients of a gate_up -> down twin, flag off vs on, including a repeated-id case
    that keeps advanced indexing;
  - the memo hits only identical integers with the same split, is per stream, is bounded, and is off by default;
  - a capture neither reads nor fills it.

  `test_pinned_ring.py` pins the flag off, since it watches the transfer itself.

## 0.35.0 — 2026-10-03 — three defaults for experts4bit-qlora's fused training step, all value-identical: the pinned index ring outside capture, the lean padded LoRA delta, and the prefill M-tile height from the group sizes

**0.35.0.** Three defaults change, and no output changes. Every result is bit-identical to 0.34.1's, and each previous setting is one environment variable away:
- `GNF4_PINNED_RING=0`;
- `NF4_QLORA_LEAN_DELTA=0`;
- `GNF4_PREFILL_TILE_RULE=max`.

All three came from experts4bit-qlora's training head-to-head (TC1, experts4bit-qlora#835 / #945). Each was measured on an RTX 5090 in e4b's fused training step on Qwen3-30B-A3B before its default moved:

| change | new / previous step time (shipped, matched) | register |
|---|---|---|
| the pinned index ring outside capture, with e4b's single-read grouping | 0.866, 0.847 | `e4b.train.host-syncs.qwen3.5090.2026-10-03` |
| the lean padded LoRA delta | 0.939, 0.911 | `e4b.train.lora-delta-lean.qwen3.5090.2026-10-03` |
| the prefill M-tile height from the group sizes | 0.924, 0.968 | `e4b.train.prefill-tile-rule.qwen3.5090.2026-10-03` |

- Held-out loss was unchanged in every A/B.
- One untested effect: serving's eager decode also goes through `to_device_i32`, and the ring was not measured there. `GNF4_PINNED_RING=0` restores the old build for a fully host-bound path.
- **Also in this release (tooling only):** a CI guard against merge-conflict markers.
- `docs/system-manifest.json` is unchanged. Its `consumer_ci_pin` prose still names v0.34.0. experts4bit-qlora's CI moves its pin to this release's commit in its next release, and the prose follows in the release after that, kernel first.

### The prefill M-tile height comes from the group sizes by default (`GNF4_PREFILL_TILE_RULE=max` restores the largest-group rule)

- **Why.** experts4bit-qlora's TC1 amendment 14 registered a 5090 A/B of the `cost` rule (#441) with a decision rule. If both arms
  stepped at or below 0.99 of `max`, `cost` would become the default. The box (`tc1-5090-43`, Ryzen 9 7950X) measured:

  | arm | `cost` / `max` | cross-draw range |
  |---|---|---|
  | shipped | **0.924** | 0.918 – 0.930 |
  | matched | **0.968** | 0.964 – 0.971 |

  Every pair was stable and held-out loss unchanged. `max` launched 128-row tiles on about 92 % of calls; `cost` launched mostly 64
  (64 %) and 32 (24 %).
- **What.** `_prefill_tile_rule()` now defaults to `cost`. Outputs are identical under either rule.
- **Inference prefill.** On the RTX A2000's 42-batch sweep (16–4096 tokens, three router skews), `cost` / `max` ran 0.604–1.019 per
  batch, median 0.956. It was slower than `max` only on a 64-token batch, by 1.9 %. Large groups still take the 128-row tile.

### `GNF4_PREFILL_TILE_RULE=cost`: the prefill M-tile height from the group sizes, not the largest group (opt-in; default unchanged)

- **Why.** `gemm_4bit_grouped`'s M-tile path uses one tile height for every group in a launch, keyed on `max(sizes)`. One hot
  expert therefore puts every group on 128-row tiles. The real router does this at training-sized batches: on a 4-layer slice of
  Qwen3-30B-A3B trained on experts4bit-qlora's TC1 alpaca rows, the median group was 35 rows, while the largest group in a call
  had a median of 155. On experts4bit-qlora's 5090 profile (`tc1-5090-41`), this kernel is 811 ms of a 2.05 s step's device time.
- **What.** `_prefill_block_m_cost(sizes)` picks the height in {16, 32, 64, 128} that minimises
  `sum(ceil(rows / BLOCK_M)) x (D + BLOCK_M)`, with ties going to the taller tile. Each tile pays a fixed decode of its expert's
  weight slice (D rows' worth) plus its rows' MMA. `D` defaults to 96 (`GNF4_PREFILL_TILE_D`), and one pass over the sizes costs
  about 13 µs. `PREFILL_BM_STATS` counts the heights actually launched. The default rule stays `max`.
- **Measured on an RTX A2000** (`bench/tile-rule/`):
  - 42 synthetic batches fit `tiles x (a + b x BLOCK_M)` to R² 0.998 (D ≈ 110–118). Slowdown against the best height, worst and
    geometric mean: `max` 1.656 and 1.179, `cost` 1.175 and 1.024.
  - The real-router replay takes 711.5 ms under `max`, 545.5 ms under `cost` and 538.5 ms at best.
  - The 4-layer training step, ABBA order, takes 1.619 / 1.589 s under `max` and 1.484 / 1.493 s under `cost`.
  - Outputs are bit-identical across rules.
- **Next.** experts4bit-qlora's TC1 measures the rule on an RTX 5090 before the default changes.
- **Tests** (`kernel/test_prefill_tile_rule.py`):
  - the rule is the argmin it claims, against a brute force over 7 size lists × 5 values of D;
  - a hot expert no longer sets every tile, and large groups keep the tall tile;
  - ties go to the taller tile, and D moves the pick;
  - the environment parsing works;
  - on CUDA both rules compute the same bytes, and the counter records the launched height.

### CI: `conflict-marker-guard` refuses merge-conflict markers in tracked text (tooling only)

- New workflow on push and pull_request: a positive control plants a two-sided conflict and asserts both marker lines are
  flagged, then `git grep` refuses any tracked line beginning `<<<<<<< ` or `>>>>>>> ` (the lone `=======` is a legitimate
  setext underline and is not matched; a conflict always carries the other two). `guard-allow` on the line exempts a
  deliberate quotation. Motivated by two CHANGELOG races on experts4bit-qlora in one hour (e4b#848's rebase staged an
  unresolved file; hotfix e4b#852). Lands here first, then mirrors to experts4bit-qlora. No package code changes.

### `GNF4_PINNED_RING=1`: index transfers outside a capture without a host sync (opt-in; default unchanged)

- **Why.** Outside a CUDA-graph capture, `to_device_i32` builds a pageable tensor, and that copy is `cudaMemcpyAsync`
  plus `cudaStreamSynchronize`. On the host-bound 3060 Ti step the wait was free, which is why the capture arena is
  capture-only. It is not free in experts4bit-qlora's fused training step on an RTX 5090: its profile spent
  1.27 s of a 7.28 s profiled step in `cudaStreamSynchronize`, and 8 of the 13 syncs per MoE layer pass are these
  copies (5 forward, 3 backward; experts4bit-qlora#945).
- **What.** `_PinnedRing`, a small per-device ring of pinned slots (`GNF4_PINNED_RING_SLOTS`, default 256, of
  `GNF4_PINNED_RING_SLOT_INTS`, default 16 Ki ints). Each call writes its ints into the next slot, copies with
  `non_blocking=True` and records the slot's event. A slot is rewritten only after its event completes; a wrap onto
  a copy still in flight waits for that copy and counts it in `waits`. Values are identical to the pageable path's.
  A call larger than a slot falls back to it. Captures still use the arena, whose slices are permanent.
- **Measured on an RTX A2000** (Qwen3-30B-A3B layer shape, 512 tokens, with experts4bit-qlora's single-read
  grouping): syncs per layer go from 6 forward / 3 backward to 1 / 0. Host time returns in 3.9 / 3.6 ms instead of
  waiting out the 17.5 / 21.5 ms GPU span. The training-step effect is to be measured on a 5090 before any default
  changes.
- **Tests** (`kernel/test_pinned_ring.py`, CUDA):
  - values equal the pageable path's;
  - no synchronizing call, against a control in which the pageable path is caught;
  - a 2-slot ring wrapped 12 times behind a 200 M-cycle `torch.cuda._sleep` keeps every value, and the host waits;
  - an oversize call falls back;
  - the ring is off by default.

### The pinned index ring is the default outside capture (`GNF4_PINNED_RING=0` turns it off)

- **Why.** experts4bit-qlora's TC1 amendment 10 registered a 5090 A/B with a decision rule. If e4b's single-read grouping plus
  this ring stepped the fused training step below 0.95 of the legacy path on both arms, the ring would become the default.
  The box (`tc1-5090-38`) measured **0.866** on the shipped arm (cross-draw 0.843 – 0.889) and **0.847** on the matched arm
  (0.840 – 0.854). Every pair was stable, held-out loss and peak VRAM were unchanged, and each new-path arm's ring staged
  53,680 transfers without waiting once (experts4bit-qlora#945, `e4b.train.host-syncs.qwen3.5090.2026-10-03`).
- **What.** `_pinned_ring_enabled()` is now on unless `GNF4_PINNED_RING=0`. Values are identical to the pageable build, and
  captures still use the arena.
- **Not measured here.** Serving's eager decode also goes through `to_device_i32`. A fully host-bound path pays the ring's few
  microseconds of bookkeeping per call where the sync was free; `GNF4_PINNED_RING=0` restores the old build for such a path.

### The padded LoRA delta does less work for the same bytes (`NF4_QLORA_LEAN_DELTA=0` restores the previous body)

- **Why.** experts4bit-qlora's TC1 amendment 12 profiled the fused training step on an RTX 5090 after #945's sync fix
  (`tc1-5090-41`, P19 HELD). The shipped arm spent 94 ms of its 2.05 s of device time per step in one kernel: a
  scalar-times-tensor multiply, 1,152 times per step. That is `lora_delta_grouped`'s `scaling *` over the padded
  `[G, widest, N]` block, in the forward, the checkpoint recompute and the backward. At the field recipe (r16, alpha 16) the
  scaling is 1.0. The matched arm read 0.740 device-busy, under amendment 12's 0.75 line, so its decision rule names
  launch volume in the LoRA path as the next work.
- **What.** Four changes to the padded path, each exact:
  - one flat row index (`g * widest + slot`) instead of the `(group, slot)` pair. Advanced indexing with two index
    tensors sorted its indices in the backward;
  - the gather back to row order goes through `_GatherRows`, whose backward is a plain `index_copy_` scatter. Autograd's
    own backward for `index_select` is an atomic `index_add_`, slow in bf16 on sm_86, and these rows are unique;
  - the gathered rows are the output. `a_cat` has exactly `total` rows on this path, so the zero fill and slice copy
    were redundant;
  - `scaling` multiplies the gathered rows, not the padded block, and is skipped at exactly 1 (`_scaled`; a tensor
    `scaling` is always applied). The `loop` and `grouped_mm` paths skip it at 1 too.
- **Measured on an RTX A2000** (a 2-layer Qwen3-MoE at Qwen3-30B-A3B's layer shape, r16 alpha 16, e4b's fused training step,
  ABBA order). Launches per step 1,424 → 1,344, device time 228.5 → 216.3 ms, wall 241.0 → 227.1 ms. The 5090 effect is
  to be measured by experts4bit-qlora's TC1 before it is quoted.
- **Tests** (`kernel/test_lora_delta_lean.py`, CPU and CUDA):
  - forward and all three gradients are `torch.equal` to the previous body, kept in the test verbatim. The grid covers
    4 group layouts (including empty groups), scalings 1, 2, 0.5 and 1.7, and bf16/bf16, bf16/fp32 and fp32/fp32
    activation and adapter dtypes;
  - device-tensor expert ids give the same bytes;
  - the skip fires only at exactly 1;
  - `_GatherRows`' backward equals `index_select`'s;
  - CUDA launches per forward and backward drop, and `NF4_QLORA_LEAN_DELTA=0` reaches the old body.

## 0.34.1 — 2026-10-01 — K25 decodes the NF4 codebook with an exact select tree by default (lane K26): bit-identical outputs at 0.373 / 0.383 of the paired lookup's time; lane K27 reads the tree at the served kernel's TF32 precision

**0.34.1.** One behavior change: `nf4_smallm.gemm_nf4_grouped_smallm` (K25) now defaults to `lut="tree"`. Its outputs are bit-identical to the previous default (`pair`) and to `load`, which both stay available. The rest is evidence: lanes K26 and K27 (benches, pre-registrations, results, receipts and register rows). `docs/system-manifest.json`'s `consumer_ci_pin` prose now names v0.34.0, the release whose commit experts4bit-qlora's CI installs; it had still named v0.33.0. The compatibility records are otherwise unchanged.

- **K27 read (RTX 5090): TF32_PATH. K25 with the select tree at the served precision (fp32 weights, TF32 MMA) runs at 0.448 / 0.502 of the served NF4 GEMM with the same error.** (`gnf4.kernel.k27-nf4-tree-precision.5090.2026-10-01`)
  - **ms per B=16 step (Granite / OLMoE):**
    - TF32 tree 2.588 / 4.847 (best plan 32 / 64 / 4 / 3);
    - bf16 tree 1.832 / 3.139 (32 / 128 / 4 / 2; bit-equal to the paired lookup);
    - the served kernel 5.780 / 9.660;
    - P92's K25 6.070 / 9.989.
  - **Error.** rms against fp64: the TF32 tree equals the served kernel to four digits; the bf16 arms read 1.35×.
  - **Next:** K25-tree in TF32 end to end on both families (experts4bit-qlora).
  - `kernel/RESULTS-k27-nf4-tree-precision.md`, `kernel/receipts-k27/5090/` (`k27-5090-3`; lane $0.044 with a bandwidth refusal and a guard 429 before it).

- **K27 registered: does K25 with the select tree keep its speed at the served kernel's weight precision? TF32 against bf16 at the NF4 families' B=16 shapes on one RTX 5090 (bench and prereg).** (`kernel/PREREG-k27-nf4-tree-precision.md`, `kernel/k27_bench.py`)
  - **Why.** P92 read K25 (bf16 weight operand) QUALITY_FAIL on OLMoE. K25's `dot_bf16=False` keeps the fp32 weight through TF32 MMA, the served precision class.
  - **The rule.**
    - TF32_PATH if `tree32 / served` ≤ 0.60 with `err(tree32) / err(served)` ≤ 1.10 in both families (an fp64 error proxy);
    - BF16_ONLY if only the bf16 tree clears 0.60;
    - NONE otherwise.
  - **A2000 correctness pass** (`--quick`, not a reading): every plan ran; `tree16` bit-equal to `pair16`; `err(tree32) / err(served)` 1.000; `tree32 / served` 0.46 / 0.64.

- **K25 decodes its codebook with an exact select tree by default (`lut="tree"`), as lane K26 pointed: bit-identical outputs, at 0.373 / 0.383 of the paired lookup's time on an RTX 5090 (Granite / OLMoE B=16 shapes).** (`gnf4.kernel.k26-nf4-decode-ablation.5090.2026-10-01`)
  - **What.** `nf4_smallm` loads the 16 fp32 codebook values once per program and selects each weight with a 4-level tree on the nibble's bits, in place of a load per byte (`pair`) or per nibble (`load`). Both lookups stay available.
  - **Contract.** `kernel/test_nf4_grouped_smallm_interp.py`:
    - the tree is bit-identical to `pair` and `load` across cases, plans (three tree plans added) and the masked K tail (a new test);
    - compiled, the weight read back through the MMA is the bf16 dequant.
    RTX A2000: compiled 30/30, interpreter 26 passed; a mutation that swaps one tree leaf fails 9 tests.
  - **The K26 bench** names its product arm `lut="pair"` explicitly, so a rerun keeps measuring what it measured.

- **K26 read (RTX 5090): DECODE. The NF4 codebook lookup is about 80 % of K25's time; an exact select-tree decode takes K25 to 0.373 / 0.383 (Granite / OLMoE) at bit-identical outputs.** (`gnf4.kernel.k26-nf4-decode-ablation.5090.2026-10-01`)
  - **Arms, ms per B=16 step:**
    - K25: 5.869 / 9.898;
    - `nibble − 8` in place of the lookup: 1.310 / 2.050;
    - the tree: 2.189 / 3.794;
    - the served NF4 GEMM: 5.650 / 9.540.
  - **Controls.** Both bench copies are bit-equal to the kernels they copy, within 1.1 % of their times. The served path with the tree is not bit-identical and not faster.
  - **Registered pointer:** K25 takes the select tree.
  - `kernel/RESULTS-k26-nf4-decode-ablation.md`, `kernel/receipts-k26/5090/` (`k26-5090-1`, $0.03).

## 0.34.0 — 2026-10-01 — grouped small-M tensor-core GEMMs for decode batches: K19 (int4-b32) with the K20 plan as its default, K21 (native MXFP4, with a masked K tail), K23's lean grouping glue, and K25 (NF4); the MXFP4 QLoRA fused combine is deterministic (folded in from the never-published 0.33.8)

**0.34.0.** Four kernels for decode-batch experts, all K19's structure: 16-row expert tiles, the gather folded into the load, bf16 tensor-core MMA. In experts4bit-qlora they serve its licensed batched-decode routes (K19 for the int4 store, lane P88; its lean glue, lane P89; K21 for the MXFP4 store, lane P90). K25 is opt-in there (lane P92: Granite measured, OLMoE failed its quality gate). Shipped modules changed since 0.33.7: `int4_smallm`, `int4_b32`, `mxfp4_grouped`, `nf4_smallm` (new), `mxfp4_qlora` (0.33.8's fix), `_triton_shim` (CPU-path entries) and `gguf_reader` (a docstring). Every other shipped module is identical to 0.33.7. The bench files K20–K26 are campaign instruments, deliberately not packaged.

- **K26 registered: is the NF4 codebook decode what holds K25 (and the served NF4 GEMM) back? A decode ablation on the NF4 families' B=16 shapes on one RTX 5090 (bench and prereg).** (`kernel/PREREG-k26-nf4-decode-ablation.md`, `kernel/k26_bench.py`)
  - **Why.** experts4bit-qlora lane P92 read K25's GEMM within 4 % of the served NF4 GEMM in-model. K25 shares K21's skeleton but not its decode: K21 uses integer shifts, the NF4 kernels a codebook lookup per nibble.
  - **The arms.** K25 as merged against bench-local copies of it with the decode switched:
    - the same codebook (the control);
    - `nibble − 8` (prices the lookup);
    - no scale, and bytes only;
    - an exact 4-level select tree over the 16 fp32 codebook values.
    The served kernel and a copy of it with the same select tree run beside them.
  - **The rule.** DECODE if `affine / pair` ≤ 0.60 in both families, NOT_DECODE if ≥ 0.85. The registered pointer: an exact decode qualifies only when bit-equal to the kernel it replaces and at most 0.80 (K25) / 0.90 (served) of its time.
  - **A2000 correctness pass** (`--quick`, not a reading):
    - every control bit-equal;
    - `tree` bit-equal to K25;
    - `stree` not bit-equal to the served kernel: the same layout/lowering effect `tl.gather` showed in K25.

- **K25: K19's grouped small-M tensor-core GEMM on the NF4 store (`nf4_smallm.gemm_nf4_grouped_smallm`), opt-in; no consumer, no speed claim yet.**
  - **Why.** experts4bit-qlora's lane P91 (#564) read the NF4 families' B=16 decode steps on an RTX 5090: the served grouped GEMM (`_gemm_nf4_grouped`) is 61.7 % (Granite, `r12epi`) and 71.9 % (OLMoE, `nf4`) of kernel time. That kernel gathers its rows in a separate launch, steps K 64 at a time, and multiplies TF32 on fp32-dequantised weights.
  - **What it is.** K19's kernel with the NF4 dequant, as K21 is on the MXFP4 store:
    - the grid, tile table, in-kernel gather, sorted output, K23's `scatter` / `gather_div` and K21's masked K tail are K19's;
    - each nibble decodes through the fp32 codebook (element 2j is the high nibble), is scaled by its per-64 absmax in fp32, rounded to bf16, and multiplied on the tensor cores.
  - **Arithmetic.** The weight operand is exactly `dequant_ref(...).to(bfloat16)`, the dequant-then-GEMM path's operand. That is not the served kernel's TF32, which rounds the weight less. So a consumer gates it on quality: on the A2000, at Granite and OLMoE expert shapes on synthetic weights, its rms error against an fp64 product of the fp32 dequant is 1.37× the served kernel's (1.369–1.374 over four shapes).
  - **Two codebook decodes, bit-identical:**
    - `lut="pair"` (default) loads one int64 per packed byte holding both of its fp32 codebook values;
    - `lut="load"` loads one fp32 per nibble.
    A `tl.gather` register decode was tried and left out: its weights are exact, but its outputs moved a bit at some shapes on the A2000.
  - **Contract:** `kernel/test_nf4_grouped_smallm_interp.py`, registered as an interpreter file and in CI's interpreter job:
    - within one bf16 ulp of the dequant reference, including the masked tail and K = 2880;
    - the decodes, the gather, strided stack views, `scatter` and `gather_div` are bit-identical to their plain forms;
    - deterministic; refusals;
    - compiled only: plans move no output bit, and the weight operand read back through the MMA is the bf16 dequant.
  - **RTX A2000:** 28/28 compiled; interpreter 24 passed (4 compiled-only skips). Six mutations each fail the suite: pair halves swapped, nibble order, absmax column, absmax rounded to bf16, no scatter, no `gather_div`.
  - **Shared memory.** On the A2000's 99 KB per block, `"load"` overflows at BLOCK_N × KC of 32 × 256 and 64 × 128, and `"pair"` only at 128 × 256.

- **K24 read (gpt-oss-20b, RTX 5090): VOID by its instrument again, and per-layer stores did not close the gap; descriptively K21 with its masked-tail plans reads 0.50× the served NF4 route, at 50 % of the byte floor.** (`kernel/RESULTS-k24-gptoss-per-layer.md`)
  - **Census:** step 22.50 ms; `_gemm_nf4_grouped` 17.90 ms/step (79 %).
  - **Bench, ms/step:** served 15.18; K21 best (32 / KC 128 / 4 warps / 3 stages) 7.62; default (32 / 256) 9.22;
    MXFP4 GEMV 23.84; floor 3.81.
  - **All 54 plans are bit-identical to the default**, the masked KC 128/256 plans included.
  - **Why VOID:** the bench's served NF4 kernel read 14.85 ms/step against the census's 17.90 (−17 %, band 15 %), the
    same miss as K22. K22's inferred cause (cross-layer L2 reuse) is refuted. The next candidate, inferred: the bench
    replays wikitext teacher-forced routing, while the census decodes its own prompts.
  - **Next:** an experts4bit-qlora opt-in route for the MXFP4 store's batched rows to K21, then an end-to-end lane with
    the store's KL instrument as the gate.

- **K23: the grouping glue around K19 folds into the two kernels it brackets; opt-in, no speed claim yet.**
  - **Why.** experts4bit-qlora P88 censused Qwen3-30B-A3B's B=16 step on an RTX 5090, 8 graph replays per arm. Diffing
    its K19 arm against its GEMV arm leaves 0.685 ms/step of launches that K19's route adds:
    - the tile builder, 0.430;
    - three fills, 0.096 (+144 elementwise calls per step);
    - an index kernel, 0.094 (by its count, the unsort);
    - a scatter/gather kernel, 0.065.

    Both arms also pay an `index_select` of 0.46 ms/step. By its call count and per-call time it is inferred to be
    the `[T * top_k, H]` expansion of the token rows, which `gather_div` makes unnecessary.
  - **What.**
    - `int4_b32.build_group_tiles_fused(..., lean=True)`: the builder reads the ids at their own dtype and zeroes the
      padding slots itself: one launch where the default path makes up to five calls (a cast, three
      zero-fills, the builder). Live tiles cover exactly the slots below the tile
      total, so no address is written twice.
    - `sorted_ids=True` appends `ids[order]` as a sixth output. `warps=` sets the launch's warp count.
    - `int4_smallm.gemm_int4_b32_grouped_smallm(..., scatter=order)`: K19 stores sorted row i at row `order[i]`. That is
      the caller's unsort in the store; the values are the same bits.
    - `gather_div=k` (with `order`): `x` is the step's `[T, H]` token rows, and sorted row i reads token row
      `order[i] // k`. That is what reading the expansion `x.repeat_interleave(k, 0)` reads, without the copy.
  - **Contract.**
    - `test_lean_tile_table_is_identical`: the default call's integers exactly, into poisoned buffers, at int64 and
      int32 ids.
    - `test_scatter_is_the_unsort`: bit-identical to `index_copy_`, with and without the gather.
    - `test_gather_div_reads_token_rows_as_their_expansion`: bit-identical to the expanded call, with and without
      scatter; bad shapes are refused.
    - All run under the interpreter and compiled. On the RTX A2000 (correctness only): the builder file 17/17, K19's
      22/22. Mutation arms each fail the new tests:
      - dropping the self-zeroing fails 10/10 lean cases;
      - dropping the scatter fails 3 of 4 (the fourth routing is already sorted);
      - dropping the divide fails 2 of 3 (the third is k = 1).
    - With every option off, both kernels do the same work as before: the new branches are compile-time constants,
      and the builder only gains one unused pointer argument.

- **K21 takes a masked K tail: KC need not divide K.** `gemm_mxfp4_grouped_smallm`'s KC is any of 32, 64, 128 or 256 (refused otherwise). When KC does not divide K, the last chunk is masked: activations and weights past K load as zero, so the padded columns add exact zeros. A constexpr `EVEN_K` keeps the common case mask-free.
  - **Why.** gpt-oss's K = 2880 previously capped K21 at KC 64, and K22 read K21 at only 37 % of the byte floor there. On Qwen3, KC 256 was worth 75 % → 89 % of the floor (K20).
  - **Tests.** Masked-tail reference cases (K = 2880 at KC 256 and 128, K = 96 at KC 64) and an unsupported-KC refusal. The compiled plan-identity test now runs K = 2880's KC 256/128 plans masked, and they stay bit-identical to KC 64. RTX A2000: compiled 14 passed; interpreter 23 with K19's file.

- **K22 read (gpt-oss-20b, RTX 5090): VOID by its instrument; descriptively, 79 % of the B=16 step is the NF4 expert GEMM, and K21 reads 0.68× that route at 37 % of the byte floor.** (`kernel/RESULTS-k22-gptoss-mxfp4-b16.md`)
  - **Census:** step 22.52 ms; `_gemm_nf4_grouped` 17.86 ms/step.
  - **Recorded gpt-oss routing:** `[128, 24, 16, 4]`, 18.2 distinct experts per layer per step. Kept in the receipts.
  - **Bench:** served 15.17 ms/step, K21 best 10.30 (KC 64), MXFP4 GEMV 21.65, floor 3.83.
  - **Why VOID:** the bench's served NF4 kernel read 17 % under the census (band 15 %). The likely cause, inferred: the bench shared one weight set across all 24 layers, letting L2 serve overlapping experts.
  - **Next:** a K21 masked-K-tail variant (gpt-oss's K = 2880 caps KC at 64), then a re-read with per-layer stores.

- **K21: K19's grouped small-M tensor-core GEMM on the native MXFP4 store (`mxfp4_grouped.gemm_mxfp4_grouped_smallm`), opt-in; no consumer, no speed claim yet.**
  - **Why.** experts4bit-qlora serves gpt-oss's licensed MXFP4 store with `gemv_mxfp4_b32` up to 16 rows. At B=16 a call routes 64 rows (16 × top-4), so the consumer falls back to NF4. K21 is the batched kernel the store lacks: the first kernel of the throughput push to other model families.
  - **What it is.** K19's kernel with only the dequant swapped. An e2m1 nibble decodes to twice its value as an exact integer (`gemv_mxfp4_b32`'s construction), and the per-32 e8m0 byte becomes `2^(e - 128)`, absorbing the half. So every MXFP4 weight is exact in bf16, and the MMA operand equals `dequant_mxfp4`. The grid, tile table, in-kernel gather and sorted output are K19's. The default plan is 32/256; until the masked tail above, `plan_smallm` lowered it to KC 64 for gpt-oss's K = 2880.
  - **Contract:** `kernel/test_mxfp4_grouped_smallm_interp.py`, registered as an interpreter file and in CI's interpreter job:
    - within one bf16 ulp of the dequant reference, including K = 2880;
    - the gather is bit-identical to presorting;
    - deterministic;
    - refusals;
    - compiled only: plans are bit-identical.
    RTX A2000: 10/10 compiled.

- **K20 read (RTX 5090): PROMISING. K19's default plan becomes BLOCK_N 32 / KC 256 / 4 warps / 2 stages; outputs are bit-identical across plans.** (`gnf4.kernel.k20-k19-plan-sweep.5090.2026-10-01`)
  - **The lane** (`kernel/PREREG-k20-k19-plan-sweep-5090.md`, #420; `kernel/RESULTS-k20-k19-plan-sweep-5090.md`): replays experts4bit-qlora P60's recorded B=16 routing on the 5090, one CUDA graph per decode step, sweeping 72 plans. The best plan was chosen on steps 0–7 and read on steps 8–15.
  - **Steps 8–15, ms per decode step:**
    - served route (int8 quantise + GEMV + reduce) 7.062;
    - K19 at the shipped plan (64/128) 6.206;
    - K19 at 32/256 **5.200** (0.736×; 89 % of the 4.640 ms measured byte floor);
    - the tile build 0.435 of that.
  - The instrument reproduced experts4bit-qlora P87's in-model census within the registered 15 %. Every top-ten plan has KC 256. Lane cost $0.0615.
  - **The plan is free numerically.** Compiled, all 70 plans that ran match the shipped plan bit for bit, because the MMA accumulates the same products in the same order. `test_plans_are_bit_identical_compiled` holds it (passes on sm_86 too). Under the interpreter `test_bitwise_equals_k16_per_expert` now names its plan, since numpy's fp32 dot can move a bit across KC.
  - **What follows:** an end-to-end lane in experts4bit-qlora (P88) before any consumer default moves.

- **K19: a grouped small-M int4-b32 GEMM for decode-batch experts (`int4_smallm.gemm_int4_b32_grouped_smallm`), opt-in; no default changes.**
  - **What it is.** K16's arithmetic (bf16 tensor-core MMA, the int4 tile dequantised and scaled in registers, one `tl.dot` per 128-wide K chunk) over K14's expert-major device tiles (`build_group_tiles_fused`, 16-row tiles).
  - One launch per projection covers every (tile × N block). There is no split-K, so no partials, counters or separate reduce, and activations stay bf16 (no int8 quantise).
  - The first projection's expert-major gather is folded into the load through `order`. Outputs come back in sorted order, a drop-in for K14's `gemm_int4_b32_grouped_captured`. The call is capture-legal.
  - **Contract** (`kernel/test_int4_grouped_smallm_interp.py`, registered as an interpreter file and in CI's interpreter job):
    - each sorted row is within one bf16 ulp of `x[src] @ dequant(packed[e]).T`;
    - **bit-identical to K16 (sk=1) on each expert's rows**, so grouping changes no arithmetic;
    - the in-kernel gather is bit-identical to gathering first;
    - an expert with more than 16 rows spans tiles;
    - deterministic, and a layout mismatch is refused before launch.
    - 20/20 pass under the interpreter and 20/20 compiled on the NAS RTX A2000.
  - **Exploratory A2000 probe, not a claim** (`kernel/receipts-k19-a2000-probe/`). On experts4bit-qlora P60's recorded B=16 routing (8 steps, 48 layers, gate_up + down): K19 41.9 ms/step against the served `_gemv_int4_b32` path's 79.3, tile build included. The 5090 measurement, and any default change in experts4bit-qlora behind a quality gate, are separate lanes.

- **Owner quotes and name credits are removed from the documents (docs, and one docstring).**
  - Verbatim chat quotes and name credits are removed from the kernel pre-registrations (B374, B393, K17, K18), two RESULTS pages, an upstream draft, the CI workflow comment and the `kernel/gguf_reader.py` module docstring. That docstring is text only, so no behaviour changes. Directives are paraphrased or reduced to their date; no criterion, band, measurement or date moved.
  - Two OpenTimestamps-anchored documents were edited: `kernel/RESULTS-gate2-confirmatory.md` and `kernel/RESULTS-v2-confirmatory.md`. Each now ends with a note that its `.ots` anchors the version before the edit, which git history keeps.

### Folded in from 0.33.8 (prepared 2026-09-29; never tagged or published, so it ships here)

Training through `ExpertsMxfp4LoRA` in fused mode (`mode="fused"`) no longer returns different outputs, input gradients or adapter gradients for identical inputs on CUDA. Its combine summed each token's k expert rows with one bf16 `index_add_`, which is float atomics, and it now uses the ordered add that 0.33.6 gave the prefill engine. This affects MXFP4 QLoRA training in fused mode on NVIDIA GPUs. The loop mode, inference, the prefill and decode engines, and the NF4 and int4 kernels are untouched. Upgrade if you compare training runs or need them to repeat bit for bit. Fused-mode values move at the bf16-rounding level (one fixed summation order in place of a varying one). No new number: the evidence is `test_fused_repeated_calls_are_bitwise_identical`, which passes on the RTX A2000 and fails with the bare `index_add_` restored. No floor change for experts4bit-qlora.

- **The MXFP4 QLoRA fused training path adds its combine in a fixed order, so repeated calls give the same bits (#409).**
  - **What was wrong.** `ExpertsMxfp4LoRA._forward_fused` summed each token's k expert rows with one bf16 `index_add_` over `tok_of_pair`, which repeats every token k times. That is CUDA float atomics, so identical inputs could give different outputs, dL/dx and adapter gradients from call to call. Same class as #408.
  - **What changed.** It now uses `mxfp4_pipelined._index_add_ordered_` (#410): unique rows per pass, the sequential sum bit for bit, and a gather in the backward.
  - **Test.** `test_fused_repeated_calls_are_bitwise_identical`, CUDA, k = 4 of 8 experts, 256 tokens. On the NAS RTX A2000 it passes, and fails with the bare `index_add_` restored, differing in the output, dL/dx and both B gradients.
  - The gather's backward (`hidden_states[tok_of_pair]`) proved deterministic already: with the combine fixed, every gradient repeats.
  - The loop path is unchanged, and so is `test_fused_matches_loop`.
- **The register and STATUS stop listing #409 as open.** `gnf4.open.issues` now reads #60 and #71, with its previous text in the notes. The STATUS #408 bullet says #416 fixed #409, and "What is open" drops it.

## 0.33.7 — 2026-09-29 — `kernel/fp8_kv.py`: the fused KV append writes `quantize_kv_fp8`'s bytes exactly, its quotient now IEEE-rounded (experts4bit-qlora#771, #413); the append's byte gates skip by name below sm_89 (#414); every other shipped module identical to 0.33.6

**0.33.7.** `fp8_kv_append_t1` / `fp8_kv_append_bt1`, the fused fp8 KV appends, now store exactly the bytes `quantize_kv_fp8` stores. Before, their quotient `x / scale` went through Triton's default fp32 divide, which is not IEEE-rounded. On an RTX 5090 with the hardware e4m3 cast, **21 of 5.4×10⁸ stored bytes differed under 0.33.6's append, 0 under this one** (experts4bit-qlora lane B771).
- **Who is affected.** Anyone mixing the fused append with the eager quantize in one cache, or comparing a fused-append run with an eager one: in e4b, the bucketed CUDA-graph decode against the eager runner. Rare byte flips there moved greedy tokens after tens of steps.
- **Values.** They move only where the old divide rounded differently, about once in 25 million values.
- **Nothing else changed.** No kernel besides the two appends changed, and no speed was measured.

- **The fused fp8 KV append now writes `quantize_kv_fp8`'s bytes exactly: its quotient is IEEE-rounded (e4b#771).**
  - `fp8_kv_append_t1` / `fp8_kv_append_bt1` computed each group's `x / scale` with Triton's default fp32 `/`, which is not IEEE-rounded. torch's tensor divide, in the reference, is.
  - Probed in fp32 on the NAS RTX A2000 (arch-independent): the scale matched on every row, but ~30% of quotients differed, and ~6e-8 of the stored e4m3 bytes (18 of 302M, using torch's cast in place of the hardware one).
  - That is rare, but a 48-layer Qwen3 appends ~790K values per decode step. e4b's eager step (`append_many`, the reference) and its CUDA-graph bucket step (`append_graph_bt1`, this kernel) decoded different tokens within 67–129 steps at identical rows and grouping (e4b lane P81).
  - The per-group math now lives in one jit helper, `_e4m3_group`, that both sides call. The scale keeps Triton's default `/`: it matches torch's scalar divide, and an IEEE `div_rn` would not. The quotient uses `tl.math.div_rn`: 0 fp32 mismatches in 302M values.
  - `quantize_kv_fp8`'s arithmetic is factored into `_quantize_kv_fp32`, byte-identical to before on 24 cases.
- **A gate that can see it, on any CUDA card.** `test_group_math_is_the_reference_fp32_math` compares the fused math's fp32 scale and quotient, before the e4m3 cast, with `_quantize_kv_fp32`, bitwise, over ~25K groups at three group sizes. It includes all-zero groups and single-spike groups.
  - No fp8 cast is involved, so it runs below sm_89. The byte-level gates need sm_89+ and are too small to see 6e-8.
  - On the A2000 it passes, and with the quotient reverted to `/` it fails (~27% of quotients).
  - Measured end to end in experts4bit-qlora lane B771 (RTX 5090, hardware cast): 21 of 5.4×10⁸ bytes differed before, 0 after. e4b's eager-vs-graph token divergence had a second, independent cause in e4b itself (a bucket-of-one append to a scratch slot, experts4bit-qlora#777); this fix removes the append's share.
- **The fused append's byte gates skip by name below sm_89 instead of failing to compile.** `test_bitwise_against_eager_path`, `test_untouched_bytes_stay_untouched` and `test_bt1_bitwise_against_t1_loop` gated only on "CUDA available", but the fused append's e4m3 cast (`fp8e4nv`) compiles only on sm_89+. On the NAS RTX A2000 (sm_86) the 12 of them failed with `CompilationError: type fp8e4nv not supported in this architecture`. They now skip with that reason, and the fp32 gate (`test_group_math_is_the_reference_fp32_math`, no cast) still runs on any CUDA card.

## 0.33.6 — 2026-09-29 — `kernel/mxfp4_pipelined.py`: the MXFP4 prefill combine adds in a fixed order, so identical inputs give identical bits on CUDA (#408, #410); its RTX A2000 receipts and claim (#411); every other shipped module identical to 0.33.5

**0.33.6.** The MXFP4 residency engines' prefill (`Mxfp4PipelinedGptOss._forward_prefill`, T > 1, which the NVMe, Kimi-K3 and DeepSeek-V4 subclasses inherit) no longer returns different bits for identical inputs on CUDA. Its combine added each token's expert outputs with float-atomic `index_add_`, so a forward through it could change from run to run. experts4bit-qlora's Kimi-K3 bench on an RTX A2000 drifted from process to process this way. This affects MXFP4 prefill through these engines on NVIDIA GPUs. Decode (T = 1), the NF4 grouped GEMM, the int4-b32 GEMVs and the MXFP4 QLoRA training path are untouched; the last has the same pattern (#409, open). Upgrade if you compare runs or need reproducible prefill outputs. Prefill values move at the fp32-rounding level, one fixed summation order in place of a varying one, at 287–330 µs more per chunk on the A2000 (`gnf4.kernel.mxfp4-prefill-combine-ordered.a2000.2026-09-28`). No floor change for experts4bit-qlora.

- **The MXFP4 prefill combine adds in a fixed order, so repeated calls give the same bits.**
  `Mxfp4PipelinedGptOss._forward_prefill` summed each token's routed-expert outputs with
  `out.index_add_(0, rows, ...)`. On CUDA that accumulates with float atomics, and a token that meets
  two of its experts in one chunk has its terms added in whatever order the threads win. Replaying the
  combine at Kimi-K3 geometry (topk 16 of 896, 16 slots per chunk, width 7168) on the NAS RTX A2000,
  50 identical calls gave 50 different fp32 outputs at T = 6 and at T = 90, and 2 and 4 different
  bf16 outputs after the cast. The new `_index_add_ordered_` gives every `index_add_` call unique
  rows: pass `r` adds the `r`-th occurrence of each row. Each token's terms now land in ascending
  expert id, one fp32 rounding each, which is bitwise the sequential loop on CPU and on CUDA. The
  decode path (T = 1) is unchanged. It sums the k slots with `.sum(0)` and never used `index_add_`.
  In Kimi-K3's full forward on the same card (experts4bit-qlora#761's driver, 6-token prefill), three
  processes with this file were bit-identical at every one of the 92 MoE calls, and identical to
  `torch.use_deterministic_algorithms(True)` on the shipped file. Three processes on the shipped
  file differed from each other at 3 to 8 of the 92 calls, each time with identical inputs.
  **Cost:** the replayed combine takes 287 to 330 µs more per chunk (69 → 399 µs at T = 6, 67 →
  354 µs at T = 90, 139 → 462 µs at T = 512), for the sort, one host sync and one `index_add_` per
  pass. On a 6-token Kimi-K3 prefill that is at most about 0.2 s (arithmetic: at most 6 chunks
  per layer × 92 layers × 0.33 ms), against the 175 to 185 s the prefill takes on that card.
  **New tests:** `kernel/test_mxfp4_prefill_combine.py` (CPU and CUDA: bitwise equal to the
  sequential loop; 50 repeated CUDA calls bitwise identical) and
  `test_prefill_combine_is_ordered_and_reproducible` in `kernel/test_mxfp4_pipelined.py` (the
  engine routes its combine through the helper, and repeated prefill calls give identical bits).
  Found by experts4bit-qlora#761, where Kimi-K3's p(' Paris') moved from process to process on one
  build. (#408, #410)
- **#410's receipts are registered.** `bench/prefill-combine-a2000/` holds the kernel replay (`combine_repeat`,
  `combine_pr`), the GPU test run (28 passed on the A2000 at `f180045`) and the must-fail control, with SHA256SUMS.
  New claim `gnf4.kernel.mxfp4-prefill-combine-ordered.a2000.2026-09-28` (measured). `gnf4.open.issues` adds #409. (#411)

## 0.33.5 — 2026-09-28 — `kernel/int4_smallm.py` imports on the declared Python 3.9 floor (a postponed-annotations import; no kernel body change), a static CI guard that every shipped module holds the declared floor, and documentation, issue and PR templates and package metadata (the only other shipped-module edit is `gnf4_native/build.py`'s docstring)

- **`int4_smallm` imports on 3.9.** `requires-python` is `>=3.9` and the dependencies support it (torch 2.8, triton 3.4 ships cp39), but `int4_smallm.py:115` had `dot_bf16: bool | None` in a module-level signature without `from __future__ import annotations`, which raises `TypeError` at import below 3.10. The future import fixes it; `int4_b32.py` and `nf4_grouped.py` already pair it with `@triton.jit`. On an RTX A2000 the module's contract passes 9/9 interpreted and 9/9 compiled. **New guard:** `kernel/test_requires_python_floor.py` (in CI) reads `requires-python` and fails on grammar newer than the floor or on a PEP 604 annotation evaluated at import in a module without the future import; it fails on the unfixed module at exactly line 115. CI still runs 3.11 only; the guard is static. (#406)
- **The contributor process says what happens.** `AGENTS.md` §10, `CONTRIBUTING.md` and the PR template: the maintainer
  reviews every pull request, including the maintainer's own, and squash-merges it once the required checks are green; `ci` runs on
  a pull request only after `ready-to-merge` (or leaving draft), the private-marker guard on every push; a release is a
  GitHub Release on the tag (`publish.yml`'s trigger). CONTRIBUTING no longer asks for RTX 5090 runs (sm_120 is the
  primary serving target), records the 2026-07-22 MI300X confirmatory, drops the `out-of-scope` label the repository
  does not have, and names the pre-push hook; the hardware-wanted form now applies `needs-triage` like the other two.
- **Stale statements corrected.** The README: the K16 small-M route is experts4bit-qlora's default from its 0.36.2, not
  opt-in; `examples/dequant_tax.py` needs a repository checkout (the wheel ships modules only); the torch floor is
  stated; the retired split-K is the NF4 dot-pad GEMV's (K7), not the int4-b32 GEMV's. The fp8 solution page's Install
  paragraph and `llms.txt` no longer call the f32 compute path open (#319 closed in 0.33.0). `docs/STATUS.md` moves the
  K17 and K18 reads (closed, negative) to *What changed*. `docs/INDEX.md` points at the serving kernels' solution pages
  and lists `router_probe/`, `sycl/` and `kernel/ERRATA.md`. The int4 solution page names the small-M GEMM and the two
  opt-in GEMV variants with their public claims. `docs/KERNEL_CONTRACT.md`'s status note says which parts of the Gate-0
  record are design, not the shipped signature.
- **Research records annotated, not rewritten.** Dated notes on the MXFP4 seam map (its three STOP items resolved), the
  hybrid-tier architecture notes, the tolerance contract and the NVMe determinism pre-registration; `kernel/ERRATA.md`
  cross-lists the 2026-08-15 `registered_utc` erratum.
- **Metadata.** Trove classifiers name the CUDA environment, the audiences and the Python CI tests (3.11);
  `CITATION.cff`'s `url` is the package page. `gnf4_native/build.py`'s docstring said a failed native build falls back
  to the reference path; it raises, as `kernel/cpu_grouped.py` documents.
- The historical `## Unreleased` heading between 0.10.0 and 0.9.0 is renamed: that section (the `dgrad_kernel`
  default) shipped in 0.10.0, and there was no 0.9.1.

## 0.33.4 — 2026-09-24 — `kernel/cold_deadline.py`: the GPU cost carries a measured per-host link efficiency (`link_eff`, from `bench/calibrate.py`'s new single-copy probe, schema `gnf4-hybrid-calib/2`) and a consumer-passed per-call fixed term (`gpu_us_fixed`); a /1 blob is refused unless `link_eff` is passed explicitly (#400, #402, from experts4bit-qlora lane P66); lane P69's read: the factor is 0.873 / 0.960 on one gen 4 x16 RTX 5090 against 0.64 on another and 1.0 on a gen 3 x8 A2000 — per host, not per card class (#403); every other shipped module identical to 0.33.3

- **Lane P69 read (experts4bit-qlora #741, for #400): `link_eff` is a per-host measurement, not a 5090-class constant.**
  `bench/calibrate.py` at #402's commit, run twice on a rented gen 4 x16 RTX 5090 (host EPYC 7663), reads the 64 MB
  pinned copy at 20.58 / 20.72 GB/s back-to-back and 17.97 / 19.90 GB/s one at a time — `link_eff` **0.873 / 0.960**,
  against the registered [0.55, 0.75] from lane P66's census probe on another gen 4 x16 host (0.638, EPYC 7C13): P1
  REFUTED, P2 held, P4 (repeatability) held at 9.7 %. The two hosts' difference is stated, not explained. Receipt
  `bench/cold-engine/calib-5090-p69/`; claim `gnf4.calib.link-efficiency.5090.2026-09-24`; a test loads the blob.
  Nothing moves: `Costs.from_blob` already reads each box's own figure, which this read shows is the only correct place
  for it.
- **`kernel/cold_deadline.py`: the GPU cost gets a measured link efficiency and a per-call fixed term (#400, from
  experts4bit-qlora lane P66).** Scored against a real gather on an RTX 5090 (PCIe gen 4 x16), the bytes-over-link
  term under-predicted the transfer 1.57–2.02x: the consumer's pipelined gather runs at the box's SINGLE-copy H2D rate
  (14.72 GB/s probed, 14.44 implied) while the calibration's `b_link` is the 40-deep back-to-back rate (23.07); on a
  gen 3 x8 A2000 the two agree and the model read 0.97–1.02x. `Costs` gains `link_eff` (default 1.0 = the pre-#400
  model) and `gpu_us_fixed` (default 0.0; the consumer's own measurement of its path's fixed per-call kernels — P66:
  +10 launches, +2 copies per layer whatever the cold fraction, 24.7 µs/layer captured, 168 eager on that box), and
  `gpu_us` is `bytes / (b_link · link_eff) + bytes / b_vram + gpu_us_fixed`, still flat in rows. `Costs.from_blob`
  derives `link_eff` from the blob's new `b_link.h2d_64mb_single` probe (`bench/calibrate.py`, schema
  `gnf4-hybrid-calib/2`: the same 64 MB pinned copy one at a time, synchronized on each side, median of 10) and
  **raises on a /1 blob unless `link_eff=` is passed explicitly** — `bench/cold-engine/gate2/run_gate2.py` passes 1.0
  for its /1 receipts and says so. Every consumer that builds `Costs` by keyword keeps its numbers (the defaults are
  the old model to the bit; `test_the_defaults_reproduce_the_bytes_only_model`). Not yet in any blob receipt: the
  5090 figure is P66's census probe, not this script's — a registered probe on a gen 4 box follows. Still not
  modelled: PCIe contention, and the gather's per-row compute beyond the fixed term.

## 0.33.3 — 2026-09-24 — register, tests and repository tooling only (every shipped module behaves as in 0.33.2; only `kernel/int4_b32.py`'s two docstrings changed, to state lane B393's measured contract): lane P63's row-count-invariance kernel claims with `kernel/test_row_invariance_gpu.py` in CI; lane B393 read (#393 closed) and its cross-architecture correction (#398); #386's 2^31 boundary cases observed on CPU; the CI scripts shared with experts4bit-qlora are one file each

- **Row-count invariance registered from experts4bit-qlora lane P63 (#708), kernel first.** The lane read, on one
  RTX 5090 at Qwen3-30B-A3B's gate_up on the model's own activations and routing, whether a token's rows get the same
  bits alone (T = 1) and inside a 16-, 17- or 160-token call. Every registered prediction held.
  - **Row-invariant (EXACT):** `gemv_int4_b32` (above 64 SMs its split-K plan is N-only), the NF4 dot-pad decode GEMV,
    and `combine_rows`. Claims: `gnf4.kernel.int4-gemv-row-invariant.5090.2026-09-24`,
    `gnf4.kernel.nf4-dotpad-gemv-row-invariant.5090.2026-09-24` and
    `gnf4.kernel.combine-rows-row-invariant.5090.2026-09-24`.
  - **Reorder-class:** the grouped int4 GEMM against the GEMV, and the scalar NF4 GEMV under `GNF4_GEMV_DOTPAD=0`
    (split-K planned from the rows). Claims: `gnf4.kernel.int4-grouped-gemm-reorder.5090.2026-09-24` and
    `gnf4.kernel.nf4-scalar-gemv-splitk-reorder.5090.2026-09-24`.
  - **Every path was inside its own operand model's fp64 bound.** The census is in `kernel/receipts-p63/5090/`.
  - **New test:** `kernel/test_row_invariance_gpu.py` asserts the three invariant kernels with `torch.equal` on any
    CUDA part. It includes a control that must see a split-K change. It skips on CPU, and on the NAS RTX A2000 it
    passes 18 of 18 (`kernel/receipts-p63/a2000-tests/`).
  - **B393's end-to-end size, recorded as that lane asked:** `E4B_FUSE_COMBINE=0` against the default at T = 1 is KL
    1.18e-04 nats/token on the NF4 stack and 1.70e-02 on the int4 stack (7 of 160 argmax flips). This is added to the
    note of `gnf4.kernel.combine-rows-accuracy.5090.2026-09-23`.
  - **No kernel changed.**
- **Correction (2026-09-24): lane B393's cross-architecture statement is retracted.** The read said neither
  `combine_rows`' bits nor torch's own chain are the same on sm_86 and sm_120. That was inferred from per-case
  count differences between the lane's census and the A2000 rehearsal, not from comparing outputs.
  - **What refutes it.** The attribution diagnostic, which records a sha256 of every output, ran on a second RTX 5090
    (experts4bit-qlora P63's box). The fused output, torch's chain and the sequential sum are **bit-identical on the
    two architectures in 144/144 cases**, and `combine_rows` is the FMA slot-order sum on sm_120 too
    (`kernel/receipts-b393/5090-fma-attribution/`).
  - **What is left unexplained.** The lane box's own census disagrees with both hash-checked runs in 37 cases.
  - **Corrected in** `RESULTS-b393-combine-reduce-bitwise.md`, STATUS, the `combine_rows` docstring, the
    capabilities limitation and the claim note of `gnf4.kernel.combine-rows-accuracy.5090.2026-09-23`.
  - **What stands.** Outcome B, the accuracy contract and both claims' values.
- **Lane B393 read (#393 closed): `combine_rows` and `reduce_partials` carry an accuracy contract, not a bitwise one.**
  The lane was pre-registered in #396 and run on one RTX 5090 for $0.0299, with teardown proven. The census covered
  414 cases at the served shapes, and the result is outcome B for both kernels.
  - **Neither kernel is bitwise its torch chain.** `combine_rows` differs in 95/144 cases (392 of 9.07 M elements) and
    `reduce_partials` in 49/270.
  - **Both are within the error bound of a correct fp32 summation in every case,** at the same max ratio as the chain.
    The claims are `gnf4.kernel.combine-rows-accuracy.5090.2026-09-23` and
    `gnf4.kernel.reduce-partials-slot-order.5090.2026-09-23`.
  - **Attribution.** `reduce_partials` is bitwise the slot-order sum. A follow-up diagnostic on the NAS A2000 (sm_86)
    shows `combine_rows` equal bit-for-bit to the slot-order sum with a fused multiply-add. Its PTX has `fma.rn.f32`
    only (`kernel/receipts-b393/a2000-fma-attribution/`).
  - ~~**Found while reading it.** Neither the kernel's bits nor torch's own chain are the same across sm_86 and sm_120.~~
    **Retracted 2026-09-24** (see the correction entry above): output hashes show both are bit-identical on the two
    architectures. The accuracy bound holds on both.
  - **Docstrings corrected.** `combine_rows` said "fp32 in slot order, as the torch chain's is". Neither half held.
  - **Tests.** `test_combine_rows_matches_torch` and `test_reduce_partials_matches_torch` replace the whole-tensor
    `max|d| <= max|ref| * 2**-7` with the per-element bound. Under `TRITON_INTERPRET=1` the cast term is one full ULP;
    the interpreter's truncating cast was measured at 1.98× the half-ULP bound. The new
    `test_reduce_partials_is_the_slot_order_sum` asserts `torch.equal` on silicon.
  - **No kernel changed.** The end-to-end size is experts4bit-qlora#708's to measure, with `E4B_FUSE_COMBINE=0` as its
    control.
- **`kernel/test_offset_boundary_interp.py` gains five cases (#386).** KERNEL_CONTRACT listed these kernels as carriers
  of the int64 expert-base promotion covered by the boundary suite, and no boundary test called any of them. They are
  `host_gather._gather_rows`, the `mxfp4_pipelined` / `mxfp4_residency` slot gathers, and the `fp8_kv` T=1 and batched
  appenders.
  - **The gathers** multiply an int32 id or slot by `row_words`, a stride in int64 words, so they wrap at 2^31 words
    (16 GiB). An int32 wrap moves an address by 2^32 words, so each case spans ~32 GiB of address space. It is mapped
    `MAP_NORESERVE`: the heuristic overcommit check refuses a `torch.empty` that large on a 16 GB runner and does not
    charge this mapping. Resident memory stays a few hundred MiB. The verdicts are exact copies, plus an untouched decoy
    at the wrapped address for the two that write past the boundary.
  - **The fp8 appenders** are byte-addressed. Their cases check WHERE the bytes land: the true row dequantizes to the
    input, and the wrapped row keeps its decoy. The e4m3 rounding stays `test_fp8_kv_append.py`'s GPU-only bitwise
    gate. The public wrappers refuse CPU tensors, so the cases launch the kernels with the wrappers' arguments.
  - **Calibrated** in the CPU container (torch 2.8.0 / triton 3.4.0 / numpy 2.3.2). The whole file, 20 cases, passes
    on the shipped kernels. A copy with exactly the five straddling promotions removed fails all five new cases, each at
    the wrapped address (`kernel/receipts-386/interp/`, claim `gnf4.kernel.boundary-gathers-appenders.interp.2026-09-23`).
- **`docs/KERNEL_CONTRACT.md`** says where those carriers are covered. `gnf4.open.issues` drops #386. No kernel changed.
- **`scripts/check_capabilities.py` (shared with experts4bit-qlora): the serving position is read from STATUS's position
  section.** The serving-position WARN takes "the position" to be the newest `area: serve` claims STATUS quotes. It read
  the whole file, so a lane quoted under "What is open" counted too. Since 2026-09-23 that was P61's expert-GEMV cost
  split, a diagnostic read, and the rule warned on every experts4bit-qlora CI run.
  - **The fix.** It now reads only the text before STATUS's first `## What changed` heading, or the whole file when there
    is none. "What changed" records retired rows and "What is open" pending or diagnostic ones.
  - **Checked.** On experts4bit-qlora's register the position is then P58's 2026-09-22 rows, which the capability cites,
    so the warning clears without any data edit. The runtime repository's existing serving-position tests pass unchanged.
  - The rule is still the runtime role's only.
- **Four documents still called the fp8 paged kernel's f32 compute path open under #319**, although #319 closed in 0.33.0
  and the path has been `supported` since, measured on sm_86 and sm_120 (`gnf4.serve.f32-arms-ran-fp8`). They were
  `docs/SOLUTIONS.md`, `docs/INDEX.md`, the fp8 solution page's summary line and `AGENTS.md`. `AGENTS.md` also presented
  the retired `gnf4.open.f32-compute-modes-triton34` as current and called the capability `unsupported`. All four now
  match `docs/capabilities.json` and STATUS. 0.33.1's cleanup (#381) had fixed the capability, the README and the
  solution page body, but not these.
- **`scripts/check_system_manifest.py` is one file, shared with experts4bit-qlora** (now in `SHARED`). The two copies
  had forked by 734 diff lines: gnf4's had 31 rules and e4b's 39, and one check name enforced two different rule sets.
  - **How it picks its rules.** It reads its role from the manifest, the way `check_capabilities.py` does: the
    `packages` entry whose `package` is pyproject's name. It runs the rules for that role.
    - Both roles run every manifest-only rule.
    - The kernel role runs the kernel-first floor checks against its own pyproject version and LOCAL tags, and never
      touches the network.
    - The runtime role runs the consumer's `fast` / CI-pin checks.
    - Under `--sibling` each role checks the other's side of the contract.
  - **Strictness.** Where the copies differed, it keeps the stricter reading. It applies a rule found in only one copy
    to both roles wherever the rule means something in both.
  - **Parity.** Old and new copies give identical verdicts on both repositories' `main`, in every CI form. 152 mutation
    runs found no case where an old copy failed and the new file passed. 36 runs fail only under the new file; these
    are rules that now apply here, and both `main`s pass them.
  - **Newly checked here.** The `schema_version` key; an import name with no module file; an empty `why`; duplicate
    ownership ids; whitespace-only invariant fields; and, under `--sibling`, the runtime's kernel-pinning extras and its
    ownership list.
  - **Refused as ambiguous.** A bare two-part range such as `"0.37"`. The kernel's old copy read it as `0.37.*` and the
    runtime's as exactly `0.37.0`.
  - **API and CI.** `current_record` is renamed `current_kernel_record`, and `check_dependency_floor.py` imports the new
    name. The runtime's `current_record` is a different function. CI now runs the check with `--require-tags`: the
    discoverability job already fetches the tags, so the floor-vs-tag comparison can no longer be silently skipped.
- **`scripts/check_readme_claims.py` is one file, shared with experts4bit-qlora** (now in `SHARED`; 12 shared files).
  The two copies had forked by 399 diff lines. The unified file reads its role through
  `check_system_manifest.system_role` and reads the claim-id namespace from the register itself.
  - **Shared rules.** Headline numbers must be the register's current values, cited ids must exist, and an inactive id
    may appear only on a line that says so. Both roles apply these.
  - **Per-role settings (`PROFILES`).** Where the copies still differ, each role keeps its own setting, and each
    setting carries the reason in a comment. For all but one, switching to the other role's value either fails that
    repository's `main` or lets through an input its old copy failed. The runtime's exemption for anchored documents
    is kept by choice: a finding there could only be fixed by editing an anchored file.
  - **Now also checked here.** A results row must have a result column. Ids cited as `<code>` or as link text are
    checked like backticked ones. The line must name the id's own status. The status-word test ignores URLs, HTML
    comments and bare ids, so an id such as `gnf4.retired.x` cannot vouch for itself. `docs/SOLUTIONS.md` is covered.
    The manifest is required, and without it the check exits 2.
  - **Parity.** 110 mutation rows across both repositories give 0 cases where an old copy failed and the new file
    passed. On `main` and on the v0.33.2 tag, old and new give the same exit code. CI's test step passes 124/124
    unchanged.
- **`scripts/check_change_impact.py` and `scripts/check_dependency_floor.py` are one file each, shared with
  experts4bit-qlora** (both now in `SHARED`; 14 shared files, every CI script both repositories carry except the
  per-package `wheel_smoke.py`). Each reads its role through `check_system_manifest.system_role` and keeps the settings
  that still differ in a commented `PROFILES` dict.
  - **Change impact.** Both roles now diff against `git merge-base BASE HEAD`, which is this copy's rule.
    - A branch behind its base is no longer charged with what landed on the base since it forked. The runtime's old
      copy diffed against the base itself, and so both blamed such a PR for a claim change it never made and passed one
      whose missing companion the moved base happened to supply.
    - Untracked files count as added.
    - The contract is read in either shape, and every class a trigger reports must be named in it.
    - A claim's `unit` change is now a measured-result trigger alongside `status` and `value`.
    - The new-module, new-`@triton.jit` and layout-constant triggers stay kernel-only.
  - **Dependency floor.** The kernel-floor statement rule reads both copies' forms in both roles, over the union of both
    copies' documents: `requires X`, `≥`, `ci.yml`, all of STATUS and the documents INDEX lists under "Current". The
    floor's source, the historical-line markers, the anchored-document exemption and the consumer-version pins stay per
    role.
  - **Parity.**
    - 127 mutation rows. The one where an old copy failed and the new file passes is the merge-base false positive
      above.
    - 644 historical PR ranges, with no weakening wherever the new file can run. Ranges from before the manifest existed
      exit 2, because the file cannot tell which package it is there.
    - On both `main`s, every CI form gives the same exit code and findings. This repository's checker suite passes
      124/124 unchanged.
- **`gnf4.open.issues` and STATUS list #393** (filed 2026-09-23): `combine_rows` has no bitwise contract, and
  experts4bit-qlora runs it by default. The register had said the open issues were #60 and #71 only.
- **Lane B393 registered (#393): are `combine_rows` and `reduce_partials` bitwise equal to the torch chains they
  replace?** Both are tested only to a `2**-7`-relative tolerance.
  - **Why it matters.** experts4bit-qlora runs `combine_rows` on every MoE layer by default, and its call site says
    the fused path takes "the same order and roundings".
  - **The census.** `kernel/b393_bitwise_census.py` compares each kernel with the verbatim chain and with a strictly
    sequential sum, in bf16 ULPs. It covers every served family's `(top_k, hidden)` at T = 1/16/17/64, and split-K
    factors 2–16. `kernel/test_b393_census_helpers.py` checks the instrument on CPU in CI.
  - **The pre-registration.** `kernel/PREREG-b393-combine-reduce-bitwise.md` gives the decision rule: bitwise, a
    bounded reorder-class, or a defect.
  - **Why the GPU.** An interpreter dry run executed every case but is not a reading: the interpreter's own bf16 cast
    rounding puts about half the elements 1 ULP off.
  - **A rehearsal changed the metric before registration** (disclosed there, with its receipt in
    `kernel/receipts-b393/a2000-rehearsal/`, NOT a reading).
    - It ran on the NAS RTX A2000. `combine_rows` differed from the chain by up to 36 bf16 ULP near cancellation,
      while staying within the fp32 summation bound. A "≤ 1 ULP" rule would have called correct arithmetic a defect.
    - The correct/defect line is now accuracy against the exact (fp64) sum: `bound_ratio <= 1` means a correct fp32
      sum in some order.

## 0.33.2 — 2026-09-23 — documentation, register data, tests and repository tooling only (every shipped module identical to 0.33.1): the claims register has ONE schema, shared with experts4bit-qlora; lane B374 observes the word-addressed decode routes (wide loads, and dot-pad, the default at its census shapes) past their own 2^31 boundary on an RTX 5090, closing #374; #386 opened

- **`scripts/check_claims_register.py` and `docs/claims-schema.md` are one file each, byte-identical in both
  repositories** (both now in `SHARED`). The two copies had drifted into two schemas that refused each other's data (14
  findings one way, 38 the other). The converged rules, in `docs/claims-schema.md`:
  - **Locations.** An evidence path or a `quoted_in` entry is `path` or `path#anchor`. The path is a file in the git
    tree at HEAD, never a directory, annotation or glob. The anchor is `L<n>` / `L<n>-L<m>`, or the anchor
    **github.com renders** for a Markdown heading, so every location is a working link. The checker's anchors match
    github.com's on all 371 headings of both repositories' READMEs, CHANGELOGs and docs.
  - **Evidence** is a location, `{"url"}` (an issue or pull request of a system repository), or
    `{"repository": <package>, "path": <location>}` (resolved in a `--sibling` checkout). A public-run row's FIRST
    entry is a location, because the consumer site links it.
  - **Successors** are direct and named back. `superseded_by` names the active row itself, with no chains, and that
    row lists it in `supersedes`. A retired row may name its restatement.
  - **The file is closed.** Unknown row fields and top-level keys are findings, and `area` / `tier` / lane fields take
    only their values.
  - The licence, fingerprint, date and placeholder rules are the union of both repositories' old rules.
- **Tests.** One test file, identical in both repositories, produces every rule's failure. A mutation sweep disabling
  each of 32 rules in turn was caught every time.
- **This register's migration.**
  - `{"path", "section"}` objects became `CHANGELOG.md#<anchor>` locations. The note on `gnf4.kernel.dgrad`'s entry
    moved to its `notes`.
  - URL strings became `{"url"}`, and `gnf4.open.issues`'s bare tracker URL became #60 / #71 / #374.
  - `kernel/receipts-m3/` became its index `m3_manifest.txt`.
  - Heading-prefix quotes became anchors.
- **A defect the migration found.** K17's and K18's `{"section": "Unreleased"}` evidence had been resolving, under the
  old prefix rule, to an unrelated historical `## Unreleased` heading 1,400 lines down. Both now name the 0.33.0 entry
  that carries them.
- **CI** now resolves the cross-repository evidence in experts4bit-qlora's `main`, where before it was only listed as
  SKIP.

- **`kernel/test_offset_boundary_words_gpu.py` and `kernel/PREREG-b374-word-boundary-gpu.md` (#374).** The wide-load and
  dot-pad NF4 decode routes address the stack in 32-bit words, so they wrap at 2^31 words (8 GiB of packed bytes), and
  `test_expert_offset_boundary.py`'s byte geometry never reaches that. Dot-pad has been the default decode route on
  >= 160-SM parts since M3, and no test had put it past its boundary.
  - **The test.** A real 16 GiB device buffer puts the target expert past 8 GiB and a decoy at the int32-wrapped address.
    A wrap is therefore a detectable misread, not a fault.
  - **The cases.** Four: wide split 1 and 4, dot-pad and dot-pad split-K at the census gate_up shape. Each asserts its
    route, and each is skipped legibly below 17.5 GiB free. The pure geometry check runs in CI everywhere.
  - **The lane.** B374, one RTX 5090 at <= $0.66, runs the file against the shipped kernels (P1: all pass) and against
    a copy with all SIX eid promotions removed (P2: all fail).
  - **Why six.** The dot-pad kernels promote in the load itself (`tl.load(eids_ptr + g).to(tl.int64)`), so the four
    `eid = eid.to(tl.int64)` lines alone would leave dot-pad promoted and calibrate nothing.
- **Lane B374 read (2026-09-23, RTX 5090): P1 and P2 both hold, and #374 is closed.**
  - **P1.** On the shipped kernels (0.33.1 at `94a9ff4`), all 4 cases pass, none skipped.
  - **P2.** On the copy with the six promotions stripped, all 4 fail by reading the decoy at the int32-wrapped
    address, with no faults. Wide: rel 1.467 vs the true tile, 1.822e-03 vs the decoy. Dot-pad: 1.405 / 2.408e-03.
  - **Where it is recorded.** `kernel/RESULTS-b374-word-boundary-gpu.md`, receipts in `kernel/receipts-b374/5090/`,
    claim `gnf4.kernel.word-boundary-wide-dotpad.5090.2026-09-23` (measured). The run cost $0.0354 and its teardown
    is proven.
  - **Correction.** `gnf4.kernel.expert-offset-boundary.5090.2026-09-05` gains a note: its wide and dot-pad arms
    straddle 2^31 bytes, not their own boundary. Its value and its other routes stand.
  - `gnf4.open.issues` drops #374 and adds #386. KERNEL_CONTRACT had said the boundary suite covers "each
    carrier", but it never calls the gathers (`host_gather`, `mxfp4_pipelined`, `mxfp4_residency`, all
    word-addressed) or the `fp8_kv` appenders. Their promotion is correct by inspection and untested past 2^31.
    The sentence now says so. No kernel changed.

## 0.33.1 — 2026-09-23 — documentation and repository tooling only (every shipped module identical to 0.33.0): the open-issue list and #319's closure corrected across README, STATUS, the register, the capabilities and the solution pages; the CI scripts shared with experts4bit-qlora start to become one file

- **`scripts/check_shared_tooling.py`** (new, byte-identical in experts4bit-qlora): `SHARED` lists the scripts that are one
  file in both repositories. Nine of the thirteen same-named scripts had forked, so one check name enforced two rules; the
  four already identical, the two reconciled here and the checker itself are in `SHARED`. Without `--sibling` it checks
  every listed path exists; with `--sibling` it refuses a self-comparison, a sibling outside the system, a shared file
  missing there and any differing byte, and lists the scripts still forked as NOTEs. This repository is upstream for
  shared tooling (kernel-first, as for the manifest); the consumer's CI compares its copies with this `main`.
  `kernel/test_check_shared_tooling.py` produces every failure the check claims and asserts it is detected.
- **`scripts/check_readme_links.py`** now derives the README tag pin from `CHANGELOG.md`'s latest `## <version> — <date>`
  heading cross-checked against `pyproject.toml` (experts4bit-qlora's rule). The old copy read `pyproject.toml` alone, so a
  version bump without its CHANGELOG section passed; it is now refused (calibrated on this repository's files).

- **Docs: #73 and #58 were still listed as open** in README, STATUS, the `gnf4.open.issues` claim and the NVMe solution
  page. #73 was fixed in 0.12.0 (#74/#76/#79: 1113 → 56.8 ms per layer on real K3 bytes, 78% of device); #58 was answered
  by its own trace (six of eight calls per layer are cache hits, 0.02 s/step; the stall is #60). The claim also still
  named #319, closed in 0.33.0. The open list is now #60, #71 and #374 (#353 closed the same day by experts4bit-qlora#697); the claim's previous text is kept in its notes.

- **Docs: #319's closure had not reached three places.** `fp8-paged-attention-f32-compute` in `docs/capabilities.json`
  still opened with "Open, #319 (claim `gnf4.open.f32-compute-modes-triton34` …)" and still advised gating lanes with
  `-k "f8dot or pf8"`, which excluded exactly the mislabelled arms; the fp8 solution page's GPU example called the f32 path
  "open under #319"; and the README's reproduce block still ran `test_fp8_paged_attn.py` with that filter. All three now say
  #319 is closed and cite `gnf4.serve.f32-arms-ran-fp8`. Found by the consumer site's claim-reference check, which refuses a
  retired id presented without the word "retired".

- **`scripts/check_capabilities.py` is one file in both repositories** (added to `SHARED`). This repository's copy was a
  strict subset of the consumer's; the union adds the consumer's `training_support` cross-reference (inert here: this
  schema admits no such key) and its serving-position rule, which is now gated on the repository's role in
  `docs/system-manifest.json` instead of silently never matching because of a hard-coded `e4b.` id prefix. The rule
  assumes one serving position per repository and would warn falsely here (two false warnings measured when the prefix
  was derived and the gate absent). `kernel/test_check_capabilities_role.py` pins the gate from this side.

## 0.33.0 — 2026-09-23 — two opt-in int4-b32 GEMV variants, both exact and neither a default (K17 `fused_reduce=True`, K18 `gemv_int4_b32_grouped`); #319 was a mislabelled test arm, not an f32 kernel defect; #87's int64 expert-offset promotion is now guarded by a CPU test CI runs

- **K18: `int4_b32.gemv_int4_b32_grouped(xq, xs, packed, scales, eids, N, K, part=None, out=None, mt=4)` — the split-K
  int4-b32 GEMV with each program serving up to `mt` rows of ONE expert, so the expert's weight slice is loaded once per
  program instead of once per row.** New kernel `_gemv_int4_b32_grouped`: grid `(cdiv(N, BLOCK_N), R, SK)` (the served
  GEMV's, from the same `_plan`); each program derives its tile of the call's expert-major tiling in-register from the `R`
  expert ids (`tl.histogram` over `next_pow2(E + 1)` bins, `tl.cumsum`, per-expert rank — no sort, no extra launch, no
  host sync, capture-legal); rows are computed with the served GEMV's per-row arithmetic and their fp32 partials stored at
  the ORIGINAL row index, so the served `reduce_partials` runs unchanged and the result is `torch.equal` to
  `gemv_int4_b32(..., fused_reduce=False)`. Distinct from `_gemm_int4_b32_grouped` (16-row MMA tiles, no split-K), which
  P7 measured 1.92×/1.28× slower than this GEMV at decode. Pre-registered (`kernel/PREREG-k18-grouped-expert-gemv.md`):
  P1 bitwise identity, P2 ≥ 0.5 ms/step saved on experts4bit-qlora P60's recorded Qwen3-30B-A3B B=16 routing (where
  repeated rows cost 0.92 ms/step), P3 no regression beyond +3 % at R = 8/16. **Read on the RTX 5090 2026-09-22
  (`kernel/RESULTS-k18-grouped-expert-gemv.md`, lane `k18-5090-1`, $0.1269): P1 HOLDS (0 of 256 replay checks differ);
  P2 REFUTED — grouped 9.689 against served 6.520 ms/step (1.49×, 3.17 ms slower); P3 REFUTED — 1.00–1.65× at R = 8/16,
  worst where every row is a distinct expert and nothing can be shared.** Decision rule `P1 ∧ ¬P2` → exact-and-not-faster,
  not a lever: it stays dormant as the evidence, nothing routes to it. Register row
  `gnf4.kernel.k18-grouped-expert-gemv.5090.2026-09-22`. The read also withdraws P60's reading of its 0.92 ms dedup gap as
  weight re-streaming (sharing the loads while keeping every row's arithmetic did not recover it). `GROUPED_MT_DEFAULT = 4`; `GROUPED_E_MAX = 4095` bounds the histogram at 16 KiB and
  the wrapper refuses larger `E` with `UnsupportedShapeError` before the launch (KERNEL_CONTRACT's feasibility table).
- `kernel/test_int4_b32_grouped_interp.py` (bitwise vs the served GEMV: one row, all-distinct, one expert across many
  tiles, skewed, non-power-of-two `R`, ragged `N`, `SK > 1`, `mt` ∈ {1, 2, 4, 8}; compiled adds Qwen3-30B-A3B's expert
  shapes at R=128 and a CUDA-graph replay; the `GROUPED_E_MAX` refusal) — named in `ci.yml`'s interpreter job and
  guarded in `conftest._INTERP_FILES`. `kernel/test_expert_offset_boundary.py` gains an `int4_b32_grouped` case: 2 MiB
  per expert, experts 1023/1024 straddling 2^31, bitwise vs the served GEMV and within tolerance of `dequant_int4_ref`.
  `kernel/k18_bench.py` and `kernel/k18_reduce.py` are the lane's instruments (deliberately not in the wheel); receipts
  in `kernel/receipts-k18/5090/`.
- **K17: `gemv_int4_b32(..., fused_reduce=True)` / `GNF4_GEMV_FUSED_REDUCE=1` — the int4-b32 GEMV can fold its split-K reduce into
  its own launch (fp32 partials, `acq_rel` atomic counter per (row, column block), last arriver sums in split order, casts once;
  `gemv_counter_len` sizes the `cnt` workspace; `cnt`/`out` allocated when not passed). OFF by default.** Pre-registered
  (`kernel/PREREG-k17-fused-splitk-gemv.md`, #372) and read on the RTX 5090 2026-09-21 (`kernel/RESULTS-k17-fused-splitk-gemv.md`,
  lane `k17-5090-1`, $0.0888): **P1 bitwise identity HOLDS** on all 24 shape × R rows (interpreter 197/197, compiled 27/27, the
  counter reads zero after 800+ graph replays); **P2 REFUTED** — at R=1 the fused path saves 2.04 µs on `expert_gate_up`, 0.87 on
  `attn_kv` and ≤ 0.02 µs on the other four shapes (both paths 6.20 µs), so the removed launch was hidden in the graph, not on the
  critical path; **P3 HOLDS at the slow end** (fused/two-launch 1.094 / 1.061 at R=128 on the expert shapes; the attention shapes
  6–12 % slower there, unregistered). Decision rule `P1 ∧ ¬P2` → ships opt-in; no R at which it is a default. Register row
  `gnf4.kernel.k17-fused-splitk-gemv.5090.2026-09-21`. `_gemv_int4_b32`'s signature gained `cnt_ptr`, `out_ptr`, `FUSED_REDUCE`
  (constexpr); with `FUSED_REDUCE=0` the kernel body is byte-for-byte the shipped one.
- `kernel/test_int4_b32_fused_reduce_interp.py` (named in `ci.yml`'s interpreter job and guarded in `conftest._INTERP_FILES`),
  `kernel/k17_bench.py`, `kernel/k17_reduce.py` (campaign instruments, deliberately not in the wheel).
- **`kernel/test_fp8_paged_attn.py`: every shape arm now NAMES its compute mode, and a new test asserts
  the kernel's own tally per arm** (#319). `_modes()` built its two f32 arms as `("split", {})` and
  `("packed", {"pack_heads": True})` — no `compute` key. That was correct only while an unset `compute`
  meant f32; since RESULTS-m3-default-on the default is capability-conditional and `_compute_default`
  returns **fp8 on sm_89+**. So on every Ada/Hopper/Blackwell card those arms have been running the
  **fp8** kernel, while `_close` judged them at the **f32** tolerance (2e-2) because it reads the
  tolerance off the arm's *name* — the fp8 path's own envelope being 1.5e-1. Measured on an RTX 5090
  (`compute_counts()` after one call per arm = **`{'f32': 0, 'fp8': 4}`**; `split` and `f8dot` return
  byte-identical tensors, as do `packed` and `pf8`). The 27 failures that card reported for the f32
  modes were the fp8 path's documented q/p rounding (relative Frobenius 0.049, exact at T=1) checked
  against a tolerance written for a kernel that was not running. An RTX A2000 passes the identical
  suite on the identical torch 2.8.0+cu128 / triton 3.4.0, because sm_86 has no fp8 MMA to default to.
  `test_modes_run_the_kernel_they_name` holds it shut: both paths return a plausible tensor, so the
  tally is the only witness. The claim `gnf4.open.f32-compute-modes-triton34` is **retired** (kept so
  the retraction is findable) and replaced by `gnf4.serve.f32-arms-ran-fp8`.

- **`fp8_paged_attn`: the f32 split path's dot precision is a stated arm, not an inherited one**
  (`GNF4_ATTN_F32_PRECISION` = `tf32` (default, unchanged behaviour) | `tf32x3` | `ieee`; an
  unrecognised value raises). Its two dots took fp32 operands and passed no `input_precision`, so what
  they computed was whatever Triton picks per architecture. Measured on the A2000 — the class where f32
  IS the serving default — at B=25 T=4096 H=32/8 D=128: `tf32` 0.015625 worst error (one bf16 output
  ULP) at **77.9 GB/s**; `tf32x3` **exact** at 39.5 GB/s (0.51×); `ieee` exact at 4.5 GB/s (0.06×), and
  in the emitted PTX `ieee` carries **no `mma.sync` at all** — 1045 `fma.rn.f32`, off the tensor cores
  entirely, below the 4.8 GB/s occupancy-starved first version this kernel replaced. #319's suggested
  remedy was to pin `ieee`; it is priced here and refused as a default. **This knob is not a fix for
  #319 and is not offered as one.**

- **`head_dim` 256 is covered in EVERY mode** (#324, the half that was still open). The issue asked for
  it and only the fp8 half got a test; the f32 packed kernel has no pre-launch fit model, only the
  `OutOfResources` catch, and that catch had never been exercised. The new case reproduces #324's
  numbers on the A2000 to the byte — `Required: 148480, Hardware limit: 101376` — warns once, remembers
  the geometry in `_PACKED_UNFIT`, and returns the split kernel's result, which matches the oracle.

- **#87 closed: the int64 expert-offset promotion is guarded by a test CI can actually run** (#373). Every
  `@triton.jit` body was audited from the installed 0.32.1 wheel source and all expert-id and row carriers promote before
  the stride product, so no kernel changed. What was missing was a check that could fail: both boundary suites need CUDA
  and ~2.3 GiB of device memory, so they skip in full on every runner, and a port has dropped the promotion before
  (#205). `kernel/test_offset_boundary_interp.py` straddles 2^31 on CPU under `TRITON_INTERPRET=1` (15 cases, ~42 s, a
  new `ci.yml` step), with the wrapped and correct offsets both inside the mapping so a wrap misreads a decoy tile instead
  of faulting. Falsified per module with the promotion removed: `nf4_grouped` 7 failed, `mxfp4_grouped` 3, `int4_b32` 2.
  Two corrections recorded in `docs/KERNEL_CONTRACT.md`: the Triton interpreter **does** wrap int32 offset arithmetic
  (NEP 50; the 0.14.0 entry saying it cannot is superseded, and `test_interpreter_arithmetic_still_wraps` pins it), and
  the wide-load and dot-pad routes are word-addressed, so they wrap at 8 GiB of packed bytes, not 2 GiB — the GPU
  suite's wide and dot-pad arms are built on the byte geometry and do not straddle their own boundary.

## 0.32.1 — 2026-09-19 — the `auto` LoRA-delta rule is STRUCTURAL (pad unless the padded block would not fit): P46 read the 4× flop-waste guard as the defect behind the consumer's launch-bound training step

- **`nf4_qlora.lora_delta_grouped`: the `auto` rule is now STRUCTURAL — pad unless the padded block would not fit** (P46 read,
  experts4bit-qlora `bench/p46/RESULTS-p46.md`, run `p46-qwen3lora`, RTX 5090, Qwen3-30B-A3B at the field recipe). The shipped 4×
  flop-waste guard sent ≥ 85 % of the adapter calls to the per-expert loop on every step; the padded `bmm` path forced on trained
  the same tokens to the same loss (held-out Δ +0.0007 nats, median per-step |Δ| 0.0024, the 0.05 band) at the same peak VRAM
  in **4.22 s/step against 24.46** (0.173×; 365 vs 62 tok/s). The loop is launch-bound and the flops padding wastes are
  rank-r matmuls, so waste was the wrong quantity to guard. `auto` now pads unless `G · max(rows) · (K + N) · itemsize`
  exceeds `NF4_QLORA_PAD_BYTES_LIMIT` (default 2 GiB); `NF4_QLORA_PAD_WASTE_LIMIT`, when SET, re-arms the old ratio guard on
  top; `LORA_PAD_WASTE` records the last / max waste ratio and the padded bytes for the census. `grouped_mm` stays opt-in
  (torch 2.8's `_grouped_mm` is sm_90-only — the 5090 refused it, recorded). **The consumer's training position does not move
  from this entry**: experts4bit-qlora re-runs its field-recipe head-to-head (tp4 box B) on this cut and quotes from that receipt.

- **`nf4_qlora.lora_delta_grouped`: the adapter delta's path is a recorded choice** (P46, experts4bit-qlora
  `bench/p46/P46-PREREG.md`). `NF4_QLORA_LORA_PATH` = `auto` (the shipped rule, unchanged: padded bmm below the padding-waste
  limit, the per-expert loop above) | `padded` | `loop` | `grouped_mm` (two `torch._grouped_mm` calls over the jagged
  groups with cumulative offsets — no padding, no per-expert Python; CUDA/bf16; refuses with the reason where torch has no
  kernel for the part, never a silent fallback); `NF4_QLORA_PAD_WASTE_LIMIT` overrides the 4× guard; `LORA_PATH_STATS`
  counts calls per path so a training census can prove which path served a step. Why: experts4bit-qlora's P45 census read
  ~273k per-expert `aten::mm` per optimizer step on Qwen3-30B-A3B's field recipe — `auto` taking the loop under router skew
  — with the GPU 10.8 % busy. No default changes here; the arms that decide one are registered on the consumer side.

- K16 P5 read in the consumer (2026-09-19, experts4bit-qlora `k16-p5`): the small-M route saves 1.06 ms/step on the B=16 Qwen3-30B-A3B step on the 5090 (bf16 GEMM family −2.35, `_gemm_int4_b32_smallm` +1.30); **P5 holds** and experts4bit-qlora 0.36.2 makes the route its `auto` default. The claim row, `kernel/RESULTS-k16-smallm-int4-gemm.md` and `docs/STATUS.md` carry the read; no kernel code changes. P4 (single-scale control) remains untested.

## 0.32.0 — 2026-09-19 — K16: a Marlin-class small-M int4-b32 GEMM for the attention projections ships as `int4_smallm`; read on the RTX 5090 (P1–P3 hold, P4 untested, P5 pending); the consumer routes to it opt-in

### K16 — a small-M int4-b32 GEMM for the attention projections (experimental; the consumer routes to it OPT-IN only)

- `int4_smallm.gemm_int4_b32_smallm(x [M<=16, K], packed [N, K//2], scales [N, K//32]) -> [M, N] bf16`, one launch:
  in-register int4 dequantisation with the per-32-block scale applied inside the tile, bf16 tensor-core MMA over
  K chunks of 128–256 (four to eight scale blocks per dot instead of one), split-K across programs with the
  reduction fused into the same launch (the last-arriving program of a column block sums the fp32 partials in
  split order and stores bf16). Activations stay bf16 — the arithmetic is the dequant-then-GEMM path's without
  materialising the weight. `plan_smallm` legalises (BLOCK_N, KC, SK) for a shape and refuses what the format
  cannot express; `smallm_workspace` preallocates the partial buffer and the per-column counters so the launch
  is capture-legal. Under `TRITON_INTERPRET=1` the dot runs with fp32 operands (numpy has no bf16 dot); the
  compiled suite owns the bf16 numerics.
- Pre-registered as lane K16 (`kernel/PREREG-k16-smallm-int4-gemm.md`): the kernel K15 pointed at, with Marlin's
  6.37 / 8.28 µs on `q_proj` / `o_proj` at M=16 as the target (P1 ≤ 1.4× of it; P2 beats the bf16 dequant path;
  P5 ≥ 0.4 ms/step at B=16 once routed). Correctness suites: `kernel/test_int4_smallm_interp.py` (interpreter
  fp32-dot on CPU; the same file compiled on a GPU). A2000 pilot receipt `kernel/receipts-k16/a2000-pilot.*`
  (sm_86: 2.21× / 2.41× over bf16 on q/o_proj; not the registered class).
- **The 5090 lane read (2026-09-19, `kernel/RESULTS-k16-smallm-int4-gemm.md`, rows `kernel/receipts-k16/5090/`):**
  `q_proj` 6.35 µs (bf16 dequant path 10.37, K14 grouped GEMM 12.56), `k_proj` 4.37 (6.23), `v_proj` 4.49 (6.29),
  `o_proj` 6.39 (18.61, K14 20.73); launch floor 4.61 µs; relative error 0.003 against the bf16 reference. **P1 holds**
  (1.00× / 0.77× of K15's Marlin rows against a ≤ 1.4× bar), **P2 holds** (1.63× / 2.91× over the bf16 path), **P3
  holds** (k/v faster than bf16, launch-bound); **P4 NOT TESTED** (no single-scale control arm in the bench — an open
  item, not a pass); **P5 pending** the consumer route. Decision rule → the kernel-level claim is registered as
  `measured` (`gnf4.kernel.k16-smallm-int4-gemm.5090.2026-09-19`) and the consumer route is opened opt-in
  (experts4bit-qlora#578, `E4B_ATTN_INT4_SMALLM=1`). **Nothing in this package routes to it on its own.**

## 0.31.0 — 2026-09-18 — batched int4 decode plans split-K from the row count; two pre-registered kernel lanes reported (K14 refuted, K15 comparator)

**Batched decode through the int4-b32 expert GEMV gets a plan chosen for the
batch it is in.** `int4_b32._plan` sized split-K from `N` alone, so at large
row counts every expert projection ran a configuration chosen for a batch it
was not in and paid the partials reduce to do it; the plan now takes the
activation-row count and the SM count, as the NF4 sibling planner always has.
Affects batched decode (`R >= 16` activation rows, i.e. `B * top_k` through
experts4bit-qlora's collapsed decode forward) on NVIDIA parts with **64 SMs or
fewer** under Linux; B=1 decode, which calls this GEMV at `R = top_k` (4 or 8
for every shipped MoE), returns exactly the previous plan on every card, and
so does every part with more than 64 SMs (the sm_120 serving class included).
Prefill, training, the NF4 grouped GEMM and the MXFP4 GEMV are unchanged.
Upgrade if you serve batched int4 decode on an A2000/A5000-class card; no
action otherwise. A minor release because split-K changes the grouping of the
fp32 partial sums where it engages: within one box the plan is a pure function
of `(N, K, R)`, but anything asserting bitwise equality *across* boxes must pin
`sk` rather than plan it. No API removed; `_plan(N, K)` still means decode. The
consumer floor does not move — experts4bit-qlora's `[fast]` extra stays at
`grouped-nf4-gemm>=0.30.0`; its CI pin may move to this release's commit.

### The int4-b32 split-K planner takes the row count (#357, #358)

- `_plan(N, K, R=1, sm_count=128)`: for `R >= SPLITK_R_FLOOR` (16) on parts
  with `sm_count <= SPLITK_R_TERM_MAX_SMS` (64), split-K is sized so about
  `SPLITK_TARGET_BLOCKS_PER_SM` (8) blocks per SM are resident and collapses to
  `sk = 1` — no reduce launch at all — where the grid alone covers that. `sk`
  is non-increasing in `R` and never above the N-only value, so a `part`
  buffer preallocated from a plan at another `R` still fits.
- **Measured** (`gnf4.serve.int4-b32-splitk-row-term.a2000.2026-09-10`;
  `bench/int4/RESULTS-sk-r-sweep.md`, harness `bench/int4/sk_sweep.py`,
  receipts `bench/int4/rows/sk_*.json`): RTX A2000 (sm_86, 26 SMs), CUDA-graph
  replay, full cost including `reduce_partials`, 48 cells over the qwen3_moe /
  granitemoe / olmoe `gate_up` + `down` shapes at `R = 1..128`. The N-only rule
  costs 1.136× the per-cell optimum, the R-aware rule 1.011×, and it is never
  slower than the N-only rule on any cell; 1.102× at `R = 16` rising to 1.145×
  at `R = 128` summed over the six shapes, up to 1.305× on one shape
  (qwen3_moe `down` at `R = 128`, where the reduce is not launched).
- **The floor is the safety argument, not a tuning.** B=1 decode does not
  reach this GEMV at one row — `hot_residency`'s singleton branch calls it once
  per projection at `R = top_k` — so an R term without a floor would have moved
  the *licensed* serve configuration (olmoe `gate_up` 16 → 8, qwen3_5_moe 16 → 8
  and 8 → 4) as a side effect of a batch optimisation. `SPLITK_R_FLOOR = 16`
  clears every shipped `top_k`; `kernel/test_int4_b32.py` pins `R < 16` to a
  verbatim copy of the old rule across every row count below the floor and
  every SM count, re-derives the worst-cell bound (`SK_R_BOUND = 1.07`;
  measured 1.064×) from the receipts, fails if a model with `top_k >= 16` is
  added, and checks the monotonicity above.
- **Gated to the SM class it was measured on (#358).** P39 (box 1, RTX 5090,
  128 SMs; experts4bit-qlora#533) ran the R-aware plan against the N-only one
  at B=16 on an artifact-pinned pack and read NEW/OLD = 1.0064 / 1.0063
  (self-pair spread 0.0005): no step-level gain and a small real regression —
  on 128 SMs the rule collapses `sk` to 1 at `R = 128` where the old `sk = 16`
  was worth more than the reduce it saved. Parts above 64 SMs keep the N-only
  plan at every `R` until a sweep on that class sets its own target. The
  mechanism stands; the constant does not transfer across SM classes.
- **MXFP4 is measured and deliberately unchanged.** `gemv_mxfp4_b32` shares
  the planner and the grid, but on its e2m1 loop the int4 rule regressed two of
  32 cells by 15–17 % (`bench/int4/mx_sweep.py`, `rows/mx_*.json`): split-K
  keeps earning to `R >= 32..128` there. It keeps calling `_plan(N, K)` until
  an MXFP4-specific rule has its own receipt.

### K14, pre-registered and REFUTED: at M=16 no shipped int4 arm beats dequant-then-GEMM on the attention projections (#359, #360, #361)

- `gnf4.kernel.k14-smallm-int4-gemm-refuted.5090.2026-09-11`
  (`kernel/PREREG-k14-smallm-int4-gemm.md`, `kernel/RESULTS-k14-smallm-int4-gemm.md`,
  receipts `kernel/receipts-k14/`). RTX 5090, Qwen3-30B-A3B's four attention
  projections at M=16: the grouped int4 GEMM at the best of twelve swept block
  configurations is 1.12–2.00× *slower* than the bf16 dequant-then-GEMM path,
  the int4 GEMV 1.46–2.40× slower, so the registered mix saving over 48 layers
  is 0.000 ms/step against a 0.5 ms bar. `q_proj`'s bf16 path reads 16.78 MB in
  10.35 µs — 106 % of the measured 1528 GB/s streaming ceiling — and `k_proj` /
  `v_proj` are launch-bound at 1.74× the 3.57 µs floor.
- Amendment 1 swept the `gemm` arm's block configuration: at the shipped
  `bn64/w8` it ran 2.4–6.3× bf16; at its best (`bn16/w2`, `bn32/w4`) 1.12–2.00×.
  A single projection is one M-tile, so the expert path's parallelism (the
  expert count) is not there. Without the sweep the lane would have reported a
  bad default rather than the kernel.
- Two bounds the lane did not go looking for, arithmetic under a stated
  assumption rather than measurements: `o_proj` runs at 60 % of ceiling against
  `q_proj`'s 106 % on the same bytes (≈ 0.38 ms/step if matched, on the bf16
  side); unfused q/k/v spend three launches where one would do
  (≈ 0.44 ms/step at the ceiling). A roofline int4 projection kernel would be
  worth ≈ 1.29 ms/step; nothing shipped realises it — the kernel built for that
  arithmetic reaches 22 % of the bandwidth it would need. Cost $0.0653 against
  a $1.50 ceiling.

### K15, pre-registered: Marlin wins 1.6–2.0× at M=16 and the advantage is the kernel, not the format (#362, #363, #364)

- `gnf4.kernel.k15-marlin-comparator.5090.2026-09-11`
  (`kernel/PREREG-k15-marlin-comparator.md`, `kernel/RESULTS-k15-marlin-comparator.md`,
  receipts `kernel/receipts-k15/`). Same RTX 5090, M=16: vLLM 0.28.0's Marlin
  GPTQ kernel at g128 runs `q_proj` in 6.37 µs and `o_proj` in 8.28 µs where
  this package's bf16 dequant path takes 10.3 / 16.5 µs (1.62× / 1.99×) and its
  best int4 arm 12.5 / 18.9 µs. At matched bytes (g32) Marlin still wins
  (8.18 / 8.24 µs) — the kernel, not the weight format. Relative error
  0.0000–0.0005 against Marlin's own dequantised reference.
- **INCONCLUSIVE by the registered rule, informative anyway:** substituting
  Marlin where measured saves 0.583–0.812 ms/step, inside the 0.5–1.0 ms band
  the pre-registration fixed as inconclusive. experts4bit-qlora#564's 1.67 ms
  estimate is refuted as too optimistic — Marlin runs at 34–50 % of the
  streaming ceiling, not at it. Adoption is not established: engines as
  shipped across different torch/CUDA builds in different processes; using
  Marlin would mean a GPTQ repack, a dependency and a quality gate, none
  touched here.
- `k_proj` / `v_proj` are unmeasured: `MarlinWorkspace` was sized
  `N//64 × 16 = 128` for N=512, below the 170-SM count the kernel requires
  (fixed in #363, which also measures the `use_atomic_add` path); the lane ran
  out of budget before a box used the fix. Cost $1.1253 against a $1.00 ceiling
  — over by $0.13, and the lane is closed rather than extended.

### Census and repository hygiene (#356, #355, #345–#354)

- `census/shape_census.json` carries its fetch date and coverage boundary as
  data (`FETCHED`, `COVERAGE`), and `kernel/test_census_drift.py` fails if
  regenerating is not a no-op or the model set drifts (#356; the in-repo half
  of #353 — the cross-repository coverage check stays in the consumer's CI,
  which already clones this repository with `--sibling`). An unlisted `(N, K)`
  still takes `_decode_plan`'s universal constant on purpose: it is measured at
  median regret 1.000 on dense sweeps, so refusing it would be a regression.
- `private-marker-guard` self-tests every pattern it carries (#355).
  Repository-only: CI runs on `ready-to-merge` (#352); `AGENTS.md` §10 records
  how other agents work here, succession, and that nothing is filed upstream
  without the maintainer's say-so (#345–#354). None of this is in the wheel.

## 0.30.2 — 2026-09-05 — documentation and register hygiene (no API change; consumer floor unchanged)

**The claims register and the prose that quotes it are now held to their own
bookkeeping by CI.** A read-only audit of the 0.30.1 surfaces (2026-09-05)
found nothing wrong with a number, a gate or a verdict, and several things
wrong with the fields around them: receipt paths in `docs/claims.json` that
no file matched, a `measured_on` that was a month, a `retired` row without
its reason, a `quoted_in` pointing at a README section that no longer exists,
a claim sentence describing a predicate the code had since widened, and two
different "public import surface" lists for the same package. None of it was
visible to a check, because every check keyed on `status` and on version
strings. This release fixes each item and adds the two checks that would have
caught them. Affects readers of the register, the site that renders it, and
anyone adding a claim; nothing in the kernels, the wheel's contents or its
dependency floors changes. A documentation patch: no API change, no measured
number moves, and the consumer floor does not move — experts4bit-qlora's
`[fast]` extra stays at `grouped-nf4-gemm>=0.30.0`. No action needed.

### Register corrections (`docs/claims.json`)

- `gnf4.serve.m3-defaults-on`: the sentence said the fp8 path asserts
  `k_groups in (1,2,4)` — the predicate as it stood at the 2026-08-27 run.
  `fp8_paged_attn.fp8_compute_unsupported` has admitted `(1, 2, 4, 8, 16)`
  since 0.26.0 (Gemma-4's per-layer key-scale groups; `docs/capabilities.json`
  already said so); the sentence now describes the shipped predicate and the
  notes record the correction. The measurement (7.843 → 6.803 ms/step at
  Δppl −0.0021) is untouched. Its `receipts-m3/` evidence entry is now
  `kernel/receipts-m3/`, where the receipts are.
- `gnf4.kernel.sm120-census-vs-grouped-mm`: `measured_on` was `"2026-08"`, not
  a date. It is `2026-08-29`, the receipt's commit date (PR #299); the receipt
  states no run date and ran on `main` 4f1db333 (2026-08-28), so the run falls
  on 2026-08-28/29 — the notes say so.
- `gnf4.retired.splitk-gemv` carries `retired_reason` (the K7 round-2
  measurement the sentence already quoted).
- `gnf4.retired.sm120-parked`: `quoted_in` pointed at `README.md#Status /
  roadmap`, a section the README no longer has; it points at
  `README.md#What was retired` and `docs/STATUS.md#What changed`, where the
  line lives.
- Every `evidence[]` entry is a path that resolves at HEAD. The annotated
  strings became the structured forms `docs/claims-schema.md` now documents:
  `{"path": "CHANGELOG.md", "section": "<version>"}` for a changelog entry
  (`gnf4.serve.fp8-paged-attn-windows-sinks-scale`,
  `gnf4.kernel.expert-offset-boundary.5090.2026-09-05`, and
  `gnf4.kernel.dgrad`, whose A2000 cells are recorded in the 0.7.0 entry —
  no `kernel/RESULTS-*.md` carries them, which the old glob implied);
  `{"repository": "experts4bit-qlora", "path": …}` for the cross-repository
  dgrad-gate receipt; the explicit `kernel/test_int4_b32.py` where
  `gnf4.serve.decode-glue-kernels` said `kernel/test_*.py for each kernel`.
  `quoted_in` entries that named changelog versions use the
  `CHANGELOG.md#<version>` heading form.
- `measured_on` (ISO) added to every measured, measured-private and confirmed
  row that lacked one, taken from the receipt's own stated run date or, where
  the receipt states none, from the receipt's first commit — the row's notes
  say which. Bookkeeping only; no value changes.
- `gnf4.kernel.h2h-unsloth` notes: the model-level, training-axis end-to-end
  head-to-head is registered in experts4bit-qlora as
  `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05` (2026-09-05, one RTX 5090,
  Qwen3-30B-A3B: experts4bit-qlora 1.522 s/step vs Unsloth 2.151, ratio
  1.413; held-out loss comparable at N=60, lower for Unsloth at N=200, 0.2713
  vs 0.2881); a different level and regime, so the kernel-level claim is not
  superseded. `README.md` and `docs/STATUS.md` point at it beside "Unsloth
  wins its own regime".
- `gnf4.cold-engine.phase0-premise-refuted` notes state the receipt's own
  declared gap (its roofline pipe term is unmeasured) instead of the
  placeholder word "pending"; same fact.

### Contract surfaces

- `docs/capabilities.json` `project.import_names` equals the system
  manifest's `packages.kernels.import_names` (14 modules; it listed six and
  the two surfaces disagreed). Every one is a `py-modules` entry of the wheel;
  `int4_b32` imports triton at module level and so imports only where triton
  is installed (Linux), as its capability entry already says.
  `scripts/check_system_manifest.py` asserts the two lists are equal, the
  assertion the consumer's copy already made for its side. The manifest
  itself is unchanged (byte-identical in both repositories).
- `docs/claims-schema.md` documents the evidence and `quoted_in` forms, the
  `measured_on` rule and the bookkeeping fields the new check enforces.

### Checks (CI `discoverability` job; tests in the `interp-contract` job)

- `scripts/check_claims_register.py` (new): every `evidence[]` entry resolves
  at HEAD (bare path, `path`+`section`, `glob`, `repository`+`path`, or an
  issue URL under this repository); measured / measured-private / confirmed
  rows carry an ISO `measured_on` and a public (or private) receipt;
  `superseded` ⇒ `superseded_by` resolves to an active claim that names it
  back; `retired` ⇒ `retired_reason`; `quoted_in` entries resolve; no
  `pending` / `TBD` / `TODO` in the notes of an active row. `--sibling DIR`
  resolves the cross-repository paths. Tests:
  `kernel/test_check_claims_register.py`.
- `scripts/check_readme_claims.py` (new; ported from experts4bit-qlora to
  this repository's tables and wider document set): every backticked
  `gnf4.…` id in `README.md`, `docs/STATUS.md` and `docs/solutions/*.md`
  exists, a superseded or retired id appears only on a line that says so, and
  the results tables of `README.md` and `docs/STATUS.md` quote each named
  claim's current value at the document's precision with the weakest status
  in the row. Tests: `kernel/test_check_readme_claims.py`.
- `scripts/check_wheel_metadata.py` runs with explicit `--requires`
  assertions for the wheel's own floors (`numpy`, `torch>=2.8.0.dev0`,
  `triton>=3.4; platform_system == "Linux"`) beside the structural extras
  check; the consumer floor in the manifest's current record (`>=0.30.0`) is
  the consumer's metadata and is asserted in its CI, not in this wheel.
- Version 0.30.2 in `pyproject.toml`, the README's tag pins and the STATUS
  header; `llms-full.txt` regenerated.

## 0.30.1 — 2026-09-05

**Two kernel boundaries stop being run-time surprises.** Expert stacks and
fp8 KV pools past 2 GiB are addressed in int64 in every kernel that scales an
expert or block-table index by a stride, so the reader can no longer wrap
where the writer already did not; and a tile that will not fit the card's
shared memory is refused or re-dispatched before the launch with the numbers,
instead of surfacing Triton's `OutOfResources`. Affects anyone serving large
fused expert stacks or long paged contexts on NVIDIA GPUs under Linux, and
anyone on a small-LDS device (CDNA3 class) or calling the packed fp8
attention variant at Gemma-4's sliding geometry; nothing changes numerically
for stacks and pools under 2 GiB, and no measured number moves. Upgrade if
your expert stacks, KV pools or packed-attention geometries reach either
boundary; no action otherwise. A patch release: no API change, and the
consumer floor does not move — experts4bit-qlora's `[fast]` extra stays at
`grouped-nf4-gemm>=0.30.0`.

### Correctness — the 2^31 offset boundary (#87)

- The four `fp8_paged_attn` decode kernels (split and packed, f32 and fp8
  compute) widen the block-table row to int64 before the `k_row_bytes` /
  `v_row_bytes` product; the `fp8_kv` appenders already did, so a pool past
  2^31 bytes was written correctly and read from a wrapped offset.
- The M-tile kernels (`_gemm_nf4_grouped`, `_dgrad_nf4_grouped`,
  `_gemm_mxfp4_grouped`) widen the tile's `row0`, closing the sibling
  boundary at `T * max(K, N) >= 2^31` activation elements
  (`_gemm_int4_b32_grouped` already did).
- Every carrier of the expert-base pattern is now verified, not inspected:
  `kernel/test_expert_offset_boundary.py` samples the experts (or pool rows)
  whose base offsets sit just below and just above 2^31 for the NF4 decode
  GEMV in its scalar, split-K, wide-load and dot-pad forms, the NF4 M-tile
  and dgrad, the MXFP4 GEMM / GEMV / `gemv_mxfp4_b32`, the int4-b32 GEMV and
  M-tile, and the fp8 paged decode kernels, against the pure-torch references,
  each above-boundary case in its own subprocess. The expert-id cast the
  issue asked for shipped in 0.13.2 (NF4) and 0.14.0 (MXFP4); the split-K
  and dgrad kernels it flagged by inspection, and the int4-b32 and attention
  carriers it did not name, had never been exercised above the boundary.
- `docs/KERNEL_CONTRACT.md` carries the rule under "Boundaries".
- **#87 is closed by observation in every carrier.** On an RTX 5090
  (2026-09-05, torch 2.8.0+cu128 / triton 3.4.0) the boundary file's ten
  cases pass — five below-boundary controls in-process, five above-boundary
  cases in fresh processes — beside `test_offsets_2gib.py` +
  `test_int4_b32.py` (63 passed). Registered as
  `gnf4.kernel.expert-offset-boundary.5090.2026-09-05` (measured; the test
  and this entry are the public evidence, the GPU log is in the private
  receipt tree). The `docs/STATUS.md` line that called #87 "distinct from
  the 2 GiB stride fix in 0.13.2/0.14.0" was not supported by the issue
  text — the issue asked for the expert-id cast those releases shipped and
  flagged the remaining carriers by inspection — and is withdrawn; the
  position is the one above.

### Shared-memory feasibility before the launch (#324)

- `_triton_shim.UnsupportedShapeError` (a `ValueError` with `kernel`,
  `shape`, `need_bytes`, `limit_bytes`) and
  `_triton_shim.device_shared_mem_limit` (one query per device through
  Triton's driver; 0 when unqueryable, which never refuses).
- `fp8_paged_attn.packed_unsupported` decides pre-launch, from
  `packed_tile_smem_bytes` — calibrated to reproduce the 148 480 B Triton
  reported at head_dim 256 with 8 kv heads — whether the packed fp8 tile
  fits; where it does not, the split fp8 kernel serves the call with one
  `RuntimeWarning` per geometry, and the packed grid's `n_split` is no
  longer inherited by the fallback. The packed f32 kernel, which has no
  calibrated model, falls back the same way from the launch's own overflow
  (previously a raw `OutOfResources`); a split kernel that overflows raises
  `UnsupportedShapeError` with the geometry and the numbers.
- `nf4_grouped.prefill_fit` is the M-tile fit-down as a function: the same
  stages-then-`BLOCK_M`-then-stages descent the wrapper ran inline, now
  raising `UnsupportedShapeError` when even the smallest configuration
  overflows. No NVIDIA configuration moves.
- `kernel/test_shape_feasibility.py`: the selection rules under mocked
  limits on CPU, and the fit-down against `dequant_ref` under
  `TRITON_INTERPRET=1`.
- On the same 5090 run `test_shape_feasibility.py` passes compiled and under
  the interpreter (28 each) and the fp8 paged modes pass (47; the 37 f32
  modes stay deselected under #319), with the packed-tile fallback firing at
  head_dim 256 / 8 kv heads. No registered number moves, so #324 carries no
  claim entry of its own; it is noted on the #87 entry.

## 0.30.0 — 2026-09-04

### Top-k weighted combine fused

- `combine_rows(dn [T*k, H], w [T*k], k)`: the MoE combine (fp32
  weight-and-sum over the top-k slots, bf16 out) in one launch, for the
  consumer's collapsed forward whose torch chain was four dispatches and
  two kernels per layer (Qwen3 B=1 op census). Interpreter test at three
  shapes with a masked tail.

  (This section was filed under 0.29.0 in the changelog after that tag was cut; `combine_rows` ships in 0.30.0.)

### Agent discoverability layer (#336)

- README routing sections (Use this when / Do not use this when / Start here), `docs/SOLUTIONS.md` and six problem-first pages under `docs/solutions/`, `docs/capabilities.json` under a schema, `AGENTS.md`, `llms.txt` and the generated `llms-full.txt`, `docs/discovery-queries.json`, docstrings on eleven kernels and primitives, PyPI metadata (summary, keywords, MIT license expression, labelled project URLs) and a CPU-only CI job that validates all of it. No kernel behaviour changed.

### Documentation accuracy pass (#339)

- The bitsandbytes position is version-, workload- and shape-aware: upstream 5453368 ("[CUDA] New 4bit GEMM kernels for inference", 2026-05-21) is in 0.50.0 and not in 0.49.2, so recent bitsandbytes inference consumes packed 4-bit weights directly for supported ordinary 2-D matrices; routed grouped MoE remains a separate contract and the conventional backward still dequantizes for dX. Historical comparators keep their receipts.
- FP8 paged attention is split by compute path in `docs/capabilities.json`: the fp8 compute path (sm_89+, measured on sm_120) is supported; the f32 compute path (sm_80–88 default, explicit f32) is unsupported under #319 (`gnf4.open.f32-compute-modes-triton34`); decode glue is measured-private.
- The NF4 grouped-GEMM solution page carries the comparison table, the dataflow diagram and a measured-boundaries block quoting register claims by ID.

### Packaging

- `build/lib/` and the egg-info are no longer tracked, and every CI wheel proves its modules byte-identical to their sources (#338): a tracked build directory can ship stale copies when a fresh clone gives source and copy the same timestamp.
- Project-URL labels stay under PyPI's 32-character limit (enforced by `scripts/check_wheel_metadata.py`); Homepage, Documentation, Status and Solutions point at the cerinamroth.com routing pages (#337).

## 0.29.0 — 2026-09-04

### Split-K reduce + cast fused (decode GEMVs)

- `reduce_partials(part, sk, R, N)`: the fp32 split-K partials of
  `gemv_int4_b32` / `gemv_mxfp4_b32` are reduced and cast to bf16 in one
  launch instead of the `reshape().sum(0).to(bf16)` chain (three
  dispatches, two kernels per projection call). Qwen3-30B's B=1 op
  census put that chain at the top of the glue list (864 dispatches,
  ~0.6 ms of an eager step); the graph census had the reduce class at
  13% of the 5.56 ms step. Same values to bf16 rounding; interpreter test
  with a masked tail.

## 0.28.0 — 2026-09-04

### Decode-grade MXFP4 expert GEMV

- `gemv_mxfp4_b32(xq, xs, blocks, scales, eids, N, K)`: the int4-b32 decode
  GEMV structure (split-K over 32-wide groups, KU groups per iteration,
  fp32 partials, the same sm_120 plan) on the NATIVE MXFP4 store
  (`[E, N, K//2]` e2m1 nibbles, low nibble first; `[E, N, K//32]` e8m0).
  The block dot is an exact int32 sum: an e2m1 nibble decodes branchlessly
  to twice its value as an integer ({0,1,2,3,4,6,8,12}) and the 0.5 folds
  into the scale. gpt-oss's B=1 lever: its NF4 expert GEMV is 3.50 ms of a
  7.58 ms step and the v1 MXFP4 GEMV (one program per 64 rows, no split-K)
  was slower than NF4; this one has the kernel that runs ~1.1 TB/s on int4.
  Gates: e2m1 decode table (all 16 nibbles), interpreter parity against
  `mxfp4_pack_ref` on quantised activation rows, GPU gate at K=2880.

### Rotary-only fold for attention without a head norm

- `rope_heads(x [R, HEADS, D], cos, sin)`: the rotate-half rotary for all
  heads of one projection in one launch, without the per-head RMSNorm —
  GraniteMoe and Mixtral attention has no q/k norm, so the norm+rotary
  fold could not license them. Same fp32 chain and single rounding as
  `rope_norm_heads`; tested against the upstream chain at three head
  geometries under the interpreter contract.

## 0.27.0 — 2026-09-04

Two kernel additions for experts4bit-qlora's throughput-parity build-out (P30): every measured refusal on a non-Qwen family became a change. Consumers: e4b#370 (router kinds) and e4b#371 (GraniteMoe-shaped layer fold); the lane numbers that gate those are on their PRs.

### Residual fold takes a multiplier; one-launch scaled residual add

- `rmsnorm_resid_rows(x, resid, weight, eps, scale=1.0)`: the GraniteMoe
  body is `resid + x * multiplier`; the fold now takes that multiplier
  and reproduces upstream's two bf16 roundings (product, then sum). At
  the default the path is unchanged and bitwise.
- `scaled_resid_add_rows(x, resid, scale)`: the layer tail's
  `resid + x * scale` as one launch with the same two roundings (a
  single-rounding `torch.add(alpha=)` is not the upstream value).
- Tests: the residual-fold test runs at scale 1.0 and 0.22; the scaled
  add is checked bitwise on hardware and within two ULP under the
  interpreter, and the test asserts its reference differs from the
  single-rounding add so the rounding claim is actually tested.
### Router epilogue: select-on-logits mode with an optional bias

- `router_epilogue(logits, k, norm, *, select_on_logits=False, bias=None)`:
  the existing kind is softmax over all experts, then top-k, optional
  renormalisation (Qwen3-MoE, OLMoE, Mixtral). The new mode takes the
  top-k on the LOGITS (plus a per-expert `bias` when given, gpt-oss's
  router; GraniteMoe's has none) and the softmax over the selected k —
  a different function, not a reordering, when the k are not
  renormalised. The first output in that mode is the (biased) logits.
- The kernel carries `HAS_BIAS` / `SELECT_ON_LOGITS` as compile-time
  flags; the default path is unchanged and bit-identical.
- Tests: both modes against a torch reference at several (E, k),
  with and without a bias, under the interpreter contract.

## 0.26.0 — 2026-09-04

### fp8 paged attention: key scale groups up to 16; packed variant falls back instead of failing

- Both fp8 compute kernels (split and packed) now unroll **8 and 16 key
  scale groups** beside 1/2/4, so a 512-dim head keeps 32-wide key scales
  (`k_groups=16`) instead of 128-wide. Measured on Gemma-4-26B-A4B-it's
  five 512-dim layers through experts4bit-qlora's paged decode: the fp8
  cache+dot cost falls from 0.046 to 0.017 nats in the fake-quant model
  and the served path moves −0.020 nats on the same window. Synthetic
  precision is flat across group counts (the gain is real activations'
  outlier channels). `fp8_compute_unsupported` admits `(1, 2, 4, 8, 16)`
  with the `head_dim // k_groups >= 32` rule unchanged.
- The packed variant's `OutOfResources` at head_dim 256 with 8 kv heads
  (148 KB of shared memory against a 101 KB card) is caught before
  anything is written; the split fp8 kernel serves the call, the
  geometry is remembered so later calls skip the packed launch, a
  `RuntimeWarning` fires once, and `compute_counts()` tallies the call
  once (#324).
- Tests: every fp8 mode at head_dim 128/256/512 × 4/8/16 groups against
  the fp32 oracle on identical bytes; the fallback; the refusal moves to
  a count outside the unroll. Validated on a rented RTX 5090 (47 passed
  at the fp8 modes).

## 0.25.0 — 2026-09-03

### Documentation release: the README says what is measured, with each number's evidence tier

No kernel changes. This release exists so that what PyPI renders matches
the repository after the docs audit: the README is distilled from 768
lines to one page — what the kernel is and what ships around it, the
see-it-yourself script, install, the entry-point table, one table of
what is measured with each row's evidence tier, the three limits stated
up front (a CUDA-graphed baseline wins at decode; Unsloth wins its own
bf16-resident regime; the known loser classes), where the receipts are,
what was retired, what is open.

- `docs/claims.json` — a machine-readable register of 29 claims, each
  with value, unit, hardware, tier and evidence path
  (`docs/claims-schema.md`). Every number in the README's measured
  section maps to an entry, checked mechanically.
- **`measured-private`** is a tier, not a footnote: the int4-b32 GEMV
  cells, the calibrated-pack quality numbers and the decode-glue
  composition come from a private audit tree and are labelled so.
- `docs/STATUS.md` — one page: what the kernel does today, what was
  retired, what is open, how to read the numbers.
- `docs/INDEX.md` — what each of the 22 documents is for and whether
  it is current; names the gap that the serving-side kernels of
  0.14–0.24 have no reference page under `docs/` yet.
- **Retired from the README:** "Parked: sm_120 (three consecutive
  cloud provisioning failures)". True in July, false since 0.15.0 —
  the RTX 5090 has been the primary serving target for every release
  since, and the same README carried an sm_120 census.

## 0.24.0 — 2026-09-03

### Paged decode: sliding windows, attention sinks, custom scale

One change (#318). `fp8_paged_decode_attention` gains `window` (keys
older than the last `window` tokens are skipped tile-wise and masked
within the boundary tile; `0` keeps full attention), `sinks` (a
per-head `[H]` logit that joins the softmax denominator without a
value, the gpt-oss `s_aux` convention; `None` keeps the plain softmax)
and honours the `sm_scale` already accepted — Granite's
`attention_multiplier` and Gemma-4's `1.0` reach every compute mode.
All four decode kernels take the window and sink pointer as runtime
arguments, so an engine serving a model that mixes sliding and full
layers (Gemma-4: 25 of 30 layers at 1024) launches the same compiled
kernel per layer. `k_row_bytes` / `v_row_bytes` let a pool whose stride
is wider than a layer's natural row (per-layer KV geometry, one pool)
address it correctly; a stride narrower than the row is refused.
`paged_attn_ref` takes the same three options.

Tests: `test_sliding_window_keeps_only_the_last_keys` (windows 1, 5,
16, 33, 64 against a reference that drops the keys outright),
`test_window_wider_than_context_is_full_attention` (bitwise equal to
`window=0`), `test_attention_sinks_join_the_denominator_only`,
`test_window_and_sinks_together`, `test_custom_scale_reaches_the_kernel`
(the scaled-score distribution is held fixed while the scale varies:
the fp8 path's query rounding error is proportional to the scaled
score magnitude). 35/35 in the fp8 compute modes on an RTX 5090
(torch 2.8.0+cu128, triton 3.4.0). The f32 compute modes miss the
reference on that torch/triton pair on unmodified `main` as well —
tracked as #319, unrelated to this release.

Bytes on the wire and the kernels' arithmetic for `window=0`,
`sinks=None` are unchanged; a model served before this release scores
identically after it.

## 0.23.0 — 2026-09-03

### HessianAccumulator stores off-device

One change (#316). Calibrating Mixtral-8x7B's attention — 128
projections at K=4096 — held 8 GB of fp32 Hessians on a 32 GB card
beside a 23 GB model and ran out of memory. `HessianAccumulator` now
computes each batch's Gram where the activations are and accumulates
into a Hessian that lives on the requested `device` (`"cpu"` for a
whole model), moving only the K×K result per batch; allocation is
deferred to the first batch so the default storage follows the
activations. Closed-form test over unequal batch sizes. Validated on
Mixtral on a 5090: the calibration completes (the pack itself was then
refused by experts4bit-qlora's quality gate on that model, +0.09 ppl —
calibrated int4 attention is a win on Qwen3-30B-A3B, not everywhere).

## 0.22.0 — 2026-09-03

### Calibrated int4 packing on the int4-b32 grid

One packer (#313). `gptq_pack_int4_b32(w, hessian)` produces exactly
the bytes and the fp16 per-32 scales `pack_int4_b32` produces — the
same grid, the same GEMV, the same store — and differs only in *which*
grid point each weight lands on. It quantises column by column against
`H = 2·XXᵀ` accumulated over the model's own activations
(`HessianAccumulator`), pushing each column's rounding residual into
the columns that follow through the Cholesky factor of `H⁻¹`, with the
per-block scale chosen on the *compensated* weights (a scale taken from
the source weights and a round-trip through the plain packer both
measured worse than rounding). Dead input channels are pinned; 1 %
damping.

Why it exists: round-to-nearest int4 on Qwen3-30B-A3B's attention
projections failed the perplexity gate at +0.056, and fp8 e4m3 —
carrying 4.6× lower *weight* error — bought almost none of that back.
Weight error is not what the gate measures. Packed with calibration on
a C4 validation shard, the same bytes score **−0.042** on the wikitext
gate and **−0.115** on an out-of-domain C4 text (both improvements over
bf16 attention, same sign; `experts4bit-qlora` 0.28.0 carries the
serving lane and the one-sided gate for calibrated packs). Buffers
follow the weight's device (a CPU scale meeting a CUDA column was
caught in review). CPU tests: three activation regimes against
rounding, byte-identical format, identity Hessian ≈ rounding, dead
channels.

Not in this release: a row-count-aware GEMV plan (#314) that won on a
uniform-routing microbench and lost 11 % in the real serving path —
kept as a draft with the measurement.

## 0.21.0 — 2026-09-02

### Glue round 3: the router epilogue in one launch

One kernel (#311). After the router's GEMM, torch runs a softmax over
every expert, a top-k it serves with a gather plus a bitonic sort, a
sum and a divide — five launches per layer, which the shipped-stack
census put at ~0.43 ms of a 5.66 ms single-stream step.
`router_epilogue` does all of it in one: fp32 softmax, iterated-max
top-k with ties to the lower expert index, optional renormalisation,
returning probs, weights and indices with upstream's dtypes. `top_k`
need not be a power of two — the register vectors are padded and
masked, since `tl.arange` spans only powers of two and a model whose
top_k is 6 would otherwise fail at launch.

**Why this is licensed where a fused router was refused in 0.12.x:**
that fusion folded the router GEMM, so a single CTA pulled the whole
router weight matrix and lost on occupancy. This folds only the
epilogue, where a program reads E floats — 512 bytes at E=128 — so
what is left to win is launch count. Measured through the serving
package (its #329): **1.0735x at B=1** (5.657 → 5.270 ms) and
**1.0464x at B=16** (13.823 → 13.210 ms, 1,157.5 → 1,211.2 tok/s
aggregate), with the paired quality gate PASSING at **-0.01968 ppl** —
an improvement, since the fused chain softmaxes and renormalises in a
single fp32 pass.

Tests pin the selected expert set exactly, because a different set is
a routing change rather than a rounding one.

## 0.20.0 — 2026-09-01

### Glue round 2: the residual add and the rotary chain fold away

Two decode kernels (#308), both aimed by the shipped-stack censuses,
which put the remaining non-GEMM step at ~1.9 ms of the 6.5 ms
single-stream step and ~4.0 ms of the 15.5 ms batched one:

- **`rmsnorm_resid_rows`** folds a decoder layer's residual add into
  the following RMSNorm. The add rounds once to bf16 exactly as the
  bf16 `+` it replaces — bitwise on hardware, asserted as such — and
  the norm then reads that rounded value.
- **`rope_norm_heads`** folds a projection's per-head RMSNorm together
  with the rotate-half rotary chain (slice, negate, concatenate, two
  multiplies, an add) into one launch, keeping upstream's ordering and
  its pre-rotary bf16 rounding.

Both are row/head-parallel with per-program pulls of ~2-4 KB, the same
occupancy frame that licensed the fused norm in 0.19.0 and refused the
single-CTA router. Measured through the serving package's consumer
(its #326): **1.1557x at B=1** (6.575 -> 5.689 ms) and **1.0916x at
B=16** (15.305 -> 14.021 ms, 1044.7 -> 1141.1 tok/s aggregate), with
the paired quality gate PASSING at delta -0.00105 ppl over 8192
sha-matched steps.

## 0.19.0 — 2026-09-01

### A fused row-parallel RMSNorm for the decode glue

One kernel (#306). `rmsnorm_rows` folds the T=1 RMSNorm — fp32
mean-square reduce, rsqrt, weight multiply, bf16 cast — into a single
row-parallel launch. The fusion is licensed by the occupancy rule the
router kernel failed: the per-row data pull is ~4 KB, so one program
per row costs nothing in occupancy, where the refused single-CTA
fusions pulled hundreds of KB through one SM. Consumed by the serving
package's opt-in decode glue (its #324); on the composed B=1 lane the
glue round measured 8.344 → 6.469 ms per step on the rental class with
a paired quality gate PASS (Δppl +0.0136 @ 8192 steps).

## 0.18.0 — 2026-08-31

### The uniform int4-b32 serve lane, from decode GEMV to the batched step

Everything the B=16 serving campaign shipped to main since 0.17.0, all
graph-metric measured with receipts in the audit tree (INT4B16/*):

- **int4-b32 pack + decode GEMV** (`int4_b32`, `int4_pack_ref`):
  uniform symmetric grid, arithmetic unpack, int8 activations, exact
  integer accumulation. Census cells: 1,044 GB/s dense M=1, 6.9–7.2×
  over the NF4 register-LUT GEMV; grouped top-8 cells 3.8–4.3×.
- **Grouped M-tile int4 GEMM** against the captured tile contract
  (K=32 int8 MMA, `tl.interleave` nibble planes, zero-tile exit):
  gate_up 1.947× / down 4.500× over the NF4 grouped kernel at the
  B=16 census cells; defaults are the swept winner (bn64/w8).
- **Batched-slot fp8 KV append** (`fp8_kv_append_bt1`): one launch per
  side replaces the per-slot loop (12,288 → 768 calls per B=16 step),
  byte-identical to the T=1 kernel by CI gate.
- **Tail fusion**: one-launch tile table (stable counting sort,
  decode-shape contract, exact against the chained builder),
  gather-folded activation quantise, fused SwiGLU.
- **Quantise grid**: per-(row, block) launch, ~3.6× per call.

Composed on the consumer's B=16 serving step these land 39.5 → 21.8 ms
(405 → 734 tok/s aggregate). Measured refusals kept with receipts: the
format stays OFF the lm_head (+0.18 ppl) and dense attention shapes
lose to the bf16 baseline in both the GEMV and M=16 GEMM regimes
(occupancy, mechanism isolated).


## 0.17.0 — 2026-08-27

### Both decode knobs now ship ON by default (M3, PASS)

0.16.0 shipped `GNF4_ATTN_COMPUTE=fp8` OFF and said a default flip
"needs its own registration plus a longer-horizon quality window than
1024 tokens". M3 is that registration and that window.

**8192 teacher-forced tokens through the paged decode path**, four
arms on one box, one provisioning
(`kernel/RESULTS-m3-default-on.md`, receipts in `receipts-m3/`):

| arm | step | Δppl vs OFF |
|---|---|---|
| off | 7.843 ms | — |
| `GNF4_GEMV_DOTPAD` | 7.032 ms | −0.0133 |
| `GNF4_ATTN_COMPUTE=fp8` | 7.620 ms | −0.0058 |
| both | **6.803 ms** | −0.0021 |

Bar was ±0.05 on each knob AND on the composition. Read the deltas as
zero, not as gains — all four arms sit within 0.02 on a perplexity of
8.05, and bf16/e4m3 rounding is unbiased.

**K8's +0.0092 was window noise.** Over 8192 tokens the fp8 delta is
−0.0058; the sign flipped. The cost does not grow with the horizon,
which is the question 0.16.0 left open.

### The flip is capability-conditional, and that is not cosmetic

PASS licensed the defaults on **quality and speed**, not on
**applicability**. The fp8 path asserts `sm_89+`, `v_groups == 1`,
`k_groups in (1, 2, 4)`, and — on the packed-heads branch —
`block_tokens * n_kv_heads >= 32`. M3 varied none of them.

An unconditional flip would turn a working f32 install into an
`AssertionError` on **every pre-Ada GPU** (A100 sm_80, 3090 sm_86,
T4 sm_75). So:

- **Unset env** → fp8 where fp8 can run, the certified f32 path
  otherwise. Silent, and no install that worked before breaks.
- **Explicit `GNF4_ATTN_COMPUTE=fp8`** → never downgraded. You get
  the path you named, and its asserts tell you if it is unavailable.
  Silently substituting f32 under the name the caller asked for is
  how a benchmark arm gets mislabelled.
- **`GNF4_ATTN_COMPUTE=f32`** → the certified path, as before.
- **`GNF4_GEMV_DOTPAD=0`** → forces the scalar GEMV. Dot-pad needs no
  capability guard: its dispatch already requires the shape to be in
  `_DOTPAD_CONFIGS` and the part to carry ≥ 160 SMs, so a
  non-qualifying call takes the scalar path on its own.
- Both env vars now **REFUSE an unrecognised value** rather than
  treating it as off. With the defaults ON, a typo'd `GNF4_GEMV_DOTPAD=true`
  would otherwise read as a deliberate disable, which looks intentional.

One predicate, `fp8_compute_unsupported()`, backs both the default
selection and the asserts on both fp8 branches — two copies is how a
default starts choosing a path its own asserts reject.

### New: dispatch receipts

`nf4_grouped.dispatch_counts()` and `fp8_paged_attn.compute_counts()`
record which kernel actually ran, because an env var is a request:
`GNF4_GEMV_DOTPAD=1` on a part below the SM guard silently takes the
scalar path. M3's arms used these to prove each knob engaged.

**Scope:** one box, one model (Qwen3-30B-A3B), one config. M2
measured 8.5% inter-box dispersion, so the absolute numbers are that
box's; every bar above is a same-box comparison.

## 0.16.0 — 2026-08-26

Minor release: the fastest certified single-stream point this project
has measured, and an honest restatement of the slowest one.

### `GNF4_ATTN_COMPUTE=fp8` — 159.2 tok/s single-stream (K8, PASS)

`fp8_paged_decode_attention`'s fp8-COMPUTE path was built and sm_89+
gated for two releases with its quality debt stated in its own
docstring. K8 called it in: **0.217 ms off the step at a perplexity
cost of +0.0092** (bar: +0.05), measured through the paged DECODE
path over 1024 teacher-forced tokens, with the cited fp8 error bound
re-measured on the same box (mean 0.00445, p99 0.01953, max 0.10547).

- Ladder, composing on the dot-pad knob: 6.476 ms → **6.281 ms**,
  154.4 → **159.2 tok/s**.
- **Ships OFF.** An unset env is byte-identical to the certified
  path; an unrecognised value REFUSES rather than silently running
  f32 and being recorded as the fp8 arm. A default flip needs its own
  registration plus a longer-horizon quality window than 1024 tokens.
- Disclosure: all 127 greedy tokens matched between arms. That is
  reported, not relied on — the prereg deliberately refused an
  identity bar because this path's p99 element error (~5e-2) makes
  one unsatisfiable by construction, and the verdict rests on the
  perplexity delta.

### The default ladder entry is now a RANGE (M2)

Re-certifying the rental anchor on three boxes with A/A pairs found
the constant itself was **right to 0.26%** (7.369 vs 7.35) — and that
the 5090 "class" carries **8.5% inter-box dispersion** while each box
repeats itself to 0.16%. A ±3% gate was narrower than the population
it gated.

- Certified default restated: **7.37 ms ±4.2% ≈ 130–142 tok/s**
  (previously a bare "≈136"). The two knob rows are same-box
  measurements and are unchanged.
- `kernel/decode_anchor.py` is the committed source harnesses read,
  with its bounds document-locked against RESULTS-m2. An uncertified
  literal had been gating box rentals.

### `GNF4_GEMV_SPLITK` ships OFF, refuted (K7)

Split-K on the decode GEMV is **refuted**: the census pair is flat in
split factor at `gate_up`, and on `down` every split is ~14% worse
than not splitting. The kernel ships dormant because it is the
evidence for that refutation and costs nothing unused. The 9.8% the
cycle did produce is a config retune, not the registered mechanism.

### Also

- K10 attributed the census `router` row by ablation: one
  `torch.topk(k=8, sorted=True)` per layer. `sorted=False` deletes
  the sort kernel outright but changes the selected expert SETS, so
  it was refused despite a passing perplexity delta.
- No API changes. No default changes.

## 0.15.1 — 2026-08-25

Patch release, one fix.

### `fp8_kv_append_t1` refuses cleanly on non-CUDA tensors

The availability guard checked triton importability only — but triton
installs on CPU-only Linux hosts, where a launch dies inside triton's
driver with `0 active drivers`: an error naming neither the function
nor the fix. Surfaced within the hour of 0.15.0 reaching PyPI, by
experts4bit-qlora's CI (its presence-keyed fused-append resolution
began selecting the fused path on CPU-device KVs; e4b 0.21.0 fixes
its resolution to key on device — this is the kernel keeping its own
promise). The guard now requires CUDA-resident tensors, with a
CPU-runnable refusal test.

## 0.15.0 — 2026-08-25

Minor release: the M=1 decode-kernel campaign (K1–K6-B), the graph-step
tail work (F1/F2), and the capture-safe grouping API. Single-stream
decode on the reference class (Qwen3-30B-A3B, RTX 5090) moves from
~66 tok/s at 0.14.0 defaults to **~139–140 tok/s** at 0.15.0 defaults
with the e4b 0.21.0 harness, ~152 with the opt-in dot-pad knob. Every
default flip below cites an adjudicated verdict with committed
receipts.

### Performance (defaults changed)

- **M=1 decode launch configs re-tuned for sm_120** (K1, #241/#242):
  the baked winners are worth ~13% single-stream on the class box
  (65.8 → 74.3 tok/s at the K1 rung).
- **Fused one-launch T=1 paged KV append** (`fp8_kv`, #253) — the
  gnf4 half of e4b's F1-B2 default (94.2 → 133.4 tok/s rung there):
  one launch replaces the per-layer append stack, CUDA-graph-capturable.
- **f32 paged-decode attention now fuses its combine in-kernel by
  default** (RESULTS-f2-tail, #260/#261): the last-arriving CTA per
  (seq, kv-head) reduces the split partials in the same fixed order as
  the standalone kernel — bitwise-identical, token-identical over the
  127-step receipt. Cut 0.041 ms/step alone, 0.197 ms combined with
  e4b's fused QKV. Rollback: `GNF4_F32_FUSE_COMBINE=0`.

### Performance (opt-in)

- **Dot-pad GEMV** behind `GNF4_GEMV_DOTPAD=1` (K6-B, #258/#259):
  tensor-core dot with the x-vector in M-row 0 for the two flagship
  M=1 shapes; ~152 tok/s on the class box. PARTIAL verdict (two
  boxes), so **default OFF** — the 15/16 M-row waste is registered
  honestly and the knob ships disclosed.

### New API

- **Capture-safe grouped execution** (#255):
  `build_group_tiles_device` (argsort/scatter/cumsum tile construction
  with a static ceil(R/BM)+E budget, zero-row padding no-ops) and
  `gemm_4bit_grouped_captured` — T>1 expert grouping with no `.item()`,
  no host-size dependency, legal inside CUDA graph capture. 23 CPU
  tests plus source guards against host-sync ops.

### Measurement and research artifacts (no runtime behavior change)

The K-series record under `kernel/`: K2 vectorized nibbles
REFUTED-FOR-VARIANT (#243), K3/K4 streaming-floor and wide-loads
refutations (#244–#247), K5 M-tile probe STRUCTURE-REFUTED with the
graph-replay timing basis amendment (#248–#252), K6 bespoke-GEMV
frame amendments (#254/#256/#257), the low-G split revert (#236–#240),
and the F2 prereg's in-flight bar re-derivation (fused-QKV bitwise
claim falsified by its own CPU gate before registration). Receipts for
every verdict live beside their RESULTS files.

### Packaging

- `f2_verdict` classified as a campaign instrument (not shipped);
  the packaging meta-guard enforces the classification.

## 0.14.0 — 2026-08-23

Minor release. 0.13.2 shipped before a large body of hybrid-tier and residency
runtime work; this cuts all of it, plus the MXFP4 half of the 2 GiB offset fix.

### Correctness

**MXFP4 expert stacks past 2 GiB no longer fault — the port had dropped the cast
([#205](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/205)).**
0.13.2 fixed exactly this bug in the four NF4 kernels: `eid * stride_be` is
signed-int32, so a packed stack over 2^31 bytes wraps to a negative offset and
faults. The MXFP4 port of those kernels did not carry the `eid.to(tl.int64)`
promotion across. Both `_gemm_mxfp4_grouped` and `_gemv_mxfp4_grouped` now
promote `eid` to int64 before any stride product, mirroring `nf4_grouped`.

Found live, not by inspection: a P2-G1 run died with
`cudaErrorIllegalAddress` at transient-pool slot 244 (stride 8,812,800 bytes →
2.20e9, past 2^31). The regression test lives in `kernel/test_offsets_2gib.py`
alongside NF4's — deliberately **not** in `test_mxfp4_interp.py`, because
`TRITON_INTERPRET=1` evaluates offsets with int64 semantics and the overflow
cannot manifest there, so a test in that file would have validated nothing.

Also corrected: the engine accepts a gpt-oss arena's own shape rather than the
bake rewriting it (#154); ColdTier `ensure` is overlap-safe under concurrent
callers (#102); three unread Bugbot findings (#130); and a Stage-3 verdict
correction that #177 lost in transit (#179).

### New capabilities

- **Hybrid CPU tier** — `gnf4_native` now ships as a package (compile-at-
  first-use AVX-512 kernels, C source as package data) with `cpu_grouped` as
  its torch-facing wrapper: grouped GEMV and dgrad over packed NF4/MXFP4 bytes,
  a persistent pinned pool, and a fused expert FFN.
- **`RowPool`** — the weight-tier abstraction generalized to writable rows.
- **FP8 KV cache and paged decode attention** — `fp8_kv` (quantize/pack/unpack)
  and `fp8_paged_attn` (`fp8_paged_decode_attention`, plus a reference arm).
- **CPU destination for cold experts** — `cold_cpu_view.ColdCpuView`, with
  `cold_deadline.choose` supplying the time-to-contribution cost model the
  destination rule consumes.
- **Reclaimable VRAM residency** — `vram_slots.VramSlots`.
- **Observed-reuse classification** — `reuse_profile.ReuseProfile`.
- **Expert-keyed device row cache** — `dev_row_cache.DevRowCache`.
- **`preadv` direct scatter** — cold segments land straight into the
  kernel-shaped stacks; `attach_landing` closes the tier↔consumer loop.

### Performance

Measured on the paths shipped here:

- ColdTier demote is a lazy heap rather than a full scan or sort — the sequence
  #157/#158/#159/#175/#176/#182 closes **76–82% of the soft-hard gap**, after
  `_demote_locked` was measured at 93% of it.
- The `preadv` direct-scatter fill path measured **~43% faster** and materially
  steadier than the staged path.
- Native AVX-512 grouped GEMV reached **74.8% / 82.1%** of achievable bandwidth
  at flagship shapes on bare metal (gate G2), with exactness passing everywhere.

### Packaging

- **`numpy` is now a declared dependency.** It was already load-bearing in
  `nvme_reader` and became so in `cpu_grouped`; undeclared, a clean venv broke
  at import.
- `gnf4_native` is a real shipped package (`packages = ["gnf4_native"]`) with
  `*.c` as package data — previously nothing outside `kernel/` shipped.
- Nine modules added to the `py-modules` allowlist: `row_pool`, `fp8_kv`,
  `fp8_paged_attn`, `cpu_grouped`, `cold_cpu_view`, `cold_deadline`,
  `reuse_profile`, `vram_slots`, `dev_row_cache`.

### Measurement and research artifacts (no runtime behavior change)

The bulk of the diff since 0.13.2 is the Stage-3 / elastic-execution research
record under `bench/` — preregistrations, gate receipts, and results. Most of
its headline findings are **refutations**, and none of them change runtime
behavior in this release:

- Promotion mechanics do not pay as dispatched (P2-G1, #206); rank predicts
  recurrence but cannot be spent (#200); which row you evict barely matters
  (#198); ARC does not rescue this (#197); top-k does not explain when frequency
  beats recency (#192); the deadline rule loses to its own baseline (gate 2,
  #125).
- The cache is LRU and LRU is ~1.9x off optimal — where the remaining wall is
  (#185).
- Gate 1 re-measured: storage is ~2% of cold cost; the earlier 20% used the
  box's random ceiling, not its sequential one (#136/#137).
- Promotion and the CPU tier share one DRAM budget (P2-G1c, #210); the
  partitioned persistent pool — not retention — is what fails (P2-G2, #213).
- SPEC amendment for the elastic execution controller (#203, #207, #211) and
  the P2-G1b/G1c/G2 preregistrations (#208, #209, #212) are specification and
  harness text, not shipped runtime.

## 0.13.2 — 2026-08-15

### Expert stacks past 2 GiB no longer fault — int64 offset arithmetic

`gemm_4bit_grouped` (and `dgrad_4bit_grouped`) raised an illegal memory access
whenever the packed stack `B` exceeded 2^31 bytes: `eid * stride_be` was
signed-int32, so a stack of exactly 2 GiB was the last one that worked. The
boundary was measured exactly on two shapes (256 × 8 MiB passes, 257 faults;
128 × 16 MiB predicted from the stride math and hit) — it hard-capped the
batch/arena path at DeepSeek-class expert counts.

`eid` is promoted to int64 at load in all four kernels, so every downstream
stride product promotes. Verified: the new boundary test fails on 0.13.1's
kernels and passes on these (experts sampled both sides of 2^31, plus one
grouped call touching both sides in a single launch, against `dequant_ref`);
**26/26 tensors bitwise identical below the boundary**; capture ladder 6/6
with the arena guard's named refusal intact.

## 0.13.1 — 2026-08-15

### Index transfers are capture-conditional (the §11 repair)

0.13.0's pinned-arena index transfers were unconditional. Measured on whole
machines (instrument self-pair clean to ~2%): the arena path cost the
host-bound e2e step **−1.8% median** — a registered gate failure
([`RESULTS-capturability.md` §11](bench/phase1/results/dequant_forward/RESULTS-capturability.md))
— because outside a capture the syncs it removes cost nothing while its
per-call host work does.

`to_device_i32` now takes the arena path **only while the current stream is
capturing** and performs the pre-change pageable build otherwise. The arena is
touched on every CUDA call so it exists before any capture; a capture larger
than the arena refuses by name (`GNF4_PIN_ARENA_INTS`).

Verified under a pre-stamped registration
([`kernel/prereg_capture_conditional_repair.json`](kernel/prereg_capture_conditional_repair.json)):
capture 6/6 with the named refusal; **26/26 tensors bitwise identical** to
0.13.0 and all `expert_ids` forms equal; the e2e gate **PASSED** on a
whole-machine A4000 (cap/pub1 median 1.0040, inside the instrument's own
spread — parity with 0.12.0 by construction and now by measurement).

**Scope change, stated plainly:** the +6.5–15% *uncaptured* kernel-bound win
measured for 0.13.0 (§§9–10) is forfeited — uncaptured, 0.13.1 ≡ 0.12.0. That
result is re-scoped to **captured execution**, where the arena path still
runs. There is no knob; capturing is the switch.

## 0.13.0 — 2026-08-14

### The fused training path can now be CUDA-graphed — five hazards, three never named

The dequant-on-forward baseline captures into a CUDA graph cleanly; gnf4's fused
training path failed 8/8. That is a structural asymmetry against us, because
graphing is how the host floor at small batch would be removed.

CUDA's error (`operation failed due to a previous error during capture`) is what
a **later** call reports after an **earlier** illegal one already killed the
capture, so it never names the offender. Bisected with one attempt per process
(a failed capture poisons the context) in
[`bench/phase1/probe_capture_bisect.py`](bench/phase1/probe_capture_bisect.py):

| | site | what | named beforehand? |
|---|---|---|---|
| HA | `FusedGroupedNf4.forward` | `[int(e) for e in expert_ids]` — one D2H sync **per group** | yes |
| HB | `gemm_4bit_grouped` | pageable `torch.tensor(list, device=)` | yes |
| HC | `build_group_tiles` | **three** pageable transfers per call, called **twice** per step | **no** |
| HD | `dgrad_4bit_grouped` | HB again, in the backward | **no** |
| HE | `lora_delta_grouped` | two more, plus a `repeat_interleave` reading its output length off a device tensor | **no** |

HA wants a Python list and HB wants a device tensor, which is why neither
`expert_ids` form captured. HC and HD key off `sizes`, so neither named candidate
touched them. **With both named candidates removed, capture still failed.**

Fixed as call-path changes — no kernel source, tiling constant, dispatch
threshold or dtype moves, and **every output is bitwise identical** (26/26
tensors, `torch.equal`, both `expert_ids` forms, forward and backward, including
the `dgrad_kernel=False` and `_PAD_WASTE_LIMIT` fallbacks). `expert_ids` is now
accepted and passed through as a device tensor, converted once at the boundary
when a list is given; index tensors reach the device through one pinned async
transfer instead of several pageable syncing ones (8 → 4 per step, list form;
7 → 2, tensor form).

**Which construct is legal inside a capture was measured first**, and it changed
the design: pinned memory *allocated inside* the region still fails. Only a
**pre-allocated** pinned source with `non_blocking=True` is capturable, so the
staging lives in a persistent per-device arena.

The arena answers the reuse hazard the pinned-staging entry below already names
— *"a `non_blocking=True` copy is not ordered against the host writes of the next
call"* — with the event that entry prescribes: the bump pointer rewinds only when
the stream is not capturing **and** the event recorded after the last hand-out has
completed, so the host can never overwrite bytes a pending DMA has not yet read.

**Capturability is a precondition, not a speedup**, and no number here is
reported as one. MoE routing changes every step, so a replayed graph replays the
metadata it captured; making a captured graph *usable* needs a padding or
bucketing scheme with its own registration. Scope registered pre-data in
[`kernel/prereg_capturability_scope.json`](kernel/prereg_capturability_scope.json);
full write-up in
[`RESULTS-capturability.md`](bench/phase1/results/dequant_forward/RESULTS-capturability.md).

### Benchmark harness: two standing defaults

* **Every leg reports its measurement class.** The GPU-busy fraction now runs in
  every leg beside the self-pair rather than as an after-the-fact probe. A cell
  where **either** arm is below 50% GPU-busy is a `step_ratio`, not a kernel
  measurement, and is labelled that way
  ([`kernel/prereg_gpu_busy_labelling.json`](kernel/prereg_gpu_busy_labelling.json)).
  Backfilled onto legs 2 and 3 — the numbers stay, the framing changes.
* **Real prose is the fixture default**; random token ids are opt-in and
  understate the fused advantage by 1.6–1.7×. Routing occupancy, cv, and the
  fixture's *name* land in every receipt.

## 0.12.0 — 2026-08-14

### The package would not import at all on a platform it declares support for

`pyproject.toml` pins triton as `triton>=3.4; platform_system == 'Linux'` — a
deliberate marker, since there is no triton wheel for arm64 Darwin at all
(`pip install triton` there: "No matching distribution found"). A non-Linux
install is therefore a **supported** configuration by this package's own
packaging. It simply did not work: `nf4_grouped`, `mxfp4_grouped` and
`host_gather` each ran a bare `import triton` at module scope, so importing any
of them raised `ModuleNotFoundError: No module named 'triton'`.

The failure landed in exactly the wrong place. What this package promises
without a GPU is specific and pure-torch: `dequant_ref` (whose docstring already
says "Runs on CPU (no CUDA/Triton)"), the README's CPU quickstart, and the
**taught** refusal — "requires CUDA tensors ... use `dequant_ref(packed, absmax,
N, K)`" — that `test_cpu_refusal` pins as doctrine. A raw import error preempted
all three, so a CPU-only user following the README got precisely the unhelpful
error that guard exists to prevent, one import too early for it to speak.

`kernel/_triton_shim.py` centralizes the import. Where triton is present it
binds the real modules and nothing else changes, so the CUDA path is unaffected
by construction. Where it is absent, `@triton.jit` still **defines** the kernels
— they are built at import, so the decorator must succeed — while a *launch*
raises, naming the CPU alternative for the module in hand: `dequant_ref` for
NF4, `mxfp4_pack_ref.dequant_mxfp4` for MXFP4, and for `host_gather`, the honest
answer that a device-side gather over UVA has no CPU equivalent.

This had also disarmed the contributor checklist: `test_readme_cpu_block.py` and
`test_cpu_refusal.py` are an "Always" item in the PR template *because* they are
the CPU-only tests anyone can run — and on a machine without triton they could
not even be collected. Whole kernel suite on such a box went from 196 passed
with 7 collection errors to 235 passed with none. (#78)

### The arena tier could not read DeepSeek-V4's own scale dtype

`nvme_residency._ST_TO_TORCH` had no entry for `F8_E8M0`, so staging a real
DeepSeek-V4 MXFP4 arena died with `KeyError: 'F8_E8M0'` in `segment_geometry` —
and again in `segment_tensor`, which resolves the same table.

The gap was narrow and internally inconsistent: `nvme_bake_nf4._MXFP4_BYTE_DTYPES`
and `mxfp4_residency._PACKED_BYTE_DTYPES` both already listed the tag, with
comments saying V4 labels its MXFP4 experts `I8`/`F8_E8M0` where Kimi K3 labels
both `U8` — same bytes, different label. So this package could **bake** such an
arena and **serve** from it, and only the path through `segment_geometry` — the
one a training tier's geometry check takes — could not read it back.

Found on a rented 3090 after a 149 GB download and a 147 GB relocation bake of
`deepseek-ai/DeepSeek-V4-Flash`; the bake and the load both succeeded and the very
next call raised. Maps to `uint8`, not `float8_e8m0fnu`: these tags label **bytes
to hand back unchanged**, and materializing an e8m0 exponent as a float then
casting yields the value rather than the exponent byte, scaling every block by
`2**-127`. (#75)

### `preadv` scatter: rows land in per-segment staging by DMA, no host copy

`fetch_raw` now issues ONE scattering read per row — `os.preadv` takes an iovec list, so the
kernel writes each segment straight into its staging slot. The CPU never touches the bytes.

That matters twice over. Profiling a layer fetch found the host memcpy at **39.7%** of it,
and — separately — that a CPU write to pinned memory makes the FOLLOWING H2D **~6x slower**
(70.5 ms vs 11.65 ms for the same 281 MB, same tensors, same process). A host copy is
charged once to make and once as a penalty on the transfer. Both are gone.

Measured on a real K3 layer (896 experts, top-16 decode, 281 MB):

| | per layer | achieved | of device |
|---|---|---|---|
| original | 1113.1 ms | 0.757 GB/s | 11% |
| + single fetch (#74) | 387.3 ms | 0.725 GB/s | — |
| + pinned staging (#76) | 111.4 ms | 2.52 GB/s | 11% |
| **+ scatter** | **54.3 ms** | **5.17 GB/s** | **75%** |

`scatter == copy` **bitwise on real released K3 bytes**, checked on the pod, not only against
toy fixtures.

**It refuses rather than guesses.** O_DIRECT needs every iovec base and length
`align`-aligned, and `preadv` fills sequentially so inter-segment gaps and row padding need
scratch. `_scatter_layout()` returns None unless every segment length and every gap is
align-aligned, and `fetch_raw` records `last_fetch_path` so a fallback is visible — a silent
one would be a silent multi-x regression. K3 qualifies (all six lengths are multiples of
4096, `row_stride == row_bytes`); the shared toy fixture does NOT, which is why the scatter
tests carry their own aligned fixture and assert the path taken.

Short reads resume INSIDE the buffer they stopped in (`_advance`), not at the next one —
getting that wrong would drop or duplicate a segment's bytes and produce a plausible tensor.

### `ArenaExpertSource.fetch_raw` lands rows in pinned staging — 3.5x

`fetch_raw` copied every byte on the host **three times** before the device saw it:
`bytearray(mv[...])` once per SEGMENT per expert (a required copy, since the landing
buffer is reused, but a Python-level one), then `torch.stack`, then a pageable
`.to(device)`.

The measured symptom was that the path ran at **~0.72 GB/s regardless of the device** —
identical on a 6.88 GB/s and a 22.71 GB/s NVMe. That is a host ceiling, not a read limit.

Now the reader's bytes go straight into a **pinned `[E, length]` staging tensor per
segment**, reused across calls, and each segment moves to the device in one transfer. This
is `nvme_residency.segment_into`'s shape applied to the serving path, which predated it.

Measured on a real K3 layer (896 experts, 17.5 MB rows, top-16 decode), same slice, same
bench, same pod class:

| | per layer | achieved |
|---|---|---|
| before | 387.3 ms | 0.725 GB/s |
| after | **111.4 ms** | **2.52 GB/s** |

**3.5x**, and 10x cumulative with the amplification fix above (1113 -> 111 ms). Bytes read
are unchanged at 18,529,910,784 — the fix removes host copies, not reads, and the counter
confirms it.

Returned tensors never alias the staging: `.to()` is a no-op when the source is already on
the target, so on the DEFAULT `device="cpu"` the result would have handed back the reused
buffer and the next fetch of the same expert count would rewrite a caller's earlier result
in place (Cursor Bugbot). Detected by pointer identity rather than by comparing device
strings, which get `cuda` vs `cuda:0` wrong.

The device transfer is **synchronous on purpose**: staging is reused, and a
`non_blocking=True` copy is not ordered against the *host* writes of the next call, so the
CPU could overwrite staging mid-DMA. Making it async needs an event recorded here and
waited on before reuse. Still ~9x under this box's device rate (22.94 GB/s at qd=16), which
stays open in #73.

### `moe_layer_forward` read every expert row three times

A row carries all six segments, but `moe_layer_forward` called `fused_stacks`
once per projection and each call independently ran `fetch_raw` — reading the
whole row, returning two segments, discarding four. Measured on a real 1-layer
K3 slice (896 experts, 17.5 MB rows, top-16 decode): **842 MB read where 281 MB
is needed**, confirmed to the byte by the reader's own counter.

One `fetch_raw` now serves all three projections. `fused_stacks` gained
`raw=` so a caller wanting more than one projection can fetch once; passing it
is what removes the amplification, and single-projection callers are unchanged.

Measured alongside it and NOT fixed here: the path achieves **0.757 GB/s against
6.88 GB/s** available on the same file, same pod, same queue depth — a further
9.1x that is neither the amplification nor the device (gnf4#73).

The gate lives in its own `test_arena_fetch_amplification.py` rather than in
`test_arena_experts.py`, which the packaging guard allowlists as "needs CUDA" and
CI therefore never runs. It stubs the GEMM, because the question is how many
times the bytes are read, not what the kernel computes.

## 0.11.0 — 2026-08-13

### `bake_nf4 --absmax-dtype bf16`: 5.6% off every arena row, bitwise lossless

absmax is **11.1% of a Qwen3-30B row** (294,912 of 2,654,208 B) and shipped as fp32.
For a bf16 checkpoint it can be stored bf16 with **no change to any computed value**:
absmax is `|w|.amax()` over a block, so it *is* one of the source magnitudes, and the
maximum of a set of bf16 values is a bf16 value. Measured on the real Qwen3-30B —
**80/80 expert tensors bitwise identical** after a bf16 round-trip, with an fp32-source
control correctly *not* identical.

Against ground truth (the original bf16 weights), where the NF4 quantization floor is
12.0766% relative RMSE:

| absmax storage | rel. RMSE | vs the floor | row |
|---|---|---|---|
| fp32 | 12.0766% | — | — |
| **bf16** | **12.0766%** | **+0.00%** | **−5.6%** |
| int8 (per-256 linear) | 12.0852% | +0.07% | −8.3% |

int8 was the obvious candidate and is the worse trade: 2.7 more points of row for a
numerics change, a re-bake accepted as a different quantization config, and a kernel
contract that excludes nested absmax.

- **`--absmax-dtype {f32,bf16,auto}`**, default **`f32`** — unchanged behaviour. The index
  is self-describing, but *older readers are not*: one predating this refuses the segment,
  so flipping the default would break them on a library upgrade alone.
- **`auto`** decides from the **source dtype** (a proof) rather than by sampling values (a
  guess that can pass on the experts it looked at).
- **`cast_absmax` refuses an inexact cast** instead of rounding quietly, and is applied in
  `bake_nf4` after the quantizer — so an *injected* `quantize_fn` cannot return a width the
  row geometry did not budget for, which would write a short row and shift every later
  offset.
- **`segment_into` widens** bf16/fp16 segments into an fp32 destination via a converting
  `copy_` instead of a memcpy. VRAM and the kernel contract are untouched: bf16 on disk,
  fp32 absmax in VRAM. `widening_casts()` is exported so consumers test the same table;
  **narrowing is not in it and must not be added.**

### The arena reader's queue depth scales with the host's CPU budget

`ArenaReader(qd=...)` and `ColdTier(qd=...)` now default to `None`, which resolves to
`clamp(cpus // 4, 4, 16)` via `nvme_reader.default_qd()`.

The old fixed `qd=4` was measured optimal on a 12-core box that sat at load ~9.8, where 8
and 16 came back *worse*. Re-measured on an idle 32-vCPU L40S against the same arena and
the same scattered pattern, that inverts:

| qd | O_DIRECT | vs qd=4 |
|---|---|---|
| 1 | 2.04 GB/s | 0.38x |
| 4 | 5.31 GB/s | — |
| 8 | 5.95 GB/s | +12% |
| 16 | 6.13 GB/s | +15% |

So 4 was tuned to a CPU-starved regime rather than to the device.

**This cannot regress a smaller host:** the divisor is coarse and the floor is 4, so
anything under ~20 CPUs gets exactly the depth it got before. The cap is 16 because that
is where the measurement stops.

`cpu_budget()` reads the **cgroup quota** before `sched_getaffinity`/`cpu_count`: in a
container with a CPU quota and no cpuset both of those report the *host's* cores — 256 on
the box above, where the real budget was 27.2.

The serving path (`arena_experts.ArenaExperts`) already defaulted to `qd=16` and is
unchanged; the measurement covers the training access pattern only.

## 0.10.0 — 2026-08-13

### `bake_nf4` handles fused expert layouts (Gemma-4, GraniteMoe)

A fused checkpoint ships **one 3-D `[E, X, Y]` tensor per layer** instead of per-expert
2-D tensors, and was unbakeable. Now detected rather than flagged: when per-expert
discovery finds nothing, `E` is read off `shape[0]`.

The arena row format needed no change — `bake_nf4` already quantizes `cat[gate;up]` as one
`[2I, H]` matrix and Gemma-4 ships it pre-concatenated (`[128, 1408, 2816]` slices to
exactly that). Neither did the provenance schema: the record is already
`(file, byte range, sha256)`, and a fused slab is a byte range like any other, so
`verify --against-source` re-checks exactly the bytes consumed.

Verified end-to-end on `google/gemma-4-26B-A4B`: **8/8 arena segments byte-identical** to
what experts4bit-qlora's loader builds, **8/8 provenance ranges** re-read and matched. A
full 3840-row / 12.85 GB bake then trained end-to-end, with step-0 loss bit-identical to
the host-resident arm — the check that catches a wrong expert ORDER, which no hash would.

**Refuses what it cannot bake correctly.** Per-slab and whole-stack quantization coincide
only when each expert's numel is a multiple of the 64-element block. That is asserted per
projection, because a checkpoint failing it would bake rows the loader silently cannot
reproduce.

### `capacity_for_bytes` no longer over-promises rows for pinned tiers

It returned `usable_bytes // row_stride`, assuming a row costs exactly its stride. For a
pinned tier — the default, and the one the docstring points callers at — that hands back a
`hot_rows` that OOMs partway through the first training step.

`pinned` now defaults to `True` and applies `PINNED_ROW_FACTOR = 1.9`; `pinned=False` gives
the old arithmetic for the mmap tier; `factor=` overrides.

**The constant is conservative and not well determined.** A follow-up measurement across
five `hot_rows` values found the relationship is not linear in `hot_rows` over the range
that matters — 3.1 GB of extra pinned buffer between 2048 and 3216 rows did not move the
requirement at all, and three explanations for that were tested and refuted. Every
measurement says 1.9 **under**-promises, so nothing built on it is unsafe, but it should be
read as a safe bound rather than a measured cost. See grouped-nf4-gemm#58.

Not this module's doing either way: the same effect reproduces on a bare
`torch.empty(n).pin_memory()` with no gnf4 code in the process.

### The bake says what it searched for

Discovery matching nothing surfaced as `ValueError: max() arg is an empty sequence`, naming
none of the three things that decide the match. That cost a diagnosis twice — Kimi K3's
`.weight_packed`, then Gemma-4's fused layout. The error now prints the prefix, marker and
key it searched for, plus either the near-miss names the checkpoint really has or, when the
layout is fused, that this path does not support it. `--prefix` and `--moe` are exposed on
the CLI; `bake_nf4()` always accepted them.

## Shipped in 0.10.0: the `dgrad_kernel` default (merged 2026-08-12, after 0.9.0, under an "Unreleased" heading; there was no 0.9.1)

**`dgrad_kernel` now defaults to `True`.** The single-launch dgrad has been
opt-in since 0.7.0, so the QLoRA backward took the per-expert decode loop unless
a caller asked otherwise.

- **Why it flipped.** The loop decodes through `dequant_ref`, so its gradient is
  exact — that was the entire case for the old default, and it never priced
  itself against the gap 0.7.0 had already measured: **5.92 ms vs 61.78 ms**
  (gate_up, E=256) and **3.28 ms vs 85.12 ms** (down, E=256) on an A2000 at
  T_cat=4096, with the composed training step at **403.7 → 26.5 ms**. The loop
  materializes a decoded expert per group, which is exactly the round trip the
  fused forward exists to avoid: the shipped default was paying the forward's
  thesis back in the backward.
- **Fidelity.** ~2.9e-3 relative against the exact loop — an order of magnitude
  inside bf16's own mantissa budget (eps ~3.9e-3, and a K-term dot accumulates
  ~sqrt(K) of it). Not zero, which is why this is a changelog entry and not a
  silent tweak.
- **Escape hatch unchanged.** `dgrad_kernel=False` restores the exact loop — use
  it for a bit-exact A/B against a reference trainer, or convergence forensics.
  Every guard still declines to the loop on its own: ineligible shapes, non-bf16
  gradients, evicted storage, and offload-staged weights on another device.
- `test_dgrad_kernel_is_off_by_default` is inverted to
  `test_dgrad_kernel_is_on_by_default` and now pins **both** halves — the
  default must be the kernel, and `dgrad_kernel=False` must still reach the
  exact loop, so the escape hatch the new default depends on is itself tested.
  Mutation-verified: restoring the old default fails it.
  `test_fused_backward_matches_dequant_reference` now pins `dgrad_kernel=False`
  explicitly, so its exactness assertion keeps meaning what it says instead of
  silently re-scoping to whatever the default becomes.

## 0.9.0 — 2026-08-12

**The arena grew a staging seam: `segment_into` fills a destination the caller owns.**

- **`nvme_residency.segment_into(tier, index, layer, experts, suffix, out, rows=…, non_blocking=…)`.**
  `segment_tensor` is the *serving* seam and allocates its own `[R, *shape]` result,
  which a staging path cannot use: staging holds one reusable buffer (or writes
  straight to the device) and fills only the routed rows of a full-shaped
  `[E, …]` destination. A pageable result is also a quiet correctness trap —
  copying from pageable memory silently downgrades `non_blocking=True` to a
  synchronous copy, so a caller believes it overlapped a transfer it did not.

  When the tier is pinned this is genuinely zero-bounce. `ColdTier` already lands
  rows in pinned memory, so the segment is read out of the pinned slot itself:
  disk → slot → `out`, with no intermediate host allocation. `segment_tensor`
  cannot do that at all — `torch.frombuffer` needs a writable buffer, so it copies
  through a `bytearray` first. Unpinned tiers keep that fallback, correct but with
  the extra copy.

  Bytes move as `uint8`, so bit-identity holds by construction rather than through
  a dtype-reinterpretation step that could disagree with `segment_tensor`'s.

- **`nvme_residency.segment_geometry(index, suffix)`** — `(dtype, shape_per_expert,
  seg_off, length)` without touching the tier, so a caller can size its landing
  buffer at setup rather than after the first row is resident.

- **Destinations that cannot be filled correctly are refused, not mangled.** A
  mismatched dtype reinterprets the bytes, a wrong trailing shape shifts every
  row, and a non-contiguous `out` makes `reshape(-1)` a copy that is silently
  discarded. Each raises with the mismatch named.

- **13 tests, wired into CI's NVMe step.** `test_packaging_covers_kernel` caught
  that the new file would otherwise have run nowhere — the guard working as
  designed. The pinned branch is exercised against a stand-in tier whose
  `pinned_tensor()` is an ordinary CPU tensor, because the `[slot, off:off+len]`
  arithmetic is where a skew hides and both a wrong stride and a dropped segment
  offset produce plausibly-shaped output. Two mutations confirmed the suite is
  armed: dropping the segment offset on the pinned path, and ignoring `rows=`.

  A real pinned `ColdTier` needs CUDA and is **not** exercised on CPU CI.

Consumer: `experts4bit-qlora`'s arena-backed training path
(`enable_nvme_train_residency`) stages every layer through this.

**Also, CI-side — no effect on the published wheel:**

- **The README link check stopped calling throttling a dead link.** It opened a
  fresh TLS connection for each of ~35 links in a tight loop and GitHub's edge
  dropped some of that churn, so the step failed on load — SSL handshake timeouts
  here, and on `experts4bit-qlora` a run reporting 28 of 28 links dead on a tree
  where every path existed. Established by measurement, not assumption: a URL that
  failed four `urlopen` attempts in a row answered 200 three times in a row under
  `curl`. One pooled keep-alive connection per host fixes it — 35/35 in 16 s.
  Retry is a backstop, scoped to answers that are not verdicts: **404 and 403 are
  never retried into a pass**, because a gate that turns dead links green is worse
  than one that is merely flaky.
- **The link check no longer forwards `Authorization` across origins.** Replacing
  `urlopen` with a hand-rolled `http.client` loop silently dropped its cross-host
  header stripping, and GitHub 302s assets to `*.githubusercontent.com` and object
  storage — so the Actions token would have followed. Same-origin only now (scheme
  **and** host; an `http` downgrade counts as foreign). Caught by Cursor Bugbot on
  #47.

## 0.8.3 — 2026-08-12

**Test isolation enforced, not just documented.**

- **`pytest kernel/` on a GPU box now refuses up front instead of aborting mid-run.**
  `TRITON_INTERPRET` is read when triton is first imported and latches for the life of
  the process. Two test files set it at module scope, so collecting one flipped the
  global knob and the process then died with `Cannot call @triton.jit'd outside of the
  scope of a kernel` — a stack dump, not a test failure. A fixture cannot fix it (triton
  has already read the variable before any test runs), so `conftest.py` rejects the mixed
  run and prints the split commands. The constraint was documented; nothing enforced it.

  Gated on a CUDA device actually being present. The crash needs a test that launches a
  real kernel, and with no device those skip, so mixing is harmless — which is exactly
  CI's "CPU-reachable suites" step, running `test_mxfp4_interp.py` alongside eight
  compiled-path files and passing. Refusing on filenames alone would have broken that
  green step.

## 0.8.2 — 2026-08-11

Backfilled: this entry was missing when 0.8.2 shipped.

- **Malformed k-quant input raises `ValueError` with diagnostics rather than tripping a
  bare `assert`.** Asserts vanish under `python -O`, so on-disk validation stated as an
  assert is validation that silently disappears in exactly the deployment that strips it.

## 0.8.1 — 2026-08-11

Backfilled: this entry was missing when 0.8.1 shipped.

- **The fused path is refused below triton 3.4** — it crashed there, and the obvious
  guard then made it silently *wrong* rather than absent. Both halves fixed (#45).

## 0.8.0 — 2026-08-10

**GGUF k-quant decode lane.** Reads released GGUF files and computes their bytes
directly — never a re-quantization — so a llama.cpp-format checkpoint can be served
from the exact weights its publisher shipped.

- **`kernel/kquant_ref.py`** — pure-torch dequant for `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/
  `Q6_K`/`Q8_0` plus `F32`/`F16`/`BF16` passthrough, dispatched **by ggml type per
  tensor**. That is what makes any publisher's file work through one table: a
  "Q4_K_M" file is a mix (attention in Q4_K, some ffn in Q6_K, norms in F32), and
  dynamic quants re-mix per tensor. Scope was set by parsing real released headers,
  not filenames. IQ i-quants refuse explicitly rather than guess a codebook.
- **`kernel/gguf_reader.py`** — GGUF v2/v3 header parse (metadata, tensor table,
  absolute byte extents). Every length is bounds-checked before use and a truncated
  header raises `NeedMoreBytes(minimum)` instead of guessing, so the same parser is
  safe against a ranged prefix as against a local file.
- **Oracle-adjudicated bit-exactness.** `kernel/test_kquant_ref.py` compares against
  gguf-py (the llama.cpp project's own numpy implementation) with int32-view equality
  — disagreement is STOP, not tolerance. A synthetic arm always runs; an env-gated arm
  checks sha256-pinned tensors range-fetched from real released files by
  `scripts/fetch_gguf_fixtures.py`.
- Validated on real bytes at scale: 27 sampled tensors across two publishers' 30B
  GGUFs (every quant type, layers 0 through 51) decode bit-exact and finite.

## 0.7.1 — 2026-08-06

Docs-only patch: the PyPI page for 0.7.0 froze a warning that has since been resolved
by measurement, and the training work had no README presence at all.

- **The dgrad layer-composed caveat is retired.** 0.7.0 shipped "layer-composed fidelity
  is unmeasured — gate a real run on your own parity check." Measured same-day at 16 and
  48 layers from the published wheels (experts4bit-qlora `bench/dgrad-gate/`): dgrad adds
  nothing to the fused lane's composed gradient error (4.97e-2 → 4.99e-2 mean at 48
  layers), an fp32-truth arm shows every lane on the composed bf16 noise floor (the fused
  lane *closest* to truth at 16 layers), and a 20-step real-data trajectory gate passes at
  a third of its band with dgrad at 2.87x the reference's step rate.
- **sm_120 verified.** 66 kernel tests at the v0.7.0 tag pass on an RTX PRO 4500
  Blackwell (capability 12.0 — the same arch as the RTX 5090); `_DGRAD_DEFAULT` tuned on
  sm_86 holds there, every swept config bit-identical, and dgrad measures 67–103x over
  the Python decode loop (vs 10–26x on sm_86).
- **README documents the 0.7.0 training work** — `dgrad_4bit_grouped` in the entry-point
  table, a training section with the measured numbers, and the opt-in's semantics.
- **Attribution**: the comparison baseline in the 0.7.0 notes (`enable_batched_train`)
  is @jiwoon-ahn's whole-stack-dequant approach from experts4bit-qlora#38; now credited.

No code changes; the kernel is byte-identical to 0.7.0.

## 0.7.0 — 2026-08-06

**Both per-expert Python loops in the training lane are gone.** They were the
dominant cost of a fused training step and each hid the other: removing one alone
buys little, because whichever remains dominates.

**`dgrad_4bit_grouped` — the backward of `gemm_4bit_grouped`, in one launch.**
There was no backward kernel at all, so `FusedGroupedNf4.backward` looped the
active experts in Python with a `dequant_ref` + matmul each. At 256 experts over
40 layers that is ~10k decode+matmul pairs per step, measured at 78-84% of an
experts4bit-qlora training step.

The transposed contraction cost nothing structurally: the weight tile is
`[BLOCK_N, BLOCK_K]` in both directions from the same pointer arithmetic, and
with `BLOCK_K` dividing 64 the whole output tile sits in one quant group, so the
absmax column index is a scalar rather than a gather. Against the per-expert
decode oracle on an A2000, T_cat=4096: gate_up E=256 **5.92 ms vs 61.78 ms
(10.4x)**, down E=256 **3.28 ms vs 85.12 ms (26.0x)**. A tile sweep put the
default config at 0.91x of the *forward* kernel's time on the same problem — it
reaches the forward's ceiling. Every config in the sweep produced bit-identical
output, so the config knob is speed, not fidelity.

It materializes nothing: the decode happens in registers inside the GEMM as the
forward does, preserving "packed bytes are the only residency". The whole-stack
dequantize alternative also beats the loop but spends ~1.6 GB per layer at
production width.

**Opt-in** via `dgrad_kernel=False` on `FusedGroupedNf4`,
`gemm_4bit_grouped_train`, and `fused_grouped_lora`. The default stays the loop,
whose gradient is EXACT (it decodes with the same oracle the reference uses, and
a test asserts `grad_rel == 0.0`); the kernel accumulates fp32 in a different
order and lands near 2.9e-3 — inside the bf16 budget, not zero. Opted in it
declines rather than fails: `dgrad_eligible()` is askable before launch, and the
fallbacks are non-bf16 gradients, a `BLOCK_K` that does not divide the quant
blocksize, empty/evicted storage, and offload-staged weights on another device —
where the kernel would need the whole stack resident, which is what offload
exists to avoid.

**`lora_delta_grouped` is batched.** It ran a Python loop over experts in the
*forward*, putting `2E` matmul nodes per projection per layer on the autograd
graph and paying for them again in backward. Padding the groups and running two
`bmm`s measured **2.96x on the end-to-end training step** at E=256 (403.7 → 136.5
ms) for +36% peak memory, gradients agreeing to 1.6e-3. Past `_PAD_WASTE_LIMIT`
(4x real rows) the loop is used instead, so pathological router skew cannot cost
more than it did before; the loop survives as `_lora_delta_grouped_loop` and is
the oracle the tests compare against.

**Together**, on the same A2000 step at E=256: **403.7 → 26.5 ms (~15x) at 134 MB
peak**. For scale, experts4bit-qlora's kernel-free `enable_batched_train` runs
that step in 25.0 ms but at 417 MB — this lane now matches it at under a third of
the memory.

That comparison baseline is not ours: `enable_batched_train` implements
@jiwoon-ahn's whole-stack-dequant approach from
pjordanandrsn/experts4bit-qlora#38. Measuring against it is what made the size of
the backward gap visible in the first place — see #34.

Layer-composed fidelity of the dgrad path is unmeasured. This repo has seen a
per-op-more-accurate path cost +0.023% perplexity through 16 layers, so gate a
real training run on your own parity check before flipping it on.

## 0.6.0 — 2026-08-02

**`bake_nf4(source="fp8")`: block-scaled FP8 checkpoints can be baked.** Until now the bake
read `bf16` or `mxfp4`. DeepSeek ships *both* formats under the same tensor names —
V4-Flash's experts are MXFP4 (137 GiB), **V4-Flash-Base's are block-scaled FP8 e4m3
(258 GiB)** — so the Base checkpoint could not be baked at all, and the `source="mxfp4"`
path pointed at it produces a correct-shaped arena of nonsense rather than an error.

Two things differ from the MXFP4 path and both are silent if crossed:

* **The on-disk shape is already logical.** MXFP4 packs two nibbles per byte so the bake
  doubles its K back; FP8 is one byte per element, and doubling here would describe a
  matrix twice as wide as the model has.
* **The scale is an F32 per `[128, 128]` tile**, not an e8m0 byte per 32 elements, and it is
  already the multiplier — no `2**(x-127)`. `read_fp8` rejects an `F8_E8M0` scale (that
  means MXFP4) and a non-`F8_E4M3` weight, rather than reading either as the other.

Validated against the real 149 GB `DeepSeek-V4-Flash-Base`: the reader is **bit-identical**
(max relative error `0.000e+00`) to `experts4bit-qlora`'s independently written
`dequantize_fp8_blocks`; geometry resolves to the correct `43L x 256E, I=2048, H=4096`; the
full arena bakes to **155.8 GB in 4890 s**; and the served model answers
`"The capital of Japan is"` with ` Tokyo` at p=0.90.

5 tests on a synthetic FP8 snapshot (no checkpoint needed), 3 of which fail against 0.5.1.

## 0.5.1 — 2026-08-01

**0.5.0's `source="mxfp4"` bake could not read a Kimi K3 checkpoint, which is the one it
was fixed for.** 0.5.0 made `read_mxfp4`'s tensor suffixes a parameter (`mxfp4_suffixes`)
because K3 spells them `.weight_packed`/`.weight_scale` where DeepSeek-V4 says
`.weight`/`.scale`. It left the two places that go looking for those tensors — expert
DISCOVERY and the geometry probe — hardcoded to `.weight`. So on a K3-spelled checkpoint
nothing matched, and the bake died one line in with
`ValueError: max() arg is an empty sequence`.

Parameterizing the read was necessary and not sufficient. The signature tests 0.5.0 shipped
passed either way; **only running it on real K3 bytes found this.**

Verified on the A2000 against the real 1.4 TB `moonshotai_Kimi-K3` checkpoint: discovery
now finds all **896 experts/layer**, geometry resolves to I=3072 / H=3584, and a 4-expert
slice bakes in 5 s. The baked NF4 matches the source MXFP4 it came from at **cosine 1.0024,
mean relative error 0.079** — which is NF4 re-quantization error, as expected, not agreement
by construction.

Two tests, both on a synthetic K3-spelled MXFP4 snapshot so they need no checkpoint: one
that the bake completes and its provenance chain still closes against the source, and one
that the WRONG (V4) suffix pair raises rather than producing an empty or half-built arena.
The first fails against 0.5.0 with that same `max()` error.

## 0.5.0 — 2026-08-01

**DeepSeek-V4's experts, read and served from a native MXFP4 arena.** This is the half of
`experts4bit-qlora` 0.8.0's V4 path that lives here: `enable_mxfp4_nvme_residency` imports
`Mxfp4NvmeResidencyV4` and `V4_RESIDENCY_KINDS` from this package, so without it the
documented V4 arena path raises `ImportError`.

`nvme_bake_nf4` gains a `source="mxfp4"` bake — a **relocation** of the released bytes
rather than a re-quantization, which is why it is both smaller and faster to produce than
the NF4 lane (V4-Flash: 147 GB and ~80 s, against 156 GB and a full quantize pass) — plus
`proj=` for V4's `w1`/`w3`/`w2` spelling and `moe=` for its block name.

`Mxfp4NvmeResidencyV4` is a third epilogue, and it is neither parent's: gpt-oss's **clamps**
with SwiGLU's **combination**, over a **clean-concat** `gate_up` (like K3, unlike gpt-oss's
interleaved columns). Three independent choices, each of which produces a correctly-shaped
tensor when taken from the wrong parent.

It also evaluates the GLU in **fp32** and casts back only for the down projection, because
V4's reference does (`self.w1(x).float()`); the sibling epilogues stay in compute dtype
because *theirs* do. Reproducing an epilogue means reproducing its precision, not only its
shape — the same correction made across all five execution engines in
`experts4bit-qlora` 0.8.0.

`test_mxfp4_v4.py` gates all of it (pure python, no GPU, wired into CI): the transcribed
reference, the one-sided gate clamp, not-gpt-oss's-GLU, clean-concat-not-interleaved, and
the fp32 evaluation — the last asserted structurally, since the cast back to compute dtype
is larger than the difference a numeric test would be trying to see.

## 0.4.0 — 2026-07-31

**Version-number correction. No code change from 0.3.1.**

0.3.1 shipped `#26` (prefill — many tokens per call) alongside a packaging fix and
described itself as "nothing else changed". A new capability went out under a patch
label, so anyone reading versions rather than diffs had no signal it existed. 0.4.0
is the same tree under the number semver says that feature warranted, and 0.3.1's
entry now describes what it actually contained.

Nothing to migrate: if you are on 0.3.1 you already have prefill.

## 0.3.1 — 2026-07-30

**0.3.0 announced two modules it did not ship.** `mxfp4_residency` and
`nvme_residency` were absent from `pyproject`'s `py-modules` allowlist, so they
were never in any wheel — while 0.3.0's release notes described
`K3_RESIDENCY_KINDS`, `fuse_gate_up_segments` and `Mxfp4NvmeResidency` as
shipped. Anyone who followed those notes got `ModuleNotFoundError`.

`py-modules` is an explicit allowlist: adding a file under `kernel/` does not
package it, and nothing warned. `kernel/test_packaging_covers_kernel.py` now
diffs the directory against the allowlist and fails naming the missing modules,
so the next gap lands on the pull request instead of on a user. A module that
genuinely should not ship goes in `_DELIBERATELY_UNPACKAGED` with a reason,
which keeps that decision visible rather than silent.

**Correction (added after release): 0.3.1 also shipped a new capability, and its
notes said it did not.** `#26` — prefill: the engine takes many tokens per call —
merged to `main` before the packaging fix and was swept into this tag. The line
"nothing else changed" was written from the packaging work alone rather than from
the full `v0.3.0..main` delta, and it is wrong.

What that feature does: the engine was decode-only (`a_buf.copy_(x.expand(k, -1))`
broadcasts ONE token's hidden state across the k slots). The *kernel* never was —
`gemm_mxfp4_grouped`'s `sizes` is a per-group token count and already switches to
the tiled path above one row — so this is engine plumbing. Prefill is not decode in
a loop, and the difference is I/O: stepping T tokens re-reads the whole dense side T
times and every routed row T times; entering each layer once for the prompt reads
each *distinct* expert once. Measured on Kimi K3 at full depth, 7 tokens: dense
108.76 GB once vs 761 GB; expert rows 7,080 vs 10,304 (31 % deduped by route
overlap); **233 GB vs 942 GB of I/O, 187.4 s vs 643 s**. VRAM peak unchanged at
**3.59 GB**.

By semver that warranted a minor bump, not a patch. See 0.4.0.

## 0.3.0 — 2026-07-30

**If you are on triton 3.2, the pipelined MXFP4 engine did not work at all.**
Both kernel factories imported `triton.language as tl` into their *locals*. With
`from __future__ import annotations`, `BLOCK: tl.constexpr` is the **string**
`"tl.constexpr"`, which triton resolves against the jitted function's
`__globals__` — triton 3.4 tolerates it, 3.2 raises `NameError('tl is not
defined')` from inside the compiler. Moving `tl` to module globals takes
`test_mxfp4_residency`'s companion suite from **7 failed to 7 passed** on a
triton-3.2 box.

**Experts now serve from NVMe, and the arena you already baked is readable
whatever order it was baked in.** `Mxfp4NvmeResidency` reads gate_up at one
computed offset, so it needs the two blocks segments adjacent and the two scales
segments adjacent — while `arena_experts.K3_KINDS`, the released-K3 spelling,
interleaves per projection. Both orders are legitimate; they are for different
consumers. Rather than force a re-bake of 1.45 TB, the gather takes a per-piece
`(src, dst, len)` table and lands segments where the engine expects them: no
extra bandwidth, nothing on disk touched, **any bake order readable**. The
identity case keeps the original contiguous kernel, so the previously measured
path is untouched.

`K3_RESIDENCY_KINDS` carries the real tensor names in the order this engine
wants, and the two constants cross-reference each other so the trap is visible
from either file. A mis-ordered arena is now refused with a message naming the
order that works, instead of "trailing dims differ".

**The k slots are shared across layers.** They were per-layer, so VRAM scaled
with depth — on a 92-layer model that is the difference between fitting and not.

**Also:**

- `nvme_reader`: a pinned tensor is **not** reliably page-aligned. O_DIRECT
  needs the buffer address aligned, and assuming `pin_memory()` delivers that
  is how a good checkpoint reads as a corrupt one.
- K3's SiTU activation is registered from the **release source** — none of the
  guesses matched.
- `moe_layer_forward` passed **model-global** expert ids into the kernel's
  stack index, which reads out of bounds silently. Every toy fixture used ids
  smaller than the group count, so they indexed validly by coincidence; on
  896-expert K3 with top-16 it would have corrupted essentially every layer.
- The equivalence fixture quantized random nibbles against random e8m0 scales,
  whose magnitudes a GLU squares into overflow — and `torch.equal` is False for
  identical NaNs, so byte-identical outputs compared unequal. It now quantizes
  realistic weights and compares bitwise.

**Receipts** (`docs/`): the Phase-1 oracle passes — decode bit-identical to
compressed-tensors across 33,030,144 elements, max delta 0. A real-bytes arena
round-trip on released Kimi-K3 matched 48/48 segments against the shipped
safetensors, with a byte-flip negative control. Each carries a note on what its
OpenTimestamps anchor does **not** prove: the stamps were applied after the runs,
so they establish the text has not changed since, not that the protocol predated
the data.
