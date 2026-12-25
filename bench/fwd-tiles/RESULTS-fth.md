# FTH: with no forward tile taller than 64 rows, a synthetic training step on an RTX 5090 takes 2 to 7 % less time; the switch stays opt-in (#621)

**Registered outcome: the gate HELD, and all four lengths HELD with both adapter dtypes.** This licenses two proposals and changes no default.

One RTX 5090, 2026-12-24, one started box, $0.28 in all. The
[registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/4d6eb2526e23d70aa8dc6f044ac2326ff8d580ab/bench/fth/FTH-PREREG.md) was pushed before the box started. Kernels, runner and
scripts at `781d686090191b2d27d2cb65744344c838c4f311`. The first box, id `fth-5090-1`, never answered and ran nothing; its cost is in the total. The reading is the registered retry, `fth-5090-1-r1`.

**This is a stand-in for the layers, not a training step:** eight MoE layers at Qwen3-30B-A3B's shape, with random weights and made-up routing, and no attention, router, norms or optimizer.

## Outcome

**Gate: HELD.** Tiles of 64 rows give the forward's output of 128 rows bit for bit.

`cap` is the shipped step with `GNF4_PREFILL_TILE_MAX=64`, `reuse` the shipped step. Each bar needs both dtypes.

| tokens | adapters | bar | `cap` over `reuse`, median of 24 blocks | the same with a new routing's cost in both arms | that cost, ms | outcome |
|---|---|---|---|---|---|---|
| **4,096** (primary) | bf16 | 0.98 | **0.947** | 0.948 | 0.0 | **HELD** |
| | fp32 | 0.98 | **0.958** | 0.965 | 65.1 | |
| 1,536 | bf16 | 1.00 | 0.931 | 0.923 | -0.9 | **HELD** |
| | fp32 | 1.00 | 0.945 | 0.945 | 0.8 | |
| 2,048 | bf16 | 1.00 | 0.945 | 0.945 | -2.5 | **HELD** |
| | fp32 | 1.00 | 0.959 | 0.968 | 44.3 | |
| 8,192, raised limit | bf16 | 1.00 | 0.977 | 0.977 | -0.1 | **HELD** |
| | fp32 | 1.00 | 0.981 | 0.985 | 125.4 | |

- **The fifth column is the one a proposal rests on.** In training every step has a new routing, and the timed steps shared one. **Its cost was measured on `reuse` only**: what a new routing costs `cap` is not
  known. The column divides two medians, so it can differ a little from the bar's ratio where the cost is nothing.
- At 4,096 tokens it is under 0.98 for both dtypes. So the registration's narrower outcome, "HELD on a shared routing only", does not apply.
- `cap` was faster in every one of the 192 blocks. In every cell the four repeat readings fall on the bar's side too.
- No peak rose by more than 12 KiB. The loss was the same number in every arm. The worst gradient difference of `cap` was 0.41 % (bar: 3 %); `reuse` run twice on one routing differs from itself by up to 0.39 %.

## Against the forecast

| tokens | forward kernel, 64 over 128 rows: forecast | timed | step, bf16: forecast | read | step, fp32: forecast | read |
|---|---|---|---|---|---|---|
| 1,536 | 0.85 | 0.82 | 0.948 | 0.931 | 0.958 | 0.945 |
| 2,048 | 0.90 | 0.88 | 0.967 | 0.945 | 0.974 | 0.959 |
| 4,096 | 0.88 | 0.85 | 0.958 | 0.947 | 0.967 | 0.958 |
| 8,192 | 0.93 | 0.90 | 0.978 | 0.977 | 0.983 | 0.981 |

- **The price per tile was the weak number, and it held:** a 128-row tile costs 2.08 to 2.11 times a 64-row one here. The July sweep said 1.90 to 2.14, the shipped rule says 1.4.
- **At 8,192 tokens the step saves less than the kernel alone promises:** 10.3 and 10.6 ms of 18.7. At 4,096 it is 12.4 and 12.9 ms of 15.6, at the shorter lengths nearly all. Why is not known.

The forward kernel alone, over 128 rows. No height changed a bit:

| | 512 | 1,024 | 1,536 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| 64 rows | **0.52** | **0.65** | **0.82** | **0.88** | **0.85** | **0.90** |
| 32 rows | 0.57 | 0.96 | 1.15 | 1.29 | 1.34 | 1.47 |

At 512 and 1,024 tokens the shipped rule takes 64 rows already.

## Reported, not judged

Lane DTH's rule for the input gradient, alone (`dgrad`) and with the cap (`both`), over `reuse`. **No bar reads these. They neither revive nor license that rule**, whose own bar failed.

| | 1,536, bf16 | 1,536, fp32 | 2,048, bf16 | 2,048, fp32 | 4,096, bf16 | 4,096, fp32 | 8,192, bf16 | 8,192, fp32 |
|---|---|---|---|---|---|---|---|---|
| `dgrad` | 0.977 | 0.983 | 0.968 | 0.974 | 0.952 | 0.962 | 0.942 | 0.955 |
| `both` | 0.901 | 0.929 | 0.912 | 0.932 | 0.896 | 0.917 | 0.918 | 0.935 |

- `both` is within 0.01 of the two ratios multiplied: neither takes the other's gain away.
- **A lead on what a new routing costs,** which lane DTH left open: fp32 adapters pay it from 2,048 tokens up, where the adapter delta runs in buckets. At 1,536 tokens the delta is one padded block, and they
  pay nothing. With bf16 adapters no length shows a cost.

## What follows

- **Licensed: a proposal** to cap the forward at 64 rows on the RTX 5090, at this layer shape (128 experts, top-8, 2,048 x 768, rank 16), for calls of 1,536 to 8,192 tokens (12,288 to 65,536 routed rows).
- **Then, and only then, a separate proposal** for an A/B on a real training step.
- Until then `GNF4_PREFILL_TILE_MAX` stays unset, at 128.

## What this does not say

- **What a real step gains.** The plan's forecast for the packed recipe is 2.7 to 3.5 % of the wall time. That is not measured.
- **Anything about another card.** By the July sweep a B200, an H200 or an A100 would lose.
- **8,192 tokens as shipped.** The adapter delta's byte limit was raised from 2 to 4 GiB there, in every arm. As shipped, 40 % of those calls run one expert at a time, in a longer step.
- **How 1,536 tokens compare with 2,048.** With fp32 adapters both steps take about 157 ms, because their adapter deltas run differently.
- Calls of other sizes that take 128 rows, such as a short batch with one very hot expert.

## Receipts

[`receipts/fth-5090-1-r1/`](receipts/fth-5090-1-r1/): the registration, every step (`layers-*.json`), the gate, the box's verdict, summary and versions, and the test log (46 passed on the card, none skipped).
One line is shortened: numpy's in `versions.txt` held its package's build path. The file with the host's description is left out. `test_fth_receipts.py` makes the verdict again from the steps and checks this
page's tables and numbers.

One comment in `fwd_ab.py` is wrong and stays, because the runner names that file by its hash: at `HEIGHTS` it says that 512 and 1,024 tokens "decide nothing". Their 64-row output does count in the gate. The registration's
gate named them.
