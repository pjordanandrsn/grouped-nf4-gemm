# OLN: on an RTX 5090 the per-expert loop as one autograd node keeps every bit, and a pooled step on long rows takes 0.46 of the time (#623)

**All nine bars HELD.** (BITS, GRADS, LOOP, PEAK, CALLS, STEP_4096, STEP_2048, STEP_TIME, STEP_PEAK.) By the registered table #623 may merge as it is, without a setting. The step's gain may be stated at both lengths, for this card, model and loop.

`old` is the loop as plain autograd, `new` the one of #623. Every ratio is `new` over `old`.

**Training steps:** Qwen3-30B-A3B, offloaded experts, rank-16 bf16 adapters, four micro-batches pooled. **The timed steps are forward and backward, without an optimizer update.**

| tokens a micro-batch | bar | the three blocks | **ratio** | a step, `old` → `new` | adapter calls that took the loop |
|---|---|---|---|---|---|
| 4,096 | 0.60 | 0.438, 0.456, 0.474 | **0.456** | 27.94 → 12.36 s | 192 of 192 |
| 2,048 | 0.80 | 0.798, 0.752, 0.750 | **0.752** | 7.92 → 6.02 s | 56 of 192 |

**Single calls** (forward, recompute and backward; bar 1.00):

| adapters | 65,536 rows | 131,072 rows |
|---|---|---|
| bf16 | 0.554 | 0.330 |
| fp32 | 0.464 | 0.272 |

- **The bits:** the output and three gradients of all 16 single calls are equal, and all 326 tests passed on the card. In the deterministic mode the loss and all 192 adapter gradients of a whole step are equal at both lengths.
- **Why the loop ran:** the byte limit turned the calls away. At 4,096 tokens that is every call, measured.
- **Memory:** a step's peak is the same within 0.04 MiB. A single call's is at least 447 MiB lower.
- With an optimizer update in the step, `new` peaks at 9.968 GB (2,048 tokens) and 13.567 GB (4,096). These replace lane OFP's figures, which `old` met within 0.01 %.

## It repairs a slowdown. Pooling is still not the faster choice

| tokens | pooled, `old` | pooled, `new` | one micro-batch at a time, `new` | peak, pooled / one at a time |
|---|---|---|---|---|
| 4,096 | 27.94 s | 12.36 s | 9.46 and 9.81 s | 13.57 / 10.63 GB |
| 2,048 | 7.92 s | 6.02 s | 5.74 and 5.57 s | 9.98 / 8.55 GB |

On these rows a step that takes one micro-batch at a time is still faster, and it peaks lower. Those are two steps at each length, not interleaved with the others, and no bar reads them.

## Against the forecast

| tokens | calls past the limit: forecast | read | step ratio: forecast | read |
|---|---|---|---|---|
| 4,096 | 100 % | 100 % | about 0.4 | 0.456 |
| 2,048 | 55 % | 29 % | about 0.6 | 0.752 |

At 2,048 tokens about half as many calls took the loop as forecast from another text, and the step gained less.

## What this does not say

- **The time of a step with its optimizer update.** The update is the same work with either body, so that ratio should be a little nearer to 1.
- **The bits of a step as shipped.** There `old` does not repeat its own gradients, so nothing can be said about `new`'s.
- **Anything about another card, model, rank or pool size,** or fp32 adapters in a whole step.
- **Anything about bucketing against this loop.** Lanes BKA and BEX compared it with the old one.
- **Real group sizes in the single calls.** Those are made up. The whole steps use the model's own router.

## The run

One RTX 5090, 2026-12-24, driver 595.112.07, torch 2.8.0+cu128. The [registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/808520ac5e71eb062e154002f01e95ac5a3d52ac/bench/oln/OLN-PREREG.md) was pushed first. Kernels
and scripts at `f1a9e52e86abe342ea74467391ec5acaef86a07b`, experts4bit-qlora at `5a33e45f599bf93c31d3d7efb13b821bde44b426`. A box before this one was refused for its driver and measured nothing.

[`receipts/oln-5090-1-r1/`](receipts/oln-5090-1-r1/): every single call and step, the verdict, the summary and the card's test log. Left out: the files that describe the host, the other logs, the training text and the box's copies of the scripts.
`test_oln_receipts.py` makes the verdict again from them and checks this page's numbers.
