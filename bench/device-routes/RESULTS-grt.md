# GRT: at 4,096 tokens the prototype takes 0.92 of the time of route-plan reuse, and the read it removes is not why (#596)

One RTX 5090, 2026-12-23. The
[registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/d7922385bf86b9cb42beb026953474ae0168a502/bench/grt/GRT-PREREG.md) was pushed before
the box started. Kernels, runner and script at `49f696aee0e4f2fe6095650ed156aaaf8caef2f3`, which is this pull request merged with #612. The whole run
cost $0.09 and nothing was run twice.

**At 4,096 tokens the prototype is 8 % faster than route-plan reuse with both adapter dtypes. At 512 tokens it is 10 % slower with bf16 adapters and
level with fp32, so as it stands it cannot be a default.** Leaving out the host read saves 0.1 to 0.2 % of a step at 4,096 tokens. The rest of the
gain comes from something else the prototype does, and this run does not say what.

## Outcome, 4,096 tokens

| bar | registered | bf16 adapters | fp32 adapters | outcome |
|---|---|---|---|---|
| A, same answer | every adapter tensor's gradient within 3 % of `reuse`, the loss within 1 % | worst 0.70 % | worst 0.12 % | **HELD** |
| M, peak | at most 32 MiB above `reuse` on each of six routings | 1.1 MiB lower to 9.4 MiB higher | 57 to 86 MiB lower | **HELD** |
| T, step time | median of 24 blocks, `device` over `reuse`, at most 0.97 | **0.919** | **0.917** | **HELD** |
| C, #613's tests | `test_device_routes.py` passes on the card | 71 passed, none skipped | | **PASSED** |

The worst loss difference is 0.02 % (bf16). The self-pairs were 0.999 to 1.001. Every one of the 24 blocks was faster with both dtypes: 0.913 to 0.923.
#612's own suite ran in the same box, and its reading is in that pull request.

The registration's words for this outcome: "**T, M and A HELD:** idea 2 goes on to a proposal for the experts4bit-qlora side. It licenses no default and
no claim about a real step."

## Where the time goes

Median step of the eight-layer stack, in ms:

| arm | reads of the counts | 4,096, bf16 | 4,096, fp32 | 512, bf16 | 512, fp32 |
|---|---|---|---|---|---|
| `host`, today's default | two a layer | 240.3 | 306.8 | 48.8 | 64.4 |
| `reuse`, route-plan reuse | one a layer | 237.5 | 303.8 | 46.7 | 61.6 |
| `device`, the prototype | none | 218.3 | 278.7 | 50.9 | 61.9 |
| `device_read` | one a layer, not used | 218.5 | 279.0 | 51.6 | 62.5 |

- **The read by itself:** `device` over `device_read` is 0.998 (bf16) and 0.999 (fp32) at 4,096 tokens, about 0.3 ms of a step. At 512 tokens it is
  0.986 and 0.990. At 4,096 tokens the host has issued a whole `reuse` step after 36 % (bf16) or 56 % (fp32) of its time, so the card is what a step
  waits for.
- **What is left** is 19 ms (bf16) and 25 ms (fp32) a step. The prototype differs from `reuse` in more than the read. Its delta is cut into tiles
  of one height, where `reuse` uses buckets. Its input-gradient kernel uses that height too. It builds its table on the card, and its shapes never
  change. **No arm separates these, so no cause is claimed.**

## 512 tokens, reported only

| | `device` over `reuse` | quartiles | blocks where it was faster | peak against `reuse` |
|---|---|---|---|---|
| bf16 adapters | **1.096** | 1.085 to 1.102 | 0 of 24 | 138 to 175 MiB lower |
| fp32 adapters | **1.000** | 0.986 to 1.015 | 12 of 24 | 295 to 420 MiB lower |

By arithmetic, the prototype's delta works on 3 times the real rows at 512 tokens (12,288 for 4,096) and on 1.25 times at 4,096 tokens, whatever the split.
That is a likely part of the difference between the two lengths, but it was not measured by itself. The `reuse` self-pair with fp32 adapters was 0.991, so read that cell to about 1 %.

## What this does not say

- **Anything about a real training step.** The stack has no attention, router, norms or optimizer, and the routing is made up.
- **The offloaded case.** The layers stay on the card.
- **The cost of a check.** A plan kept for the recompute has to be checked against the recompute's routes, which experts4bit-qlora does with one read a
  backward. `reuse` and `device` both leave it out.
- Lengths between 512 and 4,096 tokens, or where the two lines cross. Another card, model, rank or batch shape. Training quality.

## Receipts

[`receipts/grt-5090-1/`](receipts/grt-5090-1/): every step (`layers-4096.json`, `layers-512.json`), both suites' outcomes, the box's verdict and summary,
versions and test logs. One line is shortened: numpy's in `versions.txt` held its package's build path. The reducer gives the same `verdict.json`, byte for
byte, on another machine. To repeat that, copy the folder and run `python layer_ab.py reduce --out COPY`.

Two older suites, `test_nf4_grouped.py` and `test_eids_forms.py`, passed on the same card (77 tests). They cover the one shipped function this pull request
changes.

The branch has since taken main: #610 (bucket-aware admission, off by default), and #611 and #612, whose files the A/B does not load. `nf4_device_routes.py`, `nf4_grouped.py` and `layer_ab.py` are as measured.
