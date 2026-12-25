# TRS: with no forward tile taller than 64 rows, a real Qwen3-30B-A3B training step on an RTX 5090 takes 3 to 8 % less time (#625)

**Does `GNF4_PREFILL_TILE_MAX=64` make a real training step faster? Yes. All four bars HELD, with both adapter dtypes.** This licenses one proposal and changes no default.

`cap` is the shipped step with the switch, `ship` the shipped step. Each ratio is `cap` over `ship`, a trimmed mean over the 12 rows of real text that both ran. The step times are medians over the same rows.

| tokens | adapters | bar | repeats of a row | new rows | **new rows, each arm at its own price** | price of a new row: both arms; `ship` / `cap` | a step, `ship` / `cap` | outcome |
|---|---|---|---|---|---|---|---|---|
| **4,096** (primary) | bf16 | 0.985 | 0.958 | 0.958 | **0.958** | -0.1; 0.0 / -0.3 ms | 2,054 / 1,968 ms | **HELD** |
| | fp32 | 0.985 | 0.966 | 0.966 | **0.971** | 18.6; 13.5 / 25.5 ms | 2,536 / 2,451 ms | |
| 2,048 | bf16 | 1.00 | 0.921 | 0.921 | **0.921** | 0.4; 0.4 / 0.5 ms | 1,022 / 939 ms | **HELD** |
| | fp32 | 1.00 | 0.936 | 0.936 | **0.936** | 0.6; 0.6 / 0.6 ms | 1,260 / 1,178 ms | |

- **The bold column is the one a proposal rests on.** In training every row is new.
- **With fp32 adapters at 4,096 tokens a new row cost `cap` 12 ms more than `ship` here,** barely beyond the scatter (1.9 standard errors). The bold column counts it against `cap`: 0.005 of a step, where the plan allowed 0.01.
- **The same answer (X): HELD.** The loss is the same number in every run of a row. The gradient's cosine with `ship`'s is at least 0.99993 (bar: 0.999).
- **Memory (M): HELD.** No peak rose by more than 9 KiB (bar: 32 MiB).
- `cap` was faster on every one of the 48 rows. The worst row reads 0.968.

One RTX 5090, 2026-12-24, driver 595.91.07, 2,887 MHz during the timed steps. $0.93 over all boxes of the lane. The [registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/601edaf953f6be1c2be0cd9a9ed4489261e5674b/bench/trs/TRS-PREREG.md)
and its [Amendment 1](https://github.com/pjordanandrsn/experts4bit-qlora/blob/601edaf953f6be1c2be0cd9a9ed4489261e5674b/bench/trs/TRS-PREREG-AMENDMENT-1.md) were pushed before this box started. Kernels, runner and scripts at
`c2ce39ec22718c77353e89944a9dc14971868ef3`. **The loop that a few adapter calls take was the old one, plain autograd, as before #623,** in both arms:
no call at 2,048 tokens and 2.9 % of them at 4,096, as many in each arm.

## The first box: seen, and not counted

**The lane needed a second box.** The first one's driver (620.73.04) set a warning flag on every timed step, and the clock rule refused both arms. C4 and C2 stayed UNTESTED, and fp32 never ran. Amendment 1 allowed one more box, with
an older driver, and changed no bar. Before it was written, these figures of the first box had been seen, all with bf16 adapters:

| tokens | a step, `ship` / `cap` | ratio of the two | with one AdamW step for every step |
|---|---|---|---|
| 4,096 | 2,117 / 2,038 ms | 0.963 | 0.963 |
| 2,048 | 1,061 / 982 ms | 0.926 | 0.927 |

They are not pooled with the table above and license nothing. Three more boxes were refused before their install, because the card was too slow under load.

## Against the forecast

| `cap` over `ship`, repeats | forecast, bf16 | read | forecast, fp32 | read |
|---|---|---|---|---|
| 4,096 tokens | 0.976 | 0.958 | 0.979 | 0.966 |
| 2,048 tokens | 0.974 | 0.921 | 0.979 | 0.936 |

**It saves more than the plan expected, and the reason is not known.** The step was also shorter than in the lane that the forecast took it from (2,054 ms, not 3,048). **Nor is it explained that `cap` saves about as many milliseconds
at 2,048 tokens as at 4,096:** 83 and 86 with bf16 adapters, 81 and 85 with fp32. The plan expected about half.

## What follows

- **Licensed: one pull request that proposes 64 rows as the default on the RTX 5090 only.** It rests on real steps at 2,048 and 4,096 tokens. 1,536 and 8,192 tokens rest on [lane FTH](../fwd-tiles/RESULTS-fth.md)'s stand-in layers.
- **It is the default there now,** at this model's two shapes and for 12,288 to 65,536 routed rows. `GNF4_PREFILL_TILE_MAX=128` turns it off.
- **A possible reason for the equal saving, found afterwards and not registered:** shorter rows leave more of a tall tile empty, longer ones launch more tall tiles, and a tall tile costs this card slightly more than two of 64 rows. Counted on recorded
  routes, outside this repository, the two add up to 75 to 88 ms at 2,048 tokens and 83 to 98 at 4,096. No run has tested it.

## What this does not say

- **Anything about training quality.** The adapters never moved. One step gives the same loss and nearly the same gradient.
- **Anything about another card, model, rank or length,** adapters on the attention, or offloaded experts. By July 2026's sweep a B200, an H200 or an A100 would lose.
- **What a new row costs on another host.** One host was read.
- **A step with the loop of #623,** or a card with driver 615 or newer.

## Receipts

[`receipts/trs-5090-2/`](receipts/trs-5090-2/): the registration and its amendment, every step (`model-*.json`), the clock's samples, the gate, the box's verdict, summary and versions, and the test log (42 passed on the card, none
skipped). [`receipts/trs-5090-1-r3/`](receipts/trs-5090-1-r3/): the same of the first box. In both `versions.txt`, numpy's line held its package's build path and is shortened. Left out: the file with the host's description, the other logs, the training text and the box's copies of the scripts.
`test_trs_receipts.py` makes both verdicts again from the steps and checks this page's numbers.
