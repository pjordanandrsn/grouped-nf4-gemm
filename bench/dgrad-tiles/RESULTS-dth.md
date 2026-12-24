# DTH: the bar at 4,096 tokens FAILED, so the tile rule for the input gradient stays off (#596)

**Registered outcome: the gate HELD, 4,096 tokens FALSIFIED, 2,048 and 1,024 tokens HELD, 512 tokens UNTESTED, Delta FALSIFIED. The rule is not proposed.**

One RTX 5090, 2026-12-24, one run, $0.12 in all. The
[registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/a66122154f315cb41584a35d376a8e4141f47664/bench/dth/DTH-PREREG.md) was pushed before the box started.
Kernels, runner and scripts at `541aba09073c6d240064457fde3959858ec52e73`.

## Outcome

| bar | registered | bf16 adapters | fp32 adapters | outcome |
|---|---|---|---|---|
| Gate | tiles of 64 and 128 rows give the default's gradient bit for bit | equal | | **HELD** |
| 4,096 tokens | `reuse_dgrad` over `reuse`, median of 20 blocks, at most 0.97 | 0.954 | **0.982** | **FALSIFIED** |
| 2,048 tokens | at most 1.01 | 0.970 | 0.976 | **HELD** |
| 1,024 tokens | at most 1.01 | 0.966 | 0.979 | **HELD** |
| 512 tokens | at most 1.01 | 1.004 | 0.995 | **UNTESTED**: the rule's fp32 self-pair is 0.988, outside 0.99 to 1.01 |
| Delta, 4,096 tokens | `reuse_both` over `reuse_dgrad` at most 0.97 | **1.023** | 0.763 | **FALSIFIED** |

- At 2,048 and 1,024 tokens the rule was faster in all 80 blocks. No peak rose by more than a tenth of a MiB, and the worst gradient difference of the rule's arm was 0.46 % (bar: 3 %).
- The registration's words for 4,096 FALSIFIED: "The rule stays off, and the switch is removed or left as an experiment. No second run with other heights." It is left as an experiment.
- For Delta FALSIFIED: "The tiled delta is not pursued."
- The run ended with code 19, as registered for a bar without an answer.

## After the fact: a fault in the design

None of this changes the outcome above.

**With fp32 adapters a bucketed step pays for a routing it has not seen, and on this box it pays a lot.** The six paired routings show it: there `reuse` ran first and `reuse_dgrad` second on the same
routing. Median step in ms, with the range:

| fp32 adapters | `reuse`, first on the routing | `reuse_dgrad`, second | `reuse_tiles` and `reuse_both`, after them |
|---|---|---|---|
| 4,096 tokens | 499 (462 to 515) | 312 (309 to 312) | 322 and 310 |
| 2,048 tokens | 274 (249 to 356) | 167 (166 to 168) | 171 and 166 |

- **The plan let every step at 4,096 tokens draw its own routing**, so both arms of that bar paid this at random. Single blocks read 0.78 to 1.15 with fp32 adapters. With bf16 adapters, which do not
  show the cost, they read 0.95 to 0.96. At 2,048 tokens the steps of a block shared a routing after two uncounted ones, and the fp32 blocks read 0.97 to 0.98.
- **The noise simulation missed it** because it had only lane GRT's box, where the same `reuse` step took a steady 304 ms. The plan named that limit.
- Between the two tiled arms, whose steps are steady, the same rule reads 0.955 (bf16) and 0.965 (fp32) at 4,096 tokens, faster in every block. No bar was set for that pair.
- **Not known:** which part of the step pays. For these arms a new routing changes the shapes of the buckets; for the tiled ones it does not.

## The count was wrong in size

The rule prices a 64-row tile at 1.36 of a 32-row one, by issued instructions. Timed in the gate, a 64-row tile costs **1.52 to 1.60** (three routings a length). The direction was right at all four lengths. The
plan left 128 rows out because the count put them at more than twice a 64-row tile. Timed, 128 rows are the fastest at 4,096 and 2,048 tokens:

| the kernel alone, over 32 rows | 4,096 | 2,048 | 1,024 | 512 |
|---|---|---|---|---|
| 64 rows, counted | 0.72 | 0.77 | 0.75 | 1.04 |
| 64 rows, timed | 0.82 | 0.88 | 0.89 | 1.15 |
| 128 rows, timed | **0.78** | **0.81** | 1.04 | 1.67 |

## Where lane GRT's 8 % is

Reported without a bar. Each arm over `reuse`, median of 20 blocks:

| | 4,096, bf16 | 4,096, fp32 | 2,048, bf16 | 2,048, fp32 | 1,024, bf16 | 1,024, fp32 | 512, bf16 | 512, fp32 |
|---|---|---|---|---|---|---|---|---|
| `reuse_dgrad`, the rule | 0.954 | 0.982 | 0.970 | 0.976 | 0.966 | 0.979 | 1.004 | 0.995 |
| `reuse_tiles`, the tiled delta | 1.022 | 0.776 | 1.029 | 0.995 | 0.945 | 0.828 | 0.925 | 0.905 |
| `reuse_both` | 0.976 | 0.752 | 0.998 | 0.971 | 0.913 | 0.806 | 0.927 | 0.902 |
| `device_read`, the prototype | 0.914 | 0.713 | 0.956 | 0.956 | 0.940 | 0.859 | 0.910 | 0.977 |
| the prototype over `reuse_both` | **0.936** | **0.951** | **0.958** | **0.985** | 1.030 | 1.068 | 0.982 | 1.078 |

- **The two levers do not add up to the prototype** at 4,096 and 2,048 tokens. One more difference is left there: the **forward**. For calls this long the shipped rule cuts it into tiles of 128 rows, and the
  prototype into 64. At 1,024 and 512 tokens both take 64, and there the prototype is not consistently faster.
- The shipped forward's choice rests on a constant (96 rows) that was timed on an RTX A2000. **No arm changes the forward's height alone, so this is a lead and not a finding.**
- At 1,024 and 512 tokens the tiled delta is faster than the padded block, with a peak 160 to 720 MiB lower. Those blocks shared a routing, which spares the padded block the cost of new shapes.

## What this does not say

- **Anything about a real training step.** The stack has no attention, router, norms or optimizer, and the routing is made up.
- Another card. This box's host is also slower than lane GRT's: the same `reuse` step at 512 tokens took 72 ms here and 47 ms there. The short lengths feel that most.
- What the rule is worth with fp32 adapters at 4,096 tokens. That cell has no clean reading.

## Receipts

[`receipts/dth-5090-1/`](receipts/dth-5090-1/): the registration, every step (`layers-*.json`), the gate, the box's verdict, summary and versions, and the test log (75 passed on the card, none skipped). One
line is shortened: numpy's in `versions.txt` held its package's build path. `test_dth_receipts.py` makes the verdict again from the steps and checks the numbers above.
