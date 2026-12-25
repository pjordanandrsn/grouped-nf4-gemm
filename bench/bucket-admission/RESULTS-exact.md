# BEX: with fp32 adapters the buckets are farther from the exact gradient than the loop, so bucket-aware admission stays opt-in (#609)

One RTX 5090, 2026-12-23, $0.75 in total. The [registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/182e300e1209f873161557ceff958e743cf600e4/bench/bex/BEX-PREREG.md)
was pushed before the box started. Kernels at `127a01f241c5c2f4c2bf60ec5cf2f060b26be00a`, experts4bit-qlora at `99e470bf7cbd5f3462516efa9c3db7183d432d5b`.

## Outcome: N FALSIFIED

The bar needed both adapter dtypes. bf16 met it and fp32 did not.

| adapters | median ratio, at most 1.25 | rows above 1.05, at most 12 of 16 | |
|---|---|---|---|
| bf16 | **0.959** | **3** | held |
| fp32 | **1.284** | **13** | **not held** |

The ratio is the buckets' distance from the exact gradient over the loop's. "Exact" is the same model with the calls the byte limit refuses done in float64. Every
file was whole.

**What follows, as registered:** `NF4_QLORA_BUCKET_ADMISSION` stays opt-in. Lane BKA's gradient bar stays FALSIFIED beside this one, and its time and peak bars stay HELD. There is
no second run and no new bar on this data.

## The distances

Median over the 16 rows, as a share of the exact gradient's length:

| adapters | measured from | loop | buckets | loop, every output moved one place | loop again |
|---|---|---|---|---|---|
| bf16 | exact | 0.053 | 0.045 | 0.040 | 0.053 |
| bf16 | the loop | | 0.051 | 0.056 | 0.007 |
| fp32 | exact | 0.024 | 0.027 | 0.024 | 0.023 |
| fp32 | the loop | | 0.029 | 0.023 | 0.007 |

- **bf16:** moving every output value of the refused calls by one place shifts the gradient about as far (0.056) as the buckets do (0.051). So the gap BKA read
  with bf16 adapters needs no error in either path to explain it. That does not show there is none.
- **fp32:** the buckets shift the gradient **farther** than that one-place change does: 0.029 against 0.023, and in 13 of 16 rows. Rounding noise of that size alone does
  not cover the fp32 gap.
- The loop gave the same loss, to the last bit, both times on every row.

| adapters | shape | median ratio | rows above 1.05 | lowest and highest |
|---|---|---|---|---|
| bf16 | `packed`, 1 x 4,096 | 0.794 | 0 of 8 | 0.10, 1.00 |
| bf16 | `short`, 32 x 128 | 0.990 | 3 of 8 | 0.60, 1.23 |
| fp32 | `packed` | 1.176 | 6 of 8 | 0.89, 2.52 |
| fp32 | `short` | 1.349 | 7 of 8 | 0.85, 1.74 |

The bf16 row at 0.10 is one where the loop landed 0.67 from exact and the other arms 0.06 to 0.07. A median hardly moves for such a row.

## Where the paths part

This describes the records. It does not say why.

**The first place it can show.** Up to and including the layer of the first refused call, no arm sent a token to other experts than `exact` did. In the next layer only that layer's refused
calls can have changed anything. Tokens sent to other experts there, over the 16 rows:

| adapters | loop | buckets | one place moved | rows with any: loop, buckets, one place |
|---|---|---|---|---|
| bf16 | 981 | 946 | 1,074 | 16, 16, 16 |
| fp32 | **27** | **66** | 32 | 10, 15, 11 |

- **With fp32 adapters the buckets already differ more there**, about 2.4 times as many tokens as the loop. With bf16 adapters the three are alike.
- **Over the whole model** the same holds on `short` rows with fp32 adapters: the buckets move 1.5 to 3.3 times as many tokens as the loop, 2.1 at the median. On 5 of those 8 rows their
  routing parts from `exact`'s one layer before the loop's. On `packed` rows, and with bf16 adapters, the totals are within about 11 %.
- **The fp32 excess is in every part of the model.** The median ratio is 1.26 up to the first refused layer, 1.31 from there to the last one, and 1.38 after it. It is also in all four adapter
  tensors, at 1.21 to 1.31.

## What this does not say

- **Anything new about the loop of #623.** The loop here is the one before it. [Lane OLN](../loop-node/RESULTS-oln.md) read the new one with the same bits.
- **Why.** One call's own error was not measured on the card. The [CPU check](RESULTS-acc.md) found no error in either path for single calls, and the fp32 output error there was 1.06 times the loop's.
  A card runs other matrix code.
- **That the buckets are wrong with fp32 adapters, or right with bf16.** Both distances are from an arm that is exact only in the refused calls.
- **Whether it matters for training.** No step was taken, and held-out loss was not read.
- Another card, model, rank or batch shape. `lora_A`'s gradient hardly counts in the bar at these starting weights.

## Possible next questions

Neither is a result, and each would need its own registration.

- **Admission for bf16 adapters only.** These rows suggested it, so they cannot test it. It would need new rows.
- **One refused call on a card against float64, with fp32 adapters.** It would show whether the difference is already in the call's output.

## Receipts

[`receipts/bex-5090-1/`](receipts/bex-5090-1/): the registration's text, every presentation (`exact-bf16.json.gz`, `exact-fp32.json.gz`), the box's verdict and summary, versions and
the logs of the tests on the card (78 passed). On Python 3.11, as on the box, the reducer makes the same `verdict.json` byte for byte. Numpy's line in `versions.txt` held its package's build path and is shortened. `test_bex_receipts.py` makes the verdict again from the records and holds the routing
numbers above to them.
