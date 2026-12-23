# One skewed delta call against float64: no error found on either path (#609)

One run on a CPU, 2026-12-23, at no cost. The [registration](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/80579122ffeb97ce4deb62661e20fc57d17a0775/bench/bucket-admission/PREREG-acc.md)
was pushed before it started, and the run used that commit. Torch 2.8.0, two threads on an x86-64 Linux CPU without bf16 instructions.

## Outcome: NO ERROR FOUND

On a CPU, with independent random inputs, no expert's error in any part was above 1 % (bf16) or 0.001 % (fp32) on either path. Ordinary rounding is
about 0.25 % in bf16, so a bf16 error between that and 1 % is not excluded.

The largest error of any expert in any of the 12 calls per adapter dtype, against float64:

| adapters | part | bar | per-expert loop | buckets | buckets over loop, median call |
|---|---|---|---|---|---|
| bf16 | output | 1 % | 0.244 % | 0.244 % | 1.000 |
| bf16 | gradient of the rows | 1 % | 0.246 % | 0.246 % | 1.000 |
| bf16 | gradient of A | 1 % | 0.247 % | 0.247 % | 1.000 |
| bf16 | gradient of B | 1 % | 0.244 % | 0.244 % | 1.000 |
| fp32 | output | 0.001 % | 0.000031 % | 0.000033 % | 1.064 |
| fp32 | gradient of the rows (stored in bf16) | 1 % | 0.168 % | 0.168 % | 1.000 |
| fp32 | gradient of A | 0.001 % | 0.000040 % | 0.000040 % | 0.950 |
| fp32 | gradient of B | 0.001 % | 0.000040 % | 0.000039 % | 0.948 |

- **Nothing was near a bar.** The closest is a quarter of it.
- **With bf16 adapters the two paths had the same errors**, to every recorded digit, in all 48 comparisons. So on this CPU the order of the additions made no visible
  difference in bf16, and these calls cannot say which path rounds better.
- **With fp32 adapters they differ in the last digits.** Neither is nearer throughout: the buckets are a little farther off in the output and a little nearer
  in the gradients of A and B.
- **The planted error was seen in every part of every call**, at 139 % or more against bars of 1 % and 0.001 %.

## What follows

- **The default stays as it is**, as registered for this outcome. `NF4_QLORA_BUCKET_ADMISSION` stays opt-in.
- **BKA's failed gradient bar stands.** This does not explain it. One call has no later layers whose routing could change, its rows cannot nearly cancel as
  real ones may, and a CPU rounds differently from a card. It does not say which path is nearer in a whole model either.
- That question had its own run on a card: [RESULTS-exact.md](RESULTS-exact.md).

## Receipts

[`receipts/acc-cpu-1/`](receipts/acc-cpu-1/): `calls.jsonl`, the 72 raw records (24 calls, three ways each), and `verdict.json`. `python acc.py reduce --out receipts/acc-cpu-1` makes the
second from the first. It was reduced twice, on the machine that ran it and on another, to the same bytes.
