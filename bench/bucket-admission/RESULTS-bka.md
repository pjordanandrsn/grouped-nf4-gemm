# BKA: bucket-aware admission is 7 to 10 % faster and fails its gradient bar, so it stays opt-in (#609)

One RTX 5090, 2026-12-23. The [registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/3cd5bfe02cd86544c472ab04cb22ffff30f4c64f/bench/bka/BKA-PREREG.md)
was pushed before the box started. Kernels at `924cc0d2f367bc6c2969f244f6d85c461106af9e`, experts4bit-qlora at
`99e470bf7cbd5f3462516efa9c3db7183d432d5b`.

## Outcome

| bar | registered | read | outcome |
|---|---|---|---|
| T, step time | `packed`: time on over time off at most 0.985 with both dtypes | **0.908** (bf16 adapters), **0.901** (fp32) | **HELD** |
| M, peak | on at most 32 MiB above off in every row | no row higher; with fp32 adapters 9 to 81 MB lower | **HELD** |
| G, gradients | cosine at least 0.999 everywhere | worst **0.9982** (bf16) and **0.9989** (fp32), both on `packed` row 1 | **FALSIFIED** |

The registration's words for this: "**Anything else:** it stays opt-in, and the result is written up as it is." So
`NF4_QLORA_BUCKET_ADMISSION` stays off by default. The 7 to 10 % was measured. It was not granted as a default.

Every cell was whole, and the replay did not trigger the stop rule.

## Time

| adapters | shape | on over off | off self-pair | median step, off | calls admitted a step |
|---|---|---|---|---|---|
| bf16 | `packed`, 1 x 4,096 | 0.908 | 1.0001 | 3,048 ms | 8 of 192 |
| bf16 | `short`, 32 x 128 (no bar) | 0.926 | 1.0001 | 2,739 ms | 6 of 192 |
| fp32 | `packed`, 1 x 4,096 | 0.901 | 1.0000 | 3,666 ms | 8 of 192 |
| fp32 | `short`, 32 x 128 (no bar) | 0.911 | 1.0000 | 3,367 ms | 6.75 of 192 |

- **Every row was faster:** 0.874 to 0.955 of its time off. The rows with the most loop calls gained most.
- **Each admitted call saved** 34 to 35 ms with bf16 adapters and 45 ms with fp32. #609 estimated about 33 ms from older runs.
- **No stalled step made this.** Medians over the blocks, which the registration does not ask for, read 0.908 and 0.902 on `packed`.

## Gradients

Cosine of all adapter gradients against the row's first presentation:

| adapters | shape, row | the same arm again | the other arm |
|---|---|---|---|
| bf16 | `packed` 0 | 0.99995 | 0.99906, 0.99908 |
| bf16 | `packed` 1 | 0.99995 | **0.99825, 0.99821** |
| bf16 | `short` 0 | 0.99999 | 0.99995, 0.99995 |
| bf16 | `short` 1 | 0.99999 | 0.99970, 0.99969 |
| fp32 | `packed` 0 | 0.99995 | 0.99951, 0.99951 |
| fp32 | `packed` 1 | 0.99995 | **0.99887, 0.99888** |
| fp32 | `short` 0 | 0.99999 | 0.99985, 0.99985 |
| fp32 | `short` 1 | 0.99999 | 0.99968, 0.99968 |

The difference between the arms is real. Each arm gives the same loss, to the last bit, every time it sees a row. The two arms' losses differ,
by up to 0.005 and in both directions.

## What this does not say

- **How much faster it is than today's loop.** The time was measured against the loop from before #623. [Lane OLN](../loop-node/RESULTS-oln.md) read the new one as faster with the same bits, so expect a smaller gain. Nobody has measured it.
- **Which arm is nearer the exact gradient.** The bar measured agreement with the per-expert loop, not correctness. Nothing here says the loop
  is right and the buckets are wrong, or the reverse.
- **Why they differ this much.** The plan expected rounding only, and called this bar a gross check. Rounding that changes later layers'
  routing would look like this. So would an error in one path. The run recorded neither the routing nor per-layer differences.
- Held-out loss or training quality, another card, model, rank or batch shape, a run with attention adapters, or the peak with an optimizer's
  state live.

## What could settle it

Both would need a registration of their own before any new claim about the default. This result stands either way.
Both have since run: [RESULTS-acc.md](RESULTS-acc.md) and [RESULTS-exact.md](RESULTS-exact.md).

1. **On a CPU, no cost: is one path less accurate for a single call?** The loop and the buckets, each against the same call in float64, output
   and three gradients, bf16 and fp32 adapters, on the replay's skewed group sizes. The failing row's own sizes are UNKNOWN: the run
   did not record them, and only the model gives them. This can find an error in one path. It cannot explain the whole-model gap, and a CPU rounds
   differently from the card.
2. **On a card: which arm is nearer in the whole model?** A third arm with the delta in float64 on the same rows, with each layer's routing
   recorded in all three.

## Also reported, no bar

- **Tests on the card:** `test_bucket_admission.py` 32 passed. The older delta suites: 393 passed, 1 skipped (`torch._grouped_mm` refuses this
  card).
- **Replay, single calls:** a median saving of 31.5 ms (bf16) and 43.7 ms (fp32) a call, against the stop rule's 10.
- **GPT-OSS-20B's per-row copies against the bucketed delta** (#598), one call: 36.6 ms against 6.1 ms, and 8.02 GB against 0.46 GB above the
  start.

## Receipts

[`receipts/bka-5090-1/`](receipts/bka-5090-1/): every presentation (`model-bf16.json`, `model-fp32.json`), the replay, the box's own verdict and
summary, versions and test logs. One line is shortened: numpy's in `versions.txt` held its package's build path. `verdict-rerun.json` is the same data through this branch's reducer. That has two changes made after the
launch and before the data was read here: a peak of 0 leaves a cell unread, and the medians are reported. Neither changes an outcome.

To rerun it, copy the folder and run `python bka_box.py reduce --out COPY`, which overwrites the copy's `verdict.json`.
