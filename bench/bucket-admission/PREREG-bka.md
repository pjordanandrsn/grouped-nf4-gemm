# BKA: does bucket-aware admission make skewed training steps faster without raising the peak? (#609)

**Status: DRAFT, not registered.** No box has run. The maintainer registers it, fixes the pins and launches it.

## Question

`NF4_QLORA_BUCKET_ADMISSION=1` sends a delta call that the byte limit refuses as a single padded block to the bucketed delta instead of
the per-expert loop, when the buckets fit. Existing receipts say such a call costs about 33 ms more on the loop, about 4 % of a packed
step (#609). That is a regression, not an A/B. This is the A/B.

## Run

One RTX 5090, torch 2.8.0+cu128, Qwen3-30B-A3B at `ad44e777`, experts resident, rank 16, `enable_fast_train(dgrad=True)`,
`bka_run.sh`. Every other switch at its default. Cheap stages first:

1. **Tests on the card:** `test_bucket_admission.py` must pass, or the run stops. The older delta suites run beside it and are reported.
2. **Replay, no model:** one projection's forward, recompute and backward on made-up occupancies whose single block is over the limit,
   flag off and on, bf16 and fp32 adapters.
3. **Model, one load per adapter dtype:** eight rows of 4,096 tokens. Each row runs as 1 x 4,096 (`packed`) and as 32 x 128 (`short`),
   four times side by side (off on on off, then on off off on), in two rounds. No optimizer step, so every presentation of a row starts
   from the same weights. Gradients stay allocated throughout, as in an accumulating step. The optimizer's state is not there.

## Stop rule

After stage 2: stop, and fetch no checkpoint, if the median saving is under **10 ms per counted call** with both adapter dtypes, or if a
call did not take the path it was meant to. At TC1's 11 loop calls a step, 10 ms is about 1.1 % of the step.

## Bars

| | reads | HELD | otherwise |
|---|---|---|---|
| T, step time | `packed`, each dtype: time on over time off, all presentations | at most **0.985** with both dtypes | FALSIFIED. UNTESTED if an off/off self-pair leaves [0.99, 1.01] or fewer than 10 calls were admitted |
| M, peak | every dtype and shape: the highest allocated peak, on against off | on is at most **32 MiB** above off everywhere | FALSIFIED |
| G, gradients | the first two rows: cosine against the row's first presentation | at least **0.999** everywhere | FALSIFIED |

- **T, M and G HELD:** a pull request may turn admission on by default.
- **Anything else:** it stays opt-in, and the result is written up as it is. A failure with one adapter dtype is not a licence for the
  other.
- All read UNTESTED if a dtype or shape is missing, or if a presentation's path counts do not add up.

`short` is reported beside T: it is the shape with the larger fraction of loop calls (4.4 % in experts4bit-qlora's lane TPEAK), whose
time share nobody has read.

Also reported, with no bar: `ExpertsMxfp4LoRA._lora_rows` against the bucketed delta at GPT-OSS-20B's widths, time and peak for one call
(#598, arm 2).

## What it cannot show

- Held-out loss or training quality. The two paths differ by rounding only, and G is a gross check.
- Another card, model, rank or batch shape.
- The peak with an optimizer's state live. Both arms would carry the same state.

## Rehearsed on a CPU

- `test_bka.py` (in CI): the replay stage at a small size takes the paths it means to, and the verdict rule at and past each bar.
- `bka_rehearse.py`: the model stage and the reducer on a tiny random Qwen3-MoE through experts4bit-qlora's loader and
  `enable_fast_train`, with the real delta and a stand-in for the frozen projection. Off took the loop, on was admitted, and the reducer
  refused the smoke files.
- **Not rehearsed:** `bka_run.sh` beyond a syntax check and shellcheck, and anything that needs CUDA.
