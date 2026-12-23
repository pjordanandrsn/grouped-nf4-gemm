# BEX: in a whole model, are the buckets farther from the exact gradient than the per-expert loop is? (#609)

**Status: DRAFT, not registered.** Nothing has run on a card.

## Question

Lane BKA read that bucket-aware admission makes skewed steps 7 to 10 % faster and raises no peak. It stays off by default because its gradients agree
with the per-expert loop's only to a cosine of 0.9982, under the registered 0.999. That bar compared the two paths with each other. It cannot say
which one is off, if either is. **Measured against the same calls done in float64, are the buckets any farther off than the loop that ships today?**

## Run

- **Box, model, data and shapes:** lane BKA's. One RTX 5090, torch 2.8.0+cu128. Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts
  resident, `enable_fast_train(dgrad=True)`, gradient checkpointing. Rank 16 on the experts only, with BKA's starting weights. The same eight rows of
  4,096 tokens, each as 1 x 4,096 (`packed`) and as 32 x 128 (`short`).
- **Pins:** experts4bit-qlora `99e470bf7cbd5f3462516efa9c3db7183d432d5b`, transformers 5.18.0, bitsandbytes 0.50.2. The grouped-nf4-gemm commit is named
  at registration. Every other switch is at its default.
- **First, on the card:** `test_bucket_admission.py` must pass, or the run ends before the checkpoint is fetched.
- **Then one load per adapter dtype,** bf16 and fp32. Each of the 16 rows runs forward and backward five times, once per arm: 160 presentations in
  all. No optimizer step, so all arms of a row start from the same weights. Nothing is timed.

**The arms differ only in the calls the byte limit refuses,** 4 to 10 of a step's 192 in BKA. All other calls run the same code.

| arm | what those calls do |
|---|---|
| `exact` | the loop's own code with rows and adapters in float64, so the delta and its gradients are rounded once, to the dtype each is stored in |
| `loop` | the per-expert loop, as today |
| `buckets` | admitted: the bucketed delta |
| `jitter` | the loop, then every output value that is not 0 moved to the next number up or down in its dtype, by a fixed random pattern |
| `loop2` | the loop again |

**Distance** of an arm: over all adapter gradients of the model, the length of its difference from `exact`, over the length of `exact`.

## Bar

**N, no farther from exact.** For each row: the distance of `buckets` over the mean distance of `loop` and `loop2`. For each adapter dtype the median
of the 16 rows must be at most **1.25**, and the buckets may be farther in at most **12** of the 16.

- **HELD:** both hold with both adapter dtypes. **FALSIFIED:** anything else that is whole.
- If each row were a fair coin, 13 or more of 16 would come up about 1 time in 100. The rows are not independent: each token row is used in both
  shapes, and with both adapter dtypes.
- The second half is strict on purpose. Buckets that are farther by a hair on nearly every row fail it, whatever the median says.

**Not whole, so N is UNTESTED,** if for either adapter dtype:

- the file is missing, or the presentations are not the registered rows and arms in the registered order;
- a loss, a distance or a length is missing or not finite, or there are not 48 layers;
- the adapters are not stored in the dtype named;
- a presentation refused no call, or its refused calls did not all go where its arm sends them;
- presentations made different numbers of delta calls; or
- `loop` or `loop2` has the same gradients as `exact`, which would mean that `exact` did not run.

A crash ends the run with a non-zero code and no success marker. There is no second run without an amendment pushed before it.

## Reported, no bar

- **What the distances mean:** `loop2` from `loop` is the run's own noise. `jitter` from `loop` is how far the smallest possible change moves the
  gradient. If that is about as far as `buckets` is from `loop`, BKA's gap is the model's sensitivity and not one path's error.
- **Routing:** for every arm and layer, how many tokens chose other experts than under `exact`, and the first layer where any did.
- The distances layer by layer, every loss, and the group sizes of every refused call. BKA did not record those.

## What each outcome licenses

| outcome | what follows |
|---|---|
| N HELD | A pull request may propose bucket-aware admission as the default. It rests on BKA's time and peak bars and on this. BKA's gradient bar stays FALSIFIED, and the pull request says so. |
| N FALSIFIED | It stays opt-in. The routing record says whether the paths part inside the delta or only after a layer's routing changed. |
| N UNTESTED | Nothing. |

## What it cannot show

- **The exact gradient of the model.** `exact` is exact only in the calls it replaces. The frozen kernel and everything else still round. That is the
  right reference for this switch and no reference for the rest.
- **An error in the loop's own algebra.** `exact` runs the loop's code. `acc.py` compares both paths with a delta written out separately, on a CPU.
- Held-out loss or training quality, another card, model, rank or batch shape, or a run with attention adapters.

## Rehearsed on a CPU

- `test_exact.py` (in CI): `exact` equals a float64 delta written out separately, to one rounding; `jitter` moves every value one place and leaves its
  gradient rule alone; the bar at and past each edge; and each way a file can fail to be whole.
- `exact_rehearse.py`: the model stage and the reducer's arithmetic on a tiny random Qwen3-MoE through experts4bit-qlora's loader and
  `enable_fast_train`, with a stand-in for the frozen projection. A 5 % error planted in the buckets falsifies N with both adapter dtypes.
- `test_exact_run.py` (in CI): `exact_run.sh` with stand-ins for every command it calls.
- **Not rehearsed:** anything that needs CUDA, the memory the float64 arm takes on the card, the real install and the real fetch.
