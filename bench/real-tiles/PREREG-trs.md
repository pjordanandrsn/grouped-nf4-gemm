# TRS: do 64-row tiles make a real Qwen3-30B-A3B training step faster on an RTX 5090? (#625)

**Status: DRAFT, nothing registered, nothing run.** The registration will be experts4bit-qlora's copy, pushed before the box starts, with the commit, the ids and the ceiling. Where the two differ, it counts.

## The question

`GNF4_PREFILL_TILE_MAX=64` keeps the fused forward from cutting tiles taller than 64 rows. The shipped rule takes 128 in every call from about 1,280 tokens up. The output is the same bit for bit.
[Lane FTH](../fwd-tiles/RESULTS-fth.md) read the cap on eight stand-in layers with made-up routing: a step of 4,096 tokens took 0.948 of the time with bf16 adapters and 0.965 with fp32, a new routing's cost included.
**What is left of that in a whole step of the real model?**

**Left out: the backward rule, `GNF4_DGRAD_TILE_RULE=cost`. Lane DTH's bar for that rule failed, and it stays failed.** An earlier draft of this plan ran the rule on top of the cap, with a bar called B4.
That arm was left out before any run, to give its box time to the cap. B4 was never read, so it did not fail, and this lane says nothing about the rule.

## The arms

| arm | set | the forward's tiles at these lengths | the input gradient's |
|---|---|---|---|
| `ship` | nothing | 128 rows | 32 rows |
| `cap` | `GNF4_PREFILL_TILE_MAX=64` | at most 64 | 32 |

- **One grouped-nf4-gemm commit for all arms,** `main` at registration with this kit on top. The switch is read at every call, so one process runs both arms on one loaded model.
- **#623 is not in that commit as this is written.** It rewrites the loop that a few delta calls take at 4,096 tokens (6 to 10 of 192 in lane BKA), and would change both arms alike. The receipts record which loop ran, and
  the registration and the results name it. This lane's times are compared with no other lane's.

## What we expect

`power.py` ([receipt](receipts/power.json)): what FTH saved in eight layers, times six, over the step that [lane BKA](../bucket-admission/RESULTS-bka.md) timed on this model.

| at 4,096 tokens | bf16 adapters | fp32 |
|---|---|---|
| the shipped step | 3,048 ms | 3,666 ms |
| `cap` over `ship`, a row's repeats | **0.976** | **0.979** |
| the same on a new row, if it costs what it cost on FTH's box; on DTH's | 0.976; 0.976 | 0.981; 0.984 |

- **On those boxes a new routing cost** an fp32 step of eight layers 65 and 189 ms (medians), read on the shipped arm only.
- **Weak spot.** BKA's card ran under a lower power limit than this lane asks for.
- **At 2,048 tokens the step was never timed.** At half the longer step, `cap` over `ship` would be 0.974 (bf16) and 0.979 (fp32).

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2.
- **Host memory: at least 72 GiB,** the smaller of the machine's and the container's own limit. In 405 finished runs of lane TC1 that loaded this model with its experts on the card, the peak resident set was 60.3 GiB at
  most, file pages included. No host there had less than 108 GiB, so a smaller one is untried.
- **The card's clock, in both arms:** experts4bit-qlora's rule for timed steps (`bench/common/card_clock_timed.py`). Before the install the enforced power limit has to be at least 575 W and the clock under load at least
  2,700 MHz, or the machine is refused. After the run the same floor is read inside each arm's own timed steps.
- **Text:** the 1,200 examples of experts4bit-qlora's lane tp4, in order, joined, 192,652 tokens. The run uses 184,320 of them, none twice.
- **Limits:** one started box, one run, **$2.50 in total**. Every stage has a time limit, and none runs past the driver's deadline. The estimate is 70 minutes, about 50 of them model steps.

`trs_run.sh`, in this order:

1. **The host, the clock, the commit.** The runner stops before the install unless the clone holds exactly the registered `kernel/` and scripts.
2. **The tests** of the cap on the card. One failure or skip ends the run.
3. **The gate,** lane FTH's: does another height change a bit of the forward's output? One changed bit ends the run.
4. **The stop rule, before the model is fetched.** If 64 rows take more than **0.92** of the time of 128 in the forward kernel alone at 4,096 tokens (FTH read 0.85), the run ends as `STOPPED_EARLY`.
5. **The model stage** with bf16 adapters, then with fp32: the loader, `enable_fast_train`, checkpointing, rank 16 on the experts, everything else as shipped. It is lane BKA's stage.
6. **Each arm's clock,** then the reducer.

### The model stage

**The rows and the runs are part of the rules.** With fp32 adapters the cost of a new row scatters, with bf16 it hardly does, so most of the time goes to fp32 at 4,096 tokens.

| adapters | tokens | rows | runs of each row in each arm: new | again |
|---|---|---|---|---|
| bf16 | 4,096 | 12 | 2 | 2 |
| fp32 | 4,096 | 36 | 5 | 2 |
| bf16 | 2,048 | 12 | 2 | 2 |
| fp32 | 2,048 | 12 | 2 | 2 |

- **A pass is one arm on six rows.** It empties the allocator's cache and runs one uncounted row, the same one every time. Then it runs the six rows once (**new**). An arm's first and last pass over six rows also run them once
  more (**again**).
- **Both arms meet the same rows as new, from the same state.** The passes over six rows go `ship`, `cap`, `cap`, `ship` and so on, and start with `cap` for every second six. So each arm takes every place equally often. In
  training every row is new.
- **Before the timing,** two more rows run under `ship`, `ship` and `cap`, for the gradients. **After it,** AdamW's step is timed alone. Reported only.

## Bars

**Every bar on time is read twice: on the new runs, and on the repeats.** Each reading is made like this, and in no other way:

1. **One ratio a row:** the mean of `cap`'s runs of that row over the mean of `ship`'s, runs of one kind only. **The rows are the sample, not the runs:** a row's runs share its routing.
2. **The trimmed mean over the rows:** sort the ratios, cut a fifth of them from each side, rounded down, and average the rest. Of 36 rows that cuts 7 on each side, of 12 rows 2.
3. **The same on each half of the rows,** the first half of the text and the second. Of 18 rows it cuts 3 on each side, of 6 rows 1.

**Nothing stands in for a missing run.** If one is missing, out of order or not a finite number, that length reads nothing in that dtype, and its bar is UNTESTED. So are X and M.

| | reads | HELD | otherwise |
|---|---|---|---|
| **Gate** | every bit of the forward's output equal | go on | the run ends as `BITS_CHANGED` |
| **C4** (primary) | `cap` over `ship`, 4,096 tokens | at most **0.985** | FALSIFIED |
| **C2** | `cap` over `ship`, 2,048 tokens | at most **1.00** | FALSIFIED |
| **X** | the loss is `ship`'s number on every row, and the gradient's cosine with `ship`'s is at least **0.999** on both check rows | all of it | FALSIFIED |
| **M** | the highest peak of each row over `ship`'s | at most **32 MiB** | FALSIFIED |

- **Each bar needs both adapter dtypes.** One dtype that clearly fails is enough for FALSIFIED.
- **Both readings have to be on the same side. If they split, the bar is UNTESTED:** this run could not say which of the two a training run sees.
- **UNTESTED also if** all rows and the two halves do not fall on one side; if `ship` does not repeat itself within 0.995 to 1.005, its first repeat of a row over its second, by the same trimmed mean; or if either arm's clock
  was below the floor or could not be read.
- **X is UNTESTED** if `ship` does not repeat its own loss and gradient.
- **A length also reads nothing** if an arm's tiles are not its row of the table above in every run.
- **A crash** ends the run without a verdict. No bar is read from half a run.

### How sure the bars are

**On new rows a HELD can be wrong.** `power.py` draws 20,000 runs of this design, resampling the rows. The noise is BKA's: a row's step repeats to 0.03 %. What a new row costs comes from FTH's or DTH's box. Either both arms and
every run pay the same for a row (**by row**), or every run draws its own (**by run**), or half of the spread does (**half**). Which is true is not known. Chance that C4 reads HELD, in %:

| true ratio on the repeats | a new row costs as on | true ratio on new rows | by row | half | by run | a HELD is |
|---|---|---|---|---|---|---|
| 0.979, fp32's forecast | FTH's box | 0.981 | 100.0 | 100.0 | 99.5 | right |
| | DTH's box | 0.984 | 100.0 | 85.9 | 59.6 | right |
| 0.982 | FTH's box | 0.984 | 100.0 | 92.0 | 67.3 | right |
| | DTH's box | 0.986 | 0.0 | 0.5 | 5.0 | **wrong** |
| 0.984 | FTH's box | 0.986 | 0.0 | 4.9 | 11.2 | **wrong** |
| | DTH's box | 0.988 | 0.0 | 0.0 | 0.1 | **wrong** |

- **How often a pass is wrong depends on how close the truth is.** Drawn by run, with the true ratio on new rows on the bar, a run reads HELD in 26 %; at 0.0005 over the bar in 14 %, at 0.001 over in 7 %, at 0.002 over in 1 %.
  This holds if the cost scatters no more than it did on those two boxes. The results page gives the scatter that this run saw.
- **A wrong pass is a small one:** in every case above the cap then still saved 1.2 % or more of a step on new rows, where the bar asks for 1.5 %. One that saves nothing never read HELD.
- **What is missing to 100 is UNTESTED.** FALSIFIED needs a clear fail in one dtype: a true ratio of 0.986 or more on the repeats reads FALSIFIED in at least 97 %, and never HELD.
- **C2 is safe where we expect it:** a true ratio of 0.979 reads HELD in 100 %, one of 0.998 in 40 % or more.
- Five times BKA's noise moves no entry of the table by more than 1 point.

## What follows

| outcome | what it licenses |
|---|---|
| `BITS_CHANGED` | Nothing is proposed. The kernel's promise that the height does not change the output is corrected. |
| `STOPPED_EARLY` | Nothing, and no bar is FALSIFIED. The cap stays opt-in. A second box needs an amendment. |
| **C4, C2, X and M HELD** | **A pull request that proposes 64 rows as the default on the RTX 5090 only.** It quotes the higher of the two readings for each dtype, and says how often a pass on new rows can be wrong. **It rests on real-step evidence at 2,048 and 4,096 tokens only.** 1,536 and 8,192 tokens rest on FTH's stand-in, and it may not present them as read in a real step. |
| C4 FALSIFIED | The cap stays an opt-in experiment. No further lane on it. |
| C4 HELD, and C2 or M FALSIFIED | The same: no default. The results say where it costs. |
| X FALSIFIED | No proposal, whatever C4 reads, until the difference is explained. |
| Any of these UNTESTED | No proposal. |
| No verdict (a refusal, a crash, the deadline) | Nothing. A machine that was refused before the install read nothing and may be replaced under the registered retry ids. |

- **No outcome changes a default by itself, on this card or another.** By July 2026's sweep a B200, an H200 or an A100 would lose with the cap.
- **The results page puts both readings of every bar, with each arm's cost of a new row, in the same table as the verdict.** It says how far that cost scatters from run to run and from row to row. If both arms turn out to pay
  the same for a row, that is a finding for the page and no reason to stop early.
- There is no second run without an amendment pushed before it.
- The run ends 0 with a verdict, `BITS_CHANGED` and `STOPPED_EARLY` included; 19 when a bar was left without an answer or the tests failed; and with a failure's own code otherwise.

## What it cannot show

- **The backward rule,** alone or with the cap.
- **Training quality.** The adapters never move. X says that one step gives the same loss and nearly the same gradient.
- **How often a training run pays for a new row.** A pass starts from an empty cache, which training does once. The two readings are the two ends: every row new right after a reset, and every row seen before.
- **A step with its optimizer.** The stage has none. The ratio with one AdamW step for every one and every four rows is reported.
- **Other recipes:** adapters on the attention (a longer step, so a smaller share), offloaded experts, other models, ranks or cards, short rows, or more than 4,096 tokens.

## Rehearsed without a card

Every bar at its edge, every way the runner can end, and the whole model stage on a tiny random Qwen3-MoE with a stand-in for the frozen projection. **Not rehearsed:** CUDA, the real model, the real install and the real clone.
