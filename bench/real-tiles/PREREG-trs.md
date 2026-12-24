# TRS: do 64-row tiles make a real Qwen3-30B-A3B training step faster on an RTX 5090? (#625)

**Status: DRAFT, nothing registered, nothing run.** The registration will be experts4bit-qlora's copy, pushed before the box starts. It will add the commit, the ids and the total ceiling. Where the two differ,
the registration counts.

## The question

`GNF4_PREFILL_TILE_MAX=64` keeps the fused forward from cutting tiles taller than 64 rows. The shipped rule takes 128 rows in every call from about 1,280 tokens up. The output is the same bit for bit.
[Lane FTH](../fwd-tiles/RESULTS-fth.md) read the cap on an RTX 5090, on eight stand-in layers with made-up routing: at 4,096 tokens a step took 0.948 of the time with bf16 adapters and 0.965 with fp32, a new routing's
cost included. That licensed a proposal for this lane and nothing about real training. **This lane asks what is left of it in a whole step of the real model.**

**The second question is the backward rule, `GNF4_DGRAD_TILE_RULE=cost`. Lane DTH's bar for that rule failed, and it stays failed.** Nothing here reads it again. This lane asks something else, on new data: what
the rule adds to a real step that already has the cap. If its bar (B4) holds, that licenses a proposal and never a default. The cap's bars are decided without looking at B4 or at any run with the rule.

## The arms

| arm | set | the forward's tiles at these lengths | the input gradient's |
|---|---|---|---|
| `ship` | nothing | 128 rows | 32 rows |
| `cap` | `GNF4_PREFILL_TILE_MAX=64` | at most 64 | 32 |
| `both` | the same, and `GNF4_DGRAD_TILE_RULE=cost` | at most 64 | 32 or 64, by the rule |

- **One grouped-nf4-gemm commit for all arms,** `main` at registration with this kit on top. Both switches are read at every call, so one process runs all arms on one loaded model.
- **#623 is not in that commit as this is written.** It rewrites the loop that a few delta calls take at 4,096 tokens (6 to 10 of 192 in lane BKA). It would change all three arms alike. The receipts record which loop ran, and
  the registration and the results name it. This lane's times are compared with no other lane's.

## What we expect

`power.py` ([receipt](receipts/power.json)): what FTH saved in eight layers, times six, over the step that [lane BKA](../bucket-admission/RESULTS-bka.md) timed on this model.

| at 4,096 tokens | bf16 adapters | fp32 |
|---|---|---|
| the shipped step | 3,048 ms | 3,666 ms |
| `cap` over `ship`, a row's repeats | **0.976** | **0.979** |
| the same on a new row, if it costs what it cost on FTH's box; on DTH's | 0.976; 0.976 | 0.981; 0.984 |
| `both` over `cap`, a row's repeats | 0.975 | 0.980 |
| the same on a new row, FTH's box; DTH's | 0.975; 0.976 | 0.982; 0.984 |

- **The weak numbers.** BKA's card ran under a lower power limit than FTH's, and this lane asks for a higher one than either. DTH's own reading of the backward rule, with every routing new, comes to 0.976 (bf16)
  and 0.988 (fp32) here, so `both` over `cap` can land close to its bar.
- **At 2,048 tokens the step was never timed.** At half the longer step, `cap` over `ship` would be 0.974 (bf16) and 0.979 (fp32).

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2.
- **Host memory: at least 72 GiB,** the smaller of the machine's and the container's own limit. 405 finished runs in lane TC1's committed receipts loaded this model with its experts on the card. Their peak resident set
  was 60.3 GiB at most, file pages included. The other 12 GiB are for the rest of the machine. The smallest host any of them had was 108 GiB, so less than that is untried.
- **The card's clock, in all arms:** experts4bit-qlora's rule for timed steps (`bench/common/card_clock_timed.py`), its two files pinned by sha256. Before the install the enforced power limit has to be at least 575 W and the
  clock under load at least 2,700 MHz, or the machine is refused. After the run the same floor is read inside each arm's own timed steps.
- **Text:** the 1,200 examples of experts4bit-qlora's lane tp4, in order, joined, 192,652 tokens. The run uses 135,168 of them, none twice.
- **Limits:** one started box, one run, **$2.50 in total**. Every stage has a time limit, and none runs past the driver's deadline. The estimate is 65 minutes.

`trs_run.sh`, in this order:

1. **The host, the clock, the commit.** The runner stops before the install unless the clone holds exactly the registered `kernel/` and scripts.
2. **The tests** of both tile rules on the card. One failure or skip ends the run.
3. **The two gates,** FTH's for the forward and DTH's for the input gradient: does another height change a bit? One changed bit ends the run.
4. **The stop rule, before the model is fetched.** If 64 rows take more than **0.92** of the time of 128 in the forward kernel alone at 4,096 tokens (FTH read 0.85), this card is not like FTH's. The run ends as `STOPPED_EARLY`.
5. **The model stage** with bf16 adapters, then with fp32: the loader, `enable_fast_train`, checkpointing, rank 16 on the experts, everything else as shipped. It is lane BKA's stage.
6. **Each arm's clock,** then the reducer.

### The model stage

- **24 rows of 4,096 tokens in six groups of four, and 12 of 2,048 in six groups of two.** Each group takes the three arms in one of the six possible orders, then in the same order backwards: six passes. Over the six groups
  every arm takes every place equally often.
- **A pass is one arm.** It empties the allocator's cache and runs one uncounted row, the same one every time. Then it runs the group's rows once (**new**) and once more (**again**).
- So each arm runs each row four times: twice new and twice again. **Every arm meets the same rows as new, from the same state.**
- **Before the timing,** two more rows run under `ship`, `ship`, `cap` and `both`, for the gradients.
- **After it,** AdamW's step is timed alone, five times, at a learning rate of 0. Reported only.

**Why new rows are timed.** In training every row is new. On FTH's and DTH's boxes a new routing cost an fp32 step of eight layers 65 and 189 ms (medians), and only the shipped arm was measured. In the first form of this
design each arm met eight rows of its own first. One arm's rows can cost more than another's, and that would have been read as a difference between the arms.

## Bars

**Every bar is read twice: on the new runs, and on the repeats.** The ratio of a row is an arm's two runs over the other arm's two. The reading is the median over the rows. **The rows are the sample, not the runs:** a row's
runs share its routing.

| | reads | HELD | otherwise |
|---|---|---|---|
| **Gates** | every bit equal, forward and input gradient | go on | the run ends as `BITS_CHANGED` |
| **C4** (primary) | `cap` over `ship`, 4,096 tokens | at most **0.985** | FALSIFIED |
| **C2** | `cap` over `ship`, 2,048 tokens | at most **1.00** | FALSIFIED |
| **B4** | `both` over `cap`, 4,096 tokens | at most **0.99** | FALSIFIED |
| **X**, for `cap` and for `both` | the loss is `ship`'s number on every row, and the gradient's cosine with `ship`'s is at least **0.999** on both check rows | all of it | FALSIFIED |
| **M**, for `cap` and for `both` | the highest peak of each row over `ship`'s | at most **32 MiB** | FALSIFIED |

- **Each bar needs both adapter dtypes.** One dtype that clearly fails is enough for FALSIFIED.
- **Both readings have to be on the same side. If they split, the bar is UNTESTED:** the cap would pay on rows it has seen and not on new ones, or the reverse, and this run could not say which one a training run sees.
- **UNTESTED also if** the first and the second half of the rows fall on different sides; if the arm a bar is read against (`ship`, or `cap` for B4) does not repeat itself on the way back within 0.995 to 1.005 in its
  repeats; or if either arm's clock was below the floor or could not be read.
- **X is UNTESTED** if `ship` does not repeat its own loss and gradient.
- **A length that is not whole reads nothing:** runs missing or out of order, a number that is not finite, a call missing, or an arm whose tiles are not its row of the table above in every run.
- **A crash** ends the run without a verdict, with whatever was finished. No bar is read from half a run.

### How sure the bars are

`power.py` draws 20,000 runs of this design. It draws the rows, and a row keeps its step in all its runs. The noise is BKA's (one row's step repeats to 0.03 %). What a new row costs is drawn from FTH's or DTH's
six routings, either the same for every arm (**by row**) or anew for every run (**by run**). Which is true is not known. The allocator should meet the same shapes in every arm, which speaks for the first.

Chance of HELD, in %:

| | true ratio on the repeats | a new row costs nothing | FTH's box, by row | FTH's, by run | DTH's, by row | DTH's, by run |
|---|---|---|---|---|---|---|
| **C4** (0.985) | 0.975, about bf16's forecast | 100 | 100 | 98.9 | 100 | 80.5 |
| | 0.979, fp32's forecast | 100 | 100 | 82.3 | 100 | 40.7 |
| | 0.982 | 100 | 100 | 44.1 | 0 | 13.7 |
| | 0.984 | 99.9 | 0.1 | 18.5 | 0 | 4.1 |
| | 0.985, on the bar | 3.3 | 0 | 0.4 | 0 | 0 |
| **B4** (0.99) | 0.979, about fp32's forecast | 100 | 100 | 99.7 | 100 | 93.7 |
| | 0.985 | 100 | 100 | 78.0 | 100 | 45.7 |
| | 0.988 | 100 | 100 | 36.5 | 0 | 16.9 |
| | 0.990, on the bar | 2.5 | 0 | 0.5 | 0 | 0.1 |

- **What is missing to 100 is UNTESTED, not a wrong answer,** except on a bar itself. A true ratio on the wrong side of a bar by 0.001 reads HELD in none of the 20,000 runs, and FALSIFIED in at least 98 %.
- Five times BKA's noise moves no entry of the table by more than 5 points, except the rows on a bar.
- **A new row makes a saving smaller:** the same milliseconds out of a longer step. So a cap that saves 1.8 % on the repeats reads UNTESTED on a box like DTH's. That is meant: in training it would save less than the bar asks.
- C2 has 2 points of room. BKA did not time 2,048 tokens, so the receipt's rows for it use the longer step's noise and costs.

## What follows

| outcome | what it licenses |
|---|---|
| `BITS_CHANGED` | Nothing is proposed. The kernel's promise that the height does not change the output is corrected. |
| `STOPPED_EARLY` | Nothing, and no bar is FALSIFIED. The cap stays opt-in. A second box needs an amendment. |
| **C4, C2, X and M of `cap` HELD** | **A pull request that proposes 64 rows as the default on the RTX 5090 only.** It quotes the higher of the two readings for each dtype. **It rests on real-step evidence at 2,048 and 4,096 tokens only.** 1,536 and 8,192 tokens rest on FTH's stand-in, and it may not present them as read in a real step. |
| C4 FALSIFIED | The cap stays an opt-in experiment. No further lane on it. |
| C4 HELD, and C2 or M FALSIFIED | The same: no default. The results say where it costs. |
| X FALSIFIED for `cap` | No proposal, whatever C4 reads, until the difference is explained. |
| **B4, X and M of `both` HELD, and the cap licensed** | **A proposal only, never a default:** to take the backward rule up again (#596) for this card. Lane DTH's bar stays failed, and the proposal says so in its first sentence. |
| B4 HELD without the cap's licence | Nothing: B4 is read on top of the cap. |
| B4, or X or M of `both`, FALSIFIED | The rule stays off, and #596 closes on that part. |
| Any of these UNTESTED | Nothing for the question that needs it. |
| No verdict (a refusal, a crash, the deadline) | Nothing. A machine that was refused before the install read nothing and may be replaced under the registered retry ids. |

- **No outcome changes a default by itself, on this card or another.** By July 2026's sweep a B200, an H200 or an A100 would lose with the cap.
- **The results page puts both readings of every bar, with each arm's cost of a new row, in the same table as the verdict.**
- There is no second run without an amendment pushed before it.
- The run ends 0 with a verdict, `BITS_CHANGED` and `STOPPED_EARLY` included; 19 when a bar was left without an answer or the tests failed; and with a failure's own code otherwise.

## What it cannot show

- **Training quality.** The adapters never move. X says that one step gives the same loss and nearly the same gradient.
- **How often a training run pays for a new row.** A pass starts from an empty cache, which training does once. The two readings are the two ends: every row new right after a reset, and every row seen before.
- **A step with its optimizer.** The stage has none. The ratios with one AdamW step for every one and every four rows are reported.
- **Other recipes:** adapters on the attention (a longer step, so a smaller share), offloaded experts, other models, ranks or cards, short rows, or more than 4,096 tokens.

## Rehearsed without a card

- `test_trs.py`: every bar at its edge and past it, a split between the readings, each way a file can be damaged, the order of the runs, the gates' three ends, and that no fault of `both` reaches the cap's bars.
- `test_trs_run.py`: `trs_run.sh` with stand-ins for every command it calls: each failure's code, and what it never reaches.
- `test_trs_power.py`: the simulation judges as the reducer does, and this page quotes its receipt.
- `trs_rehearse.py`: the whole model stage twice, with the registered number of rows cut short, on a tiny random Qwen3-MoE through experts4bit-qlora's loader and `enable_fast_train`, then the clock check and the reducer. The one stand-in is the frozen projection.
- **Not rehearsed:** anything that needs CUDA, the real model, the real install and the real clone.
