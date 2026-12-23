# GRT: is a training step faster when the group sizes never reach the host, and do two pull requests' tests pass on a card? (#596, #598)

**Status: DRAFT, not registered.** No box has run. The maintainer registers it, fixes the commit and launches it.

## Questions

1. **C:** do the tests of #612 (GPT-OSS's grouped adapter delta) and of #613 (device routes) pass on an RTX 5090? Neither has run on one.
2. **B:** at Qwen3-30B-A3B's per-layer shape, is #613's prototype at least 3 % faster than route-plan reuse, with no higher peak?

Route-plan reuse (`E4B_ROUTE_PLAN_REUSE=1`) is the comparison, not the default: it already removes the recompute's read with no kernel
change, so only what the prototype adds to it counts.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128). No model, no data, no checkpoint.
- **Commit:** one grouped-nf4-gemm commit that merges both pull requests' branches, named at registration. The runner is staged from it and
  everything else runs from a clone of it. experts4bit-qlora is not installed.
- **Pins:** triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2 (only the tests need the last two).

`grt_run.sh` runs, in this order:

1. **#612's tests:** `test_mxfp4_lora_grouped.py` and `test_mxfp4_qlora.py`.
2. **#613's tests:** `test_device_routes.py`.
3. **The A/B at 4,096 tokens**, only if #613's tests PASSED.
4. **The A/B at 512 tokens**, reported only.
5. **The reducer**, then two older suites that cover the one shipped function #613 changes, reported only.

### The A/B (`layer_ab.py`)

- **The stack:** eight fused MoE layers, each with 128 experts, top-8, hidden 2,048, expert width 768, rank-16 adapters. Frozen weights are
  random NF4 bytes, different for each expert. Each layer runs under the re-entrant checkpoint: forward, then recompute and backward.
- **The routing** is made up: Zipf(0.6) over the experts, in another order in each layer. No host-size call then passes the 2 GiB limit, so
  the per-expert loop (lane BKA's subject) is not in this comparison. Six draws.
- **The arms**, each a whole step:

| arm | reads of the counts | stands for |
|---|---|---|
| `host` | two a layer | experts4bit-qlora's default |
| `reuse` | one a layer | `E4B_ROUTE_PLAN_REUSE=1` |
| `device` | none | #613's prototype, its plan kept for the recompute |
| `device_read` | one a layer, result unused | how much of `device` against `reuse` is the read itself |

- **Order:** each draw runs all four arms and then the same four backwards. 24 such blocks for each adapter dtype take the 24 possible
  orders once each: 192 presentations a cell, 48 an arm. Before them, every draw runs once with each arm, uncounted.
- **Memory of earlier sizes:** the kernels remember recent group sizes. Real steps route new tokens, so these memos are emptied before every
  presentation.

## Outcomes

**C, each suite by itself:** PASSED if pytest ends 0, nothing is skipped, and every test that needs a card ran. FAILED if pytest ends 1 and
names a failed test. Anything else (a crash, a timeout, no report, a skip) is UNTESTED.

**B, at 4,096 tokens, for both adapter dtypes (bf16 and fp32):**

| | reads | HELD | otherwise |
|---|---|---|---|
| T, step time | time of `device` over time of `reuse`, all presentations | at most **0.97** with both dtypes | FALSIFIED. UNTESTED if the self-pair of either arm leaves [0.99, 1.01] |
| M, peak | each draw's highest allocated peak, `device` against `reuse` | at most **32 MiB** above in every draw | FALSIFIED |
| A, same answer | cosine of all adapter gradients against `reuse`, both device arms, each draw | at least **0.999** everywhere | FALSIFIED. UNTESTED without every cosine, or if `host` itself is below 0.999 |

- **The self-pair** is an arm's earlier presentation in each block against its later one: the sum of the earlier times over the sum of the
  later times. It is 1 when nothing drifts.
- **32 MiB** is what "no higher peak" means here, as in lane BKA. The prototype keeps about a quarter of a MiB more per layer between forward and
  backward by design.

**A cell that is not whole reads nothing.** T, M and A are all UNTESTED if, for either dtype:

- the file is missing, or the 192 presentations are not exactly the registered ones in the registered order;
- a time or a peak is not a finite number above 0, or a loss is not finite;
- an arm read the counts another number of times than the table says;
- a host-size delta call did not take the bucketed path, or a device arm made one; or
- one `device` step with synchronizing calls turned into errors did not finish.

**What follows:**

- **T, M and A HELD:** idea 2 goes on to a proposal for the experts4bit-qlora side. It licenses no default and no claim about a real step.
- **T FALSIFIED:** idea 2 stops for training with the experts on the card.
- **What would justify a look at the offloaded case after that, fixed now:** T FALSIFIED, M and A HELD, and `device` no slower than `reuse`
  (a ratio of at most **1.00**) with both dtypes. The prototype's extra work is then paid for even where the device seldom waits. Offloaded
  training is where lane RPA measured the read's cost, and there the device waits more. It would justify writing a proposal, not a run.
  A ratio above 1.00 with either dtype, a higher peak or a different answer justifies nothing further.
- **A FALSIFIED:** the prototype is wrong. Nothing else is read from it.

The 512-token cells are reported and move no verdict. At that length the baseline pads one single block, so the arms differ in more than the
read.

**Failures.** A failed test is a result, and the run ends 0. If #613's tests do not pass, B is not run and reads UNTESTED. A suite without an
answer ends the run with code 19, after everything else has run. A crash in the 4,096-token A/B or the reducer ends it with 29 and no success
marker. There is no second run without an amendment pushed before it.

## What it cannot show

- **The offloaded case.** The layers stay on the card. A miss stops the resident case and says nothing about the offloaded one.
- **A real step's ratio.** The stack has no attention, router, norms or optimizer, and leaves out the small on-device route check that reuse
  makes. A real step spends time elsewhere too, so its gain is likely to be smaller than this one.
- **Why**, from T alone: the prototype also pads its delta differently from the buckets. `device` against `device_read` is reported for that.
- Real routing, another card, model, rank or batch shape, or training quality.

## Rehearsed on a CPU

- `test_grt.py` (in CI): the bars at and past each edge, each way a cell or a file can be damaged, and the outcome of a test run.
- `test_grt_run.py` (in CI): `grt_run.sh` with stand-ins for every command it calls: codes, markers, order, and what each failure skips.
- `layer_ab.py run --smoke`: all four arms on a small stack through Triton's interpreter. The reducer refuses its file as a reading.
- **Not rehearsed:** anything that needs CUDA, the full shape, the real install and the real clone.
