# OLN: does the per-expert loop, written as one autograd node, keep its bits on a card and stop costing rows times experts? (#623)

**Status: draft, not registered, not run.** The registration is experts4bit-qlora's copy, pushed before a box starts.

## The question

An adapter call whose padded block would pass 2 GiB runs one expert at a time. As plain autograd that loop's backward copied the whole output block, and zeroed and added the whole input
block, once **per expert**. #623 replaces it by one autograd node with the same products, which writes each expert's rows once.

- **`old`** is `_lora_delta_loop_reference`, the body `main` ships today. **`new`** is `_lora_delta_grouped_loop` at #623. Both are in the installed kernel. An arm is which of them the
  dispatcher finds under the loop's name, in one process, so nothing else differs. No setting is changed.
- **Known, on CPUs only:** the same output and gradient bits at ranks 1 to 32, and the same matrix products with the same operands, order and strides.
- **Not known:** the bits, the time and the peak on a card. And that the loop runs in the slow steps below is *inferred* from the byte limit. No path counter was logged there.

**Where it should show.** Layer-major training with offloaded experts and four micro-batches pooled (`moe_group` 4) was much slower than without pooling (`moe_group` 1) on long rows
([lane OFP](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/ofp/RESULTS-ofp.md); one step each, reported there as "not a reading"):

| tokens a micro-batch | tokens a call, pooled | calls past the limit, predicted | pooled, s | not pooled, s |
|---|---|---|---|---|
| 2,048 | 8,192 | 55 % | 10.58 | 6.65 |
| 4,096 | 16,384 | 100 % | 33.75 | 13.32 |

The predicted shares apply the byte limit to the busiest expert's rows in a 4,096-token run of the same model on another text, scaled to the longer call.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2.
- **Commits:** one grouped-nf4-gemm commit, named at registration. experts4bit-qlora `5a33e45f599bf93c31d3d7efb13b821bde44b426`, whose package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd` is the
  one lane OFP ran. The runner stops before the install if the clone's runner or that tree is another.
- **Environment:** lane OFP's, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (the second sizes a workspace that counts in the peak). A run that inherits any other lever
  is refused.
- **Limits:** one box, one run. Every stage has a time limit, and none runs past the driver's deadline.

`oln_run.sh`, in this order:

1. **The tests on the card.** `kernel/test_lora_delta_loop.py` must pass with nothing skipped. These tests compare the bits too, so a failure there does not end the run: stage 2 and the reducer
   still run, no checkpoint is fetched, and the run ends 19.
2. **Single calls, no model** (`oln_box.py calls`): 128 experts, rank 16, both of Qwen3-30B-A3B's projections (2,048 to 1,536 and 768 to 2,048), bf16 activations, bf16 and fp32 adapters, 65,536 and
   131,072 routed rows, and made-up group sizes in which the busiest expert takes 70 % or 90 % of the tokens. Sixteen cells, all past the shipped limit.
   - **The bits first.** `old`, `old` again, `new`: the output and three gradients.
   - **Then time and peak.** A unit is what one projection does in a checkpointed step: the forward, its recompute and the backward. Twelve blocks of four units, `old new new old` and `new old old new`
     in turn, after one block that is not counted.
3. **If a bit changed, the run ends here** as a result, and fetches no checkpoint.
4. **Whole training steps** (`oln_box.py step`): Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` through lane OFP's own loader and step: experts offloaded and pinned, `enable_fast_train(dgrad=True)`,
   rank-16 bf16 adapters on the experts, two rows a micro-batch, four micro-batches a step, all pooled. The text is the alpaca slice of lanes P140 and OFP (`data.json`, sha256
   `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`).
   - **Before the timing,** each length runs one step with each arm and one without pooling. These update the adapters, whose second half starts at zero. Their peak is reported, because it includes the
     optimizer's update as lane OFP's peaks did. OFP read 9.968 GB at 2,048 tokens and 13.567 GB at 4,096, with kernel 0.52.0. `old`'s peak here says whether the two boxes can be compared; if it is within 1 % of
     OFP's, `new`'s replaces it.
   - **Then three blocks** of four steps at 2,048 and at 4,096 tokens a micro-batch, in the same mirrored orders, without an update: every step starts from the same weights.
   - Two more steps without pooling (`moe_group` 1) with `new`, reported.
5. **The reducer.**

## Bars

| | reads | HELD | otherwise |
|---|---|---|---|
| **BITS** | the sixteen cells: `new` against `old`, output and three gradients | every bit equal | FALSIFIED. UNTESTED if `old` does not repeat its own bits |
| **PEAK** | each cell's highest peak above the start | `new` at most 32 MiB above `old`, in every cell | FALSIFIED |
| **CALLS** | time, `new` over `old`: the four cells of one adapter dtype and row count summed in each block, the median of the blocks | at most **1.00** in all four groups | FALSIFIED |
| **LOOP** | the path counter in every pooled step at 4,096 tokens | at least **90 %** of the adapter calls took the loop and were turned away by the byte limit | FALSIFIED: the explanation above is wrong |
| **STEP_4096** | time of a block's two `new` steps over its two `old` steps, the median of the blocks | at most **0.60** | FALSIFIED |
| **STEP_2048** | the same | at most **0.80** | FALSIFIED |
| **STEP_PEAK** | the highest bytes requested by any step, at each length | `new` at most 32 MiB above `old`, at both | FALSIFIED |

- **What we expect.** BITS, PEAK, LOOP and STEP_PEAK hold. The single calls take well under half the time: by count, the old backward moves about 155 GB at 65,536 rows and 309 GB at 131,072 (bf16, the mean of the two projections). If all the time the pooled
  steps lost to the unpooled ones was the loop, STEP_4096 reads about 0.4 and STEP_2048 about 0.6. The bars leave room for a loop that costs something, and for an uneven host.
- **UNTESTED if the answer does not repeat.** For the steps, each of the three blocks must fall on the same side of the bar. For the calls, the first six blocks and the last six must.
- **A cell or length that is not whole reads nothing:** something missing, repeated or out of order, a time or peak that is not a finite number above zero, a loss that is not finite, or a timed single call that
  did not take the loop twice because of the byte limit. A crash in the steps leaves the bits and the single calls standing.
- **The gradients of a whole step** are compared too, by a hash over every adapter's gradient in the three blocks. It is reported as "the same bits", "other bits", or "the old body does not repeat itself". The
  frozen kernels run in both arms, so if `old` does not repeat, a difference says nothing about the node.

## What follows

| outcome | what it licenses |
|---|---|
| BITS, PEAK, CALLS and STEP_PEAK HELD, and the steps' gradients not "other bits" | #623 may merge as it is: no setting, the same bits. |
| ... and STEP_4096 or STEP_2048 HELD as well | The step's gain at that length may be stated, for this card, model and loop. |
| ... and STEP_4096 or STEP_2048 FALSIFIED | #623 may still merge. The measured ratio is stated, and no gain is claimed at that length. |
| LOOP HELD | "The loop ran because of the byte limit" may be stated as measured. |
| LOOP FALSIFIED | The cause of lane OFP's slow long rows is open again, and #623's text is corrected. |
| BITS FALSIFIED, or the steps' gradients are "other bits" | No merge. It goes back to the maintainer, who decides whether it needs a setting. |
| PEAK, CALLS or STEP_PEAK FALSIFIED | No merge as it is. |
| any bar UNTESTED | Nothing from that bar. BITS, PEAK, CALLS and STEP_PEAK are each needed for the merge. |

A changed bit, or a bar that failed, is a result, and the run ends 0. A bar without an answer ends it 19, after the rest has run. Tests that fail on the card end it 19: BITS stands as the single calls read it, and STEP_PEAK is
UNTESTED, so nothing merges. A crash ends it 29. The log's last `OLN_AT` line then names the cell or step and the arm that was running, and `calls.json` keeps the finished cells, from which no
bar is read. There is no second run without an amendment pushed before it.

## What it cannot show

- **Anything about bucketing.** Lanes BKA and BEX compared it with the *old* loop. Their figures say nothing about bucketing against this one.
- **That pooling is worth using on long rows.** The steps without pooling are two, not interleaved and read by no bar.
- **Another card, model, rank, adapter dtype in a whole step, or `moe_group`.** The whole steps use bf16 adapters only.
- **Real routing in the single calls.** Those group sizes are made up, and the smallest group has 171 rows. Groups of a few rows are compared on the card only in the tests, which use small widths, and in
  the whole steps, which use the model's own router.
- **A later experts4bit-qlora.** The steps are about the package tree named above.

## Rehearsed without a card

- `test_oln.py`: each bar at and past its edge, each way a file can be damaged, and the single-call stage at a small size, with and without an error planted in either body.
- `test_oln_run.py`: `oln_run.sh` with stand-ins for every command it calls.
- `oln_rehearse.py`: the step stage on a tiny random Qwen3-MoE through experts4bit-qlora's loader, offload and layer-major step, with the real adapter delta and a stand-in for the frozen projection. All adapter
  gradients of a step are the same bits with both bodies, and an error planted in `new` shows as other bits. Not in CI: it needs experts4bit-qlora.
- **Not rehearsed:** anything that needs CUDA, the registered sizes, the real install, clone and fetch.
