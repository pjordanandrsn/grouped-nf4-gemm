# One skewed delta call against float64: does the loop or the bucketed path carry an error? (#609)

**Status: REGISTERED before any data.** Nothing had run at the registered size when this was pushed. The kit is this commit's
`bench/bucket-admission/acc.py`, and the commit that registers it changes this file only. CPU only, no cost.

## Question

Lane BKA read two things about bucket-aware admission. It is 7 to 10 % faster, and its gradients agree with the per-expert loop's to a cosine of only
0.9982, under the registered 0.999. That bar measured agreement with the loop, not correctness. **For a single call on random inputs, is either path
off by more than 1 % in bf16, or 0.001 % in fp32, for any expert?** Ordinary rounding is about 0.25 % in bf16, so this finds a fault and does not
measure rounding.

By their code the two paths round at the same places and differ in the order they add things up. So the expected answer is that neither is.

## What it cannot answer

- **It cannot explain BKA's whole-model gap.** That gap may be rounding which changes later layers' routing. One call has no later layers.
- **The inputs are independent random draws.** In a real step the rows of one expert can nearly cancel in a sum, and rounding is then a larger
  part of what is left. In small made-up calls of that kind, plain rounding alone passed 2 % for one expert, alike on both paths. This check says
  nothing about how large it is on real rows.
- **It is not the failing row.** BKA recorded call counts, not routing. The group sizes here are BKA's replay sizes.
- **A CPU rounds differently from a card**, and runs other matrix code. On a card the bucketed path also gathers its adapters and puts back their
  gradients in another way, and reuses its plan for `down`. An error found here has to be seen on a card before it is called the card's.
- **A bf16 error between rounding and 1 %** passes unseen.
- **The scaling step and empty experts.** The scale is 1, which skips the step, and every expert has rows.

## Method

`acc.py run` makes 24 calls of `lora_delta_grouped`: bf16 and fp32 adapters, `gate_up` (2,048 to 1,536) and `down` (768 to 2,048), a hot
expert of 3,072, 3,600 or 4,000 rows, two draws each. Every call has 32,768 bf16 rows, 128 experts and rank 16. Rows, adapters and the output's
gradient are independent normal draws times 0.05. Each call runs three ways:

- **loop:** the flag off. The byte limit refuses the single block and the call takes the loop, as it does today.
- **buckets:** the flag on. The call is admitted.
- **planted:** buckets again, with the adapters of the two smallest experts exchanged. That is a large error for those two experts, on about 0.5 % of
  the rows. It shows that a mix-up in the smallest experts is seen in every part. It says nothing about an error near the bar.

The reference is the same call in float64, written out by hand and not taken from autograd. The output and the gradients of the rows, A and B are
each compared expert by expert: the length of the difference over the length of the reference.

**Where:** torch 2.8.0, as in lane BKA, with two threads on one x86-64 Linux CPU that has no bf16 instructions of its own, from an unchanged
checkout, with every `NF4_QLORA_*` and `GNF4_*` switch unset. Each line of the file records this, the group sizes and the widths, and the reducer
checks them. One run. If it stops before the last call, it may be started again from the beginning with the same commit, in a new folder. The stopped
file is kept, and the write-up says so.

## Bar

**A path has an error** if any expert's difference in any part is above the bar for the dtype that part is stored in. The gradient of the rows
is stored in bf16 with either adapter dtype.

| stored in | bar | why |
|---|---|---|
| bf16 | **1 %** | one rounding is at most 0.4 %, and a part goes through two at most. For the output and the rows' gradient that is 0.92 % at the worst. For A and B it is about 0.25 % on independent draws, with no such limit |
| fp32 | **0.001 %** | one rounding is at most 0.000006 %. A part adds up to about 4,000 terms, whose errors have random signs and grow with the square root: about 0.0004 % |

**Nothing is read** if a call is missing or out of order, or has other sizes or widths; an error is not a number above 0; a call took another path
than its name says; the machine is not the one described; or a planted error stays under the bar in any part. If one path alone returned something
that is not a number, the write-up names the path.

## What each outcome licenses

| outcome | what follows |
|---|---|
| **NO ERROR FOUND**: neither path is over the bar | The default stays as it is. It may be said: "On a CPU, with independent random inputs, no expert's error in any part was above 1 % (bf16) or 0.001 % (fp32) on either path. Ordinary rounding is about 0.25 % in bf16, so a bf16 error between that and 1 % is not excluded." It may not be said that the loop or the buckets are nearer in a whole model. |
| **ERROR IN LOOP** or **ERROR IN BUCKETS** | An issue naming the path, the part and the call. No change to a default before a card shows the same. |
| **BOTH OVER** | The bar, the reference or this CPU's matrix code is wrong, or both paths carry an error, for example in code they share. An issue, and nothing said about either path. |

Reported without a bar: each path's largest error per part, and the median ratio of the buckets' error to the loop's.

BKA's result stands whatever this reads. No outcome moves BKA's bar or reopens it.

## Known before registration

- The unit tests hold the bucketed path to the loop in fp32, at small sizes, to the existing bound.
- The kit's own tests ran `acc.py --smoke`: 1,024 rows and an eighth of the widths. Neither path was over a bar there.
- For lane GRT, one call of the bucketed path at this size was compared with #613's prototype on a CPU, adapter gradients only: at most 0.27 % apart
  in bf16 and under 0.0001 % in fp32. Neither was compared with float64 or with the loop, and no receipt of it was kept.
- An independent review of this kit measured rounding at the small size on x86-64 and arm: about 0.16 % for one bf16 rounding, 0.30 % for the worst
  expert, and at most 0.00006 % in fp32. It put faults into one path. A 1 % shrink was caught, and 0.5 % and 0.8 % were not. It did not run the
  registered size.
