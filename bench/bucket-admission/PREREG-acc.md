# One skewed delta call against float64: does the loop or the bucketed path carry an error? (#609)

**Status: DRAFT, not registered.** Nothing has run at the registered size. CPU only, no cost.

## Question

Lane BKA read two things about bucket-aware admission. It is 7 to 10 % faster, and its gradients agree with the per-expert loop's to a cosine of only
0.9982, under the registered 0.999. That bar measured agreement with the loop, not correctness. **For a single call, does either path carry an
error larger than rounding?**

By their code the two paths round at the same places and differ in the order they add things up. So the expected answer is that neither does.

## What it cannot answer

- **It cannot explain BKA's whole-model gap.** That gap may be rounding which changes later layers' routing. One call has no later layers.
- **It is not the failing row.** BKA recorded call counts, not routing. The group sizes here are BKA's replay sizes.
- **A CPU rounds differently from a card**, and runs other matrix code. An error found here has to be seen on a card before it is called the
  card's.

## Method

`acc.py run` makes 24 calls of `lora_delta_grouped`: bf16 and fp32 adapters, `gate_up` (2,048 to 1,536) and `down` (768 to 2,048), a hot
expert of 3,072, 3,600 or 4,000 rows, two draws each. Every call has 32,768 bf16 rows, 128 experts and rank 16. Each runs three ways:

- **loop:** the flag off. The byte limit refuses the single block and the call takes the loop, as it does today.
- **buckets:** the flag on. The call is admitted.
- **planted:** buckets again, with the adapters of the two smallest experts exchanged. A real error, and a small one.

The reference is the same call in float64, written out by hand and not taken from autograd. The output and the gradients of the rows, A and B are
each compared expert by expert: the length of the difference over the length of the reference.

**Where:** torch 2.8.0, as in lane BKA, on one x86-64 Linux CPU with two threads. Any other torch reads nothing. One run. If it stops before the last
call, it may be started again from the beginning with the same commit, and the write-up says so.

## Bar

**A path has an error** if any expert's difference in any part is above the bar for the dtype that part is stored in. The gradient of the rows
is stored in bf16 with either adapter dtype.

| stored in | bar | why |
|---|---|---|
| bf16 | **1 %** | one rounding is at most 0.4 %, and a part goes through two or three |
| fp32 | **0.001 %** | one rounding is at most 0.000006 %, and a part adds up to about 4,000 terms |

**Nothing is read** if a call is missing or out of order, an error is not a number, a call took another path than its name says, or a planted error
stays under the bar in any part.

## What each outcome licenses

| outcome | what follows |
|---|---|
| **NO ERROR FOUND**: neither path is over the bar | The default stays as it is. It may be said that on a CPU neither path's single-call arithmetic carries an error above rounding. It may not be said that the loop or the buckets are nearer in a whole model. |
| **ERROR IN LOOP** or **ERROR IN BUCKETS** | An issue naming the path, the part and the call. No change to a default before a card shows the same. |
| **BOTH OVER** | The bar, the reference or this CPU's matrix code is wrong. An issue, and nothing said about either path. |

Reported without a bar: each path's largest error per part, and the median ratio of the buckets' error to the loop's.

BKA's result stands whatever this reads. No outcome moves BKA's bar or reopens it.

## Known before registration

- The unit tests hold the bucketed path to the loop in fp32, at small sizes, to the existing bound.
- The kit's own tests ran `acc.py --smoke`: 1,024 rows and an eighth of the widths. Neither path was over a bar there.
- For lane GRT, one bf16 call of the bucketed path at this size differed from #613's prototype by at most 0.27 %. Neither was compared with
  float64 or with the loop.
