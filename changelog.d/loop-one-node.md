### The per-expert loop of the LoRA delta runs as one autograd node: same bits, and its backward no longer copies the whole block once per expert

A call whose padded block would pass `NF4_QLORA_PAD_BYTES_LIMIT` runs `_lora_delta_grouped_loop`. As plain autograd, its backward copied the whole output block, and zeroed and added the
whole input block, once for every expert, so its cost was rows times experts. `_LoopDelta` does the same products with a hand-written backward that writes each expert's rows once.
The output and the gradients of the activations and both adapters are the same **bits** as before on a CPU: ranks 1 to 32, bf16 and fp32, empty and repeated experts, one expert only, ids in any order,
rows past the last group, autocast and checkpointing (`kernel/test_lora_delta_loop.py`). It adds no setting, and which calls take the loop does not change.
On a CPU (8,192 rows, 32 experts, widths 2,048 and 1,536, rank 16) the backward's peak falls from 117 to 61 MiB with bf16 adapters and from 248 to 91 MiB with fp32 ones, and the
forward's does not rise. **Not run on a GPU yet**: no speed or device-memory figure is claimed. The old body stays as `_lora_delta_loop_reference`, the tests' oracle.
**What no longer works:** a gradient of this path's gradient. The old body gave one. Now `create_graph=True` raises when a call takes the loop, which depends on the batch: only a call whose padded
block would pass `NF4_QLORA_PAD_BYTES_LIMIT` takes it. The message names the way out: `NF4_QLORA_COMPACT_BUCKETS=0` with a higher limit or with `NF4_QLORA_BUCKET_ADMISSION=1`. (The compact
bucketed node, which such a call would take otherwise, refuses `create_graph=True` as well, and did before.) A backward after `a_cat` was changed in place raises too; the old body went on where
`a_cat` and the adapters differ in dtype. The registered card check is `bench/loop-node/PREREG-oln.md` (lane OLN, not run).
