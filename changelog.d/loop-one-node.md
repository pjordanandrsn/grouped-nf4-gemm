### The LoRA delta's per-expert loop no longer copies the whole block for every expert

A call whose padded block would pass `NF4_QLORA_PAD_BYTES_LIMIT` runs one expert at a time. Its backward copied the whole block once per expert; it is now one autograd node that
writes each expert's rows once. The output and all three gradients are the same **bits** as before (`kernel/test_lora_delta_loop.py`). No new setting, and the same calls take the loop.
The backward's peak on a CPU falls from 116.7 to 60.8 MiB with bf16 adapters and from 248.5 to 90.5 MiB with fp32 ones (8,192 rows, 32 even groups, rank 16).
**On one RTX 5090** a pooled Qwen3-30B-A3B step (forward and backward, without the optimizer update) takes 0.456 of its time at 4,096 tokens a micro-batch (27.94 → 12.36 s) and 0.752 at 2,048 (7.92 → 6.02 s), with the same bits and the same peak. All nine bars HELD
(`bench/loop-node/RESULTS-oln.md`, `gnf4.kernel.loop-one-node.step.5090.2026-12-24`). It repairs a slowdown: on these rows one micro-batch at a time is still faster.

- **What no longer works on this path:** `create_graph=True` raises, and the message names the way out. So do `torch.func` transforms, forward-mode gradients, calling `out.grad_fn` by hand, and a
  backward after `a_cat` was changed in place when it and the adapters differ in dtype. Only calls too big to pad take the loop, so whether you meet this depends on the batch.
- **Can differ:** with uneven groups the forward can peak higher, by rows x rank values at most; on a CPU that needs a buffer for bf16 products, by the output block too, and
  the backward by rows x rank values. Transposed views (of the adapters or of `a_cat`) and widths of 1 can differ in the last bit.
- The old body stays as `_lora_delta_loop_reference`: the tests' oracle, what a tensor `scaling` still runs, and the loop arm of lane BEX's kit.
