### `NF4_QLORA_BUCKET_ADMISSION=1`: size the bucketed block before a skewed call falls back to the per-expert loop (opt-in; default unchanged)

The grouped-LoRA delta's `auto` rule sizes the SINGLE padded block, `G * max(rows)`. A call past the bucket gate never allocates
that block. It allocates `sum(G_b * W_b)` rows, at most twice the real ones. So a call with one hot expert went to the per-expert
loop because of a block it would not have built.

- **What.** With the flag set, a call the byte limit refuses as a single block is sized as buckets, in the dtype the block is
  allocated in, and takes the bucketed delta when that fits `NF4_QLORA_PAD_BYTES_LIMIT`. It keeps the loop when it does not fit, when
  the call is under the bucket gate, when a path is forced, or when `NF4_QLORA_PAD_WASTE_LIMIT` refuses it.
- **Record.** `BUCKET_ADMISSION_STATS`: `byte_refused` counts every such call with the flag on or off, `admitted` and `too_big` split
  them with it on. `LORA_PAD_WASTE["last_bytes_bucketed"]` is the size used.
- **Tested** (#609). The admitted call is the bucketed delta byte for byte, and equals the loop to the existing tests' bound, on a CPU and on
  an RTX 5090.
- **The A/B ran** on one RTX 5090, Qwen3-30B-A3B, registered before the run (lane BKA, `bench/bucket-admission/RESULTS-bka.md`). Packed steps
  took 0.908 (bf16 adapters) and 0.901 (fp32) of their time and no peak rose. The gradients' cosine against the per-expert loop fell to 0.9982,
  under the registered 0.999, so the flag stays opt-in. Which path is nearer the exact gradient was not measured.
- **`AGENTS.md`:** code and its receipts now ship in one pull request.
