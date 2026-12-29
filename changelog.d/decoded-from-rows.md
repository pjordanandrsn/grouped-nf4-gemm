### Long training calls can decode their weights once (`GNF4_DECODED_FROM_ROWS`, off by default)

- `GNF4_DECODED_FROM_ROWS=on` sends a call with at least 128 rows per expert through the decoded route: weights to bf16
  once per chunk, then one plain product. Shorter calls keep today's kernels. A whole number from 2 sets another limit.
- The sizes alone decide, so forward, recompute and backward agree. An explicit `GNF4_TRAIN_GEMM` still wins.
- The decoded route (`GNF4_TRAIN_GEMM=decoded` too) sends one table per layer. It kept 64, one per projection, so a
  48-layer model built most of them again in every backward. `GNF4_ONE_UPLOAD` now serves this route as well.
- **Speed, one RTX 5090** (experts4bit-qlora, lane DNM, Qwen3-30B-A3B): micro-batches of about 3,800 positions took 17 %
  less time. At 512 and 1,024 positions no call changed. The two routes round differently: gradients were about 7 % further
  from fp32 than with today's kernels.
- **Not tested:** a whole training with the switch on. A chunk of decoded weights takes up to 256 MiB more memory
  (`GNF4_DECODED_MAX_BYTES`).
