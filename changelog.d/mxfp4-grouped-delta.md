### GPT-OSS training: the fused path copies each expert's adapter once, not once per row

`ExpertsMxfp4LoRA(mode="fused")` gathered `A[e]` and `B[e]` for every routed row. It now calls `lora_delta_grouped`, the NF4 path's
batched delta, which copies each present expert's matrices once (#598, arm 2). At GPT-OSS-20B's `gate_up` widths, rank 16, fp32
adapters and 8,192 rows, that is 17 MiB of matrix copies instead of 4.2 GiB, by arithmetic. The delta pads its rows instead. The
result is the same to rounding. The group sizes and expert ids now come to the host in one read, where the sizes took one read per
expert.

On one RTX 5090, `test_mxfp4_lora_grouped.py` and `test_mxfp4_qlora.py` passed (30 tests, none skipped), with the compiled path against the
per-expert loop at a nonzero adapter B. No step time or peak was measured.
