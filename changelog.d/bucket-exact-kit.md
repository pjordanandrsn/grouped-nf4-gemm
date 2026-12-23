### Bucket-aware admission measured against exact gradients: it stays opt-in (#609)

One RTX 5090, Qwen3-30B-A3B, registered before the run (lane BEX, `bench/bucket-admission/RESULTS-exact.md`). The buckets' gradient was compared with one whose refused delta calls
ran in float64. With bf16 adapters the buckets were no farther from it than the per-expert loop (median ratio 0.96). With fp32 adapters they were (1.28, bar 1.25; farther in 13 of 16 rows, bar 12).
The bar needed both, so it is FALSIFIED. `NF4_QLORA_BUCKET_ADMISSION` stays off by default, and lane BKA's failed gradient bar stands beside it.
