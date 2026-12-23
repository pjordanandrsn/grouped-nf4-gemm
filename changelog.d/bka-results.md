### Lane BKA: `NF4_QLORA_BUCKET_ADMISSION` makes skewed steps 7 to 10 % faster and stays opt-in

One RTX 5090, Qwen3-30B-A3B, registered before the run (#609, `bench/bucket-admission/RESULTS-bka.md`). Packed steps took 0.908 (bf16 adapters)
and 0.901 (fp32) of their time and no peak rose. The gradients' cosine against the per-expert loop fell to 0.9982, under the registered 0.999, so
the default does not move. Which path is nearer the exact gradient was not measured.
