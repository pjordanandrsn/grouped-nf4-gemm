### On the RTX 5090 the fused forward cuts tiles of at most 64 rows (default)

A Qwen3-30B-A3B training step (forward and backward, without the optimizer update) takes 0.958 (bf16 adapters) and 0.971 (fp32) of the time at 4,096 tokens, and 0.921 and 0.936 at 2,048 (lane TRS, #625, `bench/real-tiles/RESULTS-trs.md`, `gnf4.kernel.prefill-tile-cap.step.5090.2026-12-24`). The output keeps every bit.

- **Where:** compute capability 12.0 with 170 SMs, this model's two expert shapes, 12,288 to 65,536 routed rows. At 1,536 and 8,192 tokens it rests on lane FTH's stand-in layers. Everything else keeps tiles of up to 128 rows.
- **Way back:** `GNF4_PREFILL_TILE_MAX=128`. Unset now means `auto`; a number holds on every card, as before.
