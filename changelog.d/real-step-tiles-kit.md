### Lane TRS's plan and box kit: 64-row tiles in a real Qwen3-30B-A3B training step (bench only; no default changes, nothing run)

`bench/real-tiles/` times `GNF4_PREFILL_TILE_MAX=64` against the shipped rule in whole training steps on one RTX 5090, at 4,096 and 2,048 tokens (#625). `GNF4_DGRAD_TILE_RULE=cost` runs on top of the cap with a bar of its own.
Lane DTH's failed bar for that rule stays failed.
