### Lane TRS: 64-row tiles make a real Qwen3-30B-A3B training step faster on an RTX 5090 (bench only; no default changes)

With `GNF4_PREFILL_TILE_MAX=64` a training step took 0.958 (bf16 adapters) and 0.971 (fp32) of the shipped one's time at 4,096 tokens, and 0.921 and 0.936 at 2,048, on new rows. The loss was the same number, and the peak rose by at most
9 KiB. All four registered bars HELD (#625, `bench/real-tiles/RESULTS-trs.md`). The kernels ran the loop from before #623.

- **It licenses one proposal,** 64 rows as the default on the RTX 5090 only. The switch stays unset until then.
- **It took a second box.** The first one's driver made the clock rule refuse its times. They are on the page and count for nothing.
- `bench/real-tiles/` holds the plan, the box kit and the receipts. The backward rule `GNF4_DGRAD_TILE_RULE=cost` is not in this lane: lane DTH's failed bar for it stays failed.
