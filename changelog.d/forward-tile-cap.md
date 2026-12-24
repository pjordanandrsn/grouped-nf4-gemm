### `GNF4_PREFILL_TILE_MAX`: a cap on the forward's tile height, for the RTX 5090 (opt-in; no default changes)

The fused forward takes tiles of up to 128 rows. With `GNF4_PREFILL_TILE_MAX=64` the `cost` rule loses its tallest choice; 128, the default, changes nothing. In July 2026's sweep a
128-row tile costs an RTX 5090 1.9 to 2.1 times a 64-row one, a B200 or H200 only 1.1 to 1.4 times, so a cap can only ever be right for some cards.
Lane FTH read it on one RTX 5090 (`bench/fwd-tiles/RESULTS-fth.md`), on a synthetic stack of layers and not a training step. The forward's output kept every bit. Capped at 64 rows, a step took
0.931 to 0.977 of the shipped time with bf16 adapters and 0.945 to 0.981 with fp32 ones, at 1,536 to 8,192 tokens; every registered bar held. With the cost of a new routing in both arms, fp32 reads up to 0.985.
