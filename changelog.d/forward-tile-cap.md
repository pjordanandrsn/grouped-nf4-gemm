### `GNF4_PREFILL_TILE_MAX`: a cap on the forward's tile height (off by default)

The fused forward takes tiles of up to 128 rows. With `GNF4_PREFILL_TILE_MAX=64` the `cost` rule loses its tallest choice; 128, the default, changes nothing. In July 2026's sweep a
128-row tile costs an RTX 5090 1.9 to 2.1 times a 64-row one, a B200 or H200 only 1.1 to 1.4 times, so a cap can only ever be right for some cards. No step has been timed with it. Lane
FTH's plan and kit (`bench/fwd-tiles/`) ask whether it pays on the RTX 5090.
