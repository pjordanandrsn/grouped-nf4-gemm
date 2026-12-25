### `GNF4_DGRAD_TILE_RULE=cost`: the input gradient's tile height follows the group sizes (an experiment, off; its bar failed)

`dgrad_4bit_grouped` always runs in tiles of 32 rows. With `cost` it takes 64 where those tiles cost less in total by a count of the compiled kernel's instructions (#596).
Lane DTH read it on one RTX 5090 (`bench/dgrad-tiles/RESULTS-dth.md`). No bit of the gradient changed. The bar at 4,096 tokens **failed**: 0.954 of a synthetic step's time with bf16
adapters, 0.982 with fp32 ones, against 0.97 for both. 2,048 and 1,024 tokens held (0.966 to 0.979), 512 has no answer. So the default stays at 32 rows and nothing is proposed.
`DGRAD_BM_STATS` counts launches by height.
