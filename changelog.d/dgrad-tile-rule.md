### `GNF4_DGRAD_TILE_RULE=cost`: the input gradient's tile height follows the group sizes (opt-in; default unchanged)

`dgrad_4bit_grouped` always runs in tiles of 32 rows. With `cost` it takes 64 where those tiles cost less in total (#596). The cost of a tile is the number of
instructions the compiled kernel issues, counted without a GPU for the RTX 5090's target at triton 3.4.0 (`bench/dgrad-tiles/tile_cost.py`), and not a timing. `DGRAD_BM_STATS`
counts launches by height. **Not run on a GPU.** The plan and kit for a card run are in `bench/dgrad-tiles/`.
