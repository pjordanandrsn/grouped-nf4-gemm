### `GNF4_ONE_UPLOAD`: one grouping's tables in one upload (an experiment, off by default, not timed)

The fused training projection walks its groups in Python once for the forward's tile table and once for the backward's, and sends tables, expert ids and row counts in five uploads. With `GNF4_ONE_UPLOAD=1` array operations build all of it, one upload sends it, and the backward keeps what its forward made.
Every launch gets the same arguments, and output and gradients have the same bytes (`kernel/test_one_upload.py`, on a CPU). It has not run on a card and no speed is claimed. `ONE_UPLOAD_STATS` counts the groupings built, found again and not served, and the backwards that read their tables.
Leave it off where experts4bit-qlora's `E4B_BACKWARD_INDEX_CACHE` is on (offloaded experts): a recompute would send again what that cache keeps.
`gemm_4bit_grouped` takes a prebuilt table as `tiles=`, as `dgrad_4bit_grouped` does.
