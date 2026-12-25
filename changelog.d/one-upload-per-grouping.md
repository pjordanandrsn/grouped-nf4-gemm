### `GNF4_ONE_UPLOAD`: one grouping's tables in one upload (on by default on the RTX 5090)

The fused training projection walked its groups in Python once for the forward's tile table and once for the backward's, and sent tables, expert ids and row counts in five uploads. With `GNF4_ONE_UPLOAD=1` array operations build all of it, one upload sends it, and the backward keeps what its forward made.
Every launch gets the same arguments, and output and gradients have the same bytes (`kernel/test_one_upload.py`).
The default, `auto`, is on for the RTX 5090, and off while experts4bit-qlora's `E4B_BACKWARD_INDEX_CACHE` runs (offloaded experts): a recompute would send again what that cache keeps. `0` is the way back. `ONE_UPLOAD_STATS` counts the groupings built, found again and not served (an empty expert, for one), and the backwards that read their tables. Its `auto` counts the calls the default switched on, served or not.
`gemm_4bit_grouped` takes a prebuilt table as `tiles=`, as `dgrad_4bit_grouped` does.
TIMING OPEN: see `NF4_QLORA_ONE_WRITE`; the two were timed together only.
