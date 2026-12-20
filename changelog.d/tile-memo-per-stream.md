### build_group_tiles: the twin memo is per device and current stream, and a capture never uses it

`build_group_tiles` memoizes its last list call so the down GEMM reuses the gate_up GEMM's tile table (#297). A memoized
table is the result of an upload queued on the stream that built it, but the memo keyed on `(sizes, block_m, device)`
only: a caller on a second stream with the same sizes got those tensors back with no dependency on that copy, and could
read the table before it landed. A capture also took a hit on a table built eagerly, and an eager caller could be handed
a table a capture had staged. The key now carries the device index and the raw current-stream handle, the context
`to_device_i32`'s upload memo (#444) already keys on, and a capture neither reads nor fills the memo. The gate_up -> down
twin runs on one stream and still hits; `"cuda"` and `cuda:<current>` now name one entry. Tile values, tensor `sizes`
(which never used the memo) and CPU callers are unchanged. The key is built on every list call, hits included, so it
calls the CUDA bindings directly: a `torch.device` argument is not rebuilt, and there is no `torch.cuda.is_available()`
probe per call (a torch build without CUDA, read once at import, keeps the string key).

- `kernel/test_group_tiles_readonly.py` adds five CPU tests that drive the key with the CUDA queries and the upload
  stubbed: the same-stream twin hits; another stream builds its own table; the device index is resolved; a capture
  neither reads nor fills the memo; a torch build without CUDA never queries a stream. Three of them fail on the
  previous key.
- `kernel/test_host_reuse.py` adds the CUDA run of the same contract: stream A's queue is held by a sleep so its upload
  lands late, stream B builds the same sizes and must get its own correct table, and a captured build stages its own
  copy, replays the right values and leaves the eager entry in place.
