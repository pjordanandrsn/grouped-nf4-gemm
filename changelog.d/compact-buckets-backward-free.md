### Compact bucketed delta: the backward frees the padded output grad before the block is rebuilt

`_CompactBucketedDelta.backward` (the bucketed delta's node, on by default; `NF4_QLORA_COMPACT_BUCKETS=0` off) left each bucket
loop's variable bound after its loop. That variable is a view of the buffer the loop walked, so `del gd` freed nothing: the padded
output grad `gd`, `[P, N]` in the adapters' dtype, stayed allocated while the block `x` and its grad `gx` (each `[P, K]`) were
rebuilt, and on to the return. `gh` (`[P, r]`) was held the same way after the second loop. Each view is now dropped with its buffer,
so `gd` is freed before `x` is rebuilt and `gh` once the second loop is done. Every op, operand, layout and dtype is unchanged, so
every output and gradient is the same bytes. No memory figure is measured here: from the rebuild of `x` to the return, the backward
simply holds one `[P, N]` buffer fewer.

- `kernel/test_compact_buckets.py` adds two tests. The first checks bit-identity of the output and every gradient with the old
  backward, kept as a test-local reference, on every bucket case and dtype pair of `test_lora_delta_pad_buckets.py` (unique and
  repeated ids, fp32 and bf16 adapters, scaling 1 and 0.5). The second is a `TorchDispatchMode` census that follows each buffer's
  storage: `gd` is not live when `x` is rebuilt and `gh` is not live when the input's grad is gathered. It sees both live under the
  old backward, and fails if either `del` leaves its view behind.
