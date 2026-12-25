### On the RTX 5090 the compact LoRA delta writes its padded blocks once (`NF4_QLORA_ONE_WRITE`, default)

With `NF4_QLORA_COMPACT_DELTA=1` the padded delta filled each block with zeros and then copied the real rows in. With `NF4_QLORA_ONE_WRITE=1` one PyTorch operation writes every slot once: three launches fewer a forward and backward.
`2` also takes the real rows out by the groups' start positions, so the row index is not built: at least eleven launches fewer for each new grouping, and for a moment one more buffer of the real rows.
The default, `auto`, is `2` on the RTX 5090 and off on every other card and where torch lacks the operation. It acts only where the compact form is on (`NF4_QLORA_COMPACT_DELTA=1`), which experts4bit-qlora sets for the layers it keeps: a recomputed layer gets `GNF4_ONE_UPLOAD` alone. `0` is the way back. `ONE_WRITE_STATS["auto"]` counts the calls the default served. Output and gradients have the same bytes (`kernel/test_one_write.py`). Change the setting between steps only.
TIMING OPEN: this line gives way to the card's numbers, for both defaults together and for kept layers only, before the merge.
