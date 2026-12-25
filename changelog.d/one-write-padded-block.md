### `NF4_QLORA_ONE_WRITE`: the compact LoRA delta writes its padded blocks once (an experiment, off by default, not timed)

With `NF4_QLORA_COMPACT_DELTA=1` the padded delta fills each block with zeros and then copies the real rows in. `NF4_QLORA_ONE_WRITE=1` writes every slot once, with one PyTorch operation: three launches fewer a forward and backward.
`2` also takes the real rows out by the groups' start positions, so the row index is not built: at least eleven launches fewer for each new grouping, and for a moment one more buffer of the real rows.
Output and gradients have the same bytes, and the products read the same operands in the same layout (`kernel/test_one_write.py`, on a CPU). Set it between steps. It has not run on a card and no speed is claimed.
