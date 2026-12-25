### The compact LoRA delta gives the right second gradients

With `NF4_QLORA_COMPACT_DELTA=1` (off by default), `create_graph=True` gave right first gradients and wrong second ones, without an error (#640; since v0.36.0): the node treated a saved product as a constant. It now makes that product again in this case. First gradients and ordinary training keep their bytes (`kernel/test_one_write.py`).

experts4bit-qlora from 0.61.0 turns the compact form on by itself with `keep_layers_under_gb`. With an older grouped-nf4-gemm the second gradients are wrong there without any variable set.
