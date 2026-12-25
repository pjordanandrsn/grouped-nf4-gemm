### The compact LoRA delta gives the right second gradients

With `NF4_QLORA_COMPACT_DELTA=1` (off by default; experts4bit-qlora sets it for layers it keeps), `create_graph=True` gave right first gradients and wrong second ones, without an error (#640; since v0.36.0): the node treated a saved product as a constant. It now makes that product again in this case. First gradients and ordinary training keep their bytes (`kernel/test_one_write.py`).
