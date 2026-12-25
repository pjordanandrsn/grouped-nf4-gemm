### Second gradients through fused training are refused where they were wrong

With `create_graph=True` the compiled backward of the frozen projection (routes `fused` and `decoded`, the default since v0.10.0) was missing from the second gradient. With adapters
nothing said so (#640). It now raises, and the message names `dgrad_kernel=False`, whose per-expert loop gives the right one for this part. **Ordinary training is not touched**: it never asks for a second
gradient, and no gradient changes.

- The projection raises only where something would be lost: a loss that is linear in its output still runs.
- The LoRA delta's compact buckets and the device-routes prototype (`GNF4_DEVICE_ROUTES=1`) refuse every `create_graph=True`. The buckets raised before as well; the message now names `NF4_QLORA_COMPACT_BUCKETS=0`.
- In a whole experts4bit-qlora model `dgrad_kernel=False` alone is not enough: its fused RMSNorm and rotary need `E4B_FUSED_RMSNORM=0` and `E4B_FUSED_ROPE=0` as well.
- Tested on a CPU, with stand-ins for the compiled kernels (`kernel/test_nf4_qlora_grad.py`, `kernel/test_device_routes.py`). Not run on a card; the routes `dense` and `grouped_mm` need one and are untested here.
