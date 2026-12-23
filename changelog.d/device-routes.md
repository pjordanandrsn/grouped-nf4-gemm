### Prototype, off by default: fused NF4 training without reading the group sizes back to the host

`kernel/nf4_device_routes.py` runs the fused training call with the per-expert counts kept on the device (#596): the tile table, the launch
grids and the LoRA delta's buffers take a fixed size from the routed rows and the number of experts. It is not in the wheel, no shipped
code calls it, and it refuses without `GNF4_DEVICE_ROUTES=1`. The one shipped change is that `dgrad_4bit_grouped` accepts a prebuilt tile
table (`tiles=`); without it every call is unchanged.

CPU and interpreter tests only: no GPU has run it, so there is no measured step time or peak. experts4bit-qlora does not use it.
