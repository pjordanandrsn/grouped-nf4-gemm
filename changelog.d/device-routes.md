### Prototype, off by default: fused NF4 training without reading the group sizes back to the host

`kernel/nf4_device_routes.py` runs the fused training call with the per-expert counts kept on the device (#596): the tile table, the launch
grids and the LoRA delta's buffers take a fixed size from the routed rows and the number of experts. It is not in the wheel, no shipped
code calls it, and it refuses without `GNF4_DEVICE_ROUTES=1`. The one shipped change is that `dgrad_4bit_grouped` accepts a prebuilt tile
table (`tiles=`); without it every call is unchanged.

One RTX 5090 reading on eight layers with no model (`bench/device-routes/RESULTS-grt.md`). Against route-plan reuse, a step takes 0.92 of the time
at 4,096 tokens, with a peak at most 9.4 MiB higher. At 512 tokens it takes 1.10 of the time with bf16 adapters and 1.00 with fp32. The host read it
removes is worth 0.1 to 0.2 % of a step at 4,096 tokens; what brings the rest was not separated. It stays a prototype: experts4bit-qlora does not use
it, and nothing is claimed about a real step.
