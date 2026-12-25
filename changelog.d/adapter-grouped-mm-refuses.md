### `NF4_QLORA_LORA_PATH=grouped_mm` refuses again where torch has no grouped kernel

The setting promises to refuse on a card `torch._grouped_mm` has no kernel for. It relied on torch raising there, which torch 2.8 does. From torch 2.9 on, torch runs one product per expert instead and says nothing, for example on an RTX 5090.
The path now asks first (`nf4_route.grouped_mm_refusal`) and names the reason. Cards with a kernel are unchanged: compute capability 9.x, and 10.x from torch 2.9 on. AMD cards are refused as well; none has run it. The default, `auto`, never takes this path.
