### A CPU reference for an unpadded, segmented grouped-LoRA delta (tests only; nothing shipped changes)

`kernel/lora_delta_segmented_ref.py` states what a segmented delta must compute, forward and backward: one expert's rows are one
segment, no row is padded, and an expert's gradient may be summed from tiles (#595, #598). It is not in the wheel and no path calls it.

On small-integer inputs, where every sum is exact, it equals the compact bucketed path and GPT-OSS's former per-row gather bit for bit
at ranks 2, 4 and 8, on Zipf-skewed, single-hot-expert, singleton and empty occupancies. On random floats both stay within the
rounding bound of their own sums against fp64. CPU only; no speed is claimed.
