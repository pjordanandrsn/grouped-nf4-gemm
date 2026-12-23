### A CPU check found no error in the per-expert loop or the bucketed delta at a skewed call (#609)

`bench/bucket-admission/acc.py` compares both paths of `lora_delta_grouped` with float64, expert by expert, for single calls at lane BKA's sizes. No
expert's error was above 1 % (bf16) or 0.001 % (fp32) on either path; the largest were 0.25 % and 0.00004 %. The inputs are random and there is one call at a
time, so it does not explain BKA's whole-model gradient gap and changes no default. `bench/bucket-admission/RESULTS-acc.md` has the limits.
