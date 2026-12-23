### A CPU check of one skewed delta call against float64 (kit and draft plan; not run)

`bench/bucket-admission/acc.py` compares the per-expert loop and the bucketed path, each with a float64 reference, for a single call (#609). Lane BKA
measured how far they agree, not which is right. The plan says what each outcome licenses. No reading comes with this change.
