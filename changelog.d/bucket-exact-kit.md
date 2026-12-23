### A plan and kit for one question BKA left open (not run)

`bench/bucket-admission/exact_box.py` trains nothing: it takes the gradients of one model five ways on the same rows, once with the refused delta calls in
float64, and measures how far the per-expert loop and the buckets are from that (#609). The plan is a draft. No reading comes with this change.
