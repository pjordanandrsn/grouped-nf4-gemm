### Correction: random token ids understated the fused speedup by 1.40× to 1.80×, not by 1.6–1.7× everywhere

`bench/phase1/results/dequant_forward/RESULTS-e2e-training.md` gave one factor for every matched pair, and `e2e_train_arms.py` and `harness.py` printed it. The page's own table holds 1.40× to 1.80× over eight pairs (OLMoE, seq 512).
A test now holds the range to the receipts. The page also says that routing was read in one warm-up step, not over the timed steps, and writes GiB where it had GB. No receipt and no speedup changes. Logs of old runs keep the old sentence.
