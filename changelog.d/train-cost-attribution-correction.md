### Correction: the cold-path training cost page mixed two runs

`bench/cold-engine/RESULTS-train-cost-attribution.md` quoted +101 %, zero reads and a 100 % hit rate from a first run in which no adapter was trainable. The valid run reads +82 % of a step at 5 % cold mass and +226 % at 20 %,
with 7 and 8 disk reads. Its 0.1 % disk share is a model and a lower bound. That staging makes up the rest is likely, not measured. No receipt changes.
