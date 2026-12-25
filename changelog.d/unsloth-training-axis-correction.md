### Correction: the exploratory training comparison with Unsloth's kernel is not a win

`kernel/RESULTS-unsloth-head-to-head.md` credited the move from 0.30× to 1.11× to one default alone. Two things had changed: that default, and adapter work the Unsloth arm had not been doing.
The page now says so, and that only 7 of the 16 cells pass the run's own repeat check; over those the ratio is 0.95×. No measured value changes, and the forward verdict stands.
