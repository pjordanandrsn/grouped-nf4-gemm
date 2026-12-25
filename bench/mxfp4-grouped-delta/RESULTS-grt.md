# GPT-OSS's grouped adapter delta passes its tests on a card (#598)

One RTX 5090, 2026-12-23, lane GRT. The
[registration](https://github.com/pjordanandrsn/experts4bit-qlora/blob/d7922385bf86b9cb42beb026953474ae0168a502/bench/grt/GRT-PREREG.md) was pushed before the
box started. The commit was `49f696aee0e4f2fe6095650ed156aaaf8caef2f3`: this pull request merged with #613, whose own reading is in that pull request.

**Question C: PASSED.** `test_mxfp4_lora_grouped.py` and `test_mxfp4_qlora.py` ran 30 tests. None failed and none was skipped. The registration counts a
skipped card test as no answer, so the tests that need a card did run there:

| test | what it shows on the card |
|---|---|
| `test_the_compiled_fused_path_equals_the_loop` | the compiled fused path against the per-expert loop, with adapter B not zero, at 1 and 48 tokens |
| `test_fused_matches_loop` | the same comparison as main has it, where B starts at zero |
| `test_fused_repeated_calls_are_bitwise_identical` | a repeated call gives the same bits |

**Not measured: step time and peak.** The memory saving is still arithmetic. The tests use small layers, and no GPT-OSS checkpoint was loaded.

`mxfp4_qlora.py` and both test files are as measured. Main has since added bucket-aware admission (#610, off by default) to `nf4_qlora.py`, whose delta this path
calls. The card ran that file without it. #611, which has landed since too, touches no file the card ran. Two scripts
that called the removed per-row gather now carry their own copy of it: #611's CPU test and lane BKA's replay, whose reading stands at its own commit.

Receipts: [`receipts/grt-5090-1/`](receipts/grt-5090-1/). `tests-612.xml` names every test; the box's host name is removed from it. In `versions.txt`, numpy's line held a
build path and is shortened.
