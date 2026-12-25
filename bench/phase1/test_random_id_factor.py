"""The factor by which random token ids understate the fused speedup, held to leg-e2e's receipts wherever this repository states it."""
import json
import pathlib

HERE = pathlib.Path(__file__).parent
LEG = HERE / "results" / "dequant_forward"


def _pairs():
    for off, where in ((0, "resident"), (1, "offload")):
        cells = [json.loads((LEG / "leg-e2e" / f"{card}-off{off}.json").read_text())["cells"] for card in ("E2A", "E2H")]
        for arm in ("fast_train", "fast_train_dgrad"):
            yield where, arm, [c["text"][arm]["speedup_vs_reference"] / c["random"][arm]["speedup_vs_reference"] for c in cells]


def test_the_page_holds_every_pair():
    page = (LEG / "RESULTS-e2e-training.md").read_text()
    for where, arm, (rtx4090, h100) in _pairs():
        assert f"| {where}, `{arm}` | {rtx4090:.2f} | {h100:.2f} |" in page


def test_the_range_is_the_receipts():
    every = [x for _, _, pair in _pairs() for x in pair]
    low, high = f"{min(every):.2f}", f"{max(every):.2f}"
    assert (len(every), low, high) == (8, "1.40", "1.80")
    for name, times in (("harness.py", 2), ("e2e_train_arms.py", 3)):
        text = (HERE / name).read_text()
        assert text.count(f"{low}-{high}x") == times and "1.6-1.7x" not in text
    assert f"{low}–{high}×" in (HERE / "README.md").read_text()


def test_both_sides_move():
    page = " ".join((LEG / "RESULTS-e2e-training.md").read_text().split())
    longer, shorter = [], []
    for path in sorted((LEG / "leg-e2e").glob("*.json")):
        cells = json.loads(path.read_text())["cells"]
        change = {arm: 100 * (cells["text"][arm]["s_per_step"] / cells["random"][arm]["s_per_step"] - 1) for arm in ("reference", "fast_train", "fast_train_dgrad")}
        longer.append(change.pop("reference"))
        shorter += [-x for x in change.values()]
    assert len(longer) == 4 and f"takes {min(longer):.0f}–{max(longer):.0f}% longer a step" in page
    assert f"The fused arms take {min(shorter):.0f}–{max(shorter):.0f}% less" in page
