"""Lane BEX's receipts: today's reducer still makes its verdict from its records, and RESULTS-exact.md's routing numbers are what they hold."""
import gzip
import json
import math
import pathlib
import statistics

import pytest

import exact_box as X

HERE = pathlib.Path(__file__).parent / "receipts/bex-5090-1"


def _steps(adapters):
    """One dict per row of the records: arm to presentation."""
    pres = json.loads(gzip.decompress((HERE / f"exact-{adapters}.json.gz").read_bytes()))["presentations"]
    return [{p["arm"]: p for p in pres[k:k + len(X.ARMS)]} for k in range(0, len(pres), len(X.ARMS))]


def _leaves(v, at=()):
    """Every value of a nested file by its place."""
    if isinstance(v, (dict, list)):
        return {k: x for key, item in (v.items() if isinstance(v, dict) else enumerate(v)) for k, x in _leaves(item, (*at, key)).items()}
    return {at: v}


def test_the_verdict_is_what_the_records_say(tmp_path):
    for ad in ("bf16", "fp32"):
        (tmp_path / f"exact-{ad}.json").write_bytes(gzip.decompress((HERE / f"exact-{ad}.json.gz").read_bytes()))
    assert X.main(["reduce", "--out", str(tmp_path)]) == 0
    v, again = (json.loads((d / "verdict.json").read_text()) for d in (HERE, tmp_path))
    old, new = _leaves(v), _leaves(again)
    assert old.keys() == new.keys()
    for at, x in old.items():                                               # from Python 3.12 on, sum() of floats rounds otherwise in the last digit
        assert math.isclose(new[at], x, rel_tol=1e-12) if isinstance(x, float) else new[at] == x, at
    assert v["N"] == "FALSIFIED" and [v["read"][ad]["held"] for ad in ("bf16", "fp32")] == [True, False]


@pytest.mark.parametrize("adapters,next_layer,rows_with_any,short,packed", [
    ("bf16", {"loop": 981, "buckets": 946, "jitter": 1074}, {"loop": 16, "buckets": 16, "jitter": 16}, (0.96, 1.00, 1.04), (0.99, 1.00, 1.03)),
    ("fp32", {"loop": 27, "buckets": 66, "jitter": 32}, {"loop": 10, "buckets": 15, "jitter": 11}, (1.53, 2.06, 3.30), (0.94, 1.02, 1.11))])
def test_where_the_routing_parts(adapters, next_layer, rows_with_any, short, packed):
    moved, share = {arm: [] for arm in next_layer}, {"short": [], "packed": []}
    for p in _steps(adapters):
        first = min(layer for layer, _, _ in p["loop"]["refused"])
        for arm in X.ARMS[1:]:                                              # the same code ran on the same numbers up to here
            assert not any(p[arm]["routed_unlike_exact"][:first + 1])
        for arm in moved:
            moved[arm].append(p[arm]["routed_unlike_exact"][first + 1])
        share[p["exact"]["shape"]].append(sum(p["buckets"]["routed_unlike_exact"]) / sum(p["loop"]["routed_unlike_exact"]))
    assert {arm: sum(n) for arm, n in moved.items()} == next_layer
    assert {arm: sum(x > 0 for x in n) for arm, n in moved.items()} == rows_with_any
    for shape, want in (("short", short), ("packed", packed)):
        s = share[shape]
        assert [round(x, 2) for x in (min(s), statistics.median(s), max(s))] == list(want)


def test_the_fp32_excess_is_in_every_part_of_the_model():
    parts = {"to_first": [], "between": [], "after_last": []}
    for p in _steps("fp32"):
        layers = [layer for layer, _, _ in p["loop"]["refused"]]
        first, last = min(layers) + 1, max(layers) + 1
        for name, lo, hi in (("to_first", 0, first), ("between", first, last), ("after_last", last, X.LAYERS)):
            far = {arm: X.distance(p[arm]["to_exact"][lo:hi], p["exact"]["norm2"][lo:hi]) for arm in ("loop", "loop2", "buckets")}
            parts[name].append(2 * far["buckets"] / (far["loop"] + far["loop2"]))
    assert {name: round(statistics.median(r), 2) for name, r in parts.items()} == {"to_first": 1.26, "between": 1.31, "after_last": 1.38}
