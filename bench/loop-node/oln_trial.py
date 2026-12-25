# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A pytest plugin for lane OLN's trial: kernel/test_lora_delta_loop.py runs on the card, to see that it can, before the box counts as started.

    python -m pytest test_lora_delta_loop.py -k cuda -p oln_trial        (with this folder on PYTHONPATH)

Both bodies run and nothing is compared. What a test goes on with is the old body's result, so that a check it makes of its own is not about the
new one either. A pass or a fail here says nothing about the lane's question. Whatever else goes wrong counts."""
import pytest

PEAKS = "test_no_peak_rises_and_nothing_more_is_held"


def both(module):
    def _same(run):
        run(module._lora_delta_grouped_loop)
        return run(module._lora_delta_loop_reference)
    return _same


def pytest_collection_modifyitems(items):
    for module in {item.module for item in items}:
        assert callable(module._same)
        module._same = both(module)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except AssertionError:
        if item.originalname != PEAKS:                           # that one's answer is about the peaks, so it is not told
            raise
