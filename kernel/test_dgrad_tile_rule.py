# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``GNF4_DGRAD_TILE_RULE``: the input-gradient kernel's M-tile height, from the group sizes (``cost``) or always 32 (``fixed``, the default)."""
import pytest
import torch

import nf4_grouped as ng

CUDA = torch.cuda.is_available()
SKEWED = [[24] * 127 + [400], [1] * 64, [5, 500], [64] * 128, [33] * 40, [256] * 128, [3, 17, 33, 65, 129, 1000], [32] * 10]


def test_off_by_default_and_a_wrong_word_is_refused(monkeypatch):
    monkeypatch.delenv("GNF4_DGRAD_TILE_RULE", raising=False)
    assert all(ng._dgrad_config(s) is ng._DGRAD_DEFAULT for s in SKEWED) and ng._DGRAD_DEFAULT == (32, 64, 64, 2)
    monkeypatch.setenv("GNF4_DGRAD_TILE_RULE", "tall")
    with pytest.raises(ValueError, match="expected fixed | cost"):
        ng._dgrad_config([1])


@pytest.mark.parametrize("prebind", [True, False])
def test_the_rule_takes_the_cheaper_height(prebind, monkeypatch):
    monkeypatch.setenv("GNF4_DGRAD_TILE_RULE", "cost")
    monkeypatch.setattr(ng, "_PREBIND", prebind)
    c = ng._DGRAD_TILE_COST
    for sizes in SKEWED * 2:                                        # twice: the second pass may answer from the memo
        t32, t64 = (sum((n + h - 1) // h for n in sizes) for h in (32, 64))
        assert ng._dgrad_config(sizes) == ((64 if t64 * c[64] < t32 * c[32] else 32), 64, 64, 2), sizes
    assert ng._dgrad_config([24] * 128)[0] == 32                    # one tile an expert at both heights
    assert ng._dgrad_config([256] * 128)[0] == 64                   # half the tiles
    assert ng._prefill_block_m_cost([256] * 128) == 128             # the forward's rule shares the memo and is not disturbed by it


@pytest.mark.skipif(not CUDA, reason="the kernel needs a card")
def test_the_rule_changes_the_height_and_no_bit(monkeypatch):
    from nf4_pack_ref import make_stack
    E, N, K = 6, 256, 512
    B, absmax = make_stack(E, N, K, device="cuda")[:2]
    sizes = [700, 1, 64, 33, 129, 300]
    g = torch.randn(sum(sizes), N, dtype=torch.bfloat16, device="cuda")
    out, took = {}, {}
    for rule in ("fixed", "cost"):
        monkeypatch.setenv("GNF4_DGRAD_TILE_RULE", rule)
        before = dict(ng.DGRAD_BM_STATS)
        out[rule] = ng.dgrad_4bit_grouped(g, B, absmax, sizes, list(range(E)))
        took[rule] = {h: n - before.get(h, 0) for h, n in ng.DGRAD_BM_STATS.items() if n != before.get(h, 0)}
    assert took == {"fixed": {32: 1}, "cost": {64: 1}}
    assert torch.equal(out["fixed"], out["cost"])
