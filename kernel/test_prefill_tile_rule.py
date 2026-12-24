"""The prefill M-tile height rule: ``cost`` (the default) minimises tiles x (D + BLOCK_M) over the actual group sizes;
``max`` (GNF4_PREFILL_TILE_RULE=max) keys on the largest group, so one hot expert no longer puts every group on 128-row tiles.
The rule is a speed choice: under either rule the launch computes the same product (checked on CUDA)."""
import pytest
import torch

import nf4_grouped as ng
from nf4_grouped import _prefill_block_m, _prefill_block_m_cost, _prefill_tile_rule

CUDA = torch.cuda.is_available()


def _brute(sizes, d):
    """The rule restated the slow way, for the comparison."""
    best = None
    for bm in (16, 32, 64, 128):
        c = sum(-(-int(r) // bm) for r in sizes) * (d + bm)
        if best is None or c < best[0] or (c == best[0] and bm > best[1]):
            best = (c, bm)
    return best[1]


@pytest.mark.parametrize("sizes", [[24] * 127 + [400], [1] * 64, [5, 500], [64] * 128, [256] * 128, [3, 17, 33, 65, 129, 1000],
                                   [24, 30, 18, 77, 26, 22, 41, 9] * 16])
@pytest.mark.parametrize("d", [16.0, 64.0, 96.0, 128.0, 512.0])
def test_cost_rule_is_the_argmin_it_claims(sizes, d):
    assert _prefill_block_m_cost(sizes, d) == _brute(sizes, d)


def test_one_hot_expert_no_longer_sets_every_tile():
    """Training-sized routing: ~24 rows per expert and one hot one. ``max`` takes 128 for all; ``cost`` does not."""
    sizes = [24] * 127 + [400]
    assert _prefill_block_m(max(sizes)) == 128
    assert _prefill_block_m_cost(sizes, 96.0) in (32, 64)


def test_large_groups_keep_the_tall_tile():
    """Prefill-sized groups: both rules land on 128."""
    sizes = [256] * 128
    assert _prefill_block_m(max(sizes)) == 128 and _prefill_block_m_cost(sizes, 96.0) == 128


def test_ties_go_to_the_taller_tile_and_d_moves_the_pick():
    assert _prefill_block_m_cost([16] * 8, 0.0) == 16              # at D 0 only padding counts, and 16-row tiles pad nothing
    assert _prefill_block_m_cost([128] * 8, 0.0) == 128            # tiles x bm = 1024 at every height: the tie goes tall
    assert _prefill_block_m_cost([100] * 10, 0.0) == 16            # cheap tiles: the least padding wins
    assert _prefill_block_m_cost([100] * 10, 1000.0) == 128        # dear tiles: the fewest tiles win


def test_rule_env(monkeypatch):
    monkeypatch.delenv("GNF4_PREFILL_TILE_RULE", raising=False)
    assert _prefill_tile_rule() == "cost"                         # the default since TC1 amendment 14's 5090 A/B
    monkeypatch.setenv("GNF4_PREFILL_TILE_RULE", "max")
    assert _prefill_tile_rule() == "max"
    monkeypatch.setenv("GNF4_PREFILL_TILE_RULE", "fastest")
    with pytest.raises(ValueError, match="expected max | cost"):
        _prefill_tile_rule()
    monkeypatch.setenv("GNF4_PREFILL_TILE_D", "512")
    assert _prefill_block_m_cost([20] * 100 + [200]) == _brute([20] * 100 + [200], 512.0)


def test_the_cap_moves_only_the_calls_that_take_a_taller_tile(monkeypatch):
    calls = [[24] * 127 + [400], [5, 500], [64] * 128, [256] * 128, [3, 17, 33, 65, 129, 1000], [20] * 64]
    monkeypatch.delenv("GNF4_PREFILL_TILE_MAX", raising=False)
    shipped = [_prefill_block_m_cost(list(s)) for s in calls]
    assert {64, 128} < set(shipped)
    for top in (16, 32, 64, 128):                                          # the memo keeps the answers of two caps apart
        monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", str(top))
        got = [_prefill_block_m_cost(s) for s in calls]
        assert max(got) <= top and all(g == s for g, s in zip(got, shipped) if s <= top)
    for bad in ("0", "48", "tall", ""):
        monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", bad)
        with pytest.raises(ValueError, match=r"expected auto \| 16 \| 32 \| 64 \| 128"):
            _prefill_block_m_cost([64] * 128)


READ = [((1536, 2048), 12_288), ((2048, 768), 16_384), ((1536, 2048), 32_768), ((2048, 768), 65_536)]        # shapes and rows the lanes ran
OTHER = [((2048, 1024), 32_768), ((2048, 1536), 32_768), ((1536, 2048), 12_287), ((2048, 768), 65_537), ((2048, 768), 1)]


def _card(monkeypatch, capability, sms):
    monkeypatch.setattr(ng, "_capability", lambda device: capability)
    monkeypatch.setattr(ng, "_sm_count", lambda device: sms)


@pytest.mark.parametrize("capability,sms,capped", [((12, 0), 170, True), ((12, 0), 84, False), ((12, 0), 188, False), ((10, 0), 170, False),
                                                   ((9, 0), 132, False), ((8, 9), 128, False), (None, 64, False), (None, 170, False)])
def test_auto_caps_only_the_card_the_shapes_and_the_sizes_that_were_read(monkeypatch, capability, sms, capped):
    _card(monkeypatch, capability, sms)
    assert [ng._prefill_tile_auto(*nk, rows, "cuda:0") for nk, rows in READ] == [64 if capped else 128] * len(READ)
    assert [ng._prefill_tile_auto(*nk, rows, "cuda:0") for nk, rows in OTHER] == [128] * len(OTHER)


class _Launch:
    """Stands in for the kernel and keeps the tile height of each launch."""

    def __init__(self):
        self.heights = []

    def __getitem__(self, grid):
        return lambda *args, BLOCK_M, **kw: self.heights.append(BLOCK_M)


@pytest.mark.parametrize("env,on_card,elsewhere", [(None, 64, 128), ("auto", 64, 128), ("128", 128, 128), ("64", 64, 64), ("32", 32, 32)])
def test_the_forward_launches_the_capped_height_and_128_turns_it_off(monkeypatch, env, on_card, elsewhere):
    monkeypatch.delenv("GNF4_PREFILL_TILE_MAX", raising=False)
    if env is not None:
        monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", env)
    monkeypatch.delenv("GNF4_PREFILL_TILE_RULE", raising=False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")                            # the call accepts CPU tensors; the kernel itself is the stand-in
    monkeypatch.setattr(ng, "HAS_TL_GATHER", True)
    monkeypatch.setattr(ng.triton, "cdiv", lambda a, b: -(-a // b), raising=False)
    monkeypatch.setattr(ng, "_gemm_nf4_grouped_launch", launch := _Launch())

    def heights(calls):
        launch.heights.clear()
        for (N, K), rows in calls:
            B, absmax = torch.zeros(4, N, K // 2, dtype=torch.uint8), torch.zeros(4, N, K // 64)
            x = torch.zeros(1, 1, dtype=torch.bfloat16).expand(rows, K)
            ng.gemm_4bit_grouped(x, B, absmax, [rows - 3 * (rows // 4)] + [rows // 4] * 3, [0, 1, 2, 3])
        return list(launch.heights)

    large = [c for c in OTHER if c[1] > 1]
    _card(monkeypatch, (12, 0), 170)
    assert heights(READ) == [on_card] * len(READ) and heights(large) == [elsewhere] * len(large)
    _card(monkeypatch, (10, 0), 148)
    assert heights(READ + large) == [elsewhere] * len(READ + large)


def test_a_reader_of_the_height_without_a_call_gets_no_cap(monkeypatch):
    """The memo keeps the capped and the open answer of one grouping apart."""
    monkeypatch.delenv("GNF4_PREFILL_TILE_MAX", raising=False)
    sizes = [256] * 128
    assert [_prefill_block_m_cost(sizes, auto=a) for a in (128, 64, 128)] == [128, 64, 128] and _prefill_block_m_cost(sizes) == 128


@pytest.mark.skipif(not CUDA, reason="the fused kernel needs CUDA")
def test_the_cap_computes_the_same_product(monkeypatch):
    from nf4_pack_ref import quantize_pack_nf4
    torch.manual_seed(1)
    E, N, K = 16, 256, 512
    p, a = quantize_pack_nf4(torch.randn(E * N, K) * 0.02)
    B, A = p.reshape(E, N, K // 2).cuda(), a.reshape(E, N, K // 64).float().cuda()
    sizes, out = [200, 1, 64, 65, 127, 128, 129, 300] * 2, {}
    x = torch.randn(sum(sizes), K, device="cuda", dtype=torch.bfloat16)
    for top in ("128", "64", "32"):
        monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", top)
        before = dict(ng.PREFILL_BM_STATS)
        out[top] = ng.gemm_4bit_grouped(x, B, A, sizes, list(range(E)))
        assert ng.PREFILL_BM_STATS[int(top)] == before[int(top)] + 1
        assert torch.equal(out[top], out["128"])


@pytest.mark.skipif(not CUDA, reason="the fused kernel needs CUDA")
@pytest.mark.parametrize("N,K", sorted(ng._CAP64_SHAPES))
def test_this_card_gets_its_own_default_and_the_same_bits(monkeypatch, N, K):
    """By the card's name, not by the numbers the rule uses: a desktop RTX 5090 is capped at 64 rows, any other card is not."""
    from nf4_pack_ref import quantize_pack_nf4
    name = torch.cuda.get_device_name(0)
    want = 64 if "RTX 5090" in name and "Laptop" not in name else 128
    torch.manual_seed(2)
    E, sizes, out = 4, [9_000, 129, 23_638, 1], {}                          # 32,768 rows
    p, a = quantize_pack_nf4(torch.randn(E * N, K) * 0.02)
    B, A = p.reshape(E, N, K // 2).cuda(), a.reshape(E, N, K // 64).float().cuda()
    x = torch.randn(sum(sizes), K, device="cuda", dtype=torch.bfloat16)
    monkeypatch.delenv("GNF4_PREFILL_TILE_RULE", raising=False)
    for top, height in ((None, want), ("128", 128)):
        monkeypatch.delenv("GNF4_PREFILL_TILE_MAX", raising=False) if top is None else monkeypatch.setenv("GNF4_PREFILL_TILE_MAX", top)
        before = dict(ng.PREFILL_BM_STATS)
        out[top] = ng.gemm_4bit_grouped(x, B, A, sizes, list(range(E)))
        assert ng.PREFILL_BM_STATS[height] == before[height] + 1, (name, height)
    assert torch.equal(out[None], out["128"])


@pytest.mark.skipif(not CUDA, reason="the fused kernel needs CUDA")
def test_both_rules_compute_the_same_product(monkeypatch):
    from nf4_pack_ref import quantize_pack_nf4
    torch.manual_seed(0)
    E, N, K = 16, 256, 512
    p, a = quantize_pack_nf4(torch.randn(E * N, K) * 0.02)
    B, A = p.reshape(E, N, K // 2).cuda(), a.reshape(E, N, K // 64).float().cuda()
    sizes = [24] * 15 + [150]
    eids = list(range(E))
    x = torch.randn(sum(sizes), K, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setenv("GNF4_PREFILL_TILE_RULE", "max")
    y_max = ng.gemm_4bit_grouped(x, B, A, sizes, eids)
    monkeypatch.setenv("GNF4_PREFILL_TILE_RULE", "cost")
    y_cost = ng.gemm_4bit_grouped(x, B, A, sizes, eids)
    assert _prefill_block_m(max(sizes)) != _prefill_block_m_cost(sizes)   # the two rules really launch different tiles here
    assert torch.equal(y_max, y_cost)
    before = dict(ng.PREFILL_BM_STATS)
    ng.gemm_4bit_grouped(x, B, A, sizes, eids)                            # rule still cost: the counter records its height
    after = ng.PREFILL_BM_STATS
    assert {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)} == {_prefill_block_m_cost(sizes): 1}
