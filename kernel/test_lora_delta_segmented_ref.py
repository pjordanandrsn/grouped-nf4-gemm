"""The segmented (unpadded) LoRA-delta reference against today's paths, at ranks 2, 4 and 8 and skewed occupancy (#595, #598).

Two bars. On small-integer inputs every sum is exact in fp32 whatever its order, so the paths must agree with ``torch.equal``: any
dropped, doubled or misplaced row shows. On random floats the paths add in different orders, so both are held to an fp64 oracle
within the rounding bound of their own sums.
"""
import pytest
import torch

import nf4_qlora
from lora_delta_segmented_ref import lora_delta_segmented_ref, scratch_bytes, segments
from nf4_qlora import lora_delta_grouped
from test_lora_delta_pad_buckets import _fresh, _run, _zipf_top8_sizes

NAMES = ("out", "d_a", "d_A", "d_B")
ZIPF = _zipf_top8_sizes(tokens=256, experts=128)                       # 2,048 rows of 128 experts, as a router skews them
OCCUPANCY = {
    "zipf": (ZIPF, list(range(128))),
    "zipf-256-experts": (_zipf_top8_sizes(tokens=128, experts=256, seed=1), list(range(256))[::-1]),
    "one-hot-expert": ([1500] + [1] * 40, list(range(41))),            # a very large segment beside singletons
    "singletons": ([1] * 64, list(range(64))),
    "empties": ([0, 7, 0, 0, 130, 1, 0], [6, 5, 4, 3, 2, 1, 0]),
    "one-group": ([97], [3]),
    "on-a-tile-edge": ([64, 128, 65, 63], [2, 0, 3, 1]),
}
REPEATED = ([40, 3, 0, 9, 3, 17, 1], [2, 5, 0, 2, 5, 3, 2])


@pytest.fixture(autouse=True)
def _compact_bucketed(monkeypatch):
    """Today's shipped path past its row gate: the compact bucketed node, forced here so small calls take it."""
    for v in ("PAD_BUCKETS_LADDER", "COMPACT_BUCKETS", "LEAN_DELTA", "PAD_WASTE_LIMIT"):
        monkeypatch.delenv("NF4_QLORA_" + v, raising=False)
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded")
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1")
    _fresh()


def _ints(sizes, eids, r, act, ad, K=24, N=20, seed=0):
    """Entries in {-1, 0, 1}, thinned so that ``h`` and ``gh`` are exact in bf16 too (|value| <= K, N <= 256)."""
    g = torch.Generator().manual_seed(seed)
    E, T = max(eids) + 1, sum(sizes)

    def t(*shape, dtype):
        return torch.randint(-1, 2, shape, generator=g).to(dtype)
    return t(T, K, dtype=act), t(E, r, K, dtype=ad), t(E, N, r, dtype=ad), t(T, N, dtype=ad)


def _bucketed(inputs, sizes, eids, scaling):
    before = nf4_qlora.COMPACT_BUCKETS_STATS["calls"]
    out = _run(lora_delta_grouped, inputs, sizes, eids, scaling)
    assert nf4_qlora.COMPACT_BUCKETS_STATS["calls"] == before + 1      # really the compact bucketed node
    return out


@pytest.mark.parametrize("r", [2, 4, 8])
@pytest.mark.parametrize("name", OCCUPANCY)
@pytest.mark.parametrize("act,ad", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.bfloat16, torch.bfloat16)])
def test_equals_the_compact_bucketed_path_exactly(r, name, act, ad):
    sizes, eids = OCCUPANCY[name]
    inputs = _ints(sizes, eids, r, act, ad)
    want = _bucketed(inputs, sizes, eids, 2.0)
    got = _run(lora_delta_segmented_ref, inputs, sizes, eids, 2.0)
    for n, x, y in zip(NAMES, got, want):
        assert x.dtype == y.dtype and torch.equal(x, y), (n, (x.float() - y.float()).abs().max())
    assert got[2].count_nonzero() and got[3].count_nonzero()           # not equal because both are zero


@pytest.mark.parametrize("r", [2, 4, 8])
@pytest.mark.parametrize("name", OCCUPANCY)
@pytest.mark.parametrize("tile_rows", [1, 32, 64])
def test_tile_partials_sum_to_the_segment(r, name, tile_rows):
    """The compiled shape: every expert's gradient from tiles of at most ``tile_rows`` rows, including the short last one."""
    sizes, eids = OCCUPANCY[name]
    inputs = _ints(sizes, eids, r, torch.float32, torch.float32, seed=1)
    want = _run(lora_delta_segmented_ref, inputs, sizes, eids, 1.0)

    def tiled(*a):
        return lora_delta_segmented_ref(*a, tile_rows=tile_rows)
    for n, x, y in zip(NAMES, _run(tiled, inputs, sizes, eids, 1.0), want):
        assert torch.equal(x, y), n


@pytest.mark.parametrize("r", [2, 4, 8])
def test_a_repeated_expert_accumulates(r):
    sizes, eids = REPEATED
    inputs = _ints(sizes, eids, r, torch.float32, torch.float32, seed=2)
    want = _bucketed(inputs, sizes, eids, 1.0)
    for n, x, y in zip(NAMES, _run(lora_delta_segmented_ref, inputs, sizes, eids, 1.0), want):
        assert torch.equal(x, y), n


@pytest.mark.parametrize("r", [2, 4, 8])
@pytest.mark.parametrize("name", ["zipf", "one-hot-expert"])
def test_bf16_adapters_round_where_the_bmms_round(r, name):
    """Random bf16 inputs: ``h``, ``gh`` and every result are fp32 sums rounded once. Keeping ``h`` or ``gh`` in fp32 changes about
    a third of the entries; another order of the same fp32 sum changes next to none."""
    sizes, eids = OCCUPANCY[name]
    g = torch.Generator().manual_seed(3)
    E, T = max(eids) + 1, sum(sizes)
    inputs = tuple(torch.randn(*s, generator=g).to(torch.bfloat16) for s in ((T, 48), (E, r, 48), (E, 40, r), (T, 40)))
    want = _bucketed(inputs, sizes, eids, 2.0)
    for n, x, y in zip(NAMES, _run(lora_delta_segmented_ref, inputs, sizes, eids, 2.0), want):
        assert (x != y).float().mean() < 0.01, n


def _oracle(inputs, sizes, eids, scaling):
    """fp64 per-row einsum with each row's own expert, and the same sums over absolute values: the scale of their rounding."""
    owner = torch.repeat_interleave(torch.tensor(eids), torch.tensor(sizes))

    def grads(a, A, B, g):
        h = torch.einsum("tk,trk->tr", a, A[owner])
        gs = scaling * g
        gh = torch.einsum("tn,tnr->tr", gs, B[owner])
        return (scaling * torch.einsum("tr,tnr->tn", h, B[owner]), torch.einsum("tr,trk->tk", gh, A[owner]),
                torch.zeros_like(A).index_add_(0, owner, gh[:, :, None] * a[:, None, :]),
                torch.zeros_like(B).index_add_(0, owner, gs[:, :, None] * h[:, None, :]))
    d = [t.double() for t in inputs]
    return grads(*d), grads(*(t.abs() for t in d))


@pytest.mark.parametrize("r", [2, 4, 8])
@pytest.mark.parametrize("name", ["zipf", "one-hot-expert", "empties"])
def test_random_floats_stay_within_rounding_of_fp64(r, name):
    sizes, eids = OCCUPANCY[name]
    g = torch.Generator().manual_seed(3)
    E, T, K, N = max(eids) + 1, sum(sizes), 48, 40
    inputs = (torch.randn(T, K, generator=g), torch.randn(E, r, K, generator=g), torch.randn(E, N, r, generator=g),
              torch.randn(T, N, generator=g))
    exact, scale = _oracle(inputs, sizes, eids, 2.0)
    bound = (K + N + r + max(sizes)) * 2.0 ** -24                       # one rounding per term of the longest chain of sums
    for path in (lora_delta_segmented_ref, lora_delta_grouped):
        for n, x, y, m in zip(NAMES, _run(path, inputs, sizes, eids, 2.0), exact, scale):
            assert ((x.double() - y).abs() <= bound * m).all(), (path.__name__, n)


@pytest.mark.parametrize("r", [2, 4, 8])
def test_equals_the_mxfp4_per_row_gather(r):
    """``ExpertsMxfp4LoRA._lora_rows``, which copies an expert's matrices once per row (#598)."""
    from types import SimpleNamespace

    from mxfp4_qlora import ExpertsMxfp4LoRA
    sizes, eids = OCCUPANCY["zipf"]
    inputs = _ints(sizes, eids, r, torch.float32, torch.float32, seed=4)
    owner = torch.repeat_interleave(torch.tensor(eids), torch.tensor(sizes))

    def per_row(a, A, B, _sizes, _eids, scaling):
        return ExpertsMxfp4LoRA._lora_rows(SimpleNamespace(scaling=scaling), a, owner, A, B)
    want = _run(per_row, inputs, sizes, eids, 2.0)
    for n, x, y in zip(NAMES, _run(lora_delta_segmented_ref, inputs, sizes, eids, 2.0), want):
        assert torch.equal(x, y), n


def test_segments_cover_every_row_once():
    sizes, eids = OCCUPANCY["empties"]
    assert segments(sizes, eids) == [(0, 7, 5), (7, 130, 2), (137, 1, 1)]
    assert segments(sizes, eids, 64) == [(0, 7, 5), (7, 64, 2), (71, 64, 2), (135, 2, 2), (137, 1, 1)]


def test_what_it_refuses():
    a, A, B = torch.ones(3, 4), torch.ones(2, 2, 4), torch.ones(2, 5, 2)
    assert lora_delta_segmented_ref(a[:0], A, B, [0, 0], [0, 1]) is None
    with pytest.raises(ValueError, match="cover every row"):
        lora_delta_segmented_ref(a, A, B, [1, 1], [0, 1])


def test_scratch_bytes_counts_the_layouts():
    """Four rows over two experts, three and one: the single block holds six rows, the buckets four (3 > 2 x 1)."""
    s = scratch_bytes([3, 0, 1], K=10, N=6, r=2, itemsize=4)
    assert s == {"single": 6 * 64, "bucketed": 4 * 64, "segmented": 4 * 64, "per_row": 4 * (64 + 128), "distinct": 2 * 128}
    z = scratch_bytes(ZIPF, K=2048, N=1536, r=8, itemsize=4)
    assert z["segmented"] <= z["bucketed"] <= 2 * z["segmented"] and z["distinct"] < z["per_row"]
