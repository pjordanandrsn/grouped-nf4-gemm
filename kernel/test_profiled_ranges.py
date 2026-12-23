import pytest
from nf4_qlora import ExpertRowOrder


def test_small_plans_minimize_rows_and_cover_all():
    layout = ExpertRowOrder.from_counts([3, 0, 9, 2, 5, 0, 0], [3, 0, 1, 2, 3, 0, 0])
    assert layout.order == (4, 0, 3, 2, 1, 5, 6)
    for limit in (1, 2, 4, 8):
        supersets = [mask for mask in range(128) if (mask & ~(mask << 1)).bit_count() <= limit]
        for mask in range(128):
            ids = [e for e in range(7) if mask & (1 << e)]
            want = sum(1 << i for i in layout.slots(ids))
            plan = layout.plan(ids, limit)
            have = sum((1 << stop) - (1 << start) for start, stop in plan)
            assert len(plan) <= limit and have & want == want
            assert have.bit_count() == min(m.bit_count() for m in supersets if m & want == want)


def test_bad_slot_order_and_ids():
    with pytest.raises(ValueError):
        ExpertRowOrder([1, 1])
    with pytest.raises(ValueError):
        ExpertRowOrder([0, 1]).plan([-1], 1)
    with pytest.raises(ValueError):
        ExpertRowOrder([0, 1]).plan([1], 0)


def test_layout_is_fixed_and_supports_one_pass_id_lists():
    order = ExpertRowOrder([1, 2, 0])
    assert order.slots(iter([1, 0, 2])) == [0, 2, 1]
    with pytest.raises(AttributeError):
        order.inverse = (0, 1, 2)
