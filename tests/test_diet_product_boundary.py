"""A topic particle can spell the dried-food prefix used by packaged products."""
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser as dp


@pytest.mark.parametrize("phrase, expected", [
    ("아침에 먹은 건 망고 150g", "망고"),
    ("제가 고른 건 망고 한 개", "망고"),
    ("주문한 건 망고 하나", "망고"),
    ("먹은건 망고 두 개", "망고"),
    ("아침에 건 망고 40g", "건 망고"),
    ("먹은 건 건 망고 한 봉지", "건 망고"),
    ("식사: 건망고 1봉지", "건망고"),
])
def test_topic_particle_is_not_restored_as_product_prefix(monkeypatch, phrase, expected):
    def lookup(name, **kwargs):
        return SimpleNamespace(unit_g=40) if name.replace(" ", "") == "건망고" else None

    monkeypatch.setattr(dp, "find_processed_product", lookup)
    parsed = dp.ParsedDietLog(items=[dp.DietParseItem(food_name="망고")])
    assert dp._restore_brand_prefix(parsed, phrase).items[0].food_name == expected
