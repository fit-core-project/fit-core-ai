"""Which food a written weight belongs to, and what is left of a total: rules of two patches that have to hold together.

Public `parse_diet_log` on synthetic logs, with every nutrition source stubbed. The other wordings are in
`test_diet_explicit_corrections`.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, *logged):
        """`logged`: what the model answers, as (name, amount, unit); nothing when it is down."""
        def get_llm(*_args, **_kwargs):
            if not logged:
                raise RuntimeError("stub: LLM unavailable")
            items = [LLMDietItem.model_validate({
                "food_name": name, "amount": amount, "unit": unit, "eaten": True,
                "protein_g": 10.0, "carbs_g": 20.0, "fat_g": 5.0}) for name, amount, unit in logged]
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: LLMDietLog(items=items))
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        return [(item["food_name"], item["amount"], item["unit"]) for item in json.loads(diet_parser.parse_diet_log(text))["items"]]

    return run


def _amounts(items):
    return [(name, amount if amount is None else pytest.approx(amount, abs=0.001), unit) for name, amount, unit in items]


G, ML = "g", "ml"


@pytest.mark.parametrize("text, name, amount, unit", [
    ("국내산 두부 150g 먹었어요", "두부", 150, G),
    ("두부랑 국내산 두부 200g 먹었어", "두부", 200, G),
    ("우유 마셨고 저지방 우유 200ml 마셨습니다", "우유", 200, ML),
    ("연어 먹었어. 훈제 연어는 180g이었어", "연어", 180, G),
    ("소고기 스테이크 200g 먹었어", "소고기", 200, G),
    ("소고기 집에서 230g 먹었어", "소고기", 230, G),
    ("소고기 먹었는데 소고기 무게는 230g이었어", "소고기", 230, G),
    ("연어 총 300g 먹었어요", "연어", 300, G),
])
def test_a_weight_under_a_longer_name_is_kept(parse, text, name, amount, unit):
    assert parse(text, (name, amount, unit)) == [(name, amount, unit)]


@pytest.mark.parametrize("text, name, amount", [
    ("김치, 김치찌개 300g 먹었어", "김치", 300),
    ("김치 조금이랑 김치찌개 300g 먹었어", "김치", 300),
    ("연어랑 연어초밥 200g 먹었어", "연어", 200),
    ("닭가슴살 먹었어 단백질 23g", "닭가슴살", 23),
])
def test_a_weight_of_another_food_or_a_nutrient_is_not_taken_over(parse, text, name, amount):
    assert parse(text, (name, amount, G)) == [(name, None, None)]


@pytest.mark.parametrize("logged", [(100, G), (1, "인분"), None], ids=["100g", "one-serving", "down"])
@pytest.mark.parametrize("text, eaten", [
    ("연어 180g을 먹었습니다", [("연어", 180, G)]),
    ("연어 180g 먹었거든요", [("연어", 180, G)]),
    ("연어 180g 먹었구요 두부도 120g 먹었네요", [("연어", 180, G), ("두부", 120, G)]),
    ("닭가슴살은 150g이었고 고구마는 120g이었어요", [("닭가슴살", 150, G), ("고구마", 120, G)]),
    ("연어 180g 먹었고 두부는 100g 먹었습니다", [("연어", 180, G), ("두부", 100, G)]),
])
def test_a_written_weight_wins_over_100g_and_one_serving(parse, text, eaten, logged):
    model = [(name, *logged) for name, _amount, _unit in eaten] if logged else []
    assert parse(text, *model) == _amounts(eaten)


@pytest.mark.parametrize("model", ["down", "total", "eaten"])
@pytest.mark.parametrize("text, total, eaten", [
    ("삼겹살 600g 중에 3분의 1 먹었어", ("삼겹살", 600, G), ("삼겹살", 200, G)),
    ("삼겹살 총 600g 중에서 1/3 먹었어요", ("삼겹살", 600, G), ("삼겹살", 200, G)),
    ("삼겹살 총 600g을 셋이서 나눠 먹었습니다", ("삼겹살", 600, G), ("삼겹살", 200, G)),
    ("삼겹살 총 600g 먹었는데 나는 1/3만 먹었어요", ("삼겹살", 600, G), ("삼겹살", 200, G)),
    ("친구랑 삼겹살 총 600g 먹었는데 나는 3분의 1 먹었어요", ("삼겹살", 600, G), ("삼겹살", 200, G)),
    ("파스타 총 400g이었는데 절반만 먹었어요", ("파스타", 400, G), ("파스타", 200, G)),
    ("연어 300g을 반만 먹었습니다", ("연어", 300, G), ("연어", 150, G)),
    ("우유 500ml 중에 절반 마셨어요", ("우유", 500, ML), ("우유", 250, ML)),
    ("우유 1L 중에 절반 마셨어요", ("우유", 1, "L"), ("우유", 0.5, "L")),
    ("우유 1L 중에서 1/4 마셨습니다", ("우유", 1, "L"), ("우유", 0.25, "L")),
    ("삼겹살 1kg 중에 1/4 먹었어", ("삼겹살", 1, "kg"), ("삼겹살", 0.25, "kg")),
    ("삼겹살 1kg 중에 300g 남겼어요", ("삼겹살", 1, "kg"), ("삼겹살", 700, G)),
    ("콜라 1L 둘이서 마셨는데 친구가 600ml 마셨어요", ("콜라", 1, "L"), ("콜라", 400, ML)),
])
def test_the_part_of_a_total(parse, model, text, total, eaten):
    assert parse(text, *{"down": [], "total": [total], "eaten": [eaten]}[model]) == _amounts([eaten])


@pytest.mark.parametrize("text, eaten", [
    ("10키로 중에 5키로 뛰고 닭가슴살 200g 먹었어", ("닭가슴살", 200, G)),
    ("운동 중에 우유 1L 마셨어", ("우유", 1, "L")),
])
def test_a_distance_or_a_time_is_no_total(parse, text, eaten):
    assert parse(text) == parse(text, eaten) == [eaten]


def test_a_half_that_is_a_flavour_is_no_part(parse):
    assert parse("피자 1판 후라이드 반 양념 반 먹었어", ("피자", 1, "판")) == [("피자", 1, "판")]
