"""A count is never multiplied into a weight, a weight never into a count, and no total is impossible.

Units are written the way logs write them. The LLM is told to keep the user's unit as it is, so every
spelling below reaches `resolve_portion_grams` unchanged.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from engines.food.food_engine import FoodSearchEngine
from engines.food.food_units import (
    FOOD_UNIT_GRAMS,
    category_portion_grams,
    portion_confidence,
    preferred_basis_unit,
    resolve_portion_grams,
    unit_to_grams,
)
from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import DietParseItem, LLMDietItem, LLMDietLog, ParsedDietLog

NOT_A_PORTION = [float("nan"), float("inf"), float("-inf"), -2, "-2", "두 개", 10 ** 400]


# ---------- weight / volume spellings ----------

@pytest.mark.parametrize("unit, known_unit", [
    ("미리", "ml"), ("밀리", "ml"), ("씨씨", "ml"), ("㎖", "ml"), ("mℓ", "ml"), ("㏄", "ml"), ("milliliters", "ml"),
    ("그람", "g"),
    ("키로", "kg"), ("키로그램", "kg"), ("㎏", "kg"), ("kilograms", "kg"),
    ("ℓ", "l"), ("liter", "l"), ("Litres", "l"),
])
def test_a_respelled_weight_or_volume_is_not_a_count(unit, known_unit):
    for food in ("우유", "삼겹살", "이름없는음식"):
        assert resolve_portion_grams(food, 1.5, unit) == resolve_portion_grams(food, 1.5, known_unit)
        assert portion_confidence(food, 1.5, unit) == "explicit"
        assert unit_to_grams(food, unit) is None
    assert preferred_basis_unit(unit) == preferred_basis_unit(known_unit)


@pytest.mark.parametrize("unit", ["mg", "MG", "밀리그램", "㎎"])
def test_milligrams_are_a_thousandth_of_a_gram(unit):
    assert resolve_portion_grams("오메가3", 1000, unit) == pytest.approx(1.0)
    assert portion_confidence("오메가3", 1000, unit) == "explicit"
    assert preferred_basis_unit(unit) == "g"


@pytest.mark.parametrize("unit", ["센치미터", "㎝"])
def test_a_respelled_length_is_not_a_count(unit):
    assert resolve_portion_grams("샌드위치", 30, unit) == resolve_portion_grams("샌드위치", 30, "cm") == 400.0


def test_a_spoonful_is_not_a_generic_piece():
    # the parser cuts the size word off "큰술" / "작은술", so the unit that arrives here is "술"
    item = diet_parser._normalize_llm_units(
        ParsedDietLog(items=[DietParseItem(food_name="고추장", amount=2, unit="큰술")])).items[0]
    assert diet_parser._portion_grams("고추장", item.amount, item.unit) <= 2 * 12.0
    assert resolve_portion_grams("고추장", 2, "술") == resolve_portion_grams("고추장", 2, "숟가락") == 20.0


@pytest.mark.parametrize("food", sorted(FOOD_UNIT_GRAMS))
def test_a_written_weight_ignores_the_piece_weight(food):
    assert resolve_portion_grams(food, 250, "g") == 250.0
    assert resolve_portion_grams(food, 1.5, "kg") == 1500.0


# ---------- a number without a unit ----------

@pytest.mark.parametrize("food, amount", [
    ("우유", 200), ("두유", 190), ("아메리카노", 355), ("닭가슴살", 200), ("고구마", 150), ("양념치킨", 300),
])
def test_a_bare_number_too_large_for_pieces_is_a_weight(food, amount):
    assert resolve_portion_grams(food, amount, None) == amount
    assert resolve_portion_grams(food, amount, " ") == amount
    # a written piece unit is taken at its word
    assert resolve_portion_grams(food, amount, "개") == amount * unit_to_grams(food, "개")


@pytest.mark.parametrize("food, amount, grams", [
    ("계란", 2, 100.0), ("계란", 30, 1500.0), ("만두", 30, 900.0), ("아몬드", 30, 36.0), ("방울토마토", 25, 375.0),
    ("사과", 20, 4000.0),        # up to 20 a bare number is always a count
    ("된장찌개", 1, 400.0), ("이름없는음식", 2, 200.0), ("이름없는음식", 150, 150.0), ("콜라", 500, 500.0),
])
def test_plausible_bare_numbers_keep_their_estimates(food, amount, grams):
    assert resolve_portion_grams(food, amount, None) == pytest.approx(grams)


@pytest.mark.parametrize("food", ["마늘", "깐마늘", "샤인머스캣"])
def test_a_bare_count_uses_the_piece_weight_that_made_the_food_countable(food):
    # these foods have a weight for 알 only
    assert resolve_portion_grams(food, 3, None) == resolve_portion_grams(food, 3, "알")


# ---------- totals that cannot be a portion ----------

@pytest.mark.parametrize("unit", ["개", "g", "kg", "mg", "근", "L", "cm", "냄비", "컵", "인분", "뭉치", None])
@pytest.mark.parametrize("amount", NOT_A_PORTION, ids=lambda amount: str(amount)[:8])
def test_an_impossible_amount_has_no_grams(amount, unit):
    assert resolve_portion_grams("계란", amount, unit) is None


@pytest.mark.parametrize("name, category, unit", [
    ("차조밥", "밥류", "공기"), ("굴전", "전·적 및 부침류", "접시"), ("호박전", "전·적 및 부침류", "개"),
])
@pytest.mark.parametrize("amount", NOT_A_PORTION, ids=lambda amount: str(amount)[:8])
def test_an_impossible_amount_has_no_category_grams(name, category, unit, amount):
    meta = {"name": name, "major_category": category, "data_type": "음식", "kcal": 100.0, "protein_g": 3.0}
    assert category_portion_grams(meta, name, amount, unit, None) is None


@pytest.mark.parametrize("unit", ["개", "g", "cm", "냄비", None])
def test_nothing_eaten_is_a_valid_zero(unit):
    assert resolve_portion_grams("된장찌개" if unit == "냄비" else "계란", 0, unit) == 0.0


# ---------- through the engine and the parser ----------

class _Store:
    def __init__(self, doc):
        self.doc = doc

    def similarity_search_with_score(self, query, k):
        return [(self.doc, 0.0)]


def _search(name, amount, unit):
    meta = {"name": name, "rep_name": name, "major_category": "기타", "data_type": "음식", "kcal": 60.0,
            "protein_g": 3.0, "carb_g": 5.0, "fat_g": 3.0, "basis_value": 100.0, "basis_unit": "g", "food_id": name}
    engine = object.__new__(FoodSearchEngine)
    engine.available = True
    engine._vector_store = _Store(SimpleNamespace(metadata=meta, page_content=name))
    engine._canonical_index = None
    engine._lock = threading.Lock()
    return engine.search(name, amount, unit)


@pytest.mark.parametrize("amount, unit", [(200, "미리"), (200, "㎖"), (0.2, "ℓ"), (200, None)])
def test_the_engine_scales_a_glass_of_milk_once(amount, unit):
    hit = _search("우유", amount, unit)
    assert (hit["resolved_grams"], hit["kcal"]) == (200.0, 120.0)


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), -2.0])
def test_the_engine_never_returns_an_impossible_nutrition(amount):
    hit = _search("우유", amount, "개")
    json.dumps(hit, allow_nan=False)
    assert all(hit[key] >= 0 for key in ("kcal", "protein_g", "carbs_g", "fat_g", "resolved_grams"))


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


def test_the_fallback_reads_a_bare_200_as_grams(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    item, = json.loads(diet_parser.parse_diet_log("닭가슴살 200 먹었어"))["items"]
    assert item["protein_g"] == pytest.approx(62.0)  # table: 31 g / 100 g x 200 g


def test_a_volume_the_llm_read_from_a_bare_number_is_not_multiplied(monkeypatch, no_food_search):
    class _LLM:
        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, *_args, **_kwargs):
            return LLMDietLog(items=[LLMDietItem.model_validate({
                "food_name": "우유", "eaten": True, "amount": 200, "unit": "ml",
                "protein_g": 6.4, "carbs_g": 9.4, "fat_g": 6.8})])

    monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _LLM())
    item, = json.loads(diet_parser.parse_diet_log("우유 200 마셨어"))["items"]
    assert (item["protein_g"], item["carbs_g"], item["fat_g"]) == pytest.approx((6.4, 9.4, 6.8), abs=0.15)


def test_a_supplement_in_milligrams_is_not_a_hundred_kilograms():
    assert diet_parser._macros_from_table("오메가3", 1000, "mg")["kcal"] == pytest.approx(9.0)
