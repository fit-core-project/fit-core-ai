"""A count is never multiplied into a weight, a weight never into a count, and no total is impossible.

The LLM is told to keep the user's unit as it is. diet_parser reads the same unit in the text with the words of
`logged_unit_words`; a unit it does not know is dropped after a space ("1000 mg" -> 1000) and the LLM's macros are
rescaled to the bare number. What only a change in diet_parser can fix is an expected failure at the end.
"""
from __future__ import annotations

import json
import re
import threading
from types import SimpleNamespace

import pytest

from engines.food import food_units
from engines.food.food_engine import FoodSearchEngine
from engines.food.food_units import (
    FOOD_UNIT_GRAMS,
    category_portion_grams,
    logged_unit_words,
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
    ("키로", "kg"), ("키로그램", "kg"), ("키로그람", "kg"), ("킬로그람", "kg"), ("㎏", "kg"), ("kilograms", "kg"),
    ("ℓ", "l"), ("liter", "l"), ("Litres", "l"),
])
def test_a_respelled_weight_or_volume_is_not_a_count(unit, known_unit):
    for food in ("우유", "삼겹살", "이름없는음식"):
        assert resolve_portion_grams(food, 1.5, unit) == resolve_portion_grams(food, 1.5, known_unit)
        assert portion_confidence(food, 1.5, unit) == "explicit"
        assert unit_to_grams(food, unit) is None
    assert preferred_basis_unit(unit) == preferred_basis_unit(known_unit)


@pytest.mark.parametrize("unit", ["mg", "MG", "밀리그램", "밀리그람", "미리그램", "미리그람", "㎎"])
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


def _macros(item):
    return item["protein_g"], item["carbs_g"], item["fat_g"]


def _portions(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


@pytest.fixture
def items_after_parsing(monkeypatch, no_food_search):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *llm_items):
        """The logged items when the LLM answers with `llm_items`: (name, amount, unit, macros)."""
        answer = LLMDietLog(items=[LLMDietItem.model_validate({
            "food_name": name, "eaten": True, "amount": amount, "unit": unit,
            **dict(zip(("protein_g", "carbs_g", "fat_g"), macros))}) for name, amount, unit, macros in llm_items])
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


@pytest.fixture
def macros_after_parsing(items_after_parsing):
    def run(text, name, amount, unit, macros):
        """The macros of the logged item when the LLM answers `amount` `unit` of `name` with `macros`."""
        item, = items_after_parsing(text, (name, amount, unit, macros))
        return _macros(item)

    return run


@pytest.fixture
def items_without_llm(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


@pytest.mark.parametrize("text, unit", [
    ("우유 200 마셨어", "ml"), ("우유 200미리 마셨어", "미리"), ("우유 200 미리 마셨어", "미리"),
])
def test_a_glass_of_milk_keeps_the_macros_the_llm_gave_it(macros_after_parsing, text, unit):
    milk = (6.4, 9.4, 6.8)
    assert macros_after_parsing(text, "우유", 200, unit, milk) == pytest.approx(milk, abs=0.15)


@pytest.mark.parametrize("text, name, amount, unit, macros", [
    ("올리브유 1 큰술 먹었어", "올리브유", 1, "큰술", (0.0, 0.0, 13.5)),
    ("BCAA 5000 mg 먹었어", "BCAA", 5000, "mg", (5.0, 0.0, 0.0)),
    ("돼지고기 1 키로 먹었어", "돼지고기", 1, "키로", (180.0, 0.0, 200.0)),
])
def test_a_unit_after_a_space_keeps_the_macros_the_llm_gave_it(macros_after_parsing, text, name, amount, unit, macros):
    assert macros_after_parsing(text, name, amount, unit, macros) == pytest.approx(macros, abs=0.15)


def test_a_supplement_in_milligrams_is_not_a_hundred_kilograms():
    assert diet_parser._macros_from_table("오메가3", 1000, "mg")["kcal"] == pytest.approx(9.0)


# ---------- the unit words shared with the parser ----------

WRITTEN = [  # number, unit, grams
    ("1", "큰술", 12), ("1", "큰 술", 12), ("2", "티스푼", 8), ("1", "스푼", 10), ("2", "숟가락", 20), ("2", "숟갈", 20),
    ("8000", "mg", 8), ("8000", "MG", 8), ("8000", "㎎", 8), ("8000", "밀리그램", 8), ("150", "그람", 150),
    ("1", "키로", 1000), ("1", "키로그램", 1000), ("1", "KG", 1000), ("0.2", "㎏", 200),
    ("15", "ml", 15), ("15", "mL", 15), ("15", "㎖", 15), ("15", "cc", 15), ("15", "㏄", 15), ("15", "밀리", 15),
    ("15", "밀리리터", 15), ("15", "미리", 15), ("0.5", "L", 500), ("0.5", "l", 500), ("0.2", "ℓ", 200),
    ("30", "cm", 200), ("30", "㎝", 200),
]
SPACED_OR_NOT = pytest.mark.parametrize("space", ["", " "], ids=["attached", "spaced"])


@SPACED_OR_NOT
@pytest.mark.parametrize("number, unit, grams", [*WRITTEN, ("2", "작은술", 8)])
def test_the_fallback_reads_a_written_unit(items_without_llm, number, unit, grams, space):
    items = items_without_llm(f"닭가슴살 {number}{space}{unit} 먹었어")
    assert _portions(items) == [("닭가슴살", float(number), unit)]  # and no second food called "큰술"
    assert items[0]["protein_g"] == pytest.approx(31.0 * grams / 100, abs=0.051)


def test_the_fallback_reads_a_teaspoon_written_as_two_words(items_without_llm):
    item, = items_without_llm("닭가슴살 2 작은 술 먹었어")
    assert (item["amount"], item["unit"], item["protein_g"]) == (2, "작은 술", 2.5)


@SPACED_OR_NOT
@pytest.mark.parametrize("number, unit, grams", [*WRITTEN, ("1", "kg", 1000), ("1", "킬로", 1000)])
def test_a_written_unit_keeps_the_macros_the_llm_gave_it(items_after_parsing, number, unit, grams, space):
    macros = tuple(round(per_gram * grams, 1) for per_gram in (0.1, 0.1, 0.05))
    items = items_after_parsing(f"돼지고기 {number}{space}{unit} 먹었어", ("돼지고기", float(number), unit, macros))
    logged = {"큰 술": "큰술", "작은 술": "작은술"}.get(unit, unit)  # the LLM's spoons have one spelling
    assert _portions(items) == [("돼지고기", float(number), logged)]
    assert _macros(items[0]) == pytest.approx(macros, abs=0.051)


@pytest.mark.parametrize("text, name, amount, unit, macros", [
    ("올리브유 1 큰술 먹었어", "올리브유", 15, "ml", (0.0, 0.0, 13.5)),
    ("BCAA 5000 mg 먹었어", "BCAA", 5, "g", (5.0, 0.0, 0.0)),
    ("돼지고기 1 키로 먹었어", "돼지고기", 1000, "g", (180.0, 0.0, 200.0)),
    ("우유 200 ㎖ 마셨어", "우유", 200, "ml", (6.4, 9.4, 6.8)),
])
def test_the_same_quantity_in_another_unit_keeps_its_macros(macros_after_parsing, text, name, amount, unit, macros):
    assert macros_after_parsing(text, name, amount, unit, macros) == pytest.approx(macros, abs=0.15)


@pytest.mark.parametrize("quantity", ["1 작은술", "1작은술", "한 작은술"])
def test_a_teaspoon_of_a_known_food_is_four_grams(macros_after_parsing, quantity):
    # table: 16.9 / 66.3 / 6.9 g per 100 g
    assert macros_after_parsing(f"오트밀 {quantity} 먹었어", "오트밀", 1, "작은술", (9.0, 9.0, 9.0)) == pytest.approx(
        (0.7, 2.7, 0.3))


@pytest.mark.parametrize("quantity, amount, unit", [
    ("두 큰술", 2, "큰술"), ("반 스푼", 0.5, "스푼"), ("1/2큰술", 0.5, "큰술"), ("1/2 L", 0.5, "L"), ("1 큰술 반", 1.5, "큰술"),
    ("1큰술 반", 1.5, "큰술"), ("한 스푼 반", 1.5, "스푼"), ("1키로 반", 1.5, "키로"),
])
def test_number_words_and_fractions_reach_the_new_units(items_without_llm, quantity, amount, unit):
    assert _portions(items_without_llm(f"닭가슴살 {quantity} 먹었어")) == [("닭가슴살", amount, unit)]


@pytest.mark.parametrize("quantity", ["한 큰술 반", "1큰술 반", "1 큰술 반"])
def test_one_and_a_half_spoons_keep_the_macros_the_llm_gave_them(macros_after_parsing, quantity):
    fat = (0.0, 0.0, 20.3)
    assert macros_after_parsing(f"올리브유 {quantity} 먹었어", "올리브유", 1.5, "큰술", fat) == pytest.approx(fat, abs=0.15)


@pytest.mark.parametrize("rest, people", [
    ("둘이서 나눠 먹었어", 2), ("혼자 다 먹었어", 1), ("구워 먹었어", 1), ("사서 구워 먹었어", 1), ("정도 먹었어", 1),
])
def test_a_kilogram_of_meat_is_read_before_words_about_eating_it(items_after_parsing, rest, people):
    item, = items_after_parsing(f"삼겹살 1 키로 {rest}", ("삼겹살", 1, "키로", (180.0, 0.0, 200.0)))
    assert (item["amount"], item["unit"]) == (1 / people, "키로")
    assert _macros(item) == pytest.approx((180.0 / people, 0.0, 200.0 / people), abs=0.15)


def test_a_corrected_weight_is_the_one_logged(items_after_parsing):
    item, = items_after_parsing("삼겹살 1 키로 아니 2 키로 먹었어", ("삼겹살", 1, "키로", (180.0, 0.0, 200.0)))
    assert (item["amount"], item["unit"], _macros(item)) == (2, "키로", (360.0, 0.0, 400.0))


# ---------- what looks like an amount in a new unit and is not ----------

@pytest.mark.parametrize("text, name, amount, unit, macros", [
    ("환타 1.25L 1병 마셨어", "환타", 1, "병", (0.0, 140.0, 0.0)),
    ("환타 1.25L 한 병 마셨어", "환타", 1, "병", (0.0, 140.0, 0.0)),
    ("환타 1.25L x 2병 마셨어", "환타", 2, "병", (0.0, 280.0, 0.0)),
    ("환타 500㎖ 2캔 마셨어", "환타", 2, "캔", (0.0, 90.0, 0.0)),
    ("환타 500㎖ x 2캔 마셨어", "환타", 2, "캔", (0.0, 90.0, 0.0)),
    ("루테인 500mg 2알 먹었어", "루테인", 2, "알", (0.0, 0.0, 1.0)),
])
def test_the_size_of_each_piece_is_not_the_amount(items_after_parsing, text, name, amount, unit, macros):
    item, = items_after_parsing(text, (name, amount, unit, macros))
    assert (item["amount"], item["unit"]) == (amount, unit)
    assert _macros(item) == pytest.approx(macros, abs=0.15)


def test_a_size_after_a_space_is_still_not_a_bare_number(items_without_llm):
    # two capsules are 18 kcal; one of them is the closest reading here, a bare 1000 would be 9000 kcal
    items = items_without_llm("오메가3 1000 mg 2알 먹었어")
    assert _portions(items) == [("오메가3", 1000, "mg")]
    assert items[0]["kcal"] == pytest.approx(9.0)


@pytest.mark.parametrize("text", [
    "5키로 뛰고 닭가슴살 먹었어", "오늘 5 키로 뛰고 닭가슴살 먹었어", "60KG 벤치 후 닭가슴살 먹었어",
    "닭가슴살 먹고 5키로 뛰었어", "5키로 뛰었어. 닭가슴살 먹었어", "5키로 혼자 뛰고 닭가슴살 먹었어",
    "2L 물 마셨어. 닭가슴살 먹었어",
])
def test_a_distance_a_lifted_weight_or_a_drink_is_not_the_amount_of_a_food(items_after_parsing, text):
    items = items_after_parsing(text, ("닭가슴살", None, None, (31.0, 0.0, 3.6)))
    assert _portions(items) == [("닭가슴살", None, None)]
    assert _macros(items[0]) == (31.0, 0.0, 3.6)


@pytest.mark.parametrize("text", [
    "밥 한 숟가락 남겼어", "밥 한 숟가락만 남겼어", "밥 1숟가락 정도 남겼어", "밥 1 숟가락 덜 먹었어",
])
def test_the_spoonful_left_over_is_not_the_bowl(macros_after_parsing, text):
    bowl = (5.0, 60.1, 0.6)  # table: 210 g of rice
    assert macros_after_parsing(text, "밥", None, None, bowl) == pytest.approx(bowl, abs=0.051)


@pytest.mark.parametrize("quantity, unit", [("500cc", "cc"), ("1L", "L"), ("200미리", "미리")])
def test_the_amount_of_one_food_is_not_given_to_the_next(items_after_parsing, quantity, unit):
    amount = float(quantity.removesuffix(unit))
    items = items_after_parsing(f"{quantity} 맥주 마시고 치킨 먹었어",
                                ("맥주", amount, unit, (2.0, 17.0, 0.0)), ("치킨", None, None, (50.0, 30.0, 45.0)))
    assert _portions(items) == [("맥주", amount, unit), ("치킨", 1, "인분")]


def test_the_size_of_a_drink_is_not_given_to_the_food_before_it(items_after_parsing):
    items = items_after_parsing("치킨에 500cc 맥주 한 잔 마셨어",
                                ("치킨", None, None, (50.0, 30.0, 45.0)), ("맥주", 1, "잔", (2.0, 17.0, 0.0)))
    assert _portions(items) == [("치킨", 1, "인분"), ("맥주", 1, "잔")]


@pytest.mark.parametrize("text, amount", [
    ("핫도그 2 미리 사서 먹었어", 2), ("핫도그 반 미리 먹었어", 0.5), ("핫도그 12 미리 쪄서 먹었어", 12),  # in advance
    ("핫도그 2 술 1병 마셨어", 2),                                                                          # alcohol
])
def test_a_word_that_only_looks_like_a_unit_does_not_shrink_the_food(macros_after_parsing, text, amount):
    macros = (10.0 * amount, 25.0 * amount, 15.0 * amount)
    assert macros_after_parsing(text, "핫도그", amount, "개", macros) == pytest.approx(macros, abs=0.15)


@pytest.mark.parametrize("unit", ["mg", "키로", "그람", "미리"])
def test_a_weight_unit_without_a_number_is_not_one_of_it(items_after_parsing, unit):
    macros = (18.0, 0.0, 20.0)
    item, = items_after_parsing("돼지고기 먹었어", ("돼지고기", None, unit, macros))
    assert (item["amount"], _macros(item)) == (None, macros)


def test_every_weight_the_module_converts_is_a_word_the_parser_reads():
    words = logged_unit_words("g|그램|ml|개|리터")
    assert words.endswith("|g|그램|ml|개|리터")
    for unit in (food_units.GRAM_UNITS | food_units._MG_UNITS | food_units._KG_UNITS | food_units._LITER_UNITS
                 | food_units._LENGTH_UNITS):
        for text in (f"15{unit}", f"15 {unit}", f"15 {unit.upper()}"):
            assert re.fullmatch(rf"\d+\s*(?:{words})", text, re.IGNORECASE), text
    # not every parser pattern checks what follows the unit
    assert not re.search(rf"\d\s*(?:{words})", "1/2 large")


# ---------- only diet_parser can fix these ----------

TEASPOONS = pytest.mark.parametrize("quantity", ["1 작은술", "1작은술", "한 작은술"])


@TEASPOONS
def test_a_teaspoon_keeps_the_macros_the_llm_gave_it(macros_after_parsing, quantity):
    assert macros_after_parsing(f"올리브유 {quantity} 먹었어", "올리브유", 1, "작은술", (0.0, 0.0, 4.5)) == pytest.approx(
        (0.0, 0.0, 4.5), abs=0.15)


@TEASPOONS
def test_a_teaspoon_keeps_its_macros_once_the_parser_keeps_its_size(monkeypatch, macros_after_parsing, quantity):
    """The parser change proposed in REVIEW.md, applied here only."""
    monkeypatch.setattr(diet_parser, "_SIZE_WORDS_RE",
                        re.compile(r"(?!(?:큰|작은)\s*술$)" + diet_parser._SIZE_WORDS_RE.pattern))
    for unit, fat in (("작은술", 4.5), ("큰술", 13.5)):
        text = f"올리브유 {quantity.replace('작은술', unit)} 먹었어"
        assert macros_after_parsing(text, "올리브유", 1, unit, (0.0, 0.0, fat)) == pytest.approx((0.0, 0.0, fat), abs=0.15)


@pytest.mark.parametrize("quantity, unit", [("1 kg", "kg"), ("1kg", "kg"), ("1 킬로", "킬로")])
def test_the_fallback_reads_a_kilogram_of_food(items_without_llm, quantity, unit):
    assert _portions(items_without_llm(f"닭가슴살 {quantity} 먹었어")) == [("닭가슴살", 1, unit)]


@pytest.mark.parametrize("quantity", ["2작은 술", "두 작은 술"])
def test_the_fallback_reads_two_words_after_an_attached_number(items_without_llm, quantity):
    assert _portions(items_without_llm(f"닭가슴살 {quantity} 먹었어")) == [("닭가슴살", 2, "작은 술")]


def test_a_size_after_a_space_keeps_the_macros_of_the_count(macros_after_parsing):
    fat = (0.0, 0.0, 1.0)
    assert macros_after_parsing("루테인 500 mg 2알 먹었어", "루테인", 2, "알", fat) == pytest.approx(fat, abs=0.15)


@pytest.mark.parametrize("quantity, unit", [("500ml", "ml"), ("500 cc", "cc")])
def test_a_leading_quantity_stays_with_its_own_food(items_after_parsing, quantity, unit):
    items = items_after_parsing(f"{quantity} 맥주 마시고 치킨 먹었어",
                                ("맥주", 500, unit, (2.0, 17.0, 0.0)), ("치킨", None, None, (50.0, 30.0, 45.0)))
    assert _portions(items) == [("맥주", 500, unit), ("치킨", 1, "인분")]


@pytest.mark.parametrize("food", ["마늘", "깐마늘", "샤인머스캣"])
def test_a_bare_count_uses_the_piece_weight_that_made_the_food_countable(food):
    # these foods have a weight for 알 only
    assert resolve_portion_grams(food, 3, None) == resolve_portion_grams(food, 3, "알")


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
