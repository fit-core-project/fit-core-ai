"""미리 between a number and the cooking or buying of it (public `parse_diet_log`, synthetic logs only).

"in advance" says nothing about the amount, so a log reads the same with and without it. Only what was drunk, or is a drink by
its name, was measured in 미리. The LLM is a stub and every food search is off.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
MILK = (0.032, 0.047, 0.034)  # per ml
PIECE = (6.0, 20.0, 9.0)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture
def without_llm(monkeypatch, offline):
    def down(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", down)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


@pytest.fixture
def with_llm(monkeypatch, offline):
    def reraise(exc):
        raise exc

    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)  # no silent regex fallback

    def run(text, name, amount, unit, per_unit):
        logged = {"food_name": name, "amount": amount, "unit": unit, **_macros(per_unit, amount)}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [logged]})
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _macros(per_unit, amount):
    return {key: round(value * amount, 1) for key, value in zip(MACRO_KEYS, per_unit)}


def _nutrition(item):
    return {key: item[key] for key in MACRO_KEYS}


def _portions(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


# ---------- "in advance" ----------

DEEDS = ["볶아서", "부쳐서", "구워 놨다가", "다 쪄서", "사와서", "주문해서"]


@pytest.mark.parametrize("deed", DEEDS)
@pytest.mark.parametrize("number", [3, 14])
def test_a_count_reads_the_same_with_and_without_in_advance(without_llm, deed, number):
    said = without_llm(f"호떡 {number} 미리 {deed} 먹었어")
    assert [(item["food_name"], item["amount"]) for item in said] == [("호떡", number)]
    assert said == without_llm(f"호떡 {number} {deed} 먹었어")


@pytest.mark.parametrize("deed", [*DEEDS, "직접 구워서", "오븐에 구워서"])
def test_the_count_and_nutrition_of_the_llm_stay(with_llm, deed):
    item, = with_llm(f"호떡 14 미리 {deed} 먹었어", "호떡", 14, "개", PIECE)
    assert (item["amount"], item["unit"]) == (14, "개")
    assert _nutrition(item) == pytest.approx(_macros(PIECE, 14), abs=0.2)


@pytest.mark.parametrize("name", ["우유식빵", "커피콩빵"])
def test_a_food_that_only_begins_like_a_drink_is_counted(without_llm, name):
    item, = without_llm(f"{name} 14 미리 구워서 먹었어")
    assert (item["food_name"], item["amount"]) == (name, 14)
    assert item["unit"] in (None, "개")


def test_the_drink_named_after_it_does_not_measure_the_food(without_llm):
    food, drink = without_llm("호떡 14 미리 구워서 우유 200 미리 마셨어")
    assert (food["food_name"], food["amount"]) == ("호떡", 14) and food["unit"] in (None, "개")
    assert (drink["food_name"], drink["amount"], drink["unit"]) == ("우유", 200, "미리")


# ---------- a volume ----------

@pytest.mark.parametrize("said", [
    "300 미리 데워서 마셨어", "300미리 데워서 마셨어", "300 미리 사서 데워서 마셨어", "300 미리 데워서 천천히 다 마셨어",
    "300 미리 데워서 먹었어", "300미리 데워서 먹었어",
])
def test_measured_milk_keeps_its_volume(without_llm, with_llm, said):
    llm_item, = with_llm(f"우유 {said}", "우유", 300, "ml", MILK)
    assert (llm_item["amount"], llm_item["unit"]) == (300, "ml")
    assert _nutrition(llm_item) == pytest.approx(_macros(MILK, 300), abs=0.2)


@pytest.mark.parametrize("said", ["300 미리 데워서 마셨어", "300미리 데워서 마셨어", "300 미리 사서 마셨어", "300미리 데워서 먹었어"])
def test_without_an_llm_measured_milk_is_no_default_glass(without_llm, said):
    for name in ("우유", "콜라"):  # offline only 콜라 has a row in the parser's own table
        items = without_llm(f"{name} {said}")
        assert _portions(items) == [(name, 300, "ml")]
        assert _nutrition(items[0]) == _nutrition(without_llm(f"{name} 300ml 마셨어")[0])
    assert items[0]["carbs_g"] > 0


def test_the_food_cooked_after_a_run_is_kept_next_to_a_drink(without_llm):
    food, drink = without_llm("5km 뛰고 핫도그 12 미리 쪄서 우유 200ml 마셨어")
    assert (food["food_name"], food["amount"]) == ("핫도그", 12)
    assert (drink["food_name"], drink["amount"], drink["unit"]) == ("우유", 200, "ml")


def test_what_was_drunk_is_a_volume_whatever_its_name(without_llm):
    assert _portions(without_llm("미숫가루 300 미리 데워서 마셨어")) == [("미숫가루", 300, "ml")]


def test_a_shared_volume_is_divided_once(with_llm):
    item, = with_llm("둘이서 우유 400 미리 데워서 마셨어", "우유", 400, "ml", MILK)
    assert (item["amount"], item["unit"]) == (200, "ml")
    assert _nutrition(item) == pytest.approx(_macros(MILK, 200), abs=0.2)


# ---------- next to a workout ----------

def test_the_workout_adds_no_count(without_llm):
    item, = without_llm("벤치프레스 60kg 10회 하고 호떡 14 미리 구워서 먹었어")
    assert (item["food_name"], item["amount"]) == ("호떡", 14)


@pytest.mark.parametrize("deed", ["미리 사서", "사서", "미리 구워서"])
def test_bought_meat_is_no_lifted_weight(without_llm, deed):
    """What was bought or cooked before the workout was not lifted in it."""
    assert _portions(without_llm(f"닭가슴살 1kg {deed} 운동하고 먹었어")) == [("닭가슴살", 1, "kg")]


@pytest.mark.parametrize("deed", ["미리 사서", "사서"])
def test_meat_bought_on_a_run_was_not_eaten(without_llm, deed):
    assert without_llm(f"닭가슴살 200g {deed} 5km 뛰었어") == []


def test_a_few_drinks_bought_in_advance_are_no_millilitres(without_llm):
    item, = without_llm("커피 2 미리 사서 마셨어")
    assert (item["food_name"], item["amount"], item["unit"]) == ("커피", 2, None)
