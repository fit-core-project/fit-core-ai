"""The table's count, the count per person and the eater's own count in one log (public `parse_diet_log`, synthetic logs only).

The rules for who shared a dish and the rules for whose count it is read the same words. The LLM is a stub and every food
search is off. Each case runs with a model that logged the whole order, with one that already logged the eater's part and
with one that reports the part next to the order: all must end at the same portion with the nutrition of exactly that
portion, so a right answer is neither overwritten nor divided again.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog
from engines.quicklog.diet_personal import restate_people, restate_portions

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
PAN = (80.0, 240.0, 80.0)
ONE = {  # macros of one unit
    ("교자", "개"): (2.5, 8.0, 3.0),
    ("사과", "개"): (0.5, 28.0, 0.3),
    ("바나나", "개"): (1.3, 27.0, 0.4),
    ("피자", "판"): PAN,
    ("피자", "조각"): tuple(value * 120.0 / 950.0 for value in PAN),  # food_units weights
    ("떡볶이", "인분"): (10.0, 90.0, 9.0),
    ("삼겹살", "인분"): (34.0, 0.0, 56.0),
    ("콜라", "캔"): (0.0, 37.6, 0.0),
}


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))

    def run(text, *items, typed=True):
        """Without `items` the LLM is down."""
        def get_llm(*_args, **_kwargs):
            if not items:
                raise RuntimeError("stub: LLM unavailable")
            return llm

        answer = LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **i}) for i in items]) if typed else {"items": list(items)}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        if items:  # surface errors instead of silently testing the regex fallback
            monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _item(name, amount, unit, **extra):
    macros = (round(value * amount, 1) for value in ONE[name, unit])
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)), **extra}


def _portions(out):
    return [(i["food_name"], pytest.approx(i["amount"], abs=0.001), i["unit"]) for i in out]


def _assert_eaten(out, *expected):
    assert _portions(out) == list(expected)
    for item, (name, amount, unit) in zip(out, expected):
        for key, value in zip(MACRO_KEYS, ONE[name, unit]):
            assert item[key] == pytest.approx(value * amount, abs=0.2), (name, key)


def _logged(foods, model, meals=()):
    """What `model` logs of (name, order, part) foods."""
    items = [_item(name, *(part if model == "part" else order)) for name, order, part in foods]
    for item, (_name, _order, part) in zip(items, foods):
        if model == "reported":
            item.update(consumed_amount=part[0], consumed_unit=part[1])
    return [{**item, "meal_type": meal} for item, meal in zip(items, meals)] or items


def _cases(cases):
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


MODELS = pytest.mark.parametrize("model, typed", [("order", True), ("order", False), ("part", True), ("part", False), ("reported", True)],
                                 ids=["order", "order-legacy", "part", "part-legacy", "reported"])

SUMS = {
    "sum-per-head": ("둘이서 교자 10개 시켜서 5개씩 총 10개 먹었어", ("교자", (10, "개"), (5, "개"))),
    "sum-per-head-ahead": ("셋이서 교자 12개 시켜서 1인당 4개 합쳐서 12개 먹었어", ("교자", (12, "개"), (4, "개"))),
    "sum-of-two-meals": ("교자 15개 시켜서 나는 아침에 4개 저녁에 3개 도합 7개 먹었어", ("교자", (15, "개"), (7, "개"))),
    "sum-with-more": ("둘이서 교자 12개 시켜서 나는 3개 먹고 2개 더 먹어서 총 5개 먹었어", ("교자", (12, "개"), (5, "개"))),
    "sum-of-two-people": ("교자 10개 시켜서 나는 6개, 동생은 4개 총 10개 먹었어", ("교자", (10, "개"), (6, "개"))),
    "own-total-instead-of-per-head": ("둘이서 교자 5개씩 먹고 나는 총 7개 먹었어", ("교자", (10, "개"), (7, "개"))),
    "total-of-the-table": ("둘이서 교자 총 10개 먹었어", ("교자", (10, "개"), (5, "개"))),
    "total-of-another-food": ("사과 2개랑 바나나 총 2개 먹었어", ("사과", (2, "개"), (2, "개")), ("바나나", (2, "개"), (2, "개"))),
}
PEOPLE_LAST = {
    "other-first": ("교자 14개 시켜서 언니는 8개, 나는 6개 먹었어 둘이서", ("교자", (14, "개"), (6, "개"))),
    "other-after-the-count": ("교자 14개 시켜서 8개는 언니가 먹고 나는 6개 먹었어 둘이서", ("교자", (14, "개"), (6, "개"))),
    "food-named-again": ("교자 14개 시켜서 언니는 교자 8개, 나는 교자 6개 먹었어 둘이서", ("교자", (14, "개"), (6, "개"))),
    "three-people": ("교자 15개 시켜서 나는 4개, 동생 5개, 형 6개 먹었어 셋이서", ("교자", (15, "개"), (4, "개"))),
    "next-to-a-shared-dish": ("피자 1판이랑 교자 12개 시켜서 나는 교자 5개, 동생은 7개 먹었어 둘이서",
                              ("피자", (1, "판"), (0.5, "판")), ("교자", (12, "개"), (5, "개"))),
    "after-another-meal": ("점심에 피자 1판 먹고 저녁에 교자 12개 시켜서 나는 7개, 동생은 5개 먹었어 둘이서",
                           ("피자", (1, "판"), (1, "판")), ("교자", (12, "개"), (7, "개"))),
    "still-shared": ("교자 6개 먹었어 둘이서", ("교자", (6, "개"), (3, "개"))),
}
CORRECTED = {
    "own-count-last-dish": ("둘이서 피자 1판이랑 교자 6개 먹었어 아니 교자 4개는 내가 먹었어",
                            ("피자", (1, "판"), (0.5, "판")), ("교자", (6, "개"), (4, "개"))),
    "own-count-first-dish": ("둘이서 피자 1판이랑 교자 6개 먹었어 아니 피자 3조각은 내 거였어",
                             ("피자", (1, "판"), (3, "조각")), ("교자", (6, "개"), (3, "개"))),
    "other-table-and-own-count": ("둘이서 피자 1판이랑 교자 6개 먹었어 아니 피자는 셋이서 먹고 교자 4개는 내가 먹었어",
                                  ("피자", (1, "판"), (1 / 3, "판")), ("교자", (6, "개"), (4, "개"))),
    "first-dish-alone": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 피자는 나 혼자 먹었어",
                         ("피자", (1, "판"), (1, "판")), ("콜라", (2, "캔"), (1, "캔"))),
    "own-dish-before-the-next-meal": ("점심에 둘이서 피자 1판 먹었어 아니 피자는 내 거였어 저녁에 떡볶이 2인분 먹었어",
                                      ("피자", (1, "판"), (1, "판")), ("떡볶이", (2, "인분"), (2, "인분"))),
}
OWN = {
    "instead-of-per-head": ("둘이서 피자 1판 시켜서 4조각씩 나눴는데 나는 3조각만 먹었어", ("피자", (1, "판"), (3, "조각"))),
    "own-then-shared-cans": ("셋이서 피자 2판 시켜서 나는 3조각, 콜라 3캔은 나눠 마셨어", ("피자", (2, "판"), (3, "조각")), ("콜라", (3, "캔"), (1, "캔"))),
    "own-then-one-each": ("둘이서 교자 12개랑 콜라 2캔 시켜서 나는 교자 7개, 콜라는 하나씩 마셨어",
                          ("교자", (12, "개"), (7, "개")), ("콜라", (2, "캔"), (1, "캔"))),
    "somebody-else-no-order": ("나는 교자 6개, 동생은 교자 4개 먹었어", ("교자", (10, "개"), (6, "개"))),
}


@MODELS
@_cases({**SUMS, **PEOPLE_LAST, **CORRECTED, **OWN})
def test_every_model_ends_at_the_eaters_portion(parse, text, foods, model, typed):
    _assert_eaten(parse(text, *_logged(foods, model), typed=typed), *((name, *part) for name, _order, part in foods))


@_cases({**{name: case for name, case in {**SUMS, **PEOPLE_LAST, **CORRECTED}.items() if name != "food-named-again"}})
def test_without_a_model_the_same_portions_are_read(parse, text, foods):
    assert _portions(parse(text)) == [(name, *part) for name, _order, part in foods]


# ---------- the same food at two meals ----------

@pytest.mark.parametrize("meals", [(), ("lunch", "dinner")], ids=["no-meal-logged", "meals-logged"])
@MODELS
@_cases({
    "alone-at-dinner": ("점심에 둘이서 교자 6개 먹고 저녁에 혼자 교자 3개 먹었어", ("교자", (6, "개"), (3, "개")), ("교자", (3, "개"), (3, "개"))),
    "dinner-is-the-share-of-lunch": ("점심에 둘이서 교자 8개 먹고 저녁에 교자 4개 먹었어", ("교자", (8, "개"), (4, "개")), ("교자", (4, "개"), (4, "개"))),
    "i-at-dinner": ("점심에 둘이서 교자 6개 먹고 저녁에 나는 교자 4개 먹었어", ("교자", (6, "개"), (3, "개")), ("교자", (4, "개"), (4, "개"))),
    "per-head-at-lunch": ("점심에 둘이서 교자 5개씩 먹고 저녁에 나는 교자 4개 먹었어", ("교자", (10, "개"), (5, "개")), ("교자", (4, "개"), (4, "개"))),
    "two-tables": ("점심에 둘이서 교자 6개 먹고 저녁에 셋이서 교자 9개 먹었어", ("교자", (6, "개"), (3, "개")), ("교자", (9, "개"), (3, "개"))),
    "lunch-corrected": ("점심에 둘이서 교자 6개 먹고 저녁에 나 혼자 교자 3개 먹었어 아니 점심에 교자 8개",
                        ("교자", (6, "개"), (4, "개")), ("교자", (3, "개"), (3, "개"))),
})
def test_a_share_of_one_meal_is_not_divided_by_the_other(parse, text, foods, model, typed, meals):
    _assert_eaten(parse(text, *_logged(foods, model, meals), typed=typed), *((name, *part) for name, _order, part in foods))


@pytest.mark.parametrize("text, eaten", [
    ("점심에 둘이서 교자 6개 먹고 저녁에 혼자 교자 3개 먹었어", 6), ("점심에 둘이서 교자 5개씩 먹고 저녁에 혼자 교자 3개 먹었어", 8),
    ("아침에 교자 3개 저녁에 교자 4개 합쳐서 7개 먹었어", 7),
], ids=["shared-and-alone", "per-head-and-alone", "sum"])
def test_one_item_with_the_right_sum_of_two_meals_is_kept(parse, text, eaten):
    _assert_eaten(parse(text, _item("교자", eaten, "개")), ("교자", eaten, "개"))


# ---------- a share the model worked out in its own measure ----------

@pytest.mark.parametrize("grams, consumed", [(200, 200), (600, 600), (600, 200)], ids=["part", "order", "order-and-part"])
def test_the_weight_of_a_share_is_divided_only_when_it_is_the_order(parse, grams, consumed):
    macros = dict(zip(MACRO_KEYS, (value * grams / 200 for value in ONE["삼겹살", "인분"])))
    out = parse("셋이서 삼겹살 3인분 먹었어", {"food_name": "삼겹살", "amount": grams, "unit": "g", **macros, "consumed_amount": consumed, "consumed_unit": "g"})
    _assert_eaten(out, ("삼겹살", 1, "인분"))


@pytest.mark.parametrize("text, logged, eaten", [
    ("둘이서 피자 먹었어", 0.5, 0.5), ("둘이서 피자 먹었어", 1, 0.5), ("둘이서 피자 반 판 먹었어", 0.5, 0.25),
], ids=["share", "whole", "written-half"])
def test_a_half_nobody_wrote_is_the_share(parse, text, logged, eaten):
    _assert_eaten(parse(text, _item("피자", logged, "판")), ("피자", eaten, "판"))


@pytest.mark.parametrize("text", ["둘이서 교자 5개씩 총 10개 " * 150 + "먹었어", "교자 12개 시켜서 나는 7개, 동생은 5개 먹었어 둘이서. " * 60], ids=["sums", "people-last"])
def test_restating_a_long_log_stays_quick(text):
    restate_portions(restate_people("교자 1개", ["교자"]), ["교자"])  # the patterns are built once
    began = time.perf_counter()
    restate_portions(restate_people(text, ["교자"]), ["교자"])
    assert time.perf_counter() - began < 1.0
