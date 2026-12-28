"""Whose count it is: the eater's own, one per person, the group's total or somebody else's
(public `parse_diet_log`, synthetic logs only).

The LLM is a stub and every food search is off. Each case runs with an LLM that logged the whole order and
with one that already logged the eater's part: both must end at the same portion, so a right answer is not
overwritten and nothing is split twice.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
PIZZA_PAN = (80.0, 240.0, 80.0)
# macros of one unit
ONE = {
    ("약과", "개"): (1.2, 26.0, 7.0),
    ("교자", "개"): (2.5, 8.0, 3.0),
    ("초밥", "개"): (2.0, 6.5, 0.5),
    ("김밥", "줄"): (8.0, 60.0, 9.0),
    ("떡볶이", "인분"): (10.0, 75.0, 8.0),
    ("피자", "판"): PIZZA_PAN,
    ("피자", "조각"): tuple(value * 120.0 / 950.0 for value in PIZZA_PAN),  # food_units weights
    **{("냉면", unit): (18.0, 110.0, 6.0) for unit in ("그릇", "인분")},
    **{("라면", unit): (10.0, 80.0, 16.0) for unit in ("봉지", "개")},
    ("삼겹살", "g"): (0.17, 0.0, 0.28),
    ("삼겹살", "인분"): (34.0, 0.0, 56.0),
}

BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])
LLM_TOOK = pytest.mark.parametrize("took", ["order", "part"])


def _item(name, amount, unit, **extra):
    macros = (round(value * amount, 1) for value in ONE[name, unit])
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)), **extra}


def _assert_eaten(out, *expected):
    """Exactly these (name, amount, unit), in this order, each with the nutrition of that amount."""
    assert [(i["food_name"], pytest.approx(i["amount"], abs=0.001), i["unit"]) for i in out] == list(expected)
    for item, (name, amount, unit) in zip(out, expected):
        for key, value in zip(MACRO_KEYS, ONE[name, unit]):
            assert item[key] == pytest.approx(value * amount, abs=0.2), (name, key)


class _StubLLM:
    """No `__ror__`, so parse_diet_log calls `invoke` directly instead of building a chain."""

    def __init__(self, items, typed):
        self._items, self._typed = items, typed

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        if self._typed:
            return LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **item}) for item in self._items])
        return {"items": [dict(item) for item in self._items]}


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *llm_items, typed=True):
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(llm_items, typed))
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


# text, what the table had, what the eater had
ONE_FOOD = {
    # somebody else's count is neither the eater's nor added to it
    "other-names-the-food-again": ("약과 12개 시켜서 나는 약과 7개, 동생은 약과 5개 먹었어", ("약과", 12, "개"), ("약과", 7, "개")),
    "other-by-a-given-name": ("약과 14개 사서 나는 약과 9개, 지호는 약과 5개 먹었어", ("약과", 14, "개"), ("약과", 9, "개")),
    "other-after-the-count": ("피자 2판 시켜서 나는 3조각, 5조각은 친구가 먹었어", ("피자", 2, "판"), ("피자", 3, "조각")),
    "given-name-after-the-count": ("초밥 20개 시켜서 나는 8개, 12개는 서연이가 먹었어", ("초밥", 20, "개"), ("초밥", 8, "개")),
    "given-away": ("교자 10개 시켜서 나는 6개, 4개는 언니한테 줬어", ("교자", 10, "개"), ("교자", 6, "개")),
    "other-ate-alone": ("교자 12개 시켜서 형이 혼자 8개 먹고 나는 4개 먹었어", ("교자", 12, "개"), ("교자", 4, "개")),
    "other-alone-after-the-count": ("교자 9개 시켜서 형이 교자 5개 혼자 먹고 나는 교자 4개 먹었어", ("교자", 9, "개"), ("교자", 4, "개")),
    "others-each": ("셋이서 약과 13개 시켜서 나는 약과 5개 먹고 친구들은 약과 4개씩 먹었어", ("약과", 13, "개"), ("약과", 5, "개")),
    "other-has-a-list": ("초밥 16개 시켜서 나는 초밥 9개, 누나는 우동 1그릇이랑 초밥 7개 먹었어", ("초밥", 16, "개"), ("초밥", 9, "개")),
    "the-other-two-each": ("피자 2판 시켜서 나는 4조각 먹고 나머지 둘은 6조각씩 먹었어", ("피자", 2, "판"), ("피자", 4, "조각")),
    "other-first-no-order": ("언니는 약과 5개, 나는 약과 8개 먹었어", ("약과", 13, "개"), ("약과", 8, "개")),
    # the eater named after the count
    "mine-then-theirs": ("교자 12개 시켜서 7개는 내가 먹고 5개는 동생이 먹었어", ("교자", 12, "개"), ("교자", 7, "개")),
    "mine-out-of-a-shared-one": ("둘이서 피자 1판 시켰는데 3조각은 내가 먹었어", ("피자", 1, "판"), ("피자", 3, "조각")),
    "mine-without-a-verb": ("약과 10개 사서 6개는 제가, 4개는 민준이가 먹었어요", ("약과", 10, "개"), ("약과", 6, "개")),
    "the-counted-rest": ("초밥 20개 시켜서 언니가 12개 먹고 남은 8개는 내가 다 먹었어", ("초밥", 20, "개"), ("초밥", 8, "개")),
    "the-uncounted-rest": ("초밥 21개 시켜서 언니가 12개 먹고 나머지는 내가 먹었어", ("초밥", 21, "개"), ("초밥", 9, "개")),
    # a count per person, the group's total and the eater's own count
    "own-instead-of-per-head": ("셋이서 약과 15개 시켜서 1인당 5개인데 나는 4개만 먹었어", ("약과", 15, "개"), ("약과", 4, "개")),
    "total-after-per-head": ("셋이서 약과 15개 시켜서 각자 5개씩 합쳐서 15개 먹었어", ("약과", 15, "개"), ("약과", 5, "개")),
    "a-pan-per-head": ("셋이서 1인당 피자 1판 먹었어", ("피자", 3, "판"), ("피자", 1, "판")),
    "each-of-three": ("셋이서 각각 약과 4개 먹었어", ("약과", 12, "개"), ("약과", 4, "개")),
    "each-with-a-sibling": ("동생이랑 교자 10개를 5개씩 나눠 먹었어", ("교자", 10, "개"), ("교자", 5, "개")),
    "each-with-a-given-name": ("지호랑 피자 1판 시켜서 4조각씩 나눠 먹었어", ("피자", 1, "판"), ("피자", 4, "조각")),
    # more of the same on top of the own count
    "own-and-more": ("약과 12개 시켜서 나는 4개 먹고 2개 더 먹었어", ("약과", 12, "개"), ("약과", 6, "개")),
    "per-head-and-more": ("둘이서 교자 5개씩 먹고 나는 2개 더 먹었어", ("교자", 12, "개"), ("교자", 7, "개")),
    "more-at-another-meal": ("피자 2판 시켜서 나는 3조각 먹고 저녁에 2조각 더 먹었어", ("피자", 2, "판"), ("피자", 5, "조각")),
    # the same rules in other words
    "two-friends-together": ("교자 12개 시켜서 셋이서 먹었는데 나는 5개, 친구 둘이 7개 먹었어", ("교자", 12, "개"), ("교자", 5, "개")),
    "polite-after-a-partner": ("초밥 18개 시켜서 남자친구는 10개 먹고 저는 초밥 8개 먹었어요", ("초밥", 18, "개"), ("초밥", 8, "개")),
    "colleagues-first-no-order": ("동료들이 교자 12개 먹고 나는 교자 6개 먹었어", ("교자", 18, "개"), ("교자", 6, "개")),
    "somebody-elses-share": ("약과 10개 사서 나는 4개, 6개는 남편 몫이야", ("약과", 10, "개"), ("약과", 4, "개")),
    "put-aside": ("교자 12개 시켜서 나는 5개, 7개는 냉동실에 넣었어", ("교자", 12, "개"), ("교자", 5, "개")),
    "rest-after-two-people": ("약과 12개 사서 동생 4개, 언니 3개 주고 나머지는 내가 먹었어", ("약과", 12, "개"), ("약과", 5, "개")),
    "own-named-instead-of-per-head": ("넷이서 1인당 초밥 6개, 나는 초밥 4개만 먹었어", ("초밥", 24, "개"), ("초밥", 4, "개")),
    "own-total-of-two-meals": ("약과 20개 사서 나는 점심에 3개 저녁에 4개 합쳐서 7개 먹었어", ("약과", 20, "개"), ("약과", 7, "개")),
    # a person who cooked, gave or paid is not another eater
    "whose-cooking": ("김밥 3줄 포장해서 나는 엄마 김밥 2줄 먹었어", ("김밥", 3, "줄"), ("김밥", 2, "줄")),
    "cooked-by": ("둘이서 엄마가 구워준 교자 5개씩 먹었어", ("교자", 10, "개"), ("교자", 5, "개")),
    "given-by": ("둘이서 엄마가 교자 5개씩 구워줘서 먹었어", ("교자", 10, "개"), ("교자", 5, "개")),
    "whose-cooking-each": ("둘이서 엄마 김밥 2줄씩 먹었어", ("김밥", 4, "줄"), ("김밥", 2, "줄")),
    "people-counted-last": ("약과 12개 사서 나는 7개, 동생은 5개 먹었어 둘이서", ("약과", 12, "개"), ("약과", 7, "개")),
    "both-named-after-an-order": ("교자 12개 시켜서 친구가 7개 내가 5개 먹었어", ("교자", 12, "개"), ("교자", 5, "개")),
}


@BOTH_SCHEMAS
@LLM_TOOK
@pytest.mark.parametrize("text, order, part", list(ONE_FOOD.values()), ids=list(ONE_FOOD))
def test_the_eaters_count_is_logged_once(parse, text, order, part, took, typed):
    _assert_eaten(parse(text, _item(*(order if took == "order" else part)), typed=typed), part)


# ---------- the eater's own dish next to a shared one ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("opening", ["나는", "각자"])
def test_a_shared_dish_after_the_own_one_does_not_split_the_own_one(parse, opening, typed):
    out = parse(f"둘이서 {opening} 김밥 1줄, 떡볶이 2인분은 나눠 먹었어",
                _item("김밥", 1, "줄"), _item("떡볶이", 2, "인분"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("떡볶이", 1, "인분"))


@BOTH_SCHEMAS
@LLM_TOOK
def test_the_own_count_out_of_an_order_next_to_a_shared_dish(parse, took, typed):
    out = parse("셋이서 교자 9개랑 떡볶이 3인분 시켜서 나는 교자 4개, 떡볶이는 같이 먹었어",
                _item("교자", 9 if took == "order" else 4, "개"), _item("떡볶이", 3, "인분"), typed=typed)
    _assert_eaten(out, ("교자", 4, "개"), ("떡볶이", 1, "인분"))


@BOTH_SCHEMAS
@LLM_TOOK
def test_a_topic_before_the_food_is_not_a_person_when_the_eater_has_no_other_count_of_it(parse, took, typed):
    order, part = (("교자", 10, "개"), ("피자", 1, "판")), (("교자", 5, "개"), ("피자", 2, "조각"))
    out = parse("교자 10개랑 피자 1판 시켜서 나는 피자 2조각, 사이드는 교자 5개 먹었어",
                *(_item(*food) for food in (order if took == "order" else part)), typed=typed)
    _assert_eaten(out, *part)


@BOTH_SCHEMAS
@LLM_TOOK
@pytest.mark.parametrize("other", ["동생은", "지호는"])
def test_two_foods_of_somebody_else_are_not_added_to_the_eaters(parse, other, took, typed):
    order, part = (("교자", 10, "개"), ("초밥", 12, "개")), (("교자", 4, "개"), ("초밥", 5, "개"))
    out = parse(f"교자 10개랑 초밥 12개 시켜서 나는 교자 4개, 초밥 5개, {other} 교자 6개, 초밥 7개 먹었어",
                *(_item(*food) for food in (order if took == "order" else part)), typed=typed)
    _assert_eaten(out, *part)


@BOTH_SCHEMAS
def test_own_dishes_of_two_people_next_to_a_shared_one(parse, typed):
    out = parse("둘이서 나는 라면 1봉지, 언니는 김밥 1줄 먹고 떡볶이 2인분은 나눠 먹었어",
                _item("라면", 1, "봉지"), _item("떡볶이", 2, "인분"), typed=typed)
    _assert_eaten(out, ("라면", 1, "봉지"), ("떡볶이", 1, "인분"))


@BOTH_SCHEMAS
def test_the_same_food_logged_for_two_meals_keeps_both(parse, typed):
    out = parse("피자 2판 시켜서 나는 3조각 먹고 저녁에 2조각 더 먹었어",
                _item("피자", 3, "조각"), _item("피자", 2, "조각", meal_type="dinner"), typed=typed)
    _assert_eaten(out, ("피자", 3, "조각"), ("피자", 2, "조각"))


# ---------- nutrition of a part the LLM already logged ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("text, logged, eaten", [
    ("냉면 3그릇 시켜서 나는 1그릇 먹었어", ("냉면", 1, "인분"), ("냉면", 1, "그릇")),
    ("냉면 3그릇 시켜서 나는 1그릇 먹었어", ("냉면", 3, "인분"), ("냉면", 1, "그릇")),
    ("라면 4봉지 끓여서 나는 1봉지 먹었어", ("라면", 1, "개"), ("라면", 1, "봉지")),
    ("라면 4봉지 끓여서 나는 1봉지 먹었어", ("라면", 4, "개"), ("라면", 1, "봉지")),
], ids=["bowl-part", "bowl-order", "pack-part", "pack-order"])
def test_another_word_for_the_same_count_is_not_split_again(parse, text, logged, eaten, typed):
    _assert_eaten(parse(text, _item(*logged), typed=typed), eaten)


@pytest.mark.parametrize("weight, consumed", [(200, (200, "g")), (600, (600, "g")), (600, (1, "인분"))],
                         ids=["part", "order", "order-and-part"])
def test_a_weight_the_llm_says_was_eaten_is_split_only_when_it_is_the_order(parse, weight, consumed):
    out = parse("삼겹살 3인분 시켜서 나는 1인분 먹었어",
                _item("삼겹살", weight, "g", consumed_amount=consumed[0], consumed_unit=consumed[1]))
    _assert_eaten(out, ("삼겹살", 1, "인분"))


# ---------- lookalikes and ambiguous wording stay as they were ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("text, logged, eaten", [
    ("친구가 사준 약과 5개 먹었어", ("약과", 5, "개"), ("약과", 5, "개")),               # who paid, not who ate
    ("친구가 피자 1판 시켜줘서 3조각 먹었어", ("피자", 1, "판"), ("피자", 3, "조각")),    # who ordered
    ("약과 10개 사서 나는 점심에 3개 저녁에 2개 먹었어", ("약과", 10, "개"), ("약과", 5, "개")),
    ("약과 10개 사서 나는 유자 약과 3개, 생강 약과 2개 먹었어", ("약과", 10, "개"), ("약과", 5, "개")),  # two kinds
    ("약과 10개 사서 나는 큰 약과 3개, 맛있는 약과 2개 먹었어", ("약과", 10, "개"), ("약과", 5, "개")),  # an adjective
    ("김밥 5줄 사서 나는 참치 김밥 2줄, 엄마 김밥 1줄 먹었어", ("김밥", 5, "줄"), ("김밥", 3, "줄")),  # hers, or made by her
    ("교자 10개를 5개씩 나눠 먹었어", ("교자", 10, "개"), ("교자", 10, "개")),            # nobody else is mentioned
], ids=["who-paid", "who-ordered", "two-meals", "two-kinds", "adjective", "whose-cooking", "alone"])
def test_a_person_or_a_word_before_the_food_is_not_always_another_eater(parse, text, logged, eaten, typed):
    _assert_eaten(parse(text, _item(*logged), typed=typed), eaten)


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", [
    "셋이서 나는 교자 6개, 떡볶이 3인분 나눠 먹었어",            # nothing sets the second dish apart
    "셋이서 내가 만든 교자 6개, 떡볶이 3인분은 나눠 먹었어",      # who cooked, not who ate
    "셋이서 내가 시킨 교자 6개, 떡볶이 3인분은 나눠 먹었어",      # who ordered
], ids=["one-list", "cooked", "ordered"])
def test_a_list_that_may_be_shared_as_a_whole_is_still_shared(parse, text, typed):
    out = parse(text, _item("교자", 6, "개"), _item("떡볶이", 3, "인분"), typed=typed)
    _assert_eaten(out, ("교자", 2, "개"), ("떡볶이", 1, "인분"))
