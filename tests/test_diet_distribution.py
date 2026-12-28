"""Corrections and explicit portions in a log of several foods (public `parse_diet_log`, synthetic logs only).

The correction or the stated part is about one food, often the first or the last one named; every other
food keeps its amount and nutrition. The LLM is a stub and every food search is off. Each case runs with
an LLM that read the retracted amount and with one that read the final amount: both must end at the same
portion, so nothing is scaled twice and a right answer is not undone.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
# macros of one unit
ONE = {
    ("김밥", "줄"): (8.0, 60.0, 9.0),
    **{("라면", unit): (10.0, 80.0, 16.0) for unit in ("개", "봉지", "인분")},
    ("김밥", "인분"): (8.0, 60.0, 9.0),
    ("삼겹살", "g"): (0.17, 0.0, 0.28),
    ("삼겹살", "인분"): (34.0, 0.0, 56.0),
    ("제육볶음", "인분"): (30.0, 20.0, 25.0),
    ("만두", "개"): (2.0, 7.0, 2.0),
    ("계란", "개"): (6.3, 0.35, 4.75),  # the parser's own table (50 g each), which wins over the LLM
    ("샐러드", "접시"): (5.0, 15.0, 8.0),
    ("콜라", "캔"): (0.0, 37.6, 0.0),
    ("피자", "판"): (80.0, 240.0, 80.0),
    ("피자", "조각"): tuple(value * 120.0 / 950.0 for value in (80.0, 240.0, 80.0)),  # food_units weights
}

BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])
LLM_TOOK = pytest.mark.parametrize("llm_took", ["retracted", "corrected"])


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
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture
def parse(monkeypatch, no_food_search):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *llm_items, typed=True):
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(llm_items, typed))
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


@pytest.fixture
def parse_without_llm(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


# ---------- a correction changes the food it is about ----------

# text, then (name, unit, amount said first, amount eaten) of every food
CORRECTIONS = {
    "first-by-its-unit": ("김밥 2줄이랑 라면 1개 먹었어 아니 1줄", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "first-of-three-by-its-unit": ("피자 3조각이랑 샐러드 1접시랑 콜라 1캔 아니 2조각 먹었어",
                                   ("피자", "조각", 3, 2), ("샐러드", "접시", 1, 1), ("콜라", "캔", 1, 1)),
    "last-by-its-unit": ("김밥 2줄이랑 라면 1개 먹었어 아니 2개", ("김밥", "줄", 2, 2), ("라면", "개", 1, 2)),
    "first-by-name": ("김밥 2줄이랑 라면 1개 먹었어 아니 김밥 1줄", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "first-it-was": ("김밥 2줄이랑 라면 1개 먹었어 아 아니다 김밥 1줄이었어", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "last-it-was": ("김밥 2줄이랑 라면 2개 먹었어 아니 라면 1개였어", ("김밥", "줄", 2, 2), ("라면", "개", 2, 1)),
    "both-said-again": ("김밥 2줄이랑 라면 1개 먹었어 아니 김밥 1줄이랑 라면 2개", ("김밥", "줄", 2, 1), ("라면", "개", 1, 2)),
    "first-not-but": ("김밥 2줄이랑 라면 1개 먹었어. 아 김밥은 2줄이 아니라 1줄이야", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "last-not-but": ("김밥 2줄이랑 만두 8개 먹었어. 만두는 8개가 아니라 6개야", ("김밥", "줄", 2, 2), ("만두", "개", 8, 6)),
    "first-marker-last": ("김밥 2줄이랑 라면 1개 먹었어. 김밥은 1줄로 정정할게", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "last-marker-last": ("김밥 2줄이랑 만두 8개 먹었어. 만두 6개로 수정", ("김밥", "줄", 2, 2), ("만두", "개", 8, 6)),
    "marker-last-in-words": ("김밥 두 줄이랑 라면 하나 먹었어. 김밥은 한 줄로 정정할게", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    # 라면 is sold by 개 too, but it was just counted in 봉지 and 만두 in 개
    "first-by-the-unit-it-was-counted-in": ("만두 5개랑 라면 1봉지 먹었어 아니 6개", ("만두", "개", 5, 6), ("라면", "봉지", 1, 1)),
    # the same amount again cannot correct the first food, so it is about the last one
    "last-in-the-first-foods-unit": ("김밥 1인분이랑 라면 1개 아니 1인분 먹었어", ("김밥", "인분", 1, 1), ("라면", "인분", 1, 1)),
}
EVERY_CORRECTION = pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in CORRECTIONS.values()],
                                           ids=list(CORRECTIONS))


@BOTH_SCHEMAS
@LLM_TOOK
@EVERY_CORRECTION
def test_a_correction_changes_only_its_own_food(parse, text, foods, llm_took, typed):
    out = parse(text, *(_item(name, said if llm_took == "retracted" else eaten, unit)
                        for name, unit, said, eaten in foods), typed=typed)
    _assert_eaten(out, *((name, eaten, unit) for name, unit, _said, eaten in foods))


@EVERY_CORRECTION
def test_a_correction_adds_no_food_when_the_llm_is_down(parse_without_llm, text, foods):
    out = parse_without_llm(text)
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [(name, eaten, unit) for name, unit, _, eaten in foods]


@BOTH_SCHEMAS
def test_an_llm_that_lists_both_amounts_logs_the_food_once(parse, typed):
    out = parse("김밥 2줄이랑 라면 1개 먹었어 아니 김밥 1줄",
                _item("김밥", 2, "줄"), _item("라면", 1, "개"), _item("김밥", 1, "줄"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("라면", 1, "개"))


@LLM_TOOK
@pytest.mark.parametrize("correction, breakfast, lunch", [
    ("아침에 계란 1개", 1, 3), ("점심에 계란 4개", 2, 4), ("계란 4개", 2, 4),
], ids=["first-meal", "last-meal", "no-meal-named"])
def test_the_other_meal_of_the_same_food_is_kept(parse, correction, breakfast, lunch, llm_took):
    first, last = (2, 3) if llm_took == "retracted" else (breakfast, lunch)
    out = parse(f"아침에 계란 2개 먹고 점심에 계란 3개 먹었어 아니 {correction}",
                _item("계란", first, "개", meal_type="breakfast"), _item("계란", last, "개", meal_type="lunch"))
    _assert_eaten(out, ("계란", breakfast, "개"), ("계란", lunch, "개"))
    assert [i["meal_type"] for i in out] == ["breakfast", "lunch"]


@pytest.mark.parametrize("text", [
    "김밥 1줄이랑 라면 1개 먹었어 아니 김밥 1줄 더 먹었어",        # more, not instead
    "김밥 2줄 먹고 저녁에 김밥은 2줄 시켰어",                      # another meal, no marker
    "수정과 1잔이랑 약과 2개",                                     # 수정 inside a name
    "김밥 1줄이랑 라면 1개 아니면 2줄",                            # or
])
def test_other_statements_do_not_rewrite_the_text(text):
    assert diet_parser._corrected_text(text, ["김밥", "라면", "수정과", "약과"]) == text


def test_another_measure_of_the_last_food_is_not_the_first_food(parse):
    # 피자 is sold by 조각, so "아니 2조각" stays with the food right before the marker
    out = parse("만두 3개랑 피자 1판 아니 2조각 먹었어", _item("만두", 3, "개"), _item("피자", 1, "판"))
    _assert_eaten(out, ("만두", 3, "개"), ("피자", 2, "조각"))


def test_a_third_meal_after_the_marker_does_not_rewrite_the_first_two(parse):
    out = parse("아침에 계란 2개 먹고 점심에 계란 3개 먹었어 아니 저녁에 계란 1개도 먹었어",
                *(_item("계란", amount, "개", meal_type=meal)
                  for amount, meal in ((2, "breakfast"), (3, "lunch"), (1, "dinner"))))
    _assert_eaten(out, ("계란", 2, "개"), ("계란", 3, "개"), ("계란", 1, "개"))


@pytest.mark.parametrize("said, eaten", [
    (("삼겹살", 300, "g"), ("삼겹살", 2, "인분")), (("삼겹살", 2, "인분"), ("삼겹살", 2, "인분")),
], ids=["retracted", "corrected"])
def test_a_weighed_food_corrected_in_servings_leaves_the_other_meal(parse, said, eaten):
    out = parse("점심에 제육볶음 1인분 먹고 저녁에 삼겹살 300g 먹었어 아니 2인분 먹었어",
                _item("제육볶음", 1, "인분", meal_type="lunch"), _item(*said, meal_type="dinner"))
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [("제육볶음", 1, "인분"), eaten]


@LLM_TOOK
@pytest.mark.parametrize("correction", ["계란은 3개로 수정할게", "계란은 2개가 아니라 3개야"])
def test_a_food_logged_once_is_corrected_across_a_later_meal(parse, correction, llm_took):
    out = parse(f"아침에 계란 2개, 점심에 김밥 1줄 먹었어. {correction}",
                _item("계란", 2 if llm_took == "retracted" else 3, "개", meal_type="breakfast"),
                _item("김밥", 1, "줄", meal_type="lunch"))
    _assert_eaten(out, ("계란", 3, "개"), ("김밥", 1, "줄"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", [
    "김밥 2줄이랑 라면 1개 먹었어. 내일부터는 김밥 1줄로 바꿔야지",         # a plan
    "김밥 2줄이랑 라면 1개 먹었어. 아니 라면이 너무 먹고 싶었단 말이야",     # an excuse
    "김밥 2줄이랑 라면 1개 먹었어. 아니 라면은 진짜 못 먹겠다 너무 매워",    # a complaint
    "김밥 2줄이랑 라면 1개 먹었어. 아니 라면은 먹지 말걸 그랬어",            # regret
    "김밥 2줄이랑 라면 1개 먹었어 아니 1줄에 5천원이라니",                   # a price
], ids=["plan", "excuse", "complaint", "regret", "price"])
def test_talk_about_an_eaten_food_does_not_change_the_log(parse, text, typed):
    _assert_eaten(parse(text, _item("김밥", 2, "줄"), _item("라면", 1, "개"), typed=typed),
                  ("김밥", 2, "줄"), ("라면", 1, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text, taken_back, eaten", [
    ("김밥 1줄이랑 라면 1개 먹었어 아니 라면은 안 먹었어", ("라면", 1, "개"), [("김밥", 1, "줄")]),
    ("김밥 1줄이랑 라면 1개 먹었어 아니 김밥은 안 먹었어", ("김밥", 1, "줄"), [("라면", 1, "개")]),
    ("김밥 1줄이랑 라면 1개 아니 만두 5개 먹었어", ("라면", 1, "개"), [("김밥", 1, "줄"), ("만두", 5, "개")]),
    ("김밥 1줄이랑 라면 1개 먹었어. 라면이 아니라 만두 5개였어", ("라면", 1, "개"), [("김밥", 1, "줄"), ("만두", 5, "개")]),
    ("김밥 1줄이랑 라면 1개 먹었어 아니 김밥 말고 만두 5개", ("김밥", 1, "줄"), [("라면", 1, "개"), ("만두", 5, "개")]),
], ids=["last-not-eaten", "first-not-eaten", "last-swapped", "last-was-another", "first-swapped"])
def test_a_food_taken_back_is_dropped_and_the_others_stay(parse, text, taken_back, eaten, typed):
    order = sorted([taken_back, *eaten], key=lambda food: text.index(food[0]))
    _assert_eaten(parse(text, *(_item(*food) for food in order), typed=typed), *eaten)


@pytest.mark.parametrize("text", [
    "김밥 1줄이랑 라면 1개 먹었어 아니 만두 5개도 먹었어",         # one more food
    "김밥 1줄이랑 라면 1개 먹었어 아니 근데 만두 5개 진짜 맛있었어",  # an interjection
    "김밥 1줄이랑 라면 1개 먹고 저녁엔 라면 말고 만두 5개 먹었어",   # refused at another meal only
    "오늘은 김밥 1줄이랑 라면 1개. 아니 만두 5개까지 먹었네 ㅋㅋ",    # "even", after a full stop
    "오늘은 김밥 1줄이랑 라면 1개. 아니 만두 5개가 왜 이렇게 맛있어",  # an interjection after a full stop
])
def test_a_marker_that_takes_nothing_back_keeps_every_food(parse, text):
    foods = [("김밥", 1, "줄"), ("라면", 1, "개"), ("만두", 5, "개")]
    _assert_eaten(parse(text, *(_item(*food) for food in foods)), *foods)


# ---------- the eater's own amounts out of an order ----------

@BOTH_SCHEMAS
def test_an_order_listed_next_to_the_own_amounts_is_not_eaten_too(parse, typed):
    out = parse("피자 1판이랑 콜라 2캔 시켜서 나는 피자 2조각이랑 콜라 1캔 먹었어",
                _item("피자", 1, "판"), _item("콜라", 2, "캔"), _item("피자", 2, "조각"), _item("콜라", 1, "캔"), typed=typed)
    _assert_eaten(out, ("피자", 2, "조각"), ("콜라", 1, "캔"))


@pytest.mark.parametrize("text, eaten", [
    ("피자 1판이랑 콜라 2캔 시켜서 나는 피자 2조각이랑 콜라 1캔 먹었어", [("피자", 2, "조각"), ("콜라", 1, "캔")]),
    ("만두 10개랑 김밥 2줄 시켜서 만두는 3개 남겼어", [("만두", 7, "개"), ("김밥", 2, "줄")]),
    ("김밥 1줄이랑 만두 10개 중 4개 먹었어", [("김밥", 1, "줄"), ("만두", 4, "개")]),
], ids=["own-amounts", "leftover", "out-of"])
def test_the_fallback_logs_the_eaten_part_once(parse_without_llm, text, eaten):
    out = parse_without_llm(text)
    assert [(i["food_name"], pytest.approx(i["amount"]), i["unit"]) for i in out] == eaten


@BOTH_SCHEMAS
@pytest.mark.parametrize("took", [10, 4], ids=["order", "part"])
@pytest.mark.parametrize("text, first", [
    ("만두 10개 중 4개랑 김밥 1줄 먹었어", "만두"),
    ("김밥 1줄이랑 만두 10개 중에 4개 먹었어", "김밥"),
    ("김밥 1줄이랑 만두 10개 시켜서 나 4개 친구 6개 먹었어", "김밥"),
    ("김밥 1줄이랑 만두 10개 시켜서 친구 6개 나 4개 먹었어", "김밥"),
], ids=["first", "last", "me-then-friend", "friend-then-me"])
def test_the_eaters_count_out_of_a_total(parse, text, first, took, typed):
    foods = {"만두": ("만두", took, "개"), "김밥": ("김밥", 1, "줄")}
    names = [first, *(name for name in foods if name != first)]
    out = parse(text, *(_item(*foods[name]) for name in names), typed=typed)
    foods["만두"] = ("만두", 4, "개")
    _assert_eaten(out, *(foods[name] for name in names))


@pytest.mark.parametrize("fate", ["동생 주고", "냉동실에 넣어두고"])
def test_a_count_not_said_to_be_eaten_is_not_the_eaters_part(parse, fate):
    out = parse(f"만두 10개 중 3개는 {fate} 김밥 1줄 먹었어", _item("만두", 10, "개"), _item("김밥", 1, "줄"))
    assert out[0]["amount"] != pytest.approx(3)


@BOTH_SCHEMAS
@pytest.mark.parametrize("took", [10, 8], ids=["order", "part"])
@pytest.mark.parametrize("rest", ["만두 10개 중 2개 빼고 다 먹었어", "만두 10개 시켜서 2개는 못 먹었어",
                                  "만두 10개 시켜서 나는 2개는 안 먹었어"], ids=["except", "could-not", "did-not"])
def test_a_count_not_eaten_is_taken_off_its_own_food_only(parse, rest, took, typed):
    out = parse(f"김밥 1줄이랑 {rest}", _item("김밥", 1, "줄"), _item("만두", took, "개"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("만두", 8, "개"))


def test_not_even_one_is_still_nothing(parse):
    out = parse("김밥 1줄 먹고 콜라 2캔 시켰는데 1캔도 안 마셨어", _item("김밥", 1, "줄"), _item("콜라", 2, "캔"))
    _assert_eaten(out, ("김밥", 1, "줄"))


def test_what_the_table_ate_and_left_is_still_shared(parse):
    out = parse("셋이서 만두 20개 중 15개 먹고 5개 남겼어", _item("만두", 20, "개"))
    _assert_eaten(out, ("만두", 5, "개"))


def test_what_another_person_left_is_not_taken_off(parse):
    out = parse("나는 만두 10개 다 먹었는데 동생은 만두 3개 남겼어", _item("만두", 10, "개"))
    _assert_eaten(out, ("만두", 10, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("each", ["1인당 5조각씩", "5조각씩"])
def test_the_eaters_own_count_wins_over_the_count_per_head(parse, each, typed):
    out = parse(f"셋이서 피자 2판 시켜서 {each} 나눴는데 나는 3조각만 먹었어", _item("피자", 2, "판"), typed=typed)
    _assert_eaten(out, ("피자", 3, "조각"))


@pytest.mark.parametrize("text", [
    "셋이서 피자 2판 시켜서 1인당 3조각씩, 만두 9개는 나눠 먹었어",
    "셋이서 피자 2판 시켜서 1인당 피자 3조각, 만두 9개는 나눠 먹었어",
], ids=["closed-by-each", "said-to-be-shared"])
def test_a_shared_dish_after_a_count_per_head_is_divided(parse, text):
    out = parse(text, _item("피자", 2, "판"), _item("만두", 9, "개"))
    _assert_eaten(out, ("피자", 3, "조각"), ("만두", 3, "개"))


def test_a_clock_time_after_na_is_no_portion(parse):
    out = parse("나 7시에 피자 1판 먹었어. 셋이서 나눠 먹음", _item("피자", 1, "판"))
    _assert_eaten(out, ("피자", 0.3333, "판"))


@pytest.mark.parametrize("ordered", ["시켜 먹고", "시켜서 먹고", "시켰고"])
def test_the_same_food_ordered_at_another_meal_is_kept(parse, ordered):
    out = parse(f"점심에 김밥 2줄 {ordered} 저녁에 내가 싼 김밥 1줄 먹었어",
                _item("김밥", 2, "줄", meal_type="lunch"), _item("김밥", 1, "줄", meal_type="dinner"))
    _assert_eaten(out, ("김밥", 2, "줄"), ("김밥", 1, "줄"))


def test_a_longer_name_that_is_logged_itself_does_not_vouch_for_the_short_one(parse):
    # the text counts two 김밥; "1줄" belongs to 참치김밥, which is another food
    out = parse("참치김밥 1줄이랑 김밥 2줄 먹었어",
                {**_item("김밥", 1, "줄"), "food_name": "참치김밥"}, _item("김밥", 1, "줄"))
    assert [(i["food_name"], i["amount"]) for i in out] == [("참치김밥", 1), ("김밥", 2)]


def test_a_price_per_head_does_not_make_the_dishes_individual(parse):
    out = parse("셋이서 1인당 5천원 내고 만두 9개랑 피자 1판 먹었어", _item("만두", 9, "개"), _item("피자", 1, "판"))
    _assert_eaten(out, ("만두", 3, "개"), ("피자", 0.3333, "판"))


def test_a_food_delivered_and_eaten_earlier_is_no_order(parse):
    out = parse("김밥 2줄 시켜 먹고 라면 1개 끓였는데 나는 김밥 1줄이랑 같이 먹었어",
                _item("김밥", 2, "줄"), _item("라면", 1, "개"), _item("김밥", 1, "줄"))
    _assert_eaten(out, ("김밥", 2, "줄"), ("라면", 1, "개"), ("김밥", 1, "줄"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", [
    "셋이서 피자 2판이랑 콜라 3캔 시켰는데 나는 피자 2조각, 콜라 1캔 먹었어",
    "셋이서 피자 2판이랑 콜라 3캔 시켰는데 나는 피자 3조각이랑 콜라 1캔 아니 피자 2조각 먹었어",
    "셋이서 피자 2판이랑 콜라 3캔 시켰는데 나는 피자 3조각이랑 콜라 1캔 아니 2조각 먹었어",
], ids=["stated", "corrected-by-name", "corrected-by-unit"])
def test_own_amounts_of_two_dishes_replace_the_order(parse, text, typed):
    out = parse(text, _item("피자", 2, "판"), _item("콜라", 3, "캔"), typed=typed)
    _assert_eaten(out, ("피자", 2, "조각"), ("콜라", 1, "캔"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("took", ["order", "part"])
@pytest.mark.parametrize("text, foods", [
    ("만두 10개랑 김밥 2줄 먹었는데 만두는 3개 남겼어", (("만두", 10, 7, "개"), ("김밥", 2, 2, "줄"))),
    ("김밥 2줄이랑 만두 10개 시켜서 만두 3개 남겼어", (("김밥", 2, 2, "줄"), ("만두", 10, 7, "개"))),
    ("김밥 2줄이랑 만두 10개 먹었는데 만두는 3개 남겼어", (("김밥", 2, 2, "줄"), ("만두", 10, 7, "개"))),
], ids=["first", "last", "last-after-but"])
def test_a_left_count_is_taken_off_the_food_it_names_again(parse, text, foods, took, typed):
    out = parse(text, *(_item(name, order if took == "order" else eaten, unit) for name, order, eaten, unit in foods),
                typed=typed)
    _assert_eaten(out, *((name, eaten, unit) for name, _order, eaten, unit in foods))


# ---------- a count per person ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("each", ["1인당", "한 명당", "한 사람당", "인당"])
def test_a_count_per_head_out_of_an_order(parse, each, typed):
    out = parse(f"셋이서 피자 2판 시켜서 {each} 3조각씩 먹었어", _item("피자", 2, "판"), typed=typed)
    _assert_eaten(out, ("피자", 3, "조각"))


@BOTH_SCHEMAS
def test_a_count_per_head_of_two_dishes(parse, typed):
    out = parse("셋이서 피자 2판이랑 콜라 3캔 시켜서 1인당 피자 3조각이랑 콜라 1캔씩 먹었어",
                _item("피자", 2, "판"), _item("콜라", 3, "캔"), typed=typed)
    _assert_eaten(out, ("피자", 3, "조각"), ("콜라", 1, "캔"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("people", [1, 2], ids=["per-person", "total"])
@pytest.mark.parametrize("each", ["각자", "1인당"])
def test_a_per_person_word_covers_every_food_after_it(parse, each, people, typed):
    # without 각자 / 1인당 the first roll may be the shared one, so that wording is not pinned here
    out = parse(f"둘이서 {each} 김밥 1줄이랑 라면 1개씩 먹었어",
                _item("김밥", people, "줄"), _item("라면", people, "개"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("라면", 1, "개"))


def test_each_does_not_cover_a_dish_ordered_for_the_table(parse):
    out = parse("둘이서 피자 1판이랑 콜라 1캔씩 먹었어", _item("피자", 1, "판"), _item("콜라", 1, "캔"))
    _assert_eaten(out, ("피자", 0.5, "판"), ("콜라", 1, "캔"))
