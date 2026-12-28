"""Which meal a food is logged under (public `parse_diet_log`, synthetic logs only).

A meal word labels a food only when something was eaten at that meal. It does not when the meal was skipped or
taken back, when it only dates something else, or when 중식 is Chinese food. The LLM is a stub and every food
search is off. Each case runs typed, legacy and with the model unavailable, unless the regex parser cannot name
its foods cleanly (food names are another scope).

Conventions pinned here:
  - None means "the text does not say": a wrong label is never swapped for a guess;
  - an LLM label is replaced only when its meal word labels no food in the text. Any other label stays;
  - amounts, units and names never depend on the meal.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

B, L, D, S = "breakfast", "lunch", "dinner", "snack"
MACROS = {"protein_g": 8.0, "carbs_g": 40.0, "fat_g": 9.0}
BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])


def _item(name, amount, unit, meal=None, **extra):
    return {"food_name": name, "amount": amount, "unit": unit, "meal_type": meal, "time_of_day": None, **MACROS, **extra}


def _logged(out):
    return [(i["food_name"], i["amount"], i["unit"], i["meal_type"]) for i in out]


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
        answer = (LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **item}) for item in llm_items])
                  if typed else {"items": [dict(item) for item in llm_items]})
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


@pytest.fixture
def parse_without_llm(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


# ---------- a meal word that labels no food ----------

GIMBAP, RAMEN, JJAJANG = ("김밥", 1, "줄"), ("라면", 1, "개"), ("짜장면", 1, "그릇")
SALAD, EGGS, CHICKEN = ("샐러드", 1, "접시"), ("계란", 2, "개"), ("치킨", 2, "조각")

# text, the label a reader of the wrong meal word gives, then (food, right meal)
WRONG_WORD = {
    # skipped
    "starved": ("아침은 굶고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "did-not-eat": ("아침 안 먹고 점심에 김밥 1줄이랑 라면 1개 먹었어", B, (GIMBAP, L), (RAMEN, L)),
    "two-skipped": ("아침 점심 다 굶고 저녁에 김밥 1줄 먹었어", B, (GIMBAP, D)),
    "skipped-dinner-late-snack": ("저녁은 굶고 야식으로 라면 1개 먹었어", D, (RAMEN, S)),
    "x-in-a-list": ("아침: X\n점심: 김밥 1줄\n저녁: 샐러드 1접시", B, (GIMBAP, L), (SALAD, D)),
    "left-empty-in-a-list": ("아침:\n점심: 김밥 1줄", B, (GIMBAP, L)),
    "skipped-and-nothing-else-named": ("아침은 굶고 김밥 1줄 먹었어", B, (GIMBAP, None)),
    # taken back
    "not-this-meal": ("아침 말고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "slip-of-the-tongue": ("아침에 아니 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "corrected-afterwards": ("아침에 김밥 1줄 먹었어. 아니다 점심에 먹었어", B, (GIMBAP, L)),
    "denied-in-brackets": ("점심에 김밥 1줄 먹었어 (아침 아님)", B, (GIMBAP, L)),
    # only mentioned
    "worked-out-first": ("아침에 운동하고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "refused-one-food-there": ("아침에 빵 안 먹고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "worked-out-later": ("김밥 1줄 먹고 저녁에 운동했어", D, (GIMBAP, None)),
    "evening-snack": ("저녁에 야식으로 라면 1개 먹었어", D, (RAMEN, S)),
    "had-another-meal-first": ("아침 먹고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "came-late": ("아침에 지각해서 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "resisted-a-snack": ("야식 먹고 싶었는데 참고 아침에 계란 2개 먹었어", S, (EGGS, B)),
    "no-dinner-today": ("김밥 1줄 먹었고 저녁은 안 먹는다", D, (GIMBAP, None)),
    "late-snack-for-dinner": ("저녁 대신에 야식으로 라면 1개 먹었어", D, (RAMEN, S)),
    "not-a-snack": ("간식 말고 저녁으로 샐러드 1접시 먹었어", S, (SALAD, D)),
    "chinese-under-a-heading": ("저녁: 중식 짜장면 1그릇", L, (JJAJANG, D)),
    "chinese-in-a-list": ("점심: 굶음\n저녁: 중식 짜장면 1그릇", L, (JJAJANG, D)),
    "skipped-in-an-aside": ("점심에 샐러드 1접시 (아침은 굶음)", B, (SALAD, L)),
    "slept-in": ("아침은 늦잠 자느라 못 먹고 저녁에 라면 1개 먹었어", B, (RAMEN, D)),
    # 중식: Chinese food
    "chinese-for-dinner": ("저녁에 중식으로 짜장면 1그릇 먹었어", L, (JJAJANG, D)),
    "had-chinese-at-dinner": ("저녁에 중식 먹었어 짜장면 1그릇", L, (JJAJANG, D)),
    "chinese-dish-eaten-at-dinner": ("중식 짜장면 1그릇 저녁에 먹었어", L, (JJAJANG, D)),
    "ordered-chinese": ("중식 시켜서 짜장면 1그릇 먹었어", L, (JJAJANG, None)),
    "likes-chinese": ("중식 좋아해서 저녁에 짜장면 1그릇 먹었어", L, (JJAJANG, D)),
}
EVERY_WRONG_WORD = pytest.mark.parametrize("text, wrong, foods", [(t, w, foods) for t, w, *foods in WRONG_WORD.values()],
                                           ids=list(WRONG_WORD))

# The regex parser takes other words of these for food ("배고파서 계란"), so without an LLM only the meal is checked.
WRONG_WORD_LLM = {
    "big-breakfast": ("아침을 많이 먹어서 점심은 샐러드 1접시만 먹었어", B, (SALAD, L)),
    "worked-out-at-lunch": ("점심시간에 운동하고 저녁에 김밥 1줄 먹었어", L, (GIMBAP, D)),
    "starved-the-night-before": ("저녁은 굶고 아침에 배고파서 계란 2개 먹었어", D, (EGGS, B)),
    "meant-as-a-snack": ("간식으로 먹으려던 샐러드 1접시 저녁으로 먹었어", S, (SALAD, D)),
    "will-skip-dinner": ("김밥 1줄 먹었고 저녁은 안 먹을 예정이야", D, (GIMBAP, None)),
    "missed-breakfast": ("조식 놓치고 중식 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "no-time-for-coffee": ("아침에 커피도 못 마시고 점심에 샐러드 1접시 먹었어", B, (SALAD, L)),
    "it-was-not-lunch": ("점심 먹은 게 아니라 저녁에 김밥 1줄 먹었어", L, (GIMBAP, D)),
    "chinese-place-at-dinner": ("중식 맛집 가서 저녁에 짜장면 1그릇 먹었어", L, (JJAJANG, D)),
    "dinner-menu-was-chinese": ("저녁 메뉴는 중식, 짜장면 1그릇 먹었어", L, (JJAJANG, D)),
    "none-in-a-list": ("아침 - 없음, 점심 - 김밥 1줄", B, (GIMBAP, L)),
    "too-busy": ("아침은 바빠서 못 먹었고 점심으로 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "passed-over": ("점심은 거르고 저녁에 샐러드 1접시 먹었어", L, (SALAD, D)),
    "jumped-over": ("아침 건너뛰고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "did-not-in-long": ("아침을 먹지 않고 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "not-but": ("아침이 아니라 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "not-but-afterwards": ("아침에 김밥 1줄 먹었어. 아침이 아니라 점심이었어", B, (GIMBAP, L)),
    "asked-to-change": ("아침에 김밥 1줄 먹었어. 점심으로 수정해줘", B, (GIMBAP, L)),
    "hungry-since": ("아침부터 배고파서 점심에 김밥 1줄 먹었어", B, (GIMBAP, L)),
    "leftovers": ("저녁에 먹다 남은 치킨 2조각을 아침에 먹었어", D, (CHICKEN, B)),
    "bought-earlier": ("아침에 사둔 김밥 1줄 점심에 먹었어", B, (GIMBAP, L)),
    "chinese-restaurant": ("중식당에서 짜장면 1그릇 먹었어", L, (JJAJANG, None)),
    "chinese-restaurant-at-dinner": ("저녁에 친구랑 중식집에서 짜장면 1그릇 먹었어", L, (JJAJANG, D)),
    "a-word-inside-a-product": ("점심에 김밥 1줄이랑 건강보조식품 1알 먹었어", B, (GIMBAP, L), (("건강보조식품", 1, "알"), L)),
    "a-meal-inside-instant-food": ("즉석식품 1개 먹었어", D, (("즉석식품", 1, "개"), None)),
    "a-brand-named-morning": ("점심에 아침햇살 1병 마셨어", B, (("아침햇살", 1, "병"), L)),
}
EVERY_WRONG_LABEL = pytest.mark.parametrize(
    "text, wrong, foods", [(t, w, foods) for t, w, *foods in (*WRONG_WORD.values(), *WRONG_WORD_LLM.values())],
    ids=[*WRONG_WORD, *WRONG_WORD_LLM])


@BOTH_SCHEMAS
@EVERY_WRONG_LABEL
def test_a_label_from_the_wrong_meal_word_is_replaced(parse, text, wrong, foods, typed):
    out = parse(text, *(_item(*food, wrong) for food, _meal in foods), typed=typed)
    assert _logged(out) == [(*food, meal) for food, meal in foods]


@BOTH_SCHEMAS
@EVERY_WRONG_LABEL
def test_a_right_label_stays(parse, text, wrong, foods, typed):
    out = parse(text, *(_item(*food, meal) for food, meal in foods), typed=typed)
    assert _logged(out) == [(*food, meal) for food, meal in foods]


@EVERY_WRONG_WORD
def test_the_regex_parser_reads_the_meal_that_was_eaten(parse_without_llm, text, wrong, foods):
    assert _logged(parse_without_llm(text)) == [(*food, meal) for food, meal in foods]


@pytest.mark.parametrize("text, meal", [(t, foods[0][1]) for t, _w, *foods in WRONG_WORD_LLM.values()], ids=list(WRONG_WORD_LLM))
def test_the_regex_parser_labels_a_loosely_named_food(parse_without_llm, text, meal):
    out = parse_without_llm(text)
    food = next(i for i in out if i["amount"] is not None)
    assert food["meal_type"] == meal


# ---------- several meals ----------

SEVERAL_MEALS = {
    "one-list": ("아침에 계란 2개, 점심에 김밥 1줄, 저녁에 샐러드 1접시 먹었어", (EGGS, B), (GIMBAP, L), (SALAD, D)),
    "one-line-each": ("아침: 계란 2개\n점심: 김밥 1줄\n간식: 라면 1개", (EGGS, B), (GIMBAP, L), (RAMEN, S)),
    "foods-before-their-meal": ("계란 2개 아침에 먹고 김밥 1줄 점심에 먹었어", (EGGS, B), (GIMBAP, L)),
    "meal-in-brackets": ("김밥 1줄 (점심), 샐러드 1접시 (저녁)", (GIMBAP, L), (SALAD, D)),
    "goes-on-at-the-same-meal": ("아침에 계란 2개 먹고 샐러드 1접시 먹었어. 점심에 김밥 1줄 먹었어", (EGGS, B), (SALAD, B), (GIMBAP, L)),
    "one-skipped-in-between": ("아침에 계란 2개 먹고 점심은 굶고 저녁에 김밥 1줄 먹었어", (EGGS, B), (GIMBAP, D)),
    "canteen-words": ("조식 계란 2개, 중식 짜장면 1그릇, 석식 샐러드 1접시", (EGGS, B), (JJAJANG, L), (SALAD, D)),
    "same-food-twice": ("아침에 계란 2개 먹고 점심에 계란 3개 먹었어", (EGGS, B), (("계란", 3, "개"), L)),
    "bare-words-without-commas": ("점심 김밥 1줄 저녁 라면 1개", (GIMBAP, L), (RAMEN, D)),
    "later-meal-first": ("저녁 7시 김밥 1줄, 아침 8시 계란 2개", (GIMBAP, D), (EGGS, B)),
    "workout-before-breakfast": ("아침에 운동하고 계란 2개 먹고 점심은 김밥 1줄 먹었어", (EGGS, B), (GIMBAP, L)),
    "same-food-three-times": ("아침엔 계란 2개, 점심엔 계란 2개, 저녁엔 계란 2개", (EGGS, B), (EGGS, L), (EGGS, D)),
    "last-one-skipped": ("아침 계란 2개, 점심 샐러드 1접시, 저녁 안 먹음", (EGGS, B), (SALAD, L)),
    "meal-after-its-verb": ("김밥 1줄 먹었어 점심에, 저녁엔 샐러드 1접시 먹었어", (GIMBAP, L), (SALAD, D)),
    "lunch-box-for-breakfast": ("점심 도시락 1개 아침에 먹고 저녁에 김밥 1줄 먹었어", (("도시락", 1, "개"), B), (GIMBAP, D)),
    "added-after-aniy": ("점심에 김밥 1줄 먹었어 아니 저녁에 라면 1개도 먹었어", (GIMBAP, L), (RAMEN, D)),
    "meal-after-a-comma": ("샐러드 1접시, 아침에 먹고 점심에 김밥 1줄 먹었어", (SALAD, B), (GIMBAP, L)),
    "at-another-hour": ("아침에 계란 2개 먹었어. 3시에 라면 1개 먹었어. 저녁에 샐러드 1접시 먹었어", (EGGS, B), (RAMEN, None), (SALAD, D)),
    "skipped-said-last": ("저녁에 김밥 1줄 먹었고 아침은 안 먹었어", (GIMBAP, D)),
}
EVERY_LIST = pytest.mark.parametrize("text, foods", [(t, foods) for t, *foods in SEVERAL_MEALS.values()], ids=list(SEVERAL_MEALS))


@EVERY_LIST
def test_the_regex_parser_gives_each_food_its_own_meal(parse_without_llm, text, foods):
    assert _logged(parse_without_llm(text)) == [(*food, meal) for food, meal in foods]


@BOTH_SCHEMAS
@EVERY_LIST
def test_the_meals_an_llm_assigned_are_kept(parse, text, foods, typed):
    out = parse(text, *(_item(*food, meal) for food, meal in foods), typed=typed)
    assert _logged(out) == [(*food, meal) for food, meal in foods]


# ---------- what must not change ----------

ONE_MEAL = {
    "lunch-in-canteen-words": ("중식으로 김밥 1줄 먹었어", GIMBAP, L),
    "lunch-as-a-heading": ("중식: 짜장면 1그릇", JJAJANG, L),
    "eaten-as-lunch": ("김밥 1줄 중식으로 먹음", GIMBAP, L),
    "skipped-then-canteen-lunch": ("아침은 굶고 중식 김밥 1줄 먹었어", GIMBAP, L),
    "gave-in": ("저녁은 굶으려다 김밥 1줄 먹었어", GIMBAP, D),
    "served-as-lunch": ("중식으로 나온 김밥 1줄 먹었어", GIMBAP, L),
    "canteen-lunch": ("회사 중식 먹었어, 김밥 1줄", GIMBAP, L),
    "after-lunch": ("점심 먹고 라면 1개 먹었어", RAMEN, L),
    "after-the-evening-workout": ("샐러드 1접시 먹었어 저녁에 운동하고 나서", SALAD, D),
    "had-to-eat": ("저녁을 안 먹을 수 없어서 김밥 1줄 먹었어", GIMBAP, D),
    "chinese-at-lunch": ("점심에 중식 먹었어 짜장면 1그릇", JJAJANG, L),
    "nearly-starved": ("점심 굶을 뻔했는데 김밥 1줄 먹었어", GIMBAP, L),
    "not-that-i-did-not": ("저녁 안 먹은 건 아니고 김밥 1줄 먹었어", GIMBAP, D),
    "could-not-resist": ("아침에 못 참고 라면 1개 먹었어", RAMEN, B),
    "without-a-drink": ("점심에 콜라 없이 김밥 1줄 먹었어", GIMBAP, L),
    "hungry-that-evening": ("저녁에 배고파서 라면 1개 먹었어", RAMEN, D),
    "did-not-skip": ("아침 안 굶고 계란 2개 먹었어", EGGS, B),
    "ate-little": ("아침은 많이 안 먹었어 계란 2개", EGGS, B),
    "refused-one-food": ("아침에 콜라 안 마시고 계란 2개 먹었어", EGGS, B),
    "on-an-empty-stomach": ("아침 공복에 계란 2개 먹었어", EGGS, B),
    "worked-out-then-ate": ("아침에 운동하고 계란 2개 먹었어", EGGS, B),
    "instead-of-dinner": ("저녁 대신 샐러드 1접시 먹었어", SALAD, D),
    "before-dinner": ("저녁 먹기 전에 김밥 1줄 먹었어", GIMBAP, D),
    "after-its-food": ("김밥 1줄 점심에 먹었어", GIMBAP, L),
    "snack-word": ("간식 샐러드 1접시", SALAD, S),
}
EVERY_LOOKALIKE = pytest.mark.parametrize("text, food, meal", list(ONE_MEAL.values()), ids=list(ONE_MEAL))


@BOTH_SCHEMAS
@EVERY_LOOKALIKE
def test_a_meal_that_was_eaten_keeps_its_label(parse, text, food, meal, typed):
    assert _logged(parse(text, _item(*food, meal), typed=typed)) == [(*food, meal)]


@EVERY_LOOKALIKE
def test_a_meal_that_was_eaten_is_read_without_an_llm(parse_without_llm, text, food, meal):
    assert {i["meal_type"] for i in parse_without_llm(text)} == {meal}


@BOTH_SCHEMAS
@pytest.mark.parametrize("text, llm_meal", [
    ("아침 겸 점심으로 김밥 1줄 먹었어", B), ("아침 겸 점심으로 김밥 1줄 먹었어", L),
    ("점심 아니면 저녁에 김밥 1줄 먹었어", D),
    ("김밥 1줄 먹었어", L),                         # no meal word: the LLM had another reason
    ("저녁은 굶고 밤 11시에 김밥 1줄 먹었어", S),    # not the label of the skipped meal
    ("아침은 굶고 점심에 김밥 1줄 먹었어", None),
])
def test_an_open_question_is_left_to_the_llm(parse, text, llm_meal, typed):
    assert _logged(parse(text, _item(*GIMBAP, llm_meal), typed=typed)) == [(*GIMBAP, llm_meal)]


@pytest.mark.parametrize("text", [
    "아침 겸 점심으로 김밥 1줄 먹었어", "점심 아니면 저녁에 김밥 1줄 먹었어",
    "점심에 샐러드 1접시 먹고 저녁은 굶었어. 김밥 1줄 먹었어",
])
def test_the_regex_parser_does_not_guess_between_meals(parse_without_llm, text):
    # the regex parser may keep 겸 / 아니면 in front of the name
    assert [i["meal_type"] for i in parse_without_llm(text) if i["food_name"].endswith("김밥")] == [None]


@BOTH_SCHEMAS
@pytest.mark.parametrize("text, food, llm_meal, meal", [
    ("아침은 굶고 점심에 라멘 1그릇 먹었어", ("일본라면", 1, "그릇"), B, L),
    # it may well be the bread of the morning
    ("아침에 식빵 챙겨서 점심에 김밥 1줄 먹었어", ("토스트", 1, "개"), B, B),
], ids=["skipped", "only-mentioned"])
def test_a_food_the_llm_renamed(parse, text, food, llm_meal, meal, typed):
    assert _logged(parse(text, _item(*food, llm_meal), typed=typed)) == [(*food, meal)]


def test_a_food_the_llm_missed_gets_the_meal_that_was_eaten(parse):
    assert _logged(parse("아침은 굶고 점심에 김밥 1줄 먹었어", typed=False)) == [(*GIMBAP, L)]


# ---------- other fields ----------

def test_a_food_refused_at_one_meal_is_not_brought_back_by_its_label(parse_without_llm):
    assert _logged(parse_without_llm("점심엔 콜라 안 마셨고 저녁에 콜라 1캔 마셨어")) == [("콜라", 1, "캔", D)]


@pytest.mark.parametrize("text, meal, clock", [
    ("아침은 굶고 저녁 7시에 김밥 1줄 먹었어", D, "19:00"),
    ("저녁은 굶고 9시에 야식으로 김밥 1줄 먹었어", S, "21:00"),  # the evening still tells the hour
    ("아침 8시에 김밥 1줄 먹었어", B, "08:00"),
])
def test_the_hour_follows_the_meal_that_was_eaten(parse_without_llm, text, meal, clock):
    assert [(i["meal_type"], i["time_of_day"]) for i in parse_without_llm(text) if i["food_name"] == "김밥"] == [(meal, clock)]


@BOTH_SCHEMAS
def test_the_parts_of_a_set_follow_its_main_dish(parse, typed):
    out = parse("점심은 굶고 저녁에 생선까스 정식 1인분 먹었어", _item("생선까스 정식", 1, "인분", L), typed=typed)
    assert [(i["food_name"], i["meal_type"]) for i in out] == [("생선까스", D), ("쌀밥", D)]


@BOTH_SCHEMAS
@EVERY_WRONG_LABEL
def test_only_the_meal_changes(parse, text, wrong, foods, typed):
    """The same answer without a meal gives the same names, portions and nutrition."""
    labelled, unlabelled = (parse(text, *(_item(*food, meal) for food, _right in foods), typed=typed) for meal in (wrong, None))
    assert [{**i, "meal_type": None} for i in labelled] == [{**i, "meal_type": None} for i in unlabelled]


@pytest.mark.parametrize("text", [
    "아침 점심 " * 100 + "김밥 1줄 먹었어", "아침에 " + "가" * 1500 + " 점심에 김밥 1줄 먹었어",
    "아침에 " + "바빠서 " * 200 + "점심에 김밥 1줄 먹었어", "중식 김밥 1줄 저녁 " * 25,
], ids=["meals", "long-word", "reasons", "lists"])
def test_a_long_repetitive_log_is_read_in_reasonable_time(parse, text):
    began = time.perf_counter()
    parse(text, _item(*GIMBAP, B))
    assert time.perf_counter() - began < 3.0


@BOTH_SCHEMAS
def test_the_public_fields_are_unchanged(parse, typed):
    out = parse("아침은 굶고 점심에 김밥 1줄 먹었어", _item(*GIMBAP, B), typed=typed)
    assert set(out[0]) == {"food_name", "amount", "unit", "protein_g", "carbs_g", "fat_g", "kcal", "source", "meal_type",
                           "time_of_day"}
