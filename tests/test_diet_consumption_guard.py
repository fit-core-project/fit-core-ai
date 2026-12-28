"""Only what the user actually ate is logged, in the amount they ate (public `parse_diet_log` only).

The LLM is a stub and every food search is off, so each result comes from the post-LLM rules.

Conventions pinned here:
  - the stub's macros always describe the amount/unit it returns. "llm-order-total" is the whole
    order; "llm-already-consumed" is the eater's part. Both must end at the same nutrition, so a
    portion is never scaled twice;
  - explicit consumption ("나는 2조각", "1/4만") wins over the order size and over sharing;
  - an explicit personal count replaces amount/unit. For fractions and sharing only the nutrition is
    checked: today's output keeps the ordered amount there.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ZERO = (0.0, 0.0, 0.0)
COLA_CAN = (0.0, 37.6, 0.0)
PIZZA_PAN = (80.0, 240.0, 80.0)          # one 950 g pan
TWO_SLICES = 2 * 120.0 / 950.0           # food_units: 조각 = 120 g, 판 = 950 g

BOTH_LLM_SHAPES = pytest.mark.parametrize(
    "already_consumed", [False, True], ids=["llm-order-total", "llm-already-consumed"])


def _item(name, amount=None, unit=None, macros=(10.0, 30.0, 8.0), meal_type=None):
    return {"food_name": name, "amount": amount, "unit": unit, "meal_type": meal_type,
            "time_of_day": None, **dict(zip(MACRO_KEYS, macros))}


def _times(macros, factor):
    return tuple(round(value * factor, 1) for value in macros)


def _names(items):
    return [item["food_name"] for item in items]


def _portion(item):
    return item["amount"], item["unit"]


def _assert_macros(item, expected):
    # 3%: a pan may be converted by weight (240/950) or by slice count (2/8)
    for key, value in zip(MACRO_KEYS, expected):
        assert item[key] == pytest.approx(value, rel=0.03, abs=0.15), (item["food_name"], key)


class _StubLLM:
    """No `__ror__`, so parse_diet_log calls `invoke` directly instead of building a chain."""

    def __init__(self, items):
        self._items = items

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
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

    # parse_diet_log swallows errors and falls back to the regex parser; surface them instead, so a
    # broken LLM path cannot look like a passing (or merely wrong) result.
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *llm_items):
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: _StubLLM(llm_items))
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


# ---------- negated / planned / excluded foods ----------

@pytest.mark.parametrize("text, eaten, not_eaten", [
    ("김치찌개 1인분 먹고 콜라는 안 마셨어", _item("김치찌개", 1, "인분"), _item("콜라", 1, "캔", COLA_CAN)),
    ("제육볶음 1인분 먹었는데 밥은 못 먹었어", _item("제육볶음", 1, "인분"), _item("밥", 1, "공기", (5.0, 60.0, 0.6))),
    ("라떼 말고 아메리카노 1잔 마셨어", _item("아메리카노", 1, "잔", ZERO), _item("라떼", 1, "잔")),
    ("치킨 대신 샐러드 1접시 먹었어", _item("샐러드", 1, "접시"), _item("치킨", 1, "인분", (57.0, 27.0, 45.0))),
    ("버섯 빼고 김치찌개 1인분 먹었어", _item("김치찌개", 1, "인분"), _item("버섯", None, None, (3.0, 5.0, 0.3))),
    ("밥 없이 제육볶음 1인분만 먹었어", _item("제육볶음", 1, "인분"), _item("밥", 1, "공기", (5.0, 60.0, 0.6))),
    ("점심에 김밥 1줄 먹었고 저녁엔 치킨 먹을 예정이야", _item("김밥", 1, "줄"), _item("치킨", 1, "인분", (57.0, 27.0, 45.0))),
    ("마라탕 먹고 싶었는데 김치찌개 1인분 먹었어", _item("김치찌개", 1, "인분"), _item("마라탕", 1, "인분", (30.0, 50.0, 40.0))),
    ("떡볶이 시키려다가 참고 샐러드 1접시 먹었어", _item("샐러드", 1, "접시"), _item("떡볶이", 1, "인분", (10.0, 90.0, 10.0))),
], ids=["did-not", "could-not", "not-this-but", "instead-of", "left-out", "without", "planned", "wanted", "held-back"])
def test_unconsumed_food_with_nonzero_macros_is_dropped(parse, text, eaten, not_eaten):
    assert _names(parse(text, not_eaten, eaten)) == [eaten["food_name"]]


@pytest.mark.parametrize("hallucinated", [True, False], ids=["llm-hallucinates", "llm-returns-nothing"])
@pytest.mark.parametrize("text, food", [
    ("콜라는 안 마셨어", _item("콜라", 1, "캔", COLA_CAN)),
    ("콜라 X", _item("콜라", 1, "캔", COLA_CAN)),
    ("내일 피자 2조각 먹을 예정이야", _item("피자", 2, "조각", _times(PIZZA_PAN, TWO_SLICES))),
    ("치킨 먹고 싶다", _item("치킨", 1, "인분", (57.0, 27.0, 45.0))),
    ("케이크 먹으려다 참았어", _item("케이크", 1, "조각", (5.0, 40.0, 18.0))),
    ("저녁은 굶었어", _item("밥", 1, "공기", (5.0, 60.0, 0.6))),  # a food the text never names
], ids=["did-not", "x-mark", "planned", "wanted", "held-back", "skipped-meal"])
def test_log_with_nothing_eaten_is_empty(parse, text, food, hallucinated):
    # an empty LLM answer is correct here: the regex fallback must not bring the food back
    assert parse(text, *([food] if hallucinated else [])) == []


@pytest.mark.parametrize("text, food", [
    ("안 매운 떡볶이 1인분 먹었어", _item("떡볶이", 1, "인분", (10.0, 90.0, 10.0))),
    ("안심스테이크 1접시 먹었어", _item("안심스테이크", 1, "접시", (45.0, 5.0, 25.0))),
    ("설탕 안 넣은 커피 1잔 마셨어", _item("커피", 1, "잔", ZERO)),
    ("케이크 안 먹으려다 결국 1조각 먹었어", _item("케이크", 1, "조각", (5.0, 40.0, 18.0))),
    ("밥 안 남기고 1공기 다 먹었어", _item("밥", 1, "공기", (5.0, 60.0, 0.6))),
    ("못 참고 치킨 1마리 먹었어", _item("치킨", 1, "마리", (152.0, 72.0, 120.0))),
    ("먹으려고 사둔 샌드위치 1개 먹었어", _item("샌드위치", 1, "개", (15.0, 45.0, 14.0))),
    ("콜라 안 마신 건 아니고 1캔 마셨어", _item("콜라", 1, "캔", COLA_CAN)),
    ("아침은 굶고 점심에 김밥 1줄 먹었어", _item("김밥", 1, "줄")),
], ids=["negated-adjective", "an-inside-a-name", "negated-ingredient", "gave-in", "left-nothing",
        "could-not-resist", "bought-to-eat", "double-negation", "only-another-meal-skipped"])
def test_negation_lookalikes_keep_the_eaten_food(parse, text, food):
    out = parse(text, food)
    assert _names(out) == [food["food_name"]]
    assert _portion(out[0]) == _portion(food)


def test_food_refused_at_one_meal_and_drunk_at_another_is_kept_once(parse):
    out = parse("점심엔 콜라 안 마셨고 저녁에 콜라 1캔 마셨어",
                _item("콜라", None, None, COLA_CAN, meal_type="lunch"),
                _item("콜라", 1, "캔", COLA_CAN, meal_type="dinner"))
    assert [(i["food_name"], i["amount"], i["unit"], i["meal_type"]) for i in out] == [("콜라", 1, "캔", "dinner")]


def test_negated_food_is_dropped_when_the_llm_is_down(monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    out = json.loads(diet_parser.parse_diet_log("김치찌개 1인분 먹었고, 콜라는 안 마셨어"))["items"]
    assert _names(out) == ["김치찌개"]


# ---------- the eater's own amount vs the order ----------

@BOTH_LLM_SHAPES
@pytest.mark.parametrize("text", [
    "피자 1판 시켜서 나는 2조각 먹었어",
    "셋이서 피자 1판 시켜서 나는 2조각 먹었어",  # not 2 slices / 3
], ids=["order", "shared-order"])
def test_personal_count_wins_over_the_order(parse, text, already_consumed):
    eaten = _times(PIZZA_PAN, TWO_SLICES)
    out = parse(text, _item("피자", 2, "조각", eaten) if already_consumed else _item("피자", 1, "판", PIZZA_PAN))
    assert _names(out) == ["피자"]
    assert _portion(out[0]) == (2, "조각")
    _assert_macros(out[0], eaten)


@BOTH_LLM_SHAPES
def test_personal_glasses_win_over_shared_bottles(parse, already_consumed):
    llm_item = _item("소주", 3, "잔", (0.0, 0.8, 0.0)) if already_consumed else _item("소주", 2, "병", (0.0, 3.6, 0.0))
    out = parse("둘이서 소주 2병 시켜서 나는 3잔 마셨어", llm_item)
    assert _names(out) == ["소주"]
    assert _portion(out[0]) == (3, "잔")
    assert out[0]["kcal"] == pytest.approx(169.5, abs=0.2)  # 3 x 50 ml at 113 kcal/100 ml


@pytest.mark.parametrize("text", ["피자 1판 시켜서 혼자 다 먹었어", "피자 1판 시켰어"], ids=["ate-it-all", "no-personal-amount"])
def test_order_without_a_smaller_personal_amount_stays_whole(parse, text):
    out = parse(text, _item("피자", 1, "판", PIZZA_PAN))
    assert _portion(out[0]) == (1, "판")
    _assert_macros(out[0], PIZZA_PAN)


def test_two_meals_of_the_same_food_keep_their_own_amounts(parse):
    one_slice = _times(PIZZA_PAN, TWO_SLICES / 2)
    out = parse("점심에 피자 2조각 먹고 저녁에 나는 피자 1조각 먹었어",
                _item("피자", 2, "조각", _times(PIZZA_PAN, TWO_SLICES), meal_type="lunch"),
                _item("피자", 1, "조각", one_slice, meal_type="dinner"))
    assert [(*_portion(i), i["meal_type"]) for i in out] == [(2, "조각", "lunch"), (1, "조각", "dinner")]
    _assert_macros(out[1], one_slice)


# ---------- explicit consumed fractions ----------

@BOTH_LLM_SHAPES
@pytest.mark.parametrize("text, fraction", [
    ("피자 1판 시켜서 1/4만 먹었어", 0.25),
    ("피자 한 판의 1/4만 먹었어", 0.25),
    ("피자 1판 시켜서 1/4은 남겼어", 0.75),               # the fraction left, not the one eaten
    ("셋이서 피자 1판 시켰는데 나는 1/4만 먹었어", 0.25),  # not 1/12
    ("셋이서 피자 1판 시켰는데 나는 반만 먹었어", 0.5),    # not 1/6
], ids=["of-an-order", "of-a-pan", "left-over", "shared-quarter", "shared-half"])
def test_explicit_fraction_is_applied_exactly_once(parse, text, fraction, already_consumed):
    eaten = _times(PIZZA_PAN, fraction)
    out = parse(text, _item("피자", fraction, "판", eaten) if already_consumed else _item("피자", 1, "판", PIZZA_PAN))
    assert _names(out) == ["피자"]
    _assert_macros(out[0], eaten)


def test_fraction_applies_only_to_the_dish_it_names(parse):
    pasta = (20.0, 75.0, 18.0)
    out = parse("피자 1판이랑 파스타 1접시 시켰는데 피자는 1/4만 먹었어",
                _item("피자", 1, "판", PIZZA_PAN), _item("파스타", 1, "접시", pasta))
    assert _names(out) == ["피자", "파스타"]
    _assert_macros(out[0], _times(PIZZA_PAN, 0.25))
    _assert_macros(out[1], pasta)


def test_fraction_already_in_the_amount_is_not_applied_again(parse):
    out = parse("밥 2/3공기 먹었어", _item("밥", 0.667, "공기", (3.4, 40.1, 0.4)))
    assert out[0]["amount"] == pytest.approx(0.667, abs=0.001)
    _assert_macros(out[0], (3.4, 40.1, 0.4))


# ---------- shared meals ----------

@BOTH_LLM_SHAPES
@pytest.mark.parametrize("text, name, amount, unit, total, people", [
    ("삼겹살 3인분을 셋이서 나눠 먹었어", "삼겹살", 3, "인분", (102.0, 0.0, 168.0), 3),
    ("친구 3명이랑 피자 1판 나눠 먹었어", "피자", 1, "판", PIZZA_PAN, 4),  # three friends and the user
], ids=["three-in-all", "with-three-friends"])
def test_shared_dish_is_divided_exactly_once(parse, text, name, amount, unit, total, people, already_consumed):
    share = _times(total, 1 / people)
    out = parse(text, _item(name, amount / people, unit, share) if already_consumed else _item(name, amount, unit, total))
    assert _names(out) == [name]
    _assert_macros(out[0], share)


@pytest.mark.parametrize("text, shared, people, personal", [
    ("삼겹살 3인분 셋이서 나눠 먹고 나는 공기밥 1공기 먹었어",
     _item("삼겹살", 3, "인분", (102.0, 0.0, 168.0)), 3, _item("공기밥", 1, "공기", (5.0, 60.0, 0.6))),
    ("둘이서 탕수육 1인분이랑 짜장면 1그릇 시켜서 탕수육은 나눠 먹고 짜장면은 나 혼자 먹었어",
     _item("탕수육", 1, "인분", (30.0, 75.0, 40.0)), 2, _item("짜장면", 1, "그릇", (20.0, 110.0, 18.0))),
], ids=["own-rice", "own-noodles"])
def test_personal_dish_next_to_a_shared_one_stays_whole(parse, text, shared, people, personal):
    out = parse(text, shared, personal)
    assert _names(out) == [shared["food_name"], personal["food_name"]]
    _assert_macros(out[0], _times([shared[key] for key in MACRO_KEYS], 1 / people))
    _assert_macros(out[1], [personal[key] for key in MACRO_KEYS])


@pytest.mark.parametrize("text, food", [
    ("친구랑 둘이서 카페 가서 나는 라떼 1잔 마셨어", _item("라떼", 1, "잔", (10.0, 15.0, 9.0))),
    ("친구랑 둘이서 분식집 가서 나는 떡볶이 1인분 혼자 먹었어", _item("떡볶이", 1, "인분", (10.0, 90.0, 10.0))),
], ids=["own-drink", "own-dish"])
def test_eating_in_company_is_not_sharing(parse, text, food):
    out = parse(text, food)
    assert _portion(out[0]) == _portion(food)
    _assert_macros(out[0], [food[key] for key in MACRO_KEYS])


# ---------- zero drinks and water ----------

def test_zero_calorie_drinks_are_logged_with_zero_macros(parse):
    out = parse("물 1잔이랑 제로콜라 1캔, 아메리카노 1잔 마셨어",
                _item("물", 1, "잔", ZERO), _item("제로콜라", 1, "캔", ZERO), _item("아메리카노", 1, "잔", ZERO))
    assert [(i["food_name"], *_portion(i)) for i in out] == [("물", 1, "잔"), ("제로콜라", 1, "캔"), ("아메리카노", 1, "잔")]
    assert all(i[key] == 0.0 for i in out for key in MACRO_KEYS)


def test_water_without_an_amount_is_logged(parse):
    out = parse("물만 마셨어", _item("물", None, None, ZERO))
    assert _names(out) == ["물"]
    assert all(out[0][key] == 0.0 for key in MACRO_KEYS)


@pytest.mark.parametrize("text, not_drunk, drunk", [
    ("콜라 대신 제로콜라 1캔 마셨어", _item("콜라", 1, "캔", COLA_CAN), _item("제로콜라", 1, "캔", ZERO)),
    ("제로콜라 말고 콜라 1캔 마셨어", _item("제로콜라", 1, "캔", ZERO), _item("콜라", 1, "캔", COLA_CAN)),
    ("물은 안 마시고 제로콜라 1캔 마셨어", _item("물", 1, "잔", ZERO), _item("제로콜라", 1, "캔", ZERO)),
], ids=["zero-instead-of-regular", "regular-instead-of-zero", "no-water"])
def test_drinks_are_dropped_by_the_text_not_by_calories_or_a_shared_suffix(parse, text, not_drunk, drunk):
    out = parse(text, not_drunk, drunk)
    assert _names(out) == [drunk["food_name"]]
    _assert_macros(out[0], [drunk[key] for key in MACRO_KEYS])


# ---------- public contract ----------

def test_output_items_keep_the_public_fields_only(parse):
    out = parse("셋이서 피자 1판 시켜서 나는 2조각 먹었어", _item("피자", 1, "판", PIZZA_PAN))
    assert len(out) == 1
    assert set(out[0]) == {"food_name", "amount", "unit", "protein_g", "carbs_g", "fat_g", "kcal",
                           "source", "meal_type", "time_of_day"}

def test_personal_serving_has_no_generic_gram_conversion_for_legacy_meal(parse):
    # The legacy model returned the consumed grams. A serving of an unknown dish has no fixed weight.
    macros = (22, 49, 11)
    meal = _item("산들면", 410, "g", macros)
    out = parse("산들면 3인분 주문하고 난 1인분 먹음", meal)
    assert _portion(out[0]) == (1, "인분")
    _assert_macros(out[0], macros)
