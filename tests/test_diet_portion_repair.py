"""Amount and nutrition describe the same eaten portion (public `parse_diet_log`, synthetic logs only).

The LLM is a stub and every food search is off. "typed" stubs answer with the strict `LLMDietLog` wire
schema (whole order + consumed_* fields), "legacy" stubs with a plain dict that has no consumed_* keys.
The macros of a stub always describe the amount / unit it returns.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import DietParseItem, LLMDietItem, LLMDietLog, ParsedDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
PIZZA_PAN = (80.0, 240.0, 80.0)      # one 950 g pan
TWO_SLICES = 2 * 120.0 / 950.0       # food_units: 조각 = 120 g, 판 = 950 g

BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])


def _item(name, amount=None, unit=None, macros=(10.0, 30.0, 8.0), **consumed):
    """`consumed`: part=(amount, unit) and / or fraction=0.25."""
    part = consumed.get("part", (None, None))
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)),
            "consumed_amount": part[0], "consumed_unit": part[1], "consumed_fraction": consumed.get("fraction")}


def _times(macros, factor):
    return tuple(round(value * factor, 1) for value in macros)


def _assert_eaten(item, name, amount, unit, macros):
    assert (item["food_name"], item["unit"]) == (name, unit)
    assert item["amount"] == pytest.approx(amount, abs=0.001)
    for key, value in zip(MACRO_KEYS, macros):
        assert item[key] == pytest.approx(value, abs=0.15), (name, key)


class _StubLLM:
    """No `__ror__`, so parse_diet_log calls `invoke` directly instead of building a chain."""

    def __init__(self, items, typed):
        self._items, self._typed = items, typed

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        if self._typed:
            return LLMDietLog(items=[LLMDietItem(eaten=True, **item) for item in self._items])
        return {"items": [{k: v for k, v in item.items() if not k.startswith("consumed_")} for item in self._items]}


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


# ---------- spoken corrections ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("llm_took", ["retracted", "corrected"])
@pytest.mark.parametrize("text, name, unit, retracted, corrected", [
    ("김밥 2줄 아니 1줄 먹었어", "김밥", "줄", 2, 1),
    ("볶음밥 1그릇이 아니라 2그릇 먹었어", "볶음밥", "그릇", 1, 2),
    ("만두 10개 먹었어 아니다 8개 먹었어", "만두", "개", 10, 8),
    ("율무죽 한 그릇 아 반 그릇만 먹었어", "율무죽", "그릇", 1, 0.5),
    ("핫도그 1개 말고 2개 먹었어", "핫도그", "개", 1, 2),
], ids=["not-but", "is-not-but", "after-a-verb", "bare-ah", "instead"])
def test_the_corrected_count_wins(parse, text, name, unit, retracted, corrected, llm_took, typed):
    one = (4.0, 20.0, 3.0)
    amount = retracted if llm_took == "retracted" else corrected
    out = parse(text, _item(name, amount, unit, _times(one, amount)), typed=typed)
    assert len(out) == 1
    _assert_eaten(out[0], name, corrected, unit, _times(one, corrected))


@pytest.mark.parametrize("llm_amount", [1, 2])
def test_a_food_named_again_after_the_marker_corrects_only_itself(parse, llm_amount):
    scone, latte = (7.0, 40.0, 15.0), (8.0, 12.0, 8.0)
    out = parse("스콘 1개랑 라떼 1잔 아 아니다 스콘 2개 먹었어",
                _item("스콘", llm_amount, "개", _times(scone, llm_amount)), _item("라떼", 1, "잔", latte))
    assert len(out) == 2
    _assert_eaten(out[0], "스콘", 2, "개", _times(scone, 2))
    _assert_eaten(out[1], "라떼", 1, "잔", latte)


def test_a_corrected_number_of_people_divides_once(parse):
    out = parse("피자 1판 둘이서 아니 넷이서 나눠 먹었어", _item("피자", 1, "판", PIZZA_PAN))
    _assert_eaten(out[0], "피자", 0.25, "판", _times(PIZZA_PAN, 0.25))


@pytest.mark.parametrize("text", [
    "밥 1공기 먹었어 아 1공기 더 먹었어",       # more, not instead
    "피자 1판 먹었어 아 2조각 남겼어",           # a leftover
    "우유 1잔 마시고 아 2개 계란도 먹었어",      # goes on with another food
    "콜라 안 마신 건 아니고 1캔 마셨어",         # nothing was counted before the marker
    "수정과 1잔이랑 약과 2개",                   # 수정 inside a name
    "포카치아 2개랑 커피 1잔",                   # 아 at the end of a name
    "김밥 1줄 아니면 2줄",                       # or
])
def test_marker_lookalikes_do_not_rewrite_the_text(text):
    assert diet_parser._corrected_text(text, ["밥", "피자", "콜라", "계란", "약과", "커피"]) == text


def test_correction_reaches_the_fallback_without_an_extra_item(parse_without_llm):
    out = parse_without_llm("콜라 2캔 아니 1캔 마셨어")
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [("콜라", 1, "캔")]
    assert out[0]["carbs_g"] == pytest.approx(37.6)  # table: 10.6 g / 100 ml x 355 ml


# ---------- quantity before the food ----------

@BOTH_SCHEMAS
def test_quantities_before_their_foods_are_not_shifted_to_the_next_food(parse, typed):
    beef, rice = (30.0, 20.0, 15.0), (10.0, 70.0, 14.0)
    out = parse("200g 소불고기 1그릇 볶음밥 먹었어",
                _item("소불고기", 200, "g", beef), _item("볶음밥", 1, "그릇", rice), typed=typed)
    _assert_eaten(out[0], "소불고기", 200, "g", beef)
    _assert_eaten(out[1], "볶음밥", 1, "그릇", rice)


def test_fallback_reads_a_quantity_before_its_food(parse_without_llm):
    out = parse_without_llm("2조각 피자랑 1잔 콜라 먹었어")
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [("피자", 2, "조각"), ("콜라", 1, "잔")]


def test_a_quantity_before_a_food_is_not_the_part_of_the_food_before_it(parse):
    ade, slices = (0.0, 40.0, 0.0), _times(PIZZA_PAN, TWO_SLICES)
    out = parse("셋이서 와서 나는 레모네이드 1캔이랑 2조각 피자 먹었어",
                _item("레모네이드", 1, "캔", ade), _item("피자", 2, "조각", slices))
    _assert_eaten(out[0], "레모네이드", 1, "캔", ade)
    _assert_eaten(out[1], "피자", 2, "조각", slices)


def test_a_fraction_before_its_food_belongs_to_that_food(parse):
    out = parse("김밥 1줄이랑 반만 먹은 피자 1판", _item("김밥", 1, "줄"), _item("피자", 1, "판", PIZZA_PAN))
    _assert_eaten(out[0], "김밥", 1, "줄", (10.0, 30.0, 8.0))
    _assert_eaten(out[1], "피자", 0.5, "판", _times(PIZZA_PAN, 0.5))


def test_a_decimal_with_an_unlisted_unit_is_not_cut_at_the_dot(parse):
    milk = (16.0, 24.0, 18.0)
    out = parse("우유 0.5L 마셨어", _item("우유", 0.5, "L", milk))
    _assert_eaten(out[0], "우유", 0.5, "L", milk)


# ---------- consumed_amount and consumed_fraction ----------

@pytest.mark.parametrize("llm_item", [
    _item("피자", 1, "판", PIZZA_PAN, part=(2, "조각"), fraction=0.25),
    _item("피자", 2, "조각", _times(PIZZA_PAN, TWO_SLICES), part=(2, "조각"), fraction=0.25),
    _item("피자", 2, "조각", _times(PIZZA_PAN, TWO_SLICES), part=(2, "조각")),
], ids=["order-and-both", "part-and-both", "part-and-amount"])
def test_amount_and_fraction_of_the_same_part_are_applied_once(parse, llm_item):
    out = parse("피자 1판 시켜서 2조각(1/4) 먹었어", llm_item)
    _assert_eaten(out[0], "피자", 2, "조각", _times(PIZZA_PAN, TWO_SLICES))


@pytest.mark.parametrize("amount", [10, 4], ids=["order", "part"])
def test_a_count_out_of_a_larger_count(parse, amount):
    one = (4.0, 10.0, 3.0)
    out = parse("만두 10개 중 4개 먹었어",
                _item("만두", amount, "개", _times(one, amount), part=(4, "개"), fraction=0.4))
    _assert_eaten(out[0], "만두", 4, "개", _times(one, 4))


@pytest.mark.parametrize("guess", [
    {}, {"fraction": 0.333}, {"part": (1, "인분")}, {"part": (1, "인분"), "fraction": 0.333},
], ids=["none", "fraction", "amount", "both"])
def test_a_share_guessed_by_the_llm_is_not_divided_again(parse, guess):
    pork, rice = (102.0, 0.0, 168.0), (5.0, 60.0, 0.6)
    rice_guess = {"fraction": 0.333} if "fraction" in guess else {}
    out = parse("셋이서 삼겹살 3인분이랑 공기밥 1공기 먹었어",
                _item("삼겹살", 3, "인분", pork, **guess), _item("공기밥", 1, "공기", rice, **rice_guess))
    _assert_eaten(out[0], "삼겹살", 1, "인분", _times(pork, 1 / 3))
    _assert_eaten(out[1], "공기밥", 1, "공기", rice)  # the eater's own bowl


def test_a_stated_fraction_the_text_rules_cannot_read_still_counts(parse):
    out = parse("셋이서 피자 1판 시켰는데 난 20%만 먹었어", _item("피자", 1, "판", PIZZA_PAN, fraction=0.2))
    _assert_eaten(out[0], "피자", 0.2, "판", _times(PIZZA_PAN, 0.2))


# ---------- leftovers ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("amount", [10, 7], ids=["order", "part"])
def test_a_left_count_is_taken_off_the_ordered_count(parse, amount, typed):
    one = (4.0, 10.0, 3.0)
    out = parse("만두 10개 시켜서 3개 남겼어", _item("만두", amount, "개", _times(one, amount)), typed=typed)
    _assert_eaten(out[0], "만두", 7, "개", _times(one, 7))


def test_half_left_of_one_bowl_is_not_one_and_a_half(parse):
    rice = (10.0, 70.0, 14.0)
    out = parse("볶음밥 1그릇 반 남겼어", _item("볶음밥", 1, "그릇", rice, fraction=0.5))
    _assert_eaten(out[0], "볶음밥", 0.5, "그릇", _times(rice, 0.5))


def test_a_part_of_a_dish_without_an_amount_is_a_part_of_one_serving(parse):
    out = parse("파스타는 반만 먹었어", _item("파스타", None, None, (20.0, 75.0, 18.0)))
    _assert_eaten(out[0], "파스타", 0.5, "인분", (10.0, 37.5, 9.0))


# ---------- sharing between several dishes ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("llm_amount", [1, 2], ids=["per-person", "total"])
def test_a_count_per_person_is_not_divided(parse, llm_amount, typed):
    burger = (25.0, 40.0, 22.0)
    out = parse("둘이서 햄버거 1개씩 먹었어", _item("햄버거", llm_amount, "개", _times(burger, llm_amount)), typed=typed)
    _assert_eaten(out[0], "햄버거", 1, "개", burger)


def test_a_count_per_person_out_of_an_order(parse):
    one = (4.0, 10.0, 3.0)
    out = parse("셋이서 만두 9개를 3개씩 나눠 먹었어", _item("만두", 9, "개", _times(one, 9)))
    _assert_eaten(out[0], "만두", 3, "개", _times(one, 3))


def test_two_foods_counted_per_person_keep_their_own_counts(parse):
    roll, cake = (8.0, 60.0, 9.0), (4.0, 40.0, 1.0)
    out = parse("둘이서 김밥 1줄씩 떡 1줄씩 먹었어", _item("김밥", 1, "줄", roll), _item("떡", 1, "줄", cake))
    _assert_eaten(out[0], "김밥", 1, "줄", roll)
    _assert_eaten(out[1], "떡", 1, "줄", cake)


def test_every_share_phrase_divides_its_own_dish(parse):
    pork = (60.0, 20.0, 60.0)
    out = parse("피자 1판은 둘이서 먹고 보쌈 1접시는 넷이서 먹었어",
                _item("피자", 1, "판", PIZZA_PAN), _item("보쌈", 1, "접시", pork))
    _assert_eaten(out[0], "피자", 0.5, "판", _times(PIZZA_PAN, 0.5))
    _assert_eaten(out[1], "보쌈", 0.25, "접시", _times(pork, 0.25))


def test_share_phrases_without_topic_particles_go_to_the_dish_next_to_them(parse):
    pork = (60.0, 20.0, 60.0)
    out = parse("피자 1판 둘이서, 보쌈 1접시 넷이서 먹었어",
                _item("피자", 1, "판", PIZZA_PAN), _item("보쌈", 1, "접시", pork))
    _assert_eaten(out[0], "피자", 0.5, "판", _times(PIZZA_PAN, 0.5))
    _assert_eaten(out[1], "보쌈", 0.25, "접시", _times(pork, 0.25))


def test_a_portion_eaten_before_the_shared_dish_stays_whole(parse):
    roll, tteok = (10.0, 60.0, 12.0), (24.0, 180.0, 18.0)
    out = parse("김밥 1줄 먹고 떡볶이 2인분 셋이서 나눠 먹었어",
                _item("김밥", 1, "줄", roll), _item("떡볶이", 2, "인분", tteok))
    _assert_eaten(out[0], "김밥", 1, "줄", roll)
    _assert_eaten(out[1], "떡볶이", 0.6667, "인분", _times(tteok, 1 / 3))


def test_people_named_first_share_everything_that_follows(parse):
    pasta = (20.0, 75.0, 18.0)
    out = parse("둘이서 피자 1판 먹고 파스타 1접시 먹었어",
                _item("피자", 1, "판", PIZZA_PAN), _item("파스타", 1, "접시", pasta))
    _assert_eaten(out[0], "피자", 0.5, "판", _times(PIZZA_PAN, 0.5))
    _assert_eaten(out[1], "파스타", 0.5, "접시", _times(pasta, 0.5))


def test_joined_topics_are_shared_together_and_the_own_dish_is_not(parse):
    tteok, sundae, ramen = (12.0, 90.0, 9.0), (20.0, 30.0, 14.0), (10.0, 80.0, 16.0)
    out = parse("떡볶이 1인분이랑 순대 1인분은 둘이서 나눠 먹고 라면 1개는 내가 먹었어",
                _item("떡볶이", 1, "인분", tteok), _item("순대", 1, "인분", sundae), _item("라면", 1, "개", ramen))
    _assert_eaten(out[0], "떡볶이", 0.5, "인분", _times(tteok, 0.5))
    _assert_eaten(out[1], "순대", 0.5, "인분", _times(sundae, 0.5))
    _assert_eaten(out[2], "라면", 1, "개", ramen)


def test_the_eater_named_after_the_dish_owns_it(parse):
    pork, noodles = (102.0, 0.0, 168.0), (18.0, 110.0, 6.0)
    out = parse("셋이서 삼겹살 3인분 먹고 냉면 1인분은 내가 먹었어",
                _item("삼겹살", 3, "인분", pork), _item("냉면", 1, "인분", noodles))
    _assert_eaten(out[0], "삼겹살", 1, "인분", _times(pork, 1 / 3))
    _assert_eaten(out[1], "냉면", 1, "인분", noodles)


def test_the_rice_of_a_shared_set_is_shared_like_its_main_dish(parse):
    out = parse("돈까스 정식 2인분 둘이서 먹었어", _item("돈까스 정식", 2, "인분", (60.0, 160.0, 50.0)))
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [("돈까스", 1, "인분"), ("쌀밥", 1, "공기")]
    assert out[1]["carbs_g"] == pytest.approx(60.1, abs=0.15)  # table: 28.6 g / 100 g x 210 g


def test_the_eaters_pieces_of_a_half_and_half_chicken_are_not_the_whole_bird():
    item = DietParseItem(food_name="반반 치킨", amount=3, unit="조각", protein_g=57.0, carbs_g=27.0, fat_g=45.0)
    item._settled = "count"
    out = diet_parser._expand_set_menus(ParsedDietLog(items=[item])).items
    assert [(i.food_name, i.amount, i.unit, i.protein_g) for i in out] == [("치킨", 3, "조각", 57.0)]


# ---------- generic weights are no evidence ----------

@BOTH_SCHEMAS
def test_macros_heavier_than_a_generic_piece_are_kept(parse, typed):
    lunch_box = (35.0, 110.0, 30.0)  # 175 g of macros; nothing says "도시락 1개" weighs 100 g
    out = parse("도시락 1개 먹었어", _item("도시락", 1, "개", lunch_box), typed=typed)
    _assert_eaten(out[0], "도시락", 1, "개", lunch_box)


def test_impossible_macros_for_a_known_weight_are_still_dropped(parse):
    out = parse("도시락 150g 먹었어", _item("도시락", 150, "g", (90.0, 110.0, 80.0)))
    assert [out[0][key] for key in MACRO_KEYS] == [None, None, None]


@BOTH_SCHEMAS
def test_a_serving_the_llm_turned_into_grams_keeps_its_macros(parse, typed):
    noodles = (22.0, 49.0, 11.0)
    out = parse("산들면 1그릇 먹었어", _item("산들면", 410, "g", noodles), typed=typed)
    _assert_eaten(out[0], "산들면", 1, "그릇", noodles)


def test_an_order_in_grams_is_split_by_the_written_servings(parse):
    noodles = (22.0, 49.0, 11.0)
    out = parse("산들면 3인분 주문하고 난 1인분 먹음", _item("산들면", 1230, "g", _times(noodles, 3)))
    _assert_eaten(out[0], "산들면", 1, "인분", noodles)


def test_a_part_never_has_more_than_the_whole_order(parse):
    cake = (12.0, 90.0, 30.0)  # generic weights: 개 = 100 g, 조각 = 100 g
    out = parse("모카롤 1개 시켜서 나는 2조각 먹었어", _item("모카롤", 1, "개", cake))
    assert (out[0]["amount"], out[0]["unit"]) == (2, "조각")
    assert all(out[0][key] <= value for key, value in zip(MACRO_KEYS, cake))


def test_same_food_at_two_meals_follows_its_own_written_count(parse):
    out = parse("아침에 계란 1개 먹고 점심에 계란 3개 먹었어",
                {**_item("계란", 50, "g", (6.3, 0.4, 4.8)), "meal_type": "breakfast"},
                {**_item("계란", 150, "g", (18.9, 1.1, 14.3)), "meal_type": "lunch"})
    assert [(i["amount"], i["unit"], i["meal_type"]) for i in out] == [(1, "개", "breakfast"), (3, "개", "lunch")]
    assert [i["protein_g"] for i in out] == [pytest.approx(6.3), pytest.approx(18.9)]


@pytest.mark.parametrize("unit, known_unit", [("봉", "봉지"), ("사발", "그릇")])
def test_unit_spellings_share_the_known_weight(unit, known_unit):
    assert diet_parser._portion_grams("라면", 1, unit) == diet_parser._portion_grams("라면", 1, known_unit)


# ---------- contract ----------

def test_an_empty_structured_answer_stays_empty(parse):
    assert parse("저녁엔 떡볶이 먹으려다 참았어") == []


def test_public_fields_are_unchanged(parse):
    out = parse("피자 1판 시켜서 나는 2조각 먹었어", _item("피자", 1, "판", PIZZA_PAN, part=(2, "조각"), fraction=0.25))
    assert set(out[0]) == {"food_name", "amount", "unit", "protein_g", "carbs_g", "fat_g", "kcal",
                           "source", "meal_type", "time_of_day"}
