"""Corrections, units and leading quantities together (public `parse_diet_log`, synthetic logs only).

The LLM is a stub and every food search is off. A correction case runs with an LLM that read the retracted
amount and with one that read the final amount. Both must end at the final amount: a count the user took back
never overwrites the right one, and the other foods keep their amount and nutrition.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {  # macros of one unit
    ("김밥", "줄"): (8.0, 60.0, 9.0),
    ("참치김밥", "줄"): (10.0, 62.0, 12.0),
    ("가래떡", "줄"): (4.0, 50.0, 1.0),
    ("라면", "개"): (10.0, 80.0, 16.0),
    ("만두", "개"): (2.0, 7.0, 2.0),
    ("사과", "개"): (0.5, 28.0, 0.3),
    ("바나나", "개"): (1.3, 27.0, 0.4),
    ("샌드위치", "개"): (15.0, 30.0, 12.0),
    ("빵", "개"): (5.0, 25.0, 4.0),
    ("제육볶음", "인분"): (30.0, 20.0, 25.0),
    ("공기밥", "공기"): (5.0, 60.0, 1.0),
    ("아이스 아메리카노", "잔"): (1.0, 2.0, 0.0),
    ("우유", "팩"): (6.4, 9.4, 6.8),
    ("우유", "ml"): (0.032, 0.047, 0.034),  # food_units: one 팩 is 200 ml
}

BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])


def _item(name, amount=None, unit=None, macros=None, **extra):
    if macros is None:
        macros = tuple(round(value * amount, 1) for value in ONE[name, unit])
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)), **extra}


def _portions(out):
    return [(i["food_name"], i["amount"], i["unit"]) for i in out]


def _assert_eaten(out, *expected):
    """Exactly these (name, amount, unit), in this order, each with the nutrition of that amount."""
    assert _portions(out) == [(name, pytest.approx(amount, abs=0.001), unit) for name, amount, unit in expected]
    for item, (name, amount, unit) in zip(out, expected):
        for key, value in zip(MACRO_KEYS, ONE[name, unit]):
            assert item[key] == pytest.approx(value * amount, abs=0.2), (name, key)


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


# ---------- a correction that names its food loosely, or not at all ----------

# text, then (name, unit, amount said first, amount eaten) of every food
CORRECTIONS = {
    # ordinal references
    "the-first": ("김밥 2줄이랑 라면 1개 먹었어. 아니 첫 번째 건 1줄이야", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "the-second": ("김밥 2줄이랑 만두 8개 먹었어... 아 아니다, 두 번째 거는 6개였어", ("김밥", "줄", 2, 2), ("만두", "개", 8, 6)),
    "the-last": ("김밥 2줄, 라면 1개, 만두 8개 먹음!! 아니 마지막 건 6개",
                 ("김밥", "줄", 2, 2), ("라면", "개", 1, 1), ("만두", "개", 8, 6)),
    "the-one-in-front": ("사과 2개랑 바나나 3개 먹었어 아니 앞에 거는 1개", ("사과", "개", 2, 1), ("바나나", "개", 3, 3)),
    # shortened names and topics
    "short-name": ("제육볶음 2인분이랑 공기밥 2공기 먹었어; 아니 제육은 사실 1인분만 먹었어",
                   ("제육볶음", "인분", 2, 1), ("공기밥", "공기", 2, 2)),
    "acronym": ("아이스 아메리카노 2잔이랑 샌드위치 1개 먹었어 아니 아아 1잔",
                ("아이스 아메리카노", "잔", 2, 1), ("샌드위치", "개", 1, 1)),
    "head-noun": ("참치김밥 2줄이랑 라면 1개 먹었어 아니 김밥은 1줄", ("참치김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    # no food name in the tail
    "optional-subject": ("김밥 2줄이랑 라면 1개 먹었어 아니 나는 1줄 먹었어", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "what-i-ate": ("김밥 2줄이랑 라면 1개 먹었어. 아니 근데 내가 먹은 건 1줄이었어", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "not-but": ("김밥 2줄이랑 라면 1개 먹었어. 2줄이 아니라 1줄이야", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "wrote-it-wrong": ("김밥 2줄이랑 라면 1개 먹었어. 잘못 적었다, 김밥 1줄이야", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    # the marker stands at the end
    "end-marker": ("김밥 2줄이랑 라면 1개 먹었어. 1줄로 정정할게", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "end-marker-one-food": ("김밥 2줄 먹었어. 1줄로 정정", ("김밥", "줄", 2, 1)),
    "end-marker-after-was": ("김밥 2줄이랑 라면 1개 먹었어. 김밥은 1줄이었어, 정정!", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    # several clauses
    "two-clauses": ("김밥 2줄이랑 라면 2개 먹었어 아니 김밥은 1줄이고 라면은 1개야", ("김밥", "줄", 2, 1), ("라면", "개", 2, 1)),
    "two-clauses-reversed": ("김밥 2줄이랑 라면 2개 먹었어 아니 라면은 1개고 김밥은 1줄이었어",
                             ("김밥", "줄", 2, 1), ("라면", "개", 2, 1)),
    "both": ("김밥 2줄이랑 가래떡 2줄 먹었어 아니 둘 다 1줄씩", ("김밥", "줄", 2, 1), ("가래떡", "줄", 2, 1)),
    # explicit counts per person
    "each-by-unit": ("둘이서 김밥 2줄씩이랑 라면 1개씩 먹었어 아니 1줄씩", ("김밥", "줄", 2, 1), ("라면", "개", 1, 1)),
    "each-by-name": ("둘이서 만두 5개씩이랑 김밥 1줄씩 먹었어 아니 만두는 4개", ("만두", "개", 5, 4), ("김밥", "줄", 1, 1)),
}
EVERY_CORRECTION = pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in CORRECTIONS.values()],
                                           ids=list(CORRECTIONS))


@BOTH_SCHEMAS
@pytest.mark.parametrize("llm_took", ["retracted", "corrected"])
@EVERY_CORRECTION
def test_a_loosely_worded_correction_reaches_its_own_food_only(parse, text, foods, llm_took, typed):
    out = parse(text, *(_item(name, said if llm_took == "retracted" else eaten, unit)
                        for name, unit, said, eaten in foods), typed=typed)
    _assert_eaten(out, *((name, eaten, unit) for name, unit, _said, eaten in foods))


@EVERY_CORRECTION
def test_the_fallback_reads_the_same_corrections_without_an_extra_food(parse_without_llm, text, foods):
    assert _portions(parse_without_llm(text)) == [(name, eaten, unit) for name, unit, _said, eaten in foods]


@BOTH_SCHEMAS
@pytest.mark.parametrize("milk", [("우유", 1, "팩"), ("우유", 200, "ml")], ids=["retracted", "corrected"])
def test_a_volume_corrects_the_drink_and_not_the_bread_next_to_the_marker(parse, milk, typed):
    out = parse("우유 1팩이랑 빵 2개 먹었어 아니 200ml", _item(*milk), _item("빵", 2, "개"), typed=typed)
    _assert_eaten(out, ("우유", 200, "ml"), ("빵", 2, "개"))


def test_the_total_of_the_table_is_corrected_to_the_count_per_person(parse):
    out = parse("둘이서 김밥 2줄씩 먹었어 아니 1줄씩", _item("김밥", 4, "줄"))
    _assert_eaten(out, ("김밥", 1, "줄"))


# ---------- a right amount of the LLM is not undone ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("took, eaten", [((1, 3), (1, 3)), ((2, 1), (2, 1)), ((2, 3), (2, 1))],
                         ids=["llm-chose-the-first", "llm-chose-the-last", "llm-missed-it"])
def test_the_llm_decides_which_of_two_like_foods_was_meant(parse, took, eaten, typed):
    # "1개" fits both; the food next to the marker is only the guess for an LLM that corrected nothing
    out = parse("사과 2개랑 바나나 3개 먹었어 아니 1개", _item("사과", took[0], "개"), _item("바나나", took[1], "개"), typed=typed)
    _assert_eaten(out, ("사과", eaten[0], "개"), ("바나나", eaten[1], "개"))


@BOTH_SCHEMAS
def test_a_correction_the_rules_cannot_place_does_not_restore_the_old_count(parse, typed):
    out = parse("김밥 2줄이랑 라면 1개 먹었어. 아니 엄마가 싸 준 거 1줄이었네",
                _item("김밥", 1, "줄"), _item("라면", 1, "개"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("라면", 1, "개"))


def test_a_corrected_weight_is_the_corrected_count(parse):
    out = parse("김밥 2줄이랑 라면 1개 먹었어 아니 첫 번째 건 1줄",
                _item("김밥", 230, "g", ONE["김밥", "줄"]), _item("라면", 1, "개"))
    _assert_eaten(out, ("김밥", 1, "줄"), ("라면", 1, "개"))


@BOTH_SCHEMAS
def test_a_wrong_amount_of_another_food_is_still_put_right(parse, typed):
    # the 2 behind the marker belongs to 만두, so it is no evidence for "라면 2개"
    out = parse("김밥 1줄이랑 라면 1개 먹었어 아니 근데 만두 2개도 먹었어",
                _item("김밥", 1, "줄"), _item("라면", 2, "개"), _item("만두", 2, "개"), typed=typed)
    _assert_eaten(out, ("김밥", 1, "줄"), ("라면", 1, "개"), ("만두", 2, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", ["김밥 2줄 먹었어 아니 김밥 1줄 더 먹었어", "김밥 2줄 먹고 1줄 더 먹었어"])
def test_one_more_is_added_and_not_a_correction(parse, text, typed):
    _assert_eaten(parse(text, _item("김밥", 3, "줄"), typed=typed), ("김밥", 3, "줄"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("remark", [
    "아니 근데 1줄에 4천원이더라",            # a price
    "아니 2개 먹을걸 그랬나",                 # regret
    "아니 근데 김밥 1줄이 왜 이렇게 커",      # a remark
    "아니 배고픈 건 아닌데 2개 더 살까",      # a plan
])
def test_a_count_in_a_remark_changes_nothing(parse, remark, typed):
    out = parse(f"김밥 2줄이랑 라면 1개 먹었어. {remark}", _item("김밥", 2, "줄"), _item("라면", 1, "개"), typed=typed)
    _assert_eaten(out, ("김밥", 2, "줄"), ("라면", 1, "개"))


@pytest.mark.parametrize("took", [9, 4], ids=["order", "part"])
def test_the_eaters_part_of_an_order_is_not_a_corrected_order(parse, took):
    out = parse("셋이서 만두 9개 시켰어 아니 나는 4개 먹었어", _item("만두", took, "개"))
    _assert_eaten(out, ("만두", 4, "개"))


def test_a_count_after_not_that_i_did_not_belongs_to_the_food_named_there(parse):
    out = parse("사이다 2캔이랑 김밥 1줄 먹었어. 콜라 안 마신 건 아니고 1캔 마셨어",
                _item("사이다", 2, "캔", (0.0, 71.0, 0.0)), _item("김밥", 1, "줄"), _item("콜라", 1, "캔", (0.0, 37.6, 0.0)))
    assert _portions(out) == [("사이다", 2, "캔"), ("김밥", 1, "줄"), ("콜라", 1, "캔")]


@pytest.mark.parametrize("text", [
    "약과 2개 먹고 저녁에 약과 1개 수정과 1잔 마셨어",      # 수정 inside a name
    "김밥 2줄이랑 라면 1개 먹었어. 내일은 1줄로 바꿔줘",     # about tomorrow
    "김밥 1줄이랑 라면 1개 먹었어 아니 만두 5개 먹었어",     # a food that was not counted before
])
def test_no_earlier_count_is_rewritten(text):
    assert diet_parser._corrected_text(text, ["김밥", "라면", "만두", "약과", "수정과"]) == text


# ---------- a leading quantity stays with its own food ----------

LEADING = {
    "drink-first": ("500ml 맥주 마시고 치킨 먹었어", ["맥주", "치킨"]),
    "drink-last": ("치킨 먹고 500ml 맥주 마셨어", ["치킨", "맥주"]),
    "two-sentences": ("500ml 맥주 마셨어. 치킨도 먹었어", ["맥주", "치킨"]),
    "two-meals": ("점심에 500ml 맥주 저녁에 치킨 먹었어", ["맥주", "치킨"]),
}
PORTION = {"맥주": ("맥주", 500, "ml"), "치킨": ("치킨", 1, "인분")}


@pytest.mark.parametrize("text, order", LEADING.values(), ids=list(LEADING))
def test_a_leading_quantity_is_not_given_to_another_food(parse_without_llm, text, order):
    assert _portions(parse_without_llm(text)) == [PORTION[name] for name in order]


@pytest.mark.parametrize("text, order", LEADING.values(), ids=list(LEADING))
def test_a_leading_quantity_does_not_replace_the_llms_portions(parse, text, order):
    llm = {"맥주": _item("맥주", 500, "ml", (2.0, 17.0, 0.0)), "치킨": _item("치킨", None, None, (50.0, 30.0, 45.0))}
    assert _portions(parse(text, *(llm[name] for name in order))) == [PORTION[name] for name in order]


@pytest.mark.parametrize("text, eaten", [
    ("피자 먹었어 2조각", [("피자", 2, "조각")]),                                    # the count follows the verb
    ("200g 소불고기 먹고 1그릇 볶음밥 먹었어", [("소불고기", 200, "g"), ("볶음밥", 1, "그릇")]),
    ("김밥 점심에 2줄 먹었어", [("김밥", 2, "줄")]),                                  # the meal between food and count
])
def test_a_quantity_away_from_its_food_still_finds_it(parse_without_llm, text, eaten):
    assert _portions(parse_without_llm(text)) == eaten


# ---------- kilograms of food and of iron ----------

@pytest.mark.parametrize("text, eaten", [
    ("벤치프레스 60kg 하고 닭가슴살 1kg 먹었어", [("닭가슴살", 1, "kg")]),
    ("스쿼트 100kg 5회, 닭가슴살 0.5 kg 먹었어", [("닭가슴살", 0.5, "kg")]),
    ("몸무게 70kg 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("레그프레스 100키로 하고 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("5킬로 뛰고 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("벤치프레스 60kg 10회 3세트", []),
    ("스쿼트 100 킬로", []),
])
def test_a_kilogram_is_food_only_next_to_food(parse_without_llm, text, eaten):
    assert _portions(parse_without_llm(text)) == eaten


# ---------- teaspoons and tablespoons ----------

@pytest.mark.parametrize("llm_unit", ["{}술", "{} 술"], ids=["attached", "spaced"])
@pytest.mark.parametrize("written", ["1 {}술", "1 {} 술", "한 {} 술"])
@pytest.mark.parametrize("size, fat", [("작은", 4.0), ("큰", 12.0)], ids=["teaspoon", "tablespoon"])
def test_a_spoon_keeps_its_size(parse, size, fat, written, llm_unit):
    out = parse(f"참기름 {written.format(size)} 먹었어", _item("참기름", 1, llm_unit.format(size), (0.0, 0.0, fat)))
    assert _portions(out) == [("참기름", 1, f"{size}술")]
    assert out[0]["fat_g"] == pytest.approx(fat, abs=0.05)


@pytest.mark.parametrize("quantity, amount, unit, grams", [
    ("한 작은 술", 1, "작은 술", 4), ("다섯 큰 술", 5, "큰 술", 60), ("1/2 작은 술", 0.5, "작은 술", 2),
    ("1 큰 술 반", 1.5, "큰 술", 18), ("두 작은  술", 2, "작은 술", 8), ("1 큰 술 아니 2 큰 술", 2, "큰 술", 24),
    ("2작은술", 2, "작은술", 8), ("한 스푼", 1, "스푼", 10),
])
def test_without_an_llm_a_spoon_is_logged_as_it_was_written(parse_without_llm, quantity, amount, unit, grams):
    out = parse_without_llm(f"닭가슴살 {quantity} 먹었어")
    assert _portions(out) == [("닭가슴살", amount, unit)]
    assert out[0]["protein_g"] == pytest.approx(0.31 * grams, abs=0.051)  # table: 31 g / 100 g


@pytest.mark.parametrize("text, amount", [
    ("참기름 1 큰 술이랑 먹었어", 1), ("참기름 1 큰 술만 먹었어", 1), ("참기름 다섯 큰 술 먹었어", 5),
])
def test_a_particle_or_a_long_number_word_does_not_change_the_spoon_of_the_llm(parse, text, amount):
    out = parse(text, _item("참기름", amount, "큰술", (0.0, 0.0, 12.0 * amount)))
    assert _portions(out) == [("참기름", amount, "큰술")]
    assert out[0]["fat_g"] == pytest.approx(12.0 * amount, abs=0.05)


@pytest.mark.parametrize("text, amount", [
    ("참기름 1 큰 술로 계란 2개 구워 먹었어", 1), ("참기름 2 큰 술 남김없이 먹었어", 2), ("참기름 1 큰 술/계란 2개 먹었어", 1),
])
def test_the_number_of_a_spoon_is_never_a_bare_count(parse, text, amount):
    # one 큰술 is 12 g, a bare 1 would be 100 g: eight times the fat
    foods = [_item("참기름", amount, "큰 술", (0.0, 0.0, 12.0 * amount))]
    if "계란" in text:
        foods.append(_item("계란", 2, "개", (12.6, 0.7, 9.5)))
    out = parse(text, *foods)
    assert _portions(out)[0] == ("참기름", amount, "큰술")
    assert out[0]["fat_g"] == pytest.approx(12.0 * amount, abs=0.05)


@pytest.mark.parametrize("text", ["참기름 한 큰 술 아 아니다 두 큰 술 먹었어", "참기름 1큰술 앗 아니 2큰술 먹었어"])
def test_a_hesitation_after_a_spoon_does_not_hide_the_correction(parse, text):
    out = parse(text, _item("참기름", 1, "큰술", (0.0, 0.0, 12.0)))
    assert _portions(out) == [("참기름", 2, "큰술")]
    assert out[0]["fat_g"] == pytest.approx(24.0, abs=0.05)


def test_half_of_a_spoon_left_over_is_half_of_its_nutrition(parse):
    out = parse("참기름 1 큰 술 절반 남겼어", _item("참기름", 1, "큰 술", (0.0, 0.0, 12.0)))
    assert (out[0]["unit"], out[0]["fat_g"]) == ("큰술", pytest.approx(6.0, abs=0.05))


def test_a_kilogram_before_another_food_is_never_a_bare_count(parse):
    out = parse("닭가슴살 1 kg 먹고 고구마 2개 먹었어",
                _item("닭가슴살", 1, "kg", (310.0, 0.0, 36.0)), _item("고구마", 2, "개", (4.8, 60.3, 0.3)))
    assert _portions(out) == [("닭가슴살", 1, "kg"), ("고구마", 2, "개")]
    assert out[0]["protein_g"] == pytest.approx(310.0, abs=0.2)


def test_an_unread_distance_is_never_a_bare_count(parse):
    out = parse("닭가슴살 먹고 5 키로 열심히 뛰었어", _item("닭가슴살", None, None, (31.0, 0.0, 3.6)))
    assert _portions(out) == [("닭가슴살", None, None)]


def test_without_an_llm_a_kilogram_does_not_join_two_foods(parse_without_llm):
    out = parse_without_llm("닭가슴살 1kg 먹고 고구마 2개 먹었어")
    assert sorted(item["food_name"] for item in out) == ["고구마", "닭가슴살"]
    assert ("고구마", 2, "개") in _portions(out)


def test_without_an_llm_a_spoon_glued_to_its_food_keeps_the_food(parse_without_llm):
    assert _portions(parse_without_llm("닭가슴살2작은 술 먹었어")) == [("닭가슴살", 2, "작은 술")]


# ---------- one spelling of a spoon from the LLM, the written one without it, whatever the food ----------

SPOON_GRAMS = {"큰": 12.0, "작은": 4.0}
SPOONED = {  # amount, macros of 1 g; none of these foods is in the parser's own table
    "고추장": (2, (0.05, 0.45, 0.02)),
    "땅콩버터": (1.5, (0.25, 0.2, 0.5)),
    "들기름": (1, (0.0, 0.0, 1.0)),
    "꿀": (0.5, (0.0, 0.8, 0.0)),
}
IN_THE_TABLE = {"오트밀": (16.9, 66.3, 6.9), "두부": (8.1, 1.9, 4.8), "프로틴": (75.0, 10.0, 6.0)}  # per 100 g
SPOON_SIZES = pytest.mark.parametrize("size", list(SPOON_GRAMS), ids=["tablespoon", "teaspoon"])
SPOON_STYLES = pytest.mark.parametrize("before, inside", [(" ", " "), ("", " "), (" ", ""), ("", "")],
                                       ids=["2_big_spoon", "2big_spoon", "2_bigspoon", "2bigspoon"])


def _spooned(food, size, amount=None):
    usual, per_gram = SPOONED[food]
    return tuple(round(value * (amount or usual) * SPOON_GRAMS[size], 1) for value in per_gram)


def _assert_macros(item, macros):
    assert tuple(item[key] for key in MACRO_KEYS) == pytest.approx(macros, abs=0.051)


@BOTH_SCHEMAS
@pytest.mark.parametrize("llm_unit", ["{}술", "{} 술", "{}  술"], ids=["llm-attached", "llm-spaced", "llm-two-spaces"])
@SPOON_STYLES
@SPOON_SIZES
@pytest.mark.parametrize("food", list(SPOONED))
def test_every_spelling_of_the_llms_spoon_is_logged_as_one_unit(parse, food, size, before, inside, llm_unit, typed):
    amount, macros = SPOONED[food][0], _spooned(food, size)
    out = parse(f"{food} {amount}{before}{size}{inside}술 먹었어",
                _item(food, amount, llm_unit.format(size), macros), typed=typed)
    assert _portions(out) == [(food, amount, f"{size}술")]
    _assert_macros(out[0], macros)


@pytest.mark.parametrize("llm_unit, amount", [("2 {} 술", 2), ("두 {} 술", 2), ("1/2 {} 술", 0.5), ("한 {} 술 반", 1.5)])
@SPOON_SIZES
@pytest.mark.parametrize("food", list(SPOONED))
def test_a_spoon_with_its_number_inside_the_llms_unit_is_the_same_unit(parse, food, size, llm_unit, amount):
    macros = _spooned(food, size, amount)
    unit = llm_unit.format(size)
    out = parse(f"{food} {unit} 먹었어", _item(food, None, unit, macros))
    assert _portions(out) == [(food, amount, f"{size}술")]
    _assert_macros(out[0], macros)


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", [
    "고추장 2 큰 술이랑 들기름 1 작은 술 먹었어", "고추장 2큰술이랑 들기름 1작은술 먹었어", "고추장 2큰 술, 들기름 1 작은술 먹었어",
])
def test_two_sizes_of_spoon_in_one_log_stay_two_units(parse, text, typed):
    big, small = _spooned("고추장", "큰"), _spooned("들기름", "작은")
    out = parse(text, _item("고추장", 2, "큰 술", big), _item("들기름", 1, "작은 술", small), typed=typed)
    assert _portions(out) == [("고추장", 2, "큰술"), ("들기름", 1, "작은술")]
    _assert_macros(out[0], big)
    _assert_macros(out[1], small)


@pytest.mark.parametrize("inside", ["", " "], ids=["attached", "spaced"])
@pytest.mark.parametrize("said, eaten", [("큰", "작은"), ("작은", "큰")], ids=["to-teaspoon", "to-tablespoon"])
@pytest.mark.parametrize("food", ["땅콩버터", "들기름"])
def test_a_corrected_size_of_spoon_changes_the_nutrition_by_three(parse, food, said, eaten, inside):
    text = f"{food} 3 {said}{inside}술 아니 3 {eaten}{inside}술 먹었어"
    for took in (said, eaten):  # the LLM read the retracted size, or already the right one
        out = parse(text, _item(food, 3, f"{took}{inside}술", _spooned(food, took, 3)))
        assert _portions(out) == [(food, 3, f"{eaten}술")]
        _assert_macros(out[0], _spooned(food, eaten, 3))


@pytest.mark.parametrize("unit", ["스푼", "티스푼", "숟가락", "숟갈", "컵", "g"])
@pytest.mark.parametrize("food", list(SPOONED))
def test_no_other_unit_becomes_a_tablespoon(parse, food, unit):
    amount, macros = (24, _spooned(food, "큰", 2)) if unit == "g" else (2, _spooned(food, "작은", 2))
    out = parse(f"{food} {amount} {unit} 먹었어", _item(food, amount, unit, macros))
    assert _portions(out) == [(food, amount, unit)]
    _assert_macros(out[0], macros)


@SPOON_STYLES
@SPOON_SIZES
@pytest.mark.parametrize("food", [*SPOONED, *IN_THE_TABLE])
def test_without_an_llm_every_food_keeps_the_written_spoon(parse_without_llm, food, size, before, inside):
    out = parse_without_llm(f"{food} 3{before}{size}{inside}술 먹었어")
    assert _portions(out) == [(food, 3, f"{size}{inside}술")]
    if food in IN_THE_TABLE:
        _assert_macros(out[0], tuple(value * 3 * SPOON_GRAMS[size] / 100 for value in IN_THE_TABLE[food]))


@SPOON_STYLES
@SPOON_SIZES
@pytest.mark.parametrize("food", list(IN_THE_TABLE))
def test_the_llms_spoon_weighs_what_the_written_one_weighs(parse, food, size, before, inside):
    # the same logs and the same grams as without an LLM; only the spelling is the canonical one
    macros = tuple(value * 3 * SPOON_GRAMS[size] / 100 for value in IN_THE_TABLE[food])
    out = parse(f"{food} 3{before}{size}{inside}술 먹었어", _item(food, 3, f"{size}{inside}술", macros))
    assert _portions(out) == [(food, 3, f"{size}술")]
    _assert_macros(out[0], macros)


# ---------- the size of one piece and the count of the pieces ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("size", ["200ml", "200 ml", "200미리", "200 미리", "200ml짜리", "200 ml짜리", "0.2 L x"])
def test_the_count_behind_a_size_is_the_amount(parse, size, typed):
    text = f"우유 {size} 2팩 마셨어"
    _assert_eaten(parse(text, _item("우유", 2, "팩"), typed=typed), ("우유", 2, "팩"))
    _assert_eaten(parse(text, _item("우유", 400, "ml"), typed=typed), ("우유", 400, "ml"))  # the LLM multiplied


@pytest.mark.parametrize("took", [2, 3], ids=["retracted", "corrected"])
def test_a_corrected_count_behind_a_size_is_the_corrected_count(parse, took):
    _assert_eaten(parse("우유 200ml 2팩 아니 3팩 마셨어", _item("우유", took, "팩")), ("우유", 3, "팩"))


@pytest.mark.parametrize("took, eaten", [(3, 3), (1, 3)], ids=["llm-right", "llm-wrong"])
def test_a_count_behind_a_size_belongs_to_the_food_in_front_of_it(parse, took, eaten):
    out = parse("두유 200ml 2팩이랑 우유 200ml 3팩 마셨어",
                _item("두유", 2, "팩", (14.0, 20.0, 8.0)), _item("우유", took, "팩"))
    assert _portions(out) == [("두유", 2, "팩"), ("우유", eaten, "팩")]
    assert out[0]["protein_g"] == pytest.approx(14.0, abs=0.2)
    assert out[1]["protein_g"] == pytest.approx(6.4 * eaten, abs=0.2)


def test_a_count_behind_a_size_is_not_lent_to_a_food_with_a_shorter_name(parse):
    out = parse("흑맥주 500ml 2잔이랑 맥주 마셨어",
                _item("흑맥주", 2, "잔", (4.0, 35.0, 0.0)), _item("맥주", None, None, (2.0, 17.5, 0.0)))
    assert _portions(out)[0] == ("흑맥주", 2, "잔")
    assert (out[1]["amount"], out[1]["unit"]) not in [(2, "잔"), (500, "ml")]


def test_the_same_size_at_two_meals_keeps_both_counts(parse):
    out = parse("아침에 우유 200ml 2팩 마시고 저녁에 우유 200ml 3팩 마셨어",
                _item("우유", 2, "팩", meal_type="breakfast"), _item("우유", 3, "팩", meal_type="dinner"))
    _assert_eaten(out, ("우유", 2, "팩"), ("우유", 3, "팩"))


def test_a_length_before_a_count_is_a_size_as_well(parse):
    _assert_eaten(parse("샌드위치 30 cm 1개 먹었어", _item("샌드위치", 1, "개")), ("샌드위치", 1, "개"))


def test_a_capsule_size_with_a_particle_is_not_a_bare_number(parse):
    fat = (0.0, 0.0, 1.0)  # 500 without its unit would be 500 g of fat capsules
    out = parse("루테인 500 mg짜리 2알 먹었어", _item("루테인", 2, "알", fat))
    assert _portions(out) == [("루테인", 2, "알")]
    assert out[0]["fat_g"] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("text, eaten", [
    ("삼겹살 600g 3인분 먹었어", (600, "g")),   # the weight of all servings, not of one
    ("삼겹살 600g 먹었어", (600, "g")),
])
def test_a_weight_next_to_servings_stays_the_amount(parse, text, eaten):
    # 인분 has no weight of its own here, so the macros of the LLM are for the written 600 g
    macros = (102.0, 0.0, 170.0)
    out = parse(text, _item("삼겹살", 3, "인분", macros))
    assert _portions(out) == [("삼겹살", *eaten)]
    assert tuple(out[0][key] for key in MACRO_KEYS) == pytest.approx(macros, abs=0.2)


@pytest.mark.parametrize("text, eaten", [
    ("루테인 500mg 2알 먹었어", ("루테인", 2, "알")), ("루테인 500 mg짜리 2알 먹었어", ("루테인", 2, "알")),
    ("환타 500ml짜리 2캔 마셨어", ("환타", 2, "캔")), ("환타 500미리 x 2캔 마셨어", ("환타", 2, "캔")),
    ("샌드위치 15cm 2개 먹었어", ("샌드위치", 2, "개")), ("200ml 우유 2팩 마셨어", ("우유", 2, "팩")),
    ("닭가슴살 200g 짜리 2개 먹었어", ("닭가슴살", 2, "개")),
])
def test_without_an_llm_a_size_is_no_part_of_the_name(parse_without_llm, text, eaten):
    assert _portions(parse_without_llm(text)) == [eaten]


# ---------- a distance is no weight of the food next to it ----------

WORKOUTS = [
    "닭가슴살 먹고 5키로 뛰었어", "닭가슴살 먹고 나서 5키로 뛰었어", "닭가슴살 먹었어. 5키로 정도 뛰었어",
    "닭가슴살 먹고 혼자 5키로나 뛰었어", "닭가슴살 먹고 60kg 벤치 했어", "5키로 혼자 뛰고 닭가슴살 먹었어",
    "5키로 다 같이 뛰고 닭가슴살 먹었어", "5키로나 뛰고 닭가슴살 먹었어", "1.5 키로 뛰고 닭가슴살 먹었어",
    "닭가슴살 먹고 나서 저녁에 5키로 뛰었어",
]


@pytest.mark.parametrize("text", WORKOUTS)
def test_without_an_llm_a_distance_or_a_lifted_weight_is_no_amount(parse_without_llm, text):
    assert _portions(parse_without_llm(text)) == _portions(parse_without_llm("닭가슴살 먹었어"))


@pytest.mark.parametrize("text", WORKOUTS)
def test_a_distance_or_a_lifted_weight_does_not_replace_the_llms_portion(parse, text):
    macros = (31.0, 0.0, 3.6)
    out = parse(text, _item("닭가슴살", None, None, macros))
    assert _portions(out) == [("닭가슴살", None, None)]
    assert tuple(out[0][key] for key in MACRO_KEYS) == macros


@pytest.mark.parametrize("text", ["오늘 아침에 5키로 뛰고 닭가슴살 먹었어", "오늘 아침에 5키로 혼자 뛰고 닭가슴살 먹었어"])
def test_a_run_before_breakfast_is_no_amount_of_the_breakfast(parse_without_llm, text):
    # the meal word stands between 오늘 and the distance
    assert _portions(parse_without_llm(text)) == _portions(parse_without_llm("닭가슴살 먹었어"))


@pytest.mark.parametrize("text, eaten", [
    ("닭가슴살 1키로 먹고 5키로 뛰었어", (1, "키로")), ("5키로 혼자 뛰고 닭가슴살 1키로 먹었어", (1, "키로")),
    ("닭가슴살 1키로 혼자 다 먹고 운동했어", (1, "키로")), ("닭가슴살 1.5kg 먹고 뛰었어", (1.5, "kg")),
    ("닭가슴살 200g 먹고 5키로 뛰었어", (200, "g")), ("닭가슴살 200g 먹고 5km 뛰었어", (200, "g")),
    ("닭가슴살 200g 먹었어. 30분 뛰었어", (200, "g")),
])
def test_a_kilogram_of_meat_next_to_a_run_is_still_eaten(parse_without_llm, text, eaten):
    assert _portions(parse_without_llm(text)) == [("닭가슴살", *eaten)]


@pytest.mark.parametrize("text", [
    "5키로 " + "혼자 " * 300 + "닭가슴살 먹었어", "닭가슴살 " + "1 작은 " * 200 + "술 먹었어",
    "루테인 " + "500 mg " * 200 + "2알 먹었어", "닭가슴살 " + "가" * 1500 + " 5키로 뛰었어",
    "우유 200ml 2팩, " * 60 + "마셨어",
], ids=["asides", "spoons", "sizes", "long-word", "many-foods"])
def test_a_long_repetitive_log_is_read_in_reasonable_time(parse_without_llm, text):
    began = time.perf_counter()
    parse_without_llm(text)
    assert time.perf_counter() - began < 5.0
