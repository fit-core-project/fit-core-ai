"""Whose portion is it: the table's total, the count of one person, or the eater's own dish?

Public `parse_diet_log` on synthetic logs only; the LLM is a stub and every food search is off. Every case runs
with an LLM that logged the whole order and with one that already logged the eaten part. Both must end at the
same portion, with the nutrition of exactly that portion: nothing is divided twice, nothing is left undivided.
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
    ("피자", "판"): PAN,
    ("피자", "조각"): tuple(value * 120.0 / 950.0 for value in PAN),  # food_units weights
    ("만두", "개"): (2.0, 7.0, 2.0),
    ("햄버거", "개"): (25.0, 40.0, 22.0),
    ("라면", "개"): (10.0, 80.0, 16.0),
    ("김밥", "줄"): (8.0, 60.0, 9.0),
    ("떡볶이", "인분"): (10.0, 90.0, 9.0),
    ("제육볶음", "인분"): (30.0, 20.0, 25.0),
    ("삼겹살", "인분"): (34.0, 0.0, 56.0),
    ("공기밥", "공기"): (5.0, 60.0, 0.6),
    ("콜라", "캔"): (0.0, 37.6, 0.0),
    ("샐러드", "접시"): (5.0, 15.0, 8.0),
    ("찜닭", "마리"): (100.0, 90.0, 60.0),
    ("닭가슴살", "g"): (0.31, 0.0, 0.036),
}

BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])
LLM_TOOK = pytest.mark.parametrize("llm_took", ["order", "part"])
THIRD = 1 / 3


def _item(name, amount, unit):
    macros = (round(value * amount, 1) for value in ONE[name, unit])
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros))}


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


def _cases(cases):
    """text, then (name, (amount, unit) ordered, (amount, unit) eaten) of every food."""
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


def _check(parse, text, foods, llm_took, typed=True):
    out = parse(text, *(_item(name, *(order if llm_took == "order" else eaten)) for name, order, eaten in foods), typed=typed)
    _assert_eaten(out, *((name, *eaten) for name, _order, eaten in foods))


# ---------- who shared it ----------

COMPANY = {
    "three-persons": ("세 사람이서 만두 12개 먹었어", ("만두", (12, "개"), (4, "개"))),
    "two-persons": ("두 사람이 피자 1판 나눠 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "three-in": ("3인이서 삼겹살 3인분 먹었어", ("삼겹살", (3, "인분"), (1, "인분"))),
    "company-then-dish": ("친구랑 피자 1판 나눠 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "company-after-a-consonant": ("남편이랑 피자 한 판 나눠 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "whose-friend": ("내 친구랑 피자 1판 나눠 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "dish-then-company": ("만두 6개 동생이랑 나눠 먹음", ("만두", (6, "개"), (3, "개"))),
    "half-each": ("피자 1판 언니랑 반씩 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "one-each": ("햄버거 2개를 동생이랑 하나씩 먹었어", ("햄버거", (2, "개"), (1, "개"))),
    "one-can-each": ("콜라 2캔 동생이랑 하나씩 마셨어", ("콜라", (2, "캔"), (1, "캔"))),
    "slices-each": ("피자 1판 시켰는데 동생이랑 4조각씩 먹었어", ("피자", (1, "판"), (4, "조각"))),
    "ordered-then-shared": ("여자친구랑 떡볶이 2인분 시켜서 나눠 먹었어", ("떡볶이", (2, "인분"), (1, "인분"))),
    "two-companions": ("엄마랑 아빠랑 피자 1판 나눠 먹었어", ("피자", (1, "판"), (THIRD, "판"))),
    "parents": ("엄마 아빠랑 만두 9개 나눠 먹었어", ("만두", (9, "개"), (3, "개"))),
    "own-dish-before": ("김밥 1줄 먹고 형이랑 피자 1판 나눠 먹었어", ("김밥", (1, "줄"), (1, "줄")), ("피자", (1, "판"), (0.5, "판"))),
    "own-dish-after": ("찜닭 1마리는 동생이랑 나눠 먹고 콜라 2캔은 나 혼자 마셨어",
                       ("찜닭", (1, "마리"), (0.5, "마리")), ("콜라", (2, "캔"), (2, "캔"))),
}


@BOTH_SCHEMAS
@LLM_TOOK
@_cases(COMPANY)
def test_the_company_divides_the_dish_it_shared(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


@_cases(COMPANY)
def test_without_an_llm_the_company_is_no_food(parse_without_llm, text, foods):
    assert _portions(parse_without_llm(text)) == [(name, pytest.approx(eaten[0], abs=0.001), eaten[1])
                                                  for name, _order, eaten in foods]


@LLM_TOOK
@_cases({
    "only-met": ("친구랑 만나서 김밥 1줄 먹었어", ("김밥", (1, "줄"), (1, "줄"))),
    "only-called": ("동생이랑 통화하면서 혼자 피자 1판 두 번에 나눠 먹었어", ("피자", (1, "판"), (1, "판"))),
    "number-unknown": ("친구들이랑 피자 2판 나눠 먹었어", ("피자", (2, "판"), (2, "판"))),
    "one-person-or-two": ("동생 친구랑 피자 1판 먹었어", ("피자", (1, "판"), (1, "판"))),
    "split-the-bill": ("친구랑 반씩 내고 햄버거 1개 먹었어", ("햄버거", (1, "개"), (1, "개"))),
    "a-bit-each": ("친구랑 피자 1판 조금씩 먹었어", ("피자", (1, "판"), (1, "판"))),
    "shared-something-else": ("동생이랑 햄버거 1개 먹었어. 수다 나눠 가며", ("햄버거", (1, "개"), (1, "개"))),
    "wanted-to-share": ("친구랑 나눠 먹으려고 피자 1판 시켰는데 내가 다 먹었어", ("피자", (1, "판"), (1, "판"))),
})
def test_company_that_shared_no_dish_divides_nothing(parse, text, foods, llm_took):
    _check(parse, text, foods, llm_took)


# ---------- a total of the table and a count of one person ----------

TOTALS = {
    "bowls": ("셋이서 삼겹살 3인분이랑 공기밥 3공기 먹었어", ("삼겹살", (3, "인분"), (1, "인분")), ("공기밥", (3, "공기"), (1, "공기"))),
    "cans-behind-the-food": ("피자 2판이랑 콜라 4캔 넷이서 나눠 먹었어", ("피자", (2, "판"), (0.5, "판")), ("콜라", (4, "캔"), (1, "캔"))),
    "cans-before-the-food": ("둘이서 1판 피자랑 4캔 콜라 나눠 먹었어", ("피자", (1, "판"), (0.5, "판")), ("콜라", (4, "캔"), (2, "캔"))),
    "next-clause": ("셋이서 삼겹살 3인분 먹고 공기밥 3공기도 먹었어",
                    ("삼겹살", (3, "인분"), (1, "인분")), ("공기밥", (3, "공기"), (1, "공기"))),
    "corrected-total": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라는 4캔", ("피자", (1, "판"), (0.5, "판")), ("콜라", (2, "캔"), (2, "캔"))),
}
EACH = {
    "count-first": ("둘이서 1개씩 햄버거 먹었어", ("햄버거", (2, "개"), (1, "개"))),
    "count-first-people-last": ("1인분씩 제육볶음 둘이서 먹었어", ("제육볶음", (2, "인분"), (1, "인분"))),
    "count-first-pieces": ("셋이서 2조각씩 피자 먹었어", ("피자", (6, "조각"), (2, "조각"))),
    "count-first-after-a-shared-dish": ("둘이서 피자 1판이랑 1개씩 햄버거 먹었어",
                                        ("피자", (1, "판"), (0.5, "판")), ("햄버거", (2, "개"), (1, "개"))),
    "count-first-in-the-next-clause": ("둘이서 만두 6개 먹고 1개씩 햄버거도 먹었어",
                                       ("만두", (6, "개"), (3, "개")), ("햄버거", (2, "개"), (1, "개"))),
    "respectively": ("둘이서 각각 햄버거 1개 먹었어", ("햄버거", (2, "개"), (1, "개"))),
    "for-every-person": ("셋이서 피자 2판 시켜서 사람마다 3조각 먹었어", ("피자", (2, "판"), (3, "조각"))),
    "each-and-total": ("셋이서 만두 3개씩 총 9개 먹었어", ("만두", (9, "개"), (3, "개"))),
}


@BOTH_SCHEMAS
@LLM_TOOK
@_cases({**TOTALS, **EACH})
def test_a_total_is_divided_and_a_count_per_person_is_not(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


@LLM_TOOK
@_cases({
    "no-even-split": ("둘이서 피자 1판이랑 콜라 3캔 먹었어", ("피자", (1, "판"), (0.5, "판")), ("콜라", (3, "캔"), (3, "캔"))),
    "one-bowl": ("셋이서 삼겹살 3인분이랑 공기밥 1공기 먹었어", ("삼겹살", (3, "인분"), (1, "인분")), ("공기밥", (1, "공기"), (1, "공기"))),
    "own-cans": ("둘이서 피자 1판 먹고 나는 콜라 2캔 마셨어", ("피자", (1, "판"), (0.5, "판")), ("콜라", (2, "캔"), (2, "캔"))),
    "own-cans-before": ("콜라 2캔 마시고 둘이서 피자 1판 먹었어", ("콜라", (2, "캔"), (2, "캔")), ("피자", (1, "판"), (0.5, "판"))),
    "own-cans-said-last": ("둘이서 피자 1판이랑 콜라 2캔 시켰는데 콜라는 나 혼자 마셨어",
                           ("피자", (1, "판"), (0.5, "판")), ("콜라", (2, "캔"), (2, "캔"))),
    "own-cans-out-of-the-total": ("넷이서 피자 2판이랑 콜라 4캔 시켰는데 나는 콜라 2캔 마셨어",
                                  ("피자", (2, "판"), (0.5, "판")), ("콜라", (4, "캔"), (2, "캔"))),
    "other-meal": ("점심에 둘이서 피자 1판 먹고 저녁에 콜라 2캔 마셨어", ("피자", (1, "판"), (0.5, "판")), ("콜라", (2, "캔"), (2, "캔"))),
    "each-of-the-first-food": ("둘이서 김밥 1줄씩 떡볶이 2인분 먹었어", ("김밥", (2, "줄"), (1, "줄")), ("떡볶이", (2, "인분"), (1, "인분"))),
})
def test_an_own_or_unclear_count_is_not_split_by_the_table(parse, text, foods, llm_took):
    _check(parse, text, foods, llm_took)


# ---------- a correction said after another food, or about the people ----------

PEOPLE_CORRECTED = {
    "after-the-verb": ("피자 1판 둘이서 나눠 먹었어 아니 셋이서", ("피자", (1, "판"), (THIRD, "판"))),
    "after-the-verb-with-a-verb": ("둘이서 피자 1판 먹었어. 아니다 넷이서 먹었어", ("피자", (1, "판"), (0.25, "판"))),
    "twice": ("둘이서 피자 1판 먹었어 아니 셋이서 먹었어 아니 넷이서 먹었어", ("피자", (1, "판"), (0.25, "판"))),
    "it-was": ("둘이서 만두 12개 먹었어 아니 셋이었어", ("만두", (12, "개"), (4, "개"))),
    "company": ("동생이랑 피자 1판 나눠 먹었어 아니 셋이서", ("피자", (1, "판"), (THIRD, "판"))),
    "after-another-food": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 셋이서", ("피자", (1, "판"), (THIRD, "판")), ("만두", (6, "개"), (2, "개"))),
    "of-the-first-dish": ("피자 1판은 둘이서 먹고 만두 9개는 셋이서 먹었어 아니 피자는 넷이서",
                          ("피자", (1, "판"), (0.25, "판")), ("만두", (9, "개"), (3, "개"))),
    "companions": ("친구 둘이랑 아니 셋이랑 피자 2판 나눠 먹었어", ("피자", (2, "판"), (0.5, "판"))),
    "is-not-but": ("둘이서가 아니라 셋이서 만두 9개 먹었어", ("만두", (9, "개"), (3, "개"))),
    "people-and-count": ("둘이서 만두 6개 먹었어 아니 셋이서 만두 9개 먹었어", ("만두", (6, "개"), (3, "개"))),
    "last-table-only": ("점심에 둘이서 피자 1판 먹고 저녁에 셋이서 만두 12개 먹었어 아니 넷이서",
                        ("피자", (1, "판"), (0.5, "판")), ("만두", (12, "개"), (3, "개"))),
}
COUNT_CORRECTED = {
    "count-before-the-food": ("만두 5개랑 햄버거 2개 먹었어 아니 3개 만두", ("만두", (5, "개"), (3, "개")), ("햄버거", (2, "개"), (2, "개"))),
    "count-before-the-food-it-was": ("만두 다섯 개랑 햄버거 두 개 먹었어 아니다 세 개 만두였어",
                                     ("만두", (5, "개"), (3, "개")), ("햄버거", (2, "개"), (2, "개"))),
    "every-count-before-its-food": ("둘이서 2인분 떡볶이랑 1줄 김밥 먹었어 아니 2줄 김밥",
                                    ("떡볶이", (2, "인분"), (1, "인분")), ("김밥", (1, "줄"), (1, "줄"))),
    "order-after-the-own-part": ("셋이서 피자 2판 시켜서 3조각은 내가 먹었어 아니 피자 1판이었어", ("피자", (2, "판"), (3, "조각"))),
    "own-part": ("셋이서 만두 9개 시켜서 4개는 내가 먹었어 아니 5개", ("만두", (9, "개"), (5, "개"))),
    "before-the-order": ("피자 2판 아니 1판 시켜서 동생이랑 나눠 먹었어", ("피자", (2, "판"), (0.5, "판"))),
    "shared-dish-after-the-own-dish": ("떡볶이 2인분 동생이랑 나눠 먹고 김밥 1줄은 내가 먹었어 아니 떡볶이는 3인분",
                                       ("떡볶이", (2, "인분"), (1.5, "인분")), ("김밥", (1, "줄"), (1, "줄"))),
}


@BOTH_SCHEMAS
@LLM_TOOK
@_cases({**PEOPLE_CORRECTED, **COUNT_CORRECTED})
def test_a_correction_reaches_its_own_people_and_food(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


@LLM_TOOK
@_cases({
    "a-remark-about-people": ("둘이서 피자 1판 먹었어 아니 셋이서 간 건데 친구는 구경만 했어", ("피자", (1, "판"), (0.5, "판"))),
    "more-of-the-first-food": ("만두 5개랑 햄버거 2개 먹었어 아니 3개 만두 더 시킬걸", ("만두", (5, "개"), (5, "개")), ("햄버거", (2, "개"), (2, "개"))),
})
def test_a_remark_is_no_correction(parse, text, foods, llm_took):
    _check(parse, text, foods, llm_took)


# ---------- the eater's own dish next to a shared one ----------

OWNED = {
    "my-dish-first": ("내 라면 1개랑 떡볶이 2인분은 둘이서 나눠 먹었어", ("라면", (1, "개"), (1, "개")), ("떡볶이", (2, "인분"), (1, "인분"))),
    "my-dish-last": ("둘이서 피자 1판이랑 내 샐러드 1접시 먹었어", ("피자", (1, "판"), (0.5, "판")), ("샐러드", (1, "접시"), (1, "접시"))),
    "was-mine": ("둘이서 피자 1판이랑 샐러드 1접시 먹었는데 샐러드는 내 거였어",
                 ("피자", (1, "판"), (0.5, "판")), ("샐러드", (1, "접시"), (1, "접시"))),
    "is-mine-and": ("샐러드 1접시는 내 거고 피자 1판은 친구랑 나눠 먹었어", ("샐러드", (1, "접시"), (1, "접시")), ("피자", (1, "판"), (0.5, "판"))),
    "each-before-a-shared-dish": ("각자 콜라 1캔이랑 피자 1판은 둘이서 나눠 먹었어", ("콜라", (1, "캔"), (1, "캔")), ("피자", (1, "판"), (0.5, "판"))),
    "my-dish-shared": ("내 떡볶이 1인분 둘이서 나눠 먹었어", ("떡볶이", (1, "인분"), (0.5, "인분"))),
}


@BOTH_SCHEMAS
@LLM_TOOK
@_cases(OWNED)
def test_the_eaters_own_dish_is_not_shared(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


# ---------- an explicit allocation ----------

ALLOCATED = {
    "mine-said-after-the-count": ("셋이서 피자 2판 시켜서 3조각은 내가 먹었어", ("피자", (2, "판"), (3, "조각"))),
    "the-rest-went-elsewhere": ("피자 1판 시켜서 3조각은 내가 먹고 나머지는 동생이 먹었어", ("피자", (1, "판"), (3, "조각"))),
    "theirs-then-mine": ("둘이서 만두 9개 시켜서 5개는 동생이 먹고 4개는 내가 먹었어", ("만두", (9, "개"), (4, "개"))),
    "out-of-a-total": ("만두 9개 중에 5개는 동생이 먹고 4개는 내가 먹었어", ("만두", (9, "개"), (4, "개"))),
    "a-serving": ("셋이서 떡볶이 3인분 먹었는데 1인분은 내가 먹었어", ("떡볶이", (3, "인분"), (1, "인분"))),
    "named-again": ("둘이서 만두 9개랑 콜라 2캔 시켜서 만두 4개는 내가 먹었어", ("만두", (9, "개"), (4, "개")), ("콜라", (2, "캔"), (1, "캔"))),
    "a-list": ("만두 9개를 나 4개 동생 5개로 나눠 먹었어", ("만두", (9, "개"), (4, "개"))),
    "a-list-mine-last": ("만두 9개를 동생 5개 나 4개로 나눠 먹었어", ("만두", (9, "개"), (4, "개"))),
    "a-list-behind-the-meal": ("둘이서 만두 9개 나눠 먹었는데 나 4개 동생 5개", ("만두", (9, "개"), (4, "개"))),
    "shared-and-i-had": ("셋이서 만두 9개 나눠서 4개 먹었어", ("만두", (9, "개"), (4, "개"))),
    "shared-but-i-had": ("셋이서 피자 2판 나눠 먹었는데 3조각 먹었어", ("피자", (2, "판"), (3, "조각"))),
}


@BOTH_SCHEMAS
@LLM_TOOK
@_cases(ALLOCATED)
def test_an_allocated_count_is_eaten_whole(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


@_cases({name: case for name, case in ALLOCATED.items() if name != "named-again"})
def test_without_an_llm_the_others_parts_are_no_food(parse_without_llm, text, foods):
    assert [portion[1:] for portion in _portions(parse_without_llm(text))] == [foods[0][2]]


def test_a_whole_dish_of_the_eater_is_no_part_of_the_dish_before_it(parse):
    out = parse("셋이서 만두 9개 먹고 라면 1개는 내가 먹었어", _item("만두", 9, "개"), _item("라면", 1, "개"))
    _assert_eaten(out, ("만두", 3, "개"), ("라면", 1, "개"))


def test_what_the_table_had_before_a_leftover_is_not_the_eaters_part(parse):
    out = parse("셋이서 만두 20개 나눠서 15개 먹고 5개 남겼어", _item("만두", 20, "개"))
    _assert_eaten(out, ("만두", 5, "개"))


def test_a_dish_only_another_person_ate_is_not_moved_to_the_eater(parse):
    out = parse("김밥 1줄은 동생이 먹고 나는 만두 3개 먹었어", _item("만두", 3, "개"))
    _assert_eaten(out, ("만두", 3, "개"))


# ---------- company of a workout is no company of the meal ----------

@BOTH_SCHEMAS
@LLM_TOOK
@_cases({
    "weights-then-meal": ("친구랑 둘이서 헬스하고 닭가슴살 200g 먹었어", ("닭가슴살", (200, "g"), (200, "g"))),
    "run-then-meal": ("셋이서 5km 뛰고 김밥 1줄 먹었어", ("김밥", (1, "줄"), (1, "줄"))),
    "shared-sets": ("친구랑 스쿼트 5세트 나눠 하고 닭가슴살 200g 먹었어", ("닭가슴살", (200, "g"), (200, "g"))),
    "meal-then-weights": ("닭가슴살 200g 먹고 둘이서 헬스했어", ("닭가슴살", (200, "g"), (200, "g"))),
    "a-dish-for-the-table": ("둘이서 등산하고 피자 1판 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "said-to-be-shared": ("둘이서 헬스하고 김밥 1줄 나눠 먹었어", ("김밥", (1, "줄"), (0.5, "줄"))),
    "run-then-a-shared-dish": ("둘이서 5km 뛰고 나서 떡볶이 2인분 나눠 먹었어", ("떡볶이", (2, "인분"), (1, "인분"))),
    "meal-of-two-after-a-workout": ("헬스 끝나고 둘이서 만두 6개 먹었어", ("만두", (6, "개"), (3, "개"))),
    "meal-of-three-before-a-run": ("셋이서 피자 2판 먹고 5km 뛰었어", ("피자", (2, "판"), (2 / 3, "판"))),
})
def test_only_a_shared_meal_is_divided(parse, text, foods, llm_took, typed):
    _check(parse, text, foods, llm_took, typed)


# ---------- everything else is left alone ----------

@pytest.mark.parametrize("text", [
    "아침에 계란 두 개랑 우유 한 잔 마시고 헬스 1시간 했어", "총각김치 1접시랑 따로국밥 1그릇 먹었어",
    "내가 만든 김밥 1줄 먹었어", "내 생각엔 만두 3개 먹은 듯", "친구가 준 만두 3개 혼자 먹었어",
    "인형과 놀다가 만두 3개 먹었어", "2개 만두 먹었어", "김밥 2줄이랑 만두 5개 먹었어 아니 김밥은 1줄",
    "나는 피자 2조각, 동생은 3조각 남겼어", "둘이서 피자 1판 시켜서 나는 3조각 먹었어",
])
def test_a_log_the_parser_already_reads_is_not_rewritten(text):
    names = ["계란", "우유", "총각김치", "따로국밥", "김밥", "만두", "피자"]
    assert restate_portions(restate_people(text, names), names) == text


@pytest.mark.parametrize("text", [
    "남편이랑 " * 300 + "피자 1판 나눠 먹었어", "만두 9개를 나 4개 동생 5개로 " * 100 + "나눠 먹었어",
    "둘이서 콜라 2캔 " * 100 + "마셨어 아니 셋이서", "가" * 1500 + " 내 만두 3개는 내가 먹었어 아니 셋이서",
], ids=["company", "allocations", "people", "long-word"])
def test_restating_a_long_log_is_quick(text):
    # only this step: the time of the parser itself grows with the number of foods, whatever they are
    names = ["피자", "만두", "콜라"]
    restate_portions(restate_people("만두 1개", names), names)  # the patterns are built once
    began = time.perf_counter()
    restate_portions(restate_people(text, names), names)
    assert time.perf_counter() - began < 1.0
