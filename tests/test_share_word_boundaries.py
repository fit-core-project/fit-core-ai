"""Three short spoken forms in a shared meal, read like the longer ones that say the same.

"내 건 네 개" is "내 거는 네 개", "내 몫은 다섯 조각, 하나 남겼어" leaves one 조각, and "반반 나눠" is "반씩 나눠": no half portion and no food
called 반반. Public `parse_diet_log` on synthetic logs: with the LLM down, with one that found nothing, and with one that logged the
order or already the eater's part. Every food search is off. A dish, another count or a count that may be of something else stays.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {"만두": (2.0, 7.0, 2.0), "약과": (1.2, 26.0, 7.0), "교자": (2.5, 8.0, 3.0), "피자": (11.0, 30.0, 10.0),  # macros of one
       "콜라": (0.0, 38.0, 0.0), "치킨": (18.0, 9.0, 15.0)}
OF_THE_TABLE = {"콜라", "치킨"}  # the parser puts its own nutrition in the place of the model's


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, model="down", foods=()):
        def get_llm(*_args, **_kwargs):
            if model == "down":
                raise RuntimeError("stub: LLM unavailable")
            items = [{"food_name": name, "amount": amount, "unit": unit, **{key: one * amount for key, one in zip(MACRO_KEYS, ONE[name])}}
                     for name, order, part, unit in foods for amount in [order if model == "order" else part]]
            answer = {"items": []} if model == "empty" else LLMDietLog(
                items=[LLMDietItem.model_validate({"eaten": True, **item}) for item in items])
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


ANY_MODEL = pytest.mark.parametrize("model", ["down", "empty", "order", "part"])
NO_ORDER = pytest.mark.parametrize("model", ["down", "empty", "part"])  # no order is written that a model could log
NO_MODEL = pytest.mark.parametrize("model", ["down", "empty"])


def _cases(cases):
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


def _check(parse, model, text, foods):
    """`foods`: (name, what was ordered, what the eater had, unit). The nutrition is that of the eater's part."""
    names = [name for name, *_rest in foods]
    out = sorted(parse(text, model, foods), key=lambda i: names.index(i["food_name"]) if i["food_name"] in names else -1)
    got = [(i["food_name"], i["amount"], i["unit"]) for i in out]
    assert got == [(name, pytest.approx(part, abs=0.001), unit) for name, _order, part, unit in foods], f"{got} {text}"
    for item, (name, _order, part, unit) in zip(out, foods):
        if model in ("order", "part") and name not in OF_THE_TABLE:
            expected = [one * part for one in ONE[name]]
        else:
            alone, = parse(f"{name} {part:.4g}{unit} 먹었어", model, [(name, part, part, unit)])
            expected = [alone[key] for key in MACRO_KEYS]
        for key, value in zip(MACRO_KEYS, expected):
            assert item[key] == (value if value is None else pytest.approx(value, abs=0.2)), (name, key)


# ---------- "내 건", "제 건", "동생 건" ----------

@ANY_MODEL
@_cases({
    "both": ("둘이서 만두 10개 시켜서 내 건 네 개, 동생 건 여섯 개", ("만두", 10, 4, "개")),
    "joined": ("둘이서 만두 10개 시켜서 내건 3개야", ("만두", 10, 3, "개")),
    "polite": ("둘이서 약과 12개 시켜서 제 건 다섯 개예요", ("약과", 12, 5, "개")),
    "tense": ("셋이서 교자 15개 시켜서 제 껀 7개였어요", ("교자", 15, 7, "개")),
    "tense-joined": ("셋이서 교자 15개 시켜서 내껀 여덟 개", ("교자", 15, 8, "개")),
    "theirs-first": ("둘이서 만두 10개 시켰는데 언니 건 만두 일곱 개, 내 건 만두 세 개", ("만두", 10, 3, "개")),
    "slices": ("둘이서 피자 8조각 시켜서 제 건 5조각, 동생 건 3조각이에요", ("피자", 8, 5, "조각")),
    "left-some": ("둘이서 약과 12개 시켜서 내 건 여덟 개, 두 개 남겼어", ("약과", 12, 6, "개")),
    "next-to-a-shared-dish": ("둘이서 만두 10개랑 약과 4개 시켜서 내 건 만두 세 개, 동생 건 만두 일곱 개", ("만두", 10, 3, "개"), ("약과", 4, 2, "개")),
    "corrected": ("둘이서 만두 10개 시켜서 내 건 네 개 아니 세 개", ("만두", 10, 3, "개")),
})
def test_a_contracted_mine_is_mine(parse, model, text, foods):
    _check(parse, model, text, foods)


@NO_ORDER
@_cases({
    "both": ("내 건 약과 5개, 언니 건 약과 7개", ("약과", 5, 5, "개")),
    "polite": ("제 건 만두 네 개고 엄마 건 만두 다섯 개예요", ("만두", 4, 4, "개")),
    "theirs-first": ("동생 건 만두 여섯 개, 내 건 만두 네 개", ("만두", 4, 4, "개")),
    "a-second-dish": ("만두 4개 먹고 내 건 콜라 1캔 마셨어", ("만두", 4, 4, "개"), ("콜라", 1, 1, "캔")),
})
def test_a_contracted_mine_without_an_order(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- "하나 남겼어" of a share counted in another unit than 개 ----------

@ANY_MODEL
@_cases({
    "one": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 하나 남겼어", ("피자", 8, 4, "조각")),
    "two": ("둘이서 피자 8조각 시켜서 내 몫은 6조각이었는데 둘 남겼어", ("피자", 8, 4, "조각")),
    "three": ("셋이서 피자 12조각 시켜서 나는 여섯 조각 받았는데 셋 남겼어", ("피자", 12, 3, "조각")),
    "five": ("둘이서 약과 20개 시켜서 내 몫은 아홉 개, 다섯 남겼어", ("약과", 20, 4, "개")),
    "cans": ("둘이서 콜라 6캔 시켜서 내 몫은 4캔, 그중 하나는 남겼어", ("콜라", 6, 3, "캔")),
    "contracted": ("둘이서 피자 10조각 시켜서 내 건 일곱 조각, 셋 남겼어", ("피자", 10, 4, "조각")),
    "corrected": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 하나 남겼어 아니 둘 남겼어", ("피자", 8, 3, "조각")),
    "beside-theirs": ("둘이서 피자 8조각 시켜서 내 건 네 조각, 하나 남겼고 동생은 네 조각", ("피자", 8, 3, "조각")),
})
def test_a_bare_leftover_is_counted_like_the_share(parse, model, text, foods):
    _check(parse, model, text, foods)


@NO_MODEL
@_cases({
    "equal-split": ("셋이서 피자 9조각 나눴고 나는 하나 남겼어", ("피자", 9, 2, "조각")),
    "larger": ("둘이서 약과 16개 나눴고 나는 다섯 남겼어", ("약과", 16, 3, "개")),
    "the-table-left-one": ("둘이서 피자 9조각 나눠 먹고 하나 남겼어", ("피자", 9, 4, "조각")),
})
def test_a_bare_leftover_of_an_equal_share(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "a-bite": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 한 입 남겼어", ("피자", 8, 5, "조각")),
    "another-counter": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 한 개 남겼어", ("피자", 8, 5, "조각")),
    "a-slice-of-one": ("둘이서 피자 2판 시켜서 내 몫은 1판, 하나 남겼어", ("피자", 2, 1, "판")),
    "more-than-the-share": ("둘이서 피자 8조각 시켜서 내 몫은 두 조각, 셋 남겼어", ("피자", 8, 2, "조각")),
    "somebody-else": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 동생은 하나 남겼어", ("피자", 8, 5, "조각")),
    "none-left": ("둘이서 피자 8조각 시켜서 내 몫은 다섯 조각, 하나도 안 남겼어", ("피자", 8, 5, "조각")),
})
def test_a_leftover_of_something_else_is_not_taken_off(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- "반반" ----------

@ANY_MODEL
@_cases({
    "divided": ("둘이서 만두 10개 반반 나눠 먹었어", ("만두", 10, 5, "개")),
    "eaten": ("친구랑 만두 8개 반반 먹었어", ("만두", 8, 4, "개")),
    "each": ("언니랑 피자 1판 반반씩 먹었어", ("피자", 1, 0.5, "판")),
    "into": ("둘이서 약과 6개를 반반으로 나눴어", ("약과", 6, 3, "개")),
    "people-behind": ("만두 14개 둘이서 반반 먹었어", ("만두", 14, 7, "개")),
    "two-dishes": ("둘이서 만두 10개랑 약과 4개 반반 나눠 먹었어", ("만두", 10, 5, "개"), ("약과", 4, 2, "개")),
    "said-twice": ("동생이랑 만두 12개 반씩반씩 나눠 먹었어", ("만두", 12, 6, "개")),
    "spaced": ("둘이서 만두 10개 반 반 나눠 먹었어", ("만두", 10, 5, "개")),
    "drunk": ("둘이서 콜라 4캔 반반 나눠 마셨어", ("콜라", 4, 2, "캔")),
    "chicken-pieces": ("둘이서 치킨 8조각 반반 나눠 먹었어", ("치킨", 8, 4, "조각")),
    "nobody-named": ("만두 10개 반반 나눠 먹었어", ("만두", 10, 5, "개")),
    "a-date": ("1/4 둘이서 만두 10개 반반 나눠 먹었어", ("만두", 10, 5, "개")),
    "an-independent-count": ("둘이서 만두 10개 반반 나눠 먹고 약과 1개는 내가 먹었어", ("만두", 10, 5, "개"), ("약과", 1, 1, "개")),
})
def test_half_and_half_shares_the_dish(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "half-a-piece": ("만두 반 개 먹었어", ("만두", 0.5, 0.5, "개")),
    "only-half": ("피자 1판 반만 먹었어", ("피자", 1, 0.5, "판")),
    "one-and-a-half-each": ("둘이서 만두 3개 반 반씩 나눠 먹었어", ("만두", 3.5, 1.75, "개")),
})
def test_a_real_half_stays_a_half(parse, model, text, foods):
    _check(parse, model, text, foods)


@pytest.mark.parametrize("text, name, amount, unit", [
    ("반반 치킨 1마리 먹었어", "반반 치킨", 1, "마리"), ("반반피자 2조각 먹었어", "반반피자", 2, "조각"), ("친구랑 치킨 반반 먹었어", "치킨 반반", None, None),
    ("피자 반반 먹었어", "피자 반반", None, None), ("둘이서 반반 피자 1판 나눠 먹었어", "반반 피자", 0.5, "판"),
], ids=["chicken", "one-word", "in-company", "pizza", "shared"])
def test_a_dish_called_half_and_half_is_kept(parse, text, name, amount, unit):
    item, = parse(text)
    assert (item["food_name"], item["amount"], item["unit"]) == (name, amount, unit)
    assert diet_personal.spell_out_shares(text) == text


@NO_MODEL
@pytest.mark.parametrize("short, long", [
    ("둘이서 만두 10개 시켜서 내 건 네 개, 동생 건 여섯 개", "둘이서 만두 10개 시켜서 내 거는 네 개, 동생 거는 여섯 개"),
    ("둘이서 피자 8조각 나눠 먹고 하나 남겼어", "둘이서 피자 8조각 나눠 먹고 1조각 남겼어"),
    ("친구랑 만두 8개 반반 먹었어", "친구랑 만두 8개 반씩 먹었어"),
    # open in both forms: "동생 거" is logged as a food behind the eater's leftover
    ("둘이서 피자 8조각 시켜서 내 건 네 조각, 하나 남겼고 동생 건 네 조각", "둘이서 피자 8조각 시켜서 내 거는 네 조각, 한 조각 남겼고 동생 거는 네 조각"),
], ids=["mine", "left", "half", "their-share-behind-my-leftover"])
def test_the_short_form_reads_like_the_long_one(parse, model, short, long):
    assert parse(short, model) == parse(long, model)


def test_a_split_bill_and_a_plan_are_no_shared_meal(parse):
    assert [(i["amount"], i["unit"]) for i in parse("친구랑 반반 내고 만두 4개 먹었어")] == [(4, "개")]
    assert parse("둘이서 만두 10개 반반 나눠 먹으려다 안 먹었어") == []


# ---------- what is not one of these forms is not touched ----------

@pytest.mark.parametrize("text", [
    "내 건포도 20알 먹었어", "제 건빵 10개 먹었어", "내 건강즙 1팩 마셨어", "어제 건 만두 2개", "내가 먹은 건 만두 4개", "내 거는 만두 4개, 동생 몫은 6개",
    "치킨 반반 시켜서 혼자 먹었어", "둘이서 치킨 반반 나눠 먹었어", "후라이드 반 양념 반 먹었어", "반반 나눠 먹는 피자 1판 먹었어", "약과 반반 먹었어", "떡볶이 반반 먹었어",
    "피자 8조각 시켜서 하나 남겼어", "둘이서 피자 8조각이랑 콜라 2캔 시켜서 나는 하나 남겼어", "둘이서 떡볶이 4인분 시켜서 내 몫은 2인분, 하나 남겼어", "내 몫은 고기 300g, 하나 남겼어",
    "내 몫은 피자 5조각, 만두 하나 남겼어", "점심에 내 몫은 피자 5조각, 저녁에 하나 남겼어", "내 몫은 피자 5조각, 하나 남김없이 먹었어", "둘이서 피자 2판 나눠 먹고 하나 남겼어", "하나 남겼어", "",
])
def test_other_words_stay_as_they_were_written(text):
    assert diet_personal.spell_out_shares(text) == text


def test_reading_a_long_log_is_quick():
    diet_personal.spell_out_shares("내 건 만두 4개")  # the patterns are built once
    for text in ("내 건 만두 4조각, 하나 남겼어. " * 60, "내 건 " * 1000, "반반 " * 1000 + "먹었어", "하나 남겼어 " * 300, "내 몫은 " + "가" * 4000 + " 하나 남겼어"):
        began = time.perf_counter()
        diet_personal.spell_out_shares(text)
        assert time.perf_counter() - began < 2.0
