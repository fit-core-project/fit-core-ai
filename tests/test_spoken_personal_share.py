"""The eater's part said without a verb: "내가 먹은 건 만두 4개, 동생은 만두 6개", "내 몫은 여섯 개, 두 개 남겼어".

What another diner is said to have had is no intake of the eater, and what the eater left of their own allocation is taken
off that allocation only. Public `parse_diet_log` on synthetic logs: with the LLM down, with one that found nothing, and with
one that logged the order or already the eater's part. Every food search is off. Where the wording leaves open whose count it is,
or whether the leftover came out of the stated part, the log stays as it was written.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {"만두": (2.0, 7.0, 2.0), "약과": (1.2, 26.0, 7.0), "김밥": (8.0, 60.0, 9.0), "교자": (2.5, 8.0, 3.0),  # macros of one
       "김치 만두": (2.0, 7.0, 2.0), "초밥": (2.0, 6.5, 0.5)}


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, model, foods=()):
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


def _cases(cases):
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


def _check(parse, model, text, foods):
    """`foods`: (name, what was ordered, what the eater had, unit). The nutrition is that of the eater's part."""
    names = [name for name, *_rest in foods]
    # the order of the dishes is not what is tested here
    out = sorted(parse(text, model, foods), key=lambda i: names.index(i["food_name"]) if i["food_name"] in names else -1)
    got = [(i["food_name"], i["amount"], i["unit"]) for i in out]
    assert got == [(name, pytest.approx(part, abs=0.001), unit) for name, _order, part, unit in foods], f"{got} {text}"
    for item, (name, _order, part, unit) in zip(out, foods):
        if model in ("order", "part"):
            expected = [one * part for one in ONE[name]]
        else:
            alone, = parse(f"{name} {part:.4g}{unit} 먹었어", model)
            expected = [alone[key] for key in MACRO_KEYS]
        for key, value in zip(MACRO_KEYS, expected):
            assert item[key] == (value if value is None else pytest.approx(value, abs=0.2)), (name, key)


# ---------- "what I ate was …", next to the same dish of somebody else ----------

FOUR, FIVE, ROLL = ("만두", 4, 4, "개"), ("약과", 5, 5, "개"), ("김밥", 1, 1, "줄")


@NO_ORDER
@_cases({
    "what-i-ate": ("내가 먹은 건 만두 4개, 동생은 만두 6개", FOUR),
    "number-words": ("내가 먹은 건 만두 네 개고 동생은 만두 여섯 개", FOUR),
    "polite": ("제가 먹은 거는 만두 네 개, 엄마는 만두 다섯 개예요", FOUR),
    "my-share": ("내 몫은 약과 다섯 개, 언니는 약과 일곱 개", FIVE),
    "my-share-one-verb": ("내 몫은 약과 5개, 언니는 약과 7개 먹었어", FIVE),
    "both-shares": ("내 몫은 약과 다섯 개, 언니 몫은 약과 일곱 개", FIVE),
    "both-ate": ("내가 먹은 건 약과 5개고 언니가 먹은 건 약과 7개야", FIVE),
    "theirs-first": ("동생은 만두 여섯 개, 내 몫은 만두 네 개", FOUR),
    "their-share-first": ("동생 몫은 만두 6개고 내 몫은 만두 4개", FOUR),
    "two-others": ("내 몫은 만두 4개, 동생은 만두 6개, 언니는 만두 다섯 개", FOUR),
    "the-same-count": ("내가 먹은 건 만두 네 개, 동생도 만두 네 개", FOUR),
    "sentences": ("내가 먹은 건 만두 4개. 동생은 만두 6개.", FOUR),
    "any-name": ("내가 먹은 건 만두 4개, 지호는 만두 6개", FOUR),
    "two-dishes": ("내가 먹은 건 만두 4개랑 김밥 1줄, 동생은 만두 6개", FOUR, ROLL),
    "their-other-dish": ("내 몫은 만두 4개, 동생은 김밥 2줄", FOUR),
    "two-word-name": ("내가 먹은 건 김치 만두 네 개, 동생은 김치 만두 여섯 개", ("김치 만두", 4, 4, "개")),
    "another-meal": ("점심에 내 몫은 만두 4개, 동생은 만두 6개. 저녁에 김밥 1줄 먹었어", FOUR, ROLL),
})
def test_what_another_diner_had_is_no_intake(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "of-an-order": ("만두 10개 시켰는데 내 몫은 만두 4개, 동생은 만두 6개", ("만두", 10, 4, "개")),
    "of-a-shared-order": ("둘이서 만두 열 개 시켜서 내가 먹은 건 만두 네 개, 동생은 만두 여섯 개", ("만두", 10, 4, "개")),
    "without-the-dish": ("둘이서 만두 10개 시켜서 내 몫은 네 개, 동생은 여섯 개", ("만두", 10, 4, "개")),
    "theirs-first": ("둘이서 약과 12개 시켜서 언니 몫은 약과 일곱 개, 내 몫은 약과 다섯 개", ("약과", 12, 5, "개")),
    "three-people": ("셋이서 교자 15개 시켜서 내가 먹은 건 교자 네 개고 동생은 교자 다섯 개, 언니는 교자 여섯 개", ("교자", 15, 4, "개")),
    "next-to-a-shared-dish": ("둘이서 만두 10개랑 김밥 2줄 시켜서 내가 먹은 건 만두 네 개, 동생은 만두 여섯 개", ("만두", 10, 4, "개"), ("김밥", 2, 1, "줄")),
})
def test_my_part_of_an_order_next_to_theirs(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- a leftover of the eater's own allocation ----------

@ANY_MODEL
@_cases({
    "my-share": ("둘이서 만두 열 개 나눠서 내 몫은 여섯 개, 두 개 남겼어", ("만두", 10, 4, "개")),
    "my-share-was": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개였는데 두 개 남겼어", ("만두", 10, 4, "개")),
    "my-share-and": ("셋이서 약과 12개 시켜서 내 몫은 다섯 개고 하나 남겼어", ("약과", 12, 4, "개")),
    "got": ("셋이서 약과 12개 시켰고 나는 다섯 개 받았는데 두 개는 남겼어", ("약과", 12, 3, "개")),
    "out-of-it": ("둘이서 교자 14개 시켜서 내 몫이 여섯 개, 그중 둘은 남겼어", ("교자", 14, 4, "개")),
    "out-of-my-share": ("둘이서 초밥 12개 시켜서 나는 여섯 개, 내 몫에서 두 개 남겼어", ("초밥", 12, 4, "개")),
    "with-the-dish": ("셋이서 만두 12개 시켜서 내 몫은 만두 다섯 개, 두 개 남겼어", ("만두", 12, 3, "개")),
    "digits": ("둘이서 약과 12개 시켜서 내 몫 7개 중 2개 남겼어", ("약과", 12, 5, "개")),
    "beside-theirs": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개, 두 개 남겼고 동생은 네 개", ("만두", 10, 4, "개")),
})
def test_what_i_left_comes_off_my_own_allocation(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "ate-is-said": ("둘이서 만두 열 개 시켜서 내가 먹은 건 여섯 개, 두 개 남겼어", ("만두", 10, 6, "개")),
    "ate-verb": ("둘이서 만두 열 개 시켜서 나는 여섯 개 먹고 두 개 남겼어", ("만두", 10, 6, "개")),
    "they-left-some": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개, 동생은 두 개 남겼어", ("만두", 10, 6, "개")),
    "more-than-my-share": ("둘이서 만두 열 개 시켜서 내 몫은 두 개, 세 개 남겼어", ("만두", 10, 2, "개")),
})
def test_other_leftovers_do_not_reduce_what_i_had(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- lists, corrections, other meals ----------

@NO_ORDER
@_cases({
    "nobody-else": ("내가 먹은 건 만두 네 개", FOUR),
    "bare-subject": ("나는 만두 네 개, 동생은 만두 여섯 개", FOUR),
    "one-verb-for-both": ("나는 약과 5개, 언니는 약과 7개 먹었어", FIVE),
    "their-list": ("내 몫은 만두 4개, 동생은 만두 6개랑 김밥 2줄", FOUR),
    "the-same-list": ("내가 먹은 건 만두 네 개, 김밥 한 줄, 동생은 만두 여섯 개, 김밥 두 줄", FOUR, ROLL),
    "theirs-corrected": ("내 몫은 만두 네 개, 동생은 만두 여섯 개 아니 다섯 개", FOUR),
    "mine-corrected": ("동생은 만두 여섯 개, 내 몫은 만두 다섯 개 아니 네 개", FOUR),
    "left-without-an-order": ("내 몫은 만두 여섯 개, 두 개 남겼어", FOUR),
})
def test_lists_and_corrections(parse, model, text, foods):
    _check(parse, model, text, foods)


@pytest.mark.parametrize("model", ["down", "empty"])
@pytest.mark.parametrize("text", ["내가 먹은 건 만두 네 개, 엄마가 만든 약과 다섯 개", "내 몫은 만두 네 개, 동생이 사준 약과 다섯 개"])
def test_a_dish_made_or_bought_by_somebody_is_the_eaters(parse, model, text):
    first, second = parse(text, model)
    assert (first["food_name"], first["amount"]) == ("만두", 4) and second["food_name"].endswith("약과") and second["amount"] == 5


@ANY_MODEL
@_cases({
    "left-corrected": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개, 한 개 남겼어 아니 두 개 남겼어", ("만두", 10, 4, "개")),
    "left-and-ate-the-rest": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개, 두 개 남기고 다 먹었어", ("만두", 10, 4, "개")),
    "left-and-ate-counted": ("둘이서 만두 열 개 시켜서 내 몫은 여섯 개, 두 개 남기고 네 개 먹었어", ("만두", 10, 4, "개")),
    "any-name-adds-up": ("둘이서 만두 열 개 시켜서 내 몫은 네 개, 지호는 여섯 개", ("만두", 10, 4, "개")),
    "left-of-one-dish": ("둘이서 만두 10개랑 김밥 2줄 시켜서 내 몫은 만두 여섯 개, 두 개 남겼어", ("만두", 10, 4, "개"), ("김밥", 2, 1, "줄")),
    "taken-is-not-worked-out": ("둘이서 만두 10개 시켜서 내 몫은 다섯 개였는데 동생이 두 개 먹었어", ("만두", 10, 5, "개")),
    "which-dish-is-not-said": ("둘이서 만두 10개랑 약과 8개 시켜서 내 몫은 여섯 개, 두 개 남겼어", ("만두", 10, 5, "개"), ("약과", 8, 4, "개")),
})
def test_lists_and_corrections_of_an_order(parse, model, text, foods):
    _check(parse, model, text, foods)


@pytest.mark.parametrize("model", ["down", "empty"])
def test_the_same_dish_at_another_meal_is_kept(parse, model):
    out = parse("점심에 내 몫은 만두 네 개, 동생은 만두 여섯 개. 저녁에 만두 세 개 먹었어", model)
    assert [(i["food_name"], i["amount"], i["meal_type"]) for i in out] == [("만두", 4, "lunch"), ("만두", 3, "dinner")]


# ---------- what is unclear, or no count of another diner, stays as it was written ----------

@pytest.mark.parametrize("text", [
    "둘이서 만두 10개 시켜서 나는 여섯 개, 두 개 남겼어", "둘이서 피자 1판 시켜서 내 몫은 두 조각, 한 판 남겼어", "둘이서 만두 10개 시켜서 내 몫은 여섯 개, 두 개 남겼어?",
    "둘이서 만두 10개 시켜서 내 몫은 여섯 개, 두 개 남기고 세 개 먹었어", "나는 만두 4개, 동생이 사준 만두 6개", "나는 만두 4개, 동생이 안 먹어서 김밥 2줄",
    "나는 만두 4개, 엄마 김밥 1줄", "나는 만두 4개, 누나네 김밥 1줄", "나는 만두 4개, 엄마는 외계인 1컵", "나는 만두 4개, 서비스는 만두 2개", "나는 만두 4개, 저녁은 만두 6개",
    "나는 만두 4개, 동생은 만두 6개?", "나는 만두 4개, 동생은 만두 6개 구웠어", "나는 만두 4개, 친구랑 김밥 2줄", "동생은 만두 6개", "난 2장, 카레 1그릇",
], ids=["ate-or-got", "another-unit", "asked", "does-not-add-up", "a-present", "somebody-did-not", "mothers", "a-shop", "ice-cream", "on-the-house", "a-meal",
        "asked-theirs", "only-cooked", "in-company", "nothing-of-mine", "bread"])
def test_an_unclear_log_is_left_as_it_was_written(text):
    names = ["만두", "김밥", "피자", "외계인", "카레", "난"]
    assert diet_personal.restate_people(text, names) == text
    assert diet_personal._say_whose_count(text) == text


def test_reading_a_long_log_is_quick():
    diet_personal._say_whose_count("내 몫은 만두 4개, 동생은 만두 6개")  # the patterns are built once
    for text in ("내 몫은 만두 4개, 동생은 만두 6개. " * 60, "내 몫은 " * 800 + "4개", "동생은 " * 800 + "만두 6개", "내가 먹은 건 " + "가" * 4000):
        began = time.perf_counter()
        diet_personal._say_whose_count(text)
        assert time.perf_counter() - began < 2.0
