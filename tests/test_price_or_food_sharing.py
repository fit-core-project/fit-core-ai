"""Splitting the bill is not splitting the meal: "만두 4개 먹고 반반 나눠 냈어" is 4 만두, "만두 10개 반반 나눠 먹었어" is half of them.

Public `parse_diet_log` on synthetic logs: with the LLM down, with one that found nothing, and with one that logged the order or
already the eater's part. Every food search is off. A meal that is said to be shared stays shared, whoever paid; where only the
bill is said to be split, the count stays as it was written.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {"만두": (2.0, 7.0, 2.0), "약과": (1.2, 26.0, 7.0), "피자": (11.0, 30.0, 10.0), "김밥": (8.0, 60.0, 9.0),  # macros of one
       "치킨": (18.0, 9.0, 15.0)}
OF_THE_TABLE = {"치킨"}  # the parser puts its own nutrition in the place of the model's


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


# ---------- only the bill was split ----------

FOUR, SLICES = ("만두", 4, 4, "개"), ("피자", 2, 2, "조각")


@ANY_MODEL
@_cases({
    "paid": ("친구랑 만두 4개 먹고 반반 냈어", FOUR),
    "split-and-paid": ("친구랑 만두 4개 먹고 반반 나눠 냈어", FOUR),
    "half-each": ("만두 4개 먹었고 친구랑 반씩 나눠 계산했어", FOUR),
    "said-twice": ("친구랑 만두 4개 먹고 반씩반씩 나눠서 냈어요", FOUR),
    "by-card": ("피자 2조각 먹고 반반으로 나눠서 결제했어", SLICES),
    "the-money": ("만두 4개 먹었어. 돈은 반반 나눠 냈어", FOUR),
    "the-bill": ("만두 4개 먹었어. 계산은 반반 했어", FOUR),
    "the-money-divided": ("만두 4개 먹고 밥값은 반반 나눴어", FOUR),
    "price-of-the-dish": ("친구랑 피자 2조각 먹고 피자값은 반반 부담했어", SLICES),
    "chicken-pieces": ("치킨 3조각 먹고 친구랑 반반 나눠 냈어", ("치킨", 3, 3, "조각")),
    "two-dishes": ("만두 4개랑 김밥 1줄 먹고 언니랑 반반 나눠 냈어", FOUR, ("김밥", 1, 1, "줄")),
    "price-apart": ("친구랑 만두 4개 먹고 만두 값은 반반 냈어", FOUR),
    "a-sum": ("만두 4개 먹고 2만원을 반반 나눠 냈어", FOUR),
    "half-of-it-each": ("친구랑 만두 4개 먹고 절반씩 나눠 냈어", FOUR),
    "somebody-paid": ("만두 4개 먹고 밥값은 친구가 냈어", FOUR),
    "corrected": ("만두 4개 먹고 친구랑 반반 나눠 냈어 아니 만두 5개", ("만두", 4, 5, "개")),
})
def test_a_bill_split_after_the_meal_divides_no_food(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "paid": ("친구랑 반반 내고 만두 4개 먹었어", FOUR),
    "split-and-paid": ("친구랑 반반 나눠 내고 만두 4개 먹었어", FOUR),
    "half-each": ("언니랑 반씩 나눠 계산하고 피자 2조각 먹었어", SLICES),
    "the-money": ("밥값은 반반 나눠 내고 만두 4개 먹었어", FOUR),
    "the-bill": ("계산은 반반 하고 만두 4개 먹었어", FOUR),
    "money-behind": ("친구랑 반반 돈 내고 만두 4개 먹었어", FOUR),
    "but": ("배달비는 반반 나눠 냈는데 피자 2조각 먹었어", SLICES),
    "a-sum": ("친구랑 2만원 반반 나눠 내고 만두 4개 먹었어", FOUR),
    "price-of-the-count": ("만두 4개 값은 반반 나눠 내고 다 먹었어", FOUR),
    "i-paid": ("돈은 내가 내고 만두 4개 먹었어", FOUR),
    "between-two-dishes": ("만두 4개 먹고 반반 나눠 내고 김밥 1줄 먹었어", FOUR, ("김밥", 1, 1, "줄")),
})
def test_a_bill_split_before_the_meal_divides_no_food(parse, model, text, foods):
    _check(parse, model, text, foods)


@ANY_MODEL
@_cases({
    "a-whole-dish": ("친구랑 피자 1판 먹고 반반 나눠 냈어", ("피자", 1, 1, "판")),
    "a-larger-count": ("친구랑 만두 10개 먹고 반반 나눠 냈어", ("만두", 10, 10, "개")),
})
def test_an_unsaid_portion_is_not_guessed_from_the_bill(parse, model, text, foods):
    _check(parse, model, text, foods)


@pytest.mark.parametrize("text", ["친구랑 반반 냈어", "친구랑 반반 나눠 냈어", "밥값은 반반 나눠 냈어", "계산은 반반 했어"])
def test_a_bill_alone_is_no_food(parse, text):
    assert parse(text) == []


@ANY_MODEL
@pytest.mark.parametrize("with_bill, without", [
    # without an LLM the parser lists a name it does not know ("지호") in both: a limit of its own, and no reason to take people out
    ("지호랑 반반 나눠 내고 만두 4개 먹었어", "지호랑 만두 4개 먹었어"),
    ("언니랑 12,000원씩 반반 내고 만두 4개 먹었어", "언니랑 만두 4개 먹었어"),
], ids=["any-name", "a-sum-each"])
def test_a_split_bill_changes_nothing_in_the_log(parse, model, with_bill, without):
    assert parse(with_bill, model, [FOUR]) == parse(without, model, [FOUR])


# ---------- the meal was shared, whoever paid ----------

@ANY_MODEL
@_cases({
    "people-counted": ("둘이서 만두 10개 먹고 반반 나눠 냈어", ("만두", 10, 5, "개")),
    "three-people": ("셋이서 만두 9개 먹고 밥값은 반반 냈어", ("만두", 9, 3, "개")),
    "both-divided": ("둘이서 만두 10개 반반 나눠 먹고 반반 나눠 냈어", ("만두", 10, 5, "개")),
    "bill-first": ("친구랑 반반 내고 만두 10개 나눠 먹었어", ("만두", 10, 5, "개")),
    "bill-first-half-each": ("친구랑 반반 나눠 내고 만두 10개 반반 먹었어", ("만두", 10, 5, "개")),
    "ordered-paid-shared": ("친구랑 만두 10개 시켜서 반반 내고 나눠 먹었어", ("만두", 10, 5, "개")),
    "one-paid": ("둘이서 만두 10개 반반 나눠 먹고 계산은 내가 했어", ("만두", 10, 5, "개")),
    "own-count": ("둘이서 만두 10개 시켜서 반반 내고 나는 4개 먹었어", ("만두", 10, 4, "개")),
    "own-slices": ("친구랑 피자 8조각 시켜서 반반 나눠 냈는데 나는 3조각 먹었어", ("피자", 8, 3, "조각")),
    "each": ("둘이서 약과 6개 시켜서 반반 나눠 내고 3개씩 먹었어", ("약과", 6, 3, "개")),
})
def test_a_shared_meal_stays_shared_next_to_a_split_bill(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- the wording ----------

@pytest.mark.parametrize("text, now", [
    ("둘이서 갈비 2인분은 반반 나눠 먹었어", "둘이서 갈비 2인분은 반씩 나눠 먹었어"),
    ("둘이서 가츠돈은 반반 나눠 먹었어", "둘이서 가츠돈은 반씩 나눠 먹었어"),
    ("돈 내고 만두 10개 반반 먹었어", "돈 내고 만두 10개 반씩 먹었어"),
    ("만두 10개 반반 나눠 내 몫은 5개", "만두 10개 반씩 나눠 내 몫은 5개"),
    ("만두 10개 반반 나눴고 친구가 계산했어", "만두 10개 반씩 나눴고 친구가 계산했어"),
    ("만두값은 반반 나눠 내고 4개 먹었어", "만두값은 4개 먹었어"),  # the dish is named nowhere else
    ("만두 4개값은 반반 내고 김밥 2개 먹었어", "만두 4개값은 김밥 2개 먹었어"),  # the 개 belongs to the count
    ("둘이서 치킨 반반 나눠 계산했어", "둘이서 치킨 반반"),
], ids=["ribs", "donburi", "paid-then-shared", "my-part", "divided-then-paid", "dish-in-the-price", "count-in-the-price", "half-and-half-chicken"])
def test_only_the_bill_is_taken_out(text, now):
    assert " ".join(diet_personal.spell_out_shares(text).split()) == now


@pytest.mark.parametrize("text", [
    "반반 치킨 1마리 먹었어", "치킨 반반 시켜서 혼자 먹었어", "반반피자 2조각 먹고 내가 계산했어", "냄비우동 1그릇 먹었어", "내가 5천원 내고 만두 4개 먹었어",
    "둘이서 만두 10개 먹었는데 친구가 계산했어", "만두 3개 반 먹고 냈어",
])
def test_dishes_and_other_payments_stay_as_they_were_written(text):
    assert diet_personal.spell_out_shares(text) == text


def test_a_half_and_half_dish_survives_a_split_bill(parse):
    item, = parse("반반 치킨 1마리 먹고 반반 나눠 냈어")
    assert (item["food_name"], item["amount"], item["unit"]) == ("반반 치킨", 1, "마리")


def test_reading_a_long_log_is_quick():
    diet_personal.spell_out_shares("반반 냈어")  # the patterns are built once
    for text in ("반반 나눠 " * 1000 + "냈어", "밥값은 반반 " * 1000, "가" * 5000 + "값은 반반 냈어", "친구랑 반반 나눠 내고 만두 4개 먹었어. " * 100):
        began = time.perf_counter()
        diet_personal.spell_out_shares(text)
        assert time.perf_counter() - began < 2.0
