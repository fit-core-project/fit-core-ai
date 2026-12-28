"""Who had the rest, who left some and what was never touched (public `parse_diet_log`, model unavailable, synthetic logs only).

"약과 12개 시켜서 언니가 5개 먹고 내가 나머지 먹었어" is 7 pieces of one dish for the eater. What somebody else counted for themself is
no intake of the eater, what the eater left is taken off their own part, and food put away untouched was not eaten.
Every food search is off. Where the text does not tell who ate what, nothing is worked out.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)


@pytest.fixture
def parse(monkeypatch, offline):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _check(parse, text, *eaten):
    """In any order: which dish comes first is not what is tested here."""
    def key(item):
        return item[0], item[1] or 0

    assert sorted(((i["food_name"], i["amount"], i["unit"]) for i in parse(text)), key=key) == [
        (name, amount if amount is None else pytest.approx(amount, abs=0.001), unit) for name, amount, unit in sorted(eaten, key=key)], text


def _cases(cases):
    return pytest.mark.parametrize("text, eaten", [(text, eaten) for text, *eaten in cases.values()], ids=list(cases))


SEVEN, FIVE, COLA, TOFU = ("약과", 7, "개"), ("약과", 5, "개"), ("콜라", 1, "캔"), ("두부", 1, "모")


# ---------- the rest ----------

@pytest.mark.parametrize("rest", [
    "나머지는 내가 먹었어", "내가 나머지 먹었어", "나는 나머지 먹었어", "나머지 다 내가 먹었어", "나머지는 내가 다 먹었어요", "내가 나머지를 다 먹었어",
    "남은 건 내가 먹었어", "나는 남은 거 먹었어", "제가 남은 걸 먹었어요", "남은 약과는 내가 먹었어", "남은 약과 7개는 내가 먹었어", "나머지 7개는 내가 먹었어",
])
@pytest.mark.parametrize("log", ["약과 12개 시켜서 언니가 5개 먹고 {}", "둘이서 약과 12개 시켜서 언니가 5개 먹고 {}", "약과 12개 시켰어. 언니가 5개 먹었어. {}"])
def test_the_eater_had_what_the_other_left(parse, log, rest):
    _check(parse, log.format(rest), SEVEN)


@_cases({
    "order-in-the-others-clause": ("언니가 약과 12개 중 5개 먹고 나머지는 내가 먹었어", SEVEN),
    "out-of": ("약과 12개 중에 언니가 5개 먹고 남은 건 내가 먹었어", SEVEN),
    "two-others": ("약과 12개 시켜서 동생이 3개 언니가 2개 먹고 나머지는 내가 먹었어", SEVEN),
    "dish-named-again": ("약과 12개 시켜서 언니가 약과 5개 먹고 나머지는 내가 먹었어", SEVEN),
    "without-the-first-verb": ("약과 12개 시켜서 언니가 5개, 나머지는 내가 먹었어", SEVEN),
    "any-name": ("약과 12개 시켜서 지호가 5개 먹고 나머지는 내가 먹었어", SEVEN),
    "count-before-the-other": ("약과 12개 시켜서 5개는 언니가 먹고 나머지는 내가 먹었어", SEVEN),
    "given-away": ("약과 12개 시켜서 4개는 동생 주고 나머지는 내가 먹었어", ("약과", 8, "개")),
    "given-away-without-a-subject": ("약과 12개 시켜서 4개는 동생 주고 나머지 먹었어", ("약과", 8, "개")),
    "half": ("피자 1판 시켜서 언니가 반 먹고 나머지는 내가 먹었어", ("피자", 0.5, "판")),
    "a-third": ("약과 12개 시켜서 언니가 3분의 1 먹고 나머지는 내가 먹었어", ("약과", 8, "개")),
    "some-of-the-rest-left": ("약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹다가 2개 남겼어", FIVE),
    "some-of-the-rest-left-later": ("약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹었는데 2개 남겼어", FIVE),
    "unknown-dish": ("흑당퐁당 9개 사서 언니가 5개 먹고 내가 나머지 먹었어", ("흑당퐁당", 4, "개")),
    "one-of-two-dishes": ("약과 12개랑 떡볶이 1인분 시켜서 약과는 언니가 5개 먹고 나머지는 내가 먹었어", SEVEN, ("떡볶이", 1, "인분")),
    "second-dish-behind": ("약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹고 콜라 1캔 마셨어", SEVEN, COLA),
    "the-other-had-the-rest": ("약과 12개 시켜서 나는 5개 먹고 언니가 나머지 먹었어", FIVE),
})
def test_the_rest_of_other_logs(parse, text, eaten):
    _check(parse, text, *eaten)


@_cases({
    # no order to take it from, two orders, a count that does not add up, more than there was, a shared rest: no number is made up
    "does-not-add-up": ("약과 12개 시켜서 언니가 5개 먹고 나머지 3개는 내가 먹었어", ("약과", 3, "개")),
    "more-than-ordered": ("약과 4개 시켜서 언니가 5개 먹고 나머지는 내가 먹었어", ("약과", 4, "개")),
    "nobody-named": ("약과 12개 시켜서 언니가 5개 먹고 나머지 먹었어", ("약과", 12, "개")),
    "a-dish-called-leftover": ("남은 치킨 2조각 먹었어", ("남은 치킨", 2, "조각")),
})
def test_an_unclear_rest_is_not_worked_out(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- what somebody else counted for themself ----------

@_cases({
    "mine-first": ("나는 약과 5개 먹고 언니는 약과 7개 먹었어", FIVE),
    "theirs-first": ("언니는 약과 7개 먹고 나는 약과 5개 먹었어", FIVE),
    "one-verb": ("언니는 약과 7개, 나는 약과 5개 먹었어", FIVE),
    "two-others": ("언니는 약과 7개, 동생은 약과 3개, 나는 약과 5개 먹었어", FIVE),
    "any-name": ("지호는 약과 7개 먹고 나는 약과 5개 먹었어", FIVE),
    "my-count-without-the-dish": ("언니가 약과 7개 먹었고 나는 5개 먹었어", FIVE),
    "the-same-count": ("나는 약과 5개 먹었고 언니도 약과 5개 먹었어", FIVE),
    "sentences": ("약과 5개 먹었어. 언니는 약과 7개 먹었어", FIVE),
    "another-dish": ("언니는 라면 2봉지 먹고 나는 약과 5개 먹었어", FIVE),
    "lists": ("언니는 약과 7개랑 콜라 1캔 먹고 나는 약과 5개랑 두부 1모 먹었어", FIVE, TOFU),
    "of-one-order": ("약과 12개 시켜서 언니는 약과 5개 먹고 나는 약과 7개 먹었어", SEVEN),
    "mine-goes-on": ("나는 약과 5개 먹고 언니는 약과 7개 먹고 나는 콜라 1캔 마셨어", FIVE, COLA),
})
def test_what_somebody_else_had_is_no_intake(parse, text, eaten):
    _check(parse, text, *eaten)


@_cases({
    "two-meals": ("아침에 약과 2개 먹고 저녁에 약과 3개 먹었어", ("약과", 2, "개"), ("약과", 3, "개")),
    "a-meal-is-no-person": ("점심은 약과 7개 먹고 나는 저녁에 약과 5개 먹었어", SEVEN, FIVE),
    "my-two-dishes": ("나는 약과 5개 먹고 콜라 1캔 마셨어", FIVE, COLA),
    "a-count-before-its-dish": ("언니는 약과 7개 먹고 나는 1모 두부 먹었어", ("언니 약과", 7, "개"), TOFU),
})
def test_what_may_be_the_eaters_is_kept(parse, text, eaten):
    _check(parse, text, *eaten)


def test_a_present_from_somebody_is_eaten(parse):
    item, = parse("친구가 사준 약과 5개 먹었어")
    assert item["food_name"].endswith("약과") and (item["amount"], item["unit"]) == (5, "개")


# ---------- the eater left some of their own part ----------

@_cases({
    "equal-split": ("셋이서 약과 12개 나눴고 나는 1개 남겼어", ("약과", 3, "개")),
    "shared-meal": ("둘이서 약과 12개 나눠 먹었는데 나는 2개 남겼어", ("약과", 4, "개")),
    "counted-split": ("셋이서 약과 12개 4개씩 나눴고 나는 1개 남겼어", ("약과", 3, "개")),
    "only-the-split-counted": ("셋이서 약과 4개씩 나눠 먹었는데 나는 1개 남겼어", ("약과", 3, "개")),
    "out-of-my-part": ("둘이서 약과 12개 나눠서 내 몫에서 2개 남겼어", ("약과", 4, "개")),
    "mine": ("둘이서 약과 12개 똑같이 나눴는데 내 거 2개 남겼어", ("약과", 4, "개")),
    "part-i-got": ("둘이서 약과 12개 시켜서 나는 7개 받아서 2개 남겼어", FIVE),
    "my-counted-part": ("둘이서 약과 12개 시켜서 내 몫 7개 중 2개 남겼어", FIVE),
    "part-i-took-alone": ("약과 12개 시켜서 내가 7개 가져와서 2개 남겼어", FIVE),
    "full": ("셋이서 약과 12개 나눴고 나는 배불러서 1개 남겼어", ("약과", 3, "개")),
    "of-two-dishes": ("셋이서 계란 12개랑 콜라 1캔 나눴고 나는 계란 1개 남겼어", ("계란", 3, "개"), COLA),
    "second-dish-behind": ("셋이서 계란 12개 나눴고 나는 1개 남기고 콜라 1캔 마셨어", ("계란", 3, "개"), COLA),
})
def test_the_leftover_is_taken_off_the_eaters_part(parse, text, eaten):
    _check(parse, text, *eaten)


@_cases({
    "the-table-left-some": ("둘이서 약과 12개 나눠 먹고 2개 남겼어", FIVE),
    "somebody-else-left-some": ("둘이서 약과 12개 나눴는데 언니가 2개 남겼어", ("약과", 6, "개")),
    "eaten-count-is-said": ("둘이서 약과 12개 시켜서 나는 6개 먹고 2개 남겼어", ("약과", 6, "개")),
    "alone": ("약과 12개 시켜서 나는 2개 남겼어", ("약과", 10, "개")),
    "another-unit": ("둘이서 피자 1판 나눴는데 나는 1조각 남겼어", ("피자", 0.5, "판")),  # how many pieces a pan has is not said
})
def test_other_leftovers_are_read_as_before(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- put away untouched ----------

@pytest.mark.parametrize("kept", [
    "콜라 1캔은 내일 마시려고 냉장고에 넣었어", "콜라 1캔은 손도 안 대고 냉장고에 넣었어", "콜라 1캔은 안 마시고 냉장고에 넣었어", "콜라 1캔은 그대로 냉장고에 넣었어",
    "콜라 1캔은 뜯지도 않고 냉장고에 넣었어", "콜라 1캔은 뚜껑도 안 열고 냉장고에 넣었어", "콜라는 나중에 마시려고 냉장고에 넣어뒀어", "콜라 1캔은 저녁에 마시려고 회사 냉장고에 넣었어",
    "흑당퐁당 2개는 내일 먹으려고 냉장고에 넣었어", "약과 7개는 내일 먹으려고 냉장고에 넣었어",
])
def test_food_kept_for_later_is_not_eaten(parse, kept):
    _check(parse, f"약과 5개 먹고 {kept}", FIVE)


@_cases({
    "kept-first": ("콜라 1캔은 내일 마시려고 냉장고에 넣고 약과 5개 먹었어", FIVE),
    "both-kept": ("약과 5개랑 콜라 1캔은 내일 먹으려고 냉장고에 넣고 두부 1모 먹었어", TOFU),
    "nothing-eaten": ("약과 12개 사서 내일 먹으려고 냉장고에 넣었어",),
    "part-of-the-order": ("약과 12개 사서 나는 5개 먹고 7개는 내일 먹으려고 냉장고에 넣었어", FIVE),
    "the-rest": ("약과 12개 사서 나는 5개 먹고 나머지는 내일 먹으려고 냉장고에 넣었어", FIVE),
})
def test_other_logs_with_food_kept_for_later(parse, text, eaten):
    _check(parse, text, *eaten)


@_cases({
    "only-put-away": ("약과 5개 먹고 콜라 1캔은 냉장고에 넣었어", FIVE, COLA),
})
def test_food_that_was_only_put_away_is_named_but_not_eaten(parse, text, eaten):
    """The extraction still reads both dishes with their counts; the public parse logs the one that was eaten."""
    named = diet_parser._deterministic_diet_parse(text).items
    assert [(item.food_name, item.amount, item.unit) for item in named] == eaten, text
    _check(parse, text, FIVE)


@_cases({
    "drunk-after-all": ("콜라 1캔은 저녁에 마시려고 냉장고에 넣었는데 결국 마셨어", COLA),
    "taken-out-again": ("콜라 1캔은 이따가 마시려고 냉장고에 넣었다가 마셨어", COLA),
})
def test_food_that_may_have_been_eaten_is_kept(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- the rest of the pipeline ----------

@pytest.mark.parametrize("text, count", [
    ("계란 9개 시켜서 언니가 3개 먹고 내가 나머지 먹었어", 6), ("셋이서 계란 12개 나눴고 나는 1개 남겼어", 3), ("언니는 계란 4개 먹고 나는 계란 2개 먹었어", 2),
])
def test_nutrition_is_of_the_eaten_count(parse, text, count):
    whole, (part,) = parse(f"계란 {count}개 먹었어")[0], parse(text)
    assert whole["protein_g"] and part["amount"] == count and [part[key] for key in ("protein_g", "carbs_g", "fat_g")] == [
        pytest.approx(whole[key], abs=0.2) for key in ("protein_g", "carbs_g", "fat_g")]


@pytest.mark.parametrize("text", [
    "약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹었어 아니 4개 먹었어", "언니는 약과 7개 먹고 나는 약과 5개 아니 4개 먹었어", "둘이서 약과 12개 나눴고 나는 2개 남겼어 아니 3개 남겼어",
    "약과 12개 먹었어", "둘이서 약과 12개 시켜서 언니가 5개 먹었어", "김밥 1줄 먹고 콜라 1캔 마셨어",
])
def test_corrections_and_plain_logs_are_not_restated(text):
    assert diet_parser._restate_roles(text) == text


def test_a_model_that_answers_never_reaches_these_rules(monkeypatch, offline):
    def unexpected(_text):
        raise AssertionError("the model path must not restate the log")

    answer = LLMDietLog(items=[LLMDietItem.model_validate(
        {"eaten": True, "food_name": "약과", "amount": 12, "unit": "개", "protein_g": 24, "carbs_g": 84, "fat_g": 12})])
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(diet_parser, "_restate_roles", unexpected)
    out = json.loads(diet_parser.parse_diet_log("약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹었어"))["items"]
    assert [(i["food_name"], i["amount"], i["protein_g"]) for i in out] == [("약과", 7, 14)]


@pytest.mark.parametrize("text", [
    "약과 12개 시켜서 언니가 5개 먹고 나머지는 내가 먹었어. " * 40, "약과 12개 " + "나머지는 " * 1000, "언니는 " * 1000 + "약과 7개 먹었어", "가" * 4000 + " 5개 먹으려고",
    "나는 " * 1000 + "2개 남겼어", "콜라는 그대로 " * 300,
], ids=["logs", "rests", "people", "long-word", "eaters", "kept"])
def test_reading_the_roles_is_quick(text):
    diet_parser._restate_roles("약과 1개")
    began = time.perf_counter()
    diet_parser._restate_roles(text)
    assert time.perf_counter() - began < 3.0
