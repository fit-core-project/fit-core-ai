"""The eater's share of a shared order next to somebody else's count or a leftover, read without a model.

"둘이서 만두 10개 먹었는데 친구가 6개 먹었어" leaves 4, not 5, and "아니 동생이 7개 먹었어" corrects who had how much, not the order.
Public `parse_diet_log` on synthetic logs, with the LLM down and with one that found nothing; every food search is off. Each
portion must carry the nutrition the same fallback gives for that amount alone, and no person or plate is logged as food.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)


def _answering(monkeypatch, answer):
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)


@pytest.fixture(params=["down", "empty"])
def parse(request, monkeypatch, no_food_search):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    if request.param == "down":
        monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    else:
        _answering(monkeypatch, {"items": []})
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _check(parse, text, *eaten):
    out = parse(text)
    got = [(i["food_name"], i["amount"], i["unit"]) for i in out]
    assert got == [(name, pytest.approx(amount, abs=0.001), unit) for name, amount, unit in eaten], got
    for item, (name, amount, unit) in zip(out, eaten):
        alone, = parse(f"{name} {amount:.4g}{unit} 먹었어")
        for key in MACRO_KEYS:
            assert item[key] == (alone[key] if alone[key] is None else pytest.approx(alone[key], abs=0.2)), (name, key)


def _cases(cases):
    return pytest.mark.parametrize("text, eaten", [(text, eaten) for text, *eaten in cases.values()], ids=list(cases))


# ---------- what everybody else had is said, so the rest is the eater's ----------

@_cases({
    "friend": ("둘이서 만두 10개 먹었는데 친구가 6개 먹었어", ("만두", 4, "개")),
    "polite": ("엄마랑 만두 10개 나눠 먹었는데 엄마는 3개만 드셨어", ("만두", 7, "개")),
    "two-others": ("셋이서 만두 14개 시켜서 동생이 6개, 언니가 5개 먹었어", ("만두", 3, "개")),
    "and-a-leftover": ("둘이서 만두 12개 시켜서 동생이 5개 먹고 2개 남겼어", ("만두", 5, "개")),
    "another-unit": ("둘이서 김밥 4줄 포장해서 친구가 3줄 먹었어", ("김밥", 1, "줄")),
    "second-dish": ("둘이서 피자 1판이랑 만두 10개 먹었는데 만두는 친구가 6개 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "dish-after-the-person": ("둘이서 피자 1판이랑 만두 10개 시켰는데 친구가 만두 7개 먹었어", ("피자", 0.5, "판"), ("만두", 3, "개")),
    "first-dish": ("둘이서 만두 10개랑 떡볶이 2인분 먹었는데 만두는 친구가 6개 먹었어", ("만두", 4, "개"), ("떡볶이", 1, "인분")),
    "both-dishes": ("둘이서 만두 10개랑 김밥 4줄 먹었는데 만두는 친구가 6개 먹고 김밥은 친구가 1줄 먹었어", ("만두", 4, "개"), ("김밥", 3, "줄")),
    "second-dish-and-a-leftover": ("둘이서 피자 1판이랑 만두 10개 시켜서 만두는 친구가 5개 먹고 2개 남겼어", ("피자", 0.5, "판"), ("만두", 3, "개")),
})
def test_the_eater_had_what_the_others_left(parse, text, eaten):
    _check(parse, text, *eaten)


def test_another_dish_is_logged_as_without_the_friends_count(parse):
    shared, other = parse("둘이서 만두 10개 먹었어. 콜라 1캔 마셨어")
    mine, same = parse("둘이서 만두 10개 먹었는데 친구가 6개 먹었어. 콜라 1캔 마셨어")
    assert (shared["amount"], mine["amount"]) == (5, 4)
    assert same == other


def test_the_nutrition_goes_along_with_the_part(parse):
    alone, = parse("계란 2개 먹었어")
    item, = parse("둘이서 계란 6개 먹었는데 친구가 4개 먹었어")
    assert alone["protein_g"] and (item["amount"], item["unit"]) == (2, "개"), (alone, item)
    assert [item[key] for key in MACRO_KEYS] == pytest.approx([alone[key] for key in MACRO_KEYS], abs=0.2)


# ---------- a correction about somebody else is no new count of the order ----------

@_cases({
    "person": ("둘이서 만두 10개 먹었어 아니 친구가 6개 먹었어", ("만두", 4, "개")),
    "person-and-dish": ("둘이서 만두 10개 먹었어 아니 동생이 만두 7개 먹었어", ("만두", 3, "개")),
    "dish-and-person": ("둘이서 피자 1판이랑 만두 10개 먹었어 아니 만두는 동생이 6개 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "count-and-person": ("둘이서 피자 1판이랑 만두 10개 먹었어 아니 만두 6개는 동생이 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "one-of-two-others": ("셋이서 만두 12개 먹었어 아니 동생이 5개 먹었어", ("만두", 4, "개")),
    "both-people": ("둘이서 만두 10개 먹었어 아니 동생은 6개 나는 4개 먹었어", ("만두", 4, "개")),
})
def test_a_correction_about_somebody_else_keeps_the_order(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- the eater's count in looser words ----------

@_cases({
    "on-my-plate": ("둘이서 만두 12개 시켜서 내 접시에 7개 담아 먹었어", ("만두", 7, "개")),
    "came-to-me": ("친구랑 만두 12개 나눠 먹었는데 나한테 온 건 5개였어", ("만두", 5, "개")),
    "ate-most": ("셋이서 만두 12개 나눠 먹었는데 내가 제일 많이 먹어서 6개 먹었어", ("만두", 6, "개")),
    "a-bit-more": ("친구랑 만두 12개 나눠 먹었는데 내가 좀 더 먹어서 7개 먹었어", ("만두", 7, "개")),
    "next-to-a-shared-dish": ("셋이서 만두 12개랑 떡볶이 3인분 나눠 먹었는데 만두는 내 접시에 5개 왔어", ("만두", 5, "개"), ("떡볶이", 1, "인분")),
})
def test_a_count_loosely_said_to_be_the_eaters(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- nothing tells the eater's part: the equal share stays ----------

@_cases({
    "left-for-two": ("셋이서 만두 15개 시켰는데 동생이 6개 먹었어", ("만두", 5, "개")),
    "the-table-ate": ("셋이서 만두 20개 나눠서 15개 먹고 5개 남겼어", ("만두", 5, "개")),
    "leftover": ("둘이서 만두 10개 시켜서 2개 남겼어", ("만두", 4, "개")),
    "new-order-count": ("둘이서 만두 10개 먹었어 아니 12개 먹었어", ("만두", 6, "개")),
    "who-paid": ("둘이서 만두 10개 먹었는데 친구가 계산했어", ("만두", 5, "개")),
    "more-than-the-order": ("둘이서 만두 10개 먹었는데 친구가 12개 먹었어", ("만두", 5, "개")),
    "another-meal": ("점심에 둘이서 만두 10개 먹고 저녁에 김밥 1줄 먹었어", ("만두", 5, "개"), ("김밥", 1, "줄")),
})
def test_an_unknown_part_is_still_an_equal_share(parse, text, eaten):
    _check(parse, text, *eaten)


@pytest.mark.parametrize("text", [
    "둘이서 만두 10개 먹었는데 친구가 4개 남겼어", "셋이서 만두 12개 먹었는데 친구들이 8개 먹었어",
    "둘이서 만두 10개 먹었는데 친구가 6개 먹었나", "둘이서 만두 10개 먹었는데 친구가 6개 먹고 콜라 1캔 마셨어",
    "둘이서 만두 10개 먹었는데 친구가 6개 먹고 나는 4개 먹었어", "둘이서 떡볶이 2인분 나눠 먹고 나는 김말이 1인분 먹었어",
    "둘이서 만두 10개 먹었는데 내 앞에 있던 5개는 친구가 먹었어", "점심에 둘이서 만두 10개 먹고 저녁에 친구가 6개 먹었어",
    "둘이서 고기 만두 10개랑 김치 만두 10개 먹었는데 친구가 6개 먹었어", "만두 10개 먹었는데 친구가 6개 먹었어",
    "둘이서 만두 10개 먹었는데 친구가 10개 먹었어", "둘이서 만두 10개 먹었는데 친구가 피자 1판 시켜줬어",
], ids=["they-left", "several-friends", "wondering", "whose-can", "mine-is-said", "another-food", "taken-from-me", "another-meal",
        "which-of-two", "not-shared", "nothing-left", "who-ordered"])
def test_an_unclear_count_is_left_as_it_was_written(text):
    names = ["만두", "고기 만두", "김치 만두", "떡볶이", "콜라", "피자"]
    assert diet_personal.restate_people(text, names) == text


# ---------- a model that knows the part ----------

@pytest.mark.parametrize("logged", [4, 10], ids=["part", "order"])
@pytest.mark.parametrize("text", [
    "둘이서 만두 10개 먹었어 아니 친구가 6개 먹었어", "둘이서 만두 10개 먹었어 아니 만두 6개는 동생이 먹었어",
], ids=["person", "count-and-person"])
def test_the_models_part_is_kept_after_a_correction_about_somebody_else(monkeypatch, no_food_search, text, logged):
    _answering(monkeypatch, LLMDietLog(items=[LLMDietItem.model_validate(
        {"eaten": True, "food_name": "만두", "amount": logged, "unit": "개",
         "protein_g": 2 * logged, "carbs_g": 7 * logged, "fat_g": 2 * logged})]))
    item, = json.loads(diet_parser.parse_diet_log(text))["items"]
    assert (item["amount"], item["protein_g"]) == (4, pytest.approx(8)), (item["amount"], item["protein_g"])


def test_reading_a_long_log_is_quick(parse):
    parse("둘이서 만두 10개 먹었는데 친구가 6개 먹었어")  # the patterns are built once
    began = time.perf_counter()
    parse("둘이서 만두 10개 먹었는데 " + "친구가 6개 먹었어. " * 40)
    assert time.perf_counter() - began < 3.0
