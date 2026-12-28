"""What the eater gave away or left of a counted order is not theirs, and what they said they ate stays as it is.

"만두 10개 시켜서 4개는 동생 줬어" leaves 6, and "아니 4개는 동생 줬어" is no new count of the order. Public `parse_diet_log` on
synthetic logs: with the LLM down, with one that found nothing, and with one that logged the order or already the eater's
part. Every food search is off. Where the text does not settle who had the rest, nothing is worked out.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {"만두": (2.0, 7.0, 2.0), "약과": (1.2, 26.0, 7.0), "김밥": (8.0, 60.0, 9.0), "피자": (80.0, 240.0, 80.0)}  # macros of one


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
            logged = [(name, order if model == "order" else part, unit) for name, order, part, unit in foods]
            items = [{"food_name": name, "amount": amount, "unit": unit,
                      **{key: one * amount for key, one in zip(MACRO_KEYS, ONE[name])}} for name, amount, unit in logged]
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
    out = parse(text, model, foods)
    got = [(i["food_name"], i["amount"], i["unit"]) for i in out]
    assert got == [(name, pytest.approx(part, abs=0.001), unit) for name, _order, part, unit in foods], got
    for item, (name, _order, part, unit) in zip(out, foods):
        if model in ("order", "part"):
            expected = [one * part for one in ONE[name]]
        else:
            alone, = parse(f"{name} {part:.4g}{unit} 먹었어", model)
            expected = [alone[key] for key in MACRO_KEYS]
        for key, value in zip(MACRO_KEYS, expected):
            assert item[key] == (value if value is None else pytest.approx(value, abs=0.2)), (name, key)


# ---------- given to somebody: the rest of the order is the eater's ----------

@ANY_MODEL
@_cases({
    "count-first": ("만두 10개 시켜서 4개는 동생 줬어", ("만두", 10, 6, "개")),
    "count-first-dative": ("약과 12개 사서 5개는 언니한테 줬어", ("약과", 12, 7, "개")),
    "person-first": ("만두 10개 시켜서 동생한테 4개 줬어", ("만두", 10, 6, "개")),
    "polite": ("약과 12개 사서 엄마께 5개 드렸어", ("약과", 12, 7, "개")),
    "then-ate": ("만두 10개 시켜서 동생한테 4개 주고 먹었어", ("만두", 10, 6, "개")),
    "two-people": ("만두 12개 시켜서 동생한테 4개 주고 엄마한테 3개 드렸어", ("만두", 12, 5, "개")),
    "one-of-two-foods": ("김밥 2줄이랑 만두 10개 시켜서 만두는 동생한테 4개 줬어", ("김밥", 2, 2, "줄"), ("만두", 10, 6, "개")),
    "food-named-again": ("만두 10개랑 김밥 2줄 시켜서 만두 4개는 동생 줬어", ("만두", 10, 6, "개"), ("김밥", 2, 2, "줄")),
    "both-foods": ("만두 10개랑 김밥 3줄 시켜서 만두 4개는 동생 주고 김밥 1줄은 엄마 드렸어", ("만두", 10, 6, "개"), ("김밥", 3, 2, "줄")),
    "a-given-name": ("약과 12개 사서 지호한테 5개 줬어", ("약과", 12, 7, "개")),
    "another-dish-after-it": ("만두 10개 시켜서 동생한테 4개 주고 김밥 1줄 먹었어", ("만두", 10, 6, "개"), ("김밥", 1, 1, "줄")),
})
def test_what_was_given_away_is_not_the_eaters(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- a correction about what was given away is no new count of the order ----------

@ANY_MODEL
@_cases({
    "count-first": ("만두 10개 먹었어 아니 4개는 동생 줬어", ("만두", 10, 6, "개")),
    "person-first": ("만두 10개 먹었어 아니 동생한테 4개 줬어", ("만두", 10, 6, "개")),
    "one-of-two-foods": ("김밥 2줄이랑 만두 10개 먹었어 아니 만두 4개는 동생 줬어", ("김밥", 2, 2, "줄"), ("만두", 10, 6, "개")),
    "first-of-two-foods": ("만두 10개랑 김밥 2줄 먹었어 아니 만두는 동생한테 4개 줬어", ("만두", 10, 6, "개"), ("김밥", 2, 2, "줄")),
})
def test_a_correction_about_a_gift_keeps_the_order(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- the eater's own count is said: it stays, before or after what somebody else got ----------

@ANY_MODEL
@_cases({
    "mine-then-given": ("만두 10개 시켜서 나는 5개 먹고 3개는 동생 줬어", ("만두", 10, 5, "개")),
    "given-then-mine": ("만두 10개 시켜서 3개는 동생 주고 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "person-then-mine": ("만두 10개 시켜서 동생한테 3개 주고 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "unnamed-eater": ("만두 10개 시켜서 동생한테 3개 주고 5개 먹었어", ("만두", 10, 5, "개")),
    "ate-then-given": ("만두 10개 시켜서 5개 먹고 3개는 동생 줬어", ("만두", 10, 5, "개")),
    "the-rest": ("만두 10개 시켜서 4개는 동생 주고 나머지는 내가 먹었어", ("만두", 10, 6, "개")),
    "shared-table": ("둘이서 만두 10개 시켜서 6개는 친구 주고 나는 4개 먹었어", ("만두", 10, 4, "개")),
    "cooked": ("만두 10개 구워서 4개는 동생 주고 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "the-counted-rest": ("만두 10개 시켜서 4개는 동생 주고 나머지 6개는 내가 먹었어", ("만두", 10, 6, "개")),
    "shared-table-the-rest": ("둘이서 만두 10개 시켜서 6개는 친구 주고 나머지는 내가 먹었어", ("만두", 10, 4, "개")),
    "corrected-with-an-own-count": ("만두 10개 먹었어 아니 4개는 동생 주고 5개 먹었어", ("만두", 10, 5, "개")),
    "in-sentences-of-their-own": ("만두 10개 시켰어. 4개는 동생 줬어. 나머지는 내가 먹었어", ("만두", 10, 6, "개")),
    "before-another-meal": ("점심에 만두 10개 시켜서 4개는 동생 줬어. 저녁에 김밥 1줄 먹었어", ("만두", 10, 6, "개"), ("김밥", 1, 1, "줄")),
    "eaten-and-a-gift-on-top": ("만두 10개 먹고 동생한테 4개 줬어", ("만두", 10, 10, "개")),
})
def test_the_eaters_own_count_is_kept(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- given away and left over ----------

@ANY_MODEL
@_cases({
    "given-then-left": ("만두 10개 시켜서 동생한테 4개 주고 2개 남겼어", ("만두", 10, 4, "개")),
    "only-left": ("만두 10개 시켜서 2개 남겼어", ("만두", 10, 8, "개")),
    "left-then-given": ("만두 10개 시켜서 2개 남기고 4개는 동생 줬어", ("만두", 10, 4, "개")),
})
def test_a_leftover_next_to_a_gift(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- nothing is worked out where the text does not settle it ----------

NAMES = ["만두", "김밥", "고기 만두", "김치 만두"]


@pytest.mark.parametrize("text", [
    "친구가 만두 10개 줬어", "만두 10개 시켜서 친구가 4개 줬어", "만두 10개 시켜서 동생한테 12개 줬어", "만두 10개 시켜서 동생한테 10개 줬어",
    "만두 10개 시켜서 동생들한테 4개씩 줬어", "만두 10개 시켜서 동생한테 4개 줬나", "만두 10개 시켜서 동생한테 4개 줬어?",
    "만두 10개 시켜서 동생한테 4개 주려고 했어", "둘이서 만두 10개 시켜서 4개는 동생 줬어", "점심에 만두 10개 먹고 저녁에 동생한테 4개 줬어",
    "고기 만두 10개랑 김치 만두 10개 시켜서 동생한테 4개 줬어", "만두 10개 구워서 동생한테 4개 줬어", "만두 10개 시켜서 동생한테 김밥 1줄 줬어",
    "만두 10개 시켜서 4개는 동생 주고 나머지는 언니가 먹었어", "만두 10개 시켜서 4개는 동생 주고 3개는 언니가 먹었어",
    "친구랑 만두 10개 시켜서 4개는 동생 줬어", "만두 10개 시켜서 엄마가 동생한테 4개 줬어", "친구한테 만두 10개 받아서 6개 먹었어",
], ids=["a-present", "present-of-an-order", "more-than-the-order", "all-of-it", "several-people", "wondering", "asked", "only-planned",
        "who-had-the-rest", "another-meal", "which-of-two", "only-cooked", "another-food", "somebody-had-the-rest", "somebody-had-some",
        "in-company", "given-by-somebody-else", "got-from-somebody"])
def test_an_unclear_gift_is_left_as_it_was_written(text):
    assert diet_personal.restate_people(text, NAMES) == text


@pytest.mark.parametrize("model", ["down", "empty"])
def test_a_gift_in_slices_of_a_whole_one_keeps_the_eaters_slices(parse, model):
    out = parse("피자 2판 시켜서 2조각은 동생 주고 나는 3조각 먹었어", model)
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [("피자", 3, "조각")]


def test_reading_a_long_log_is_quick():
    diet_personal.restate_people("만두 10개 시켜서 동생한테 4개 줬어", NAMES)  # the patterns are built once
    began = time.perf_counter()
    diet_personal.restate_people("만두 10개 시켜서 " + "동생한테 4개 줬어. " * 60, NAMES)
    assert time.perf_counter() - began < 2.0
