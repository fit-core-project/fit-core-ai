"""A correction after several counts of one dish changes the count it is about: the eater's, the order, or somebody else's.

"만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었어" corrects what was eaten, not what was left, and "아니 12개 시켰어" corrects the order,
not the 4 the eater had. Public `parse_diet_log` on synthetic logs: with the LLM down, with a legacy model that found nothing,
and with a typed and a legacy model that logged the order or already the eater's part. Every food search is off.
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
            items = []
            for name, order, part, unit in foods:
                amount = order if model.endswith("order") else part
                items.append({"food_name": name, "amount": amount, "unit": unit,
                              **{key: one * amount for key, one in zip(MACRO_KEYS, ONE[name])}})
            answer = {"items": [] if model == "empty" else items}
            if model.startswith("typed"):
                answer = LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **item}) for item in items])
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


ANY_MODEL = pytest.mark.parametrize("model", ["down", "empty", "typed-order", "typed-part", "legacy-order", "legacy-part"])


def _cases(cases):
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


def _check(parse, model, text, foods):
    """`foods`: (name, what was ordered, what the eater had, unit). The nutrition is that of the eater's part, once."""
    out = parse(text, model, foods)
    got = [(i["food_name"], i["amount"], i["unit"]) for i in out]
    assert got == [(name, pytest.approx(part, abs=0.001), unit) for name, _order, part, unit in foods], got
    for item, (name, _order, part, unit) in zip(out, foods):
        if model in ("down", "empty"):
            alone, = parse(f"{name} {part:.4g}{unit} 먹었어", model)
            expected = [alone[key] for key in MACRO_KEYS]
        else:
            expected = [one * part for one in ONE[name]]
        for key, value in zip(MACRO_KEYS, expected):
            assert item[key] == (value if value is None else pytest.approx(value, abs=0.2)), (name, key)


# ---------- the eater's own amount is corrected after a leftover or somebody else's count ----------

@ANY_MODEL
@_cases({
    "after-a-leftover": ("만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었어", ("만두", 10, 5, "개")),
    "named-eater-after-a-leftover": ("만두 10개 시켜서 나는 4개 먹고 3개 남겼어 아니 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "shared-after-a-leftover": ("둘이서 만두 10개 시켜서 나는 4개 먹고 2개 남겼어 아니 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "shared-unnamed-after-a-leftover": ("둘이서 만두 10개 시켜서 나는 4개 먹고 2개 남겼어 아니 5개 먹었어", ("만두", 10, 5, "개")),
    "after-the-friends": ("둘이서 만두 10개 시켜서 나는 4개 먹고 친구는 6개 먹었어 아니 나는 5개 먹었어", ("만두", 10, 5, "개")),
    "after-the-friends-only": ("둘이서 만두 10개 먹었는데 친구가 6개 먹었어 아니 내가 6개 먹었어", ("만두", 10, 6, "개")),
    "after-the-friends-with-the-dish": ("둘이서 약과 12개 먹었는데 나는 5개 먹고 언니가 7개 먹었어 아니 내가 약과 6개 먹었어", ("약과", 12, 6, "개")),
    "of-two-foods": ("김밥 2줄이랑 만두 10개 시켜서 나는 만두 4개 먹고 3개 남겼어 아니 만두는 5개 먹었어", ("김밥", 2, 2, "줄"), ("만두", 10, 5, "개")),
    "in-another-sentence": ("약과 12개 샀는데 5개 먹고 4개 남겼어. 아니다 6개 먹었어", ("약과", 12, 6, "개")),
    "number-words": ("만두 열 개 시켜서 네 개 먹고 세 개 남겼어 아니 다섯 개 먹었어", ("만두", 10, 5, "개")),
    "with-the-leftover": ("만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹고 2개 남겼어", ("만두", 10, 5, "개")),
    "what-i-ate-was": ("만두 10개 시켜서 4개 먹고 3개 남겼어 아니 내가 먹은 건 5개였어", ("만두", 10, 5, "개")),
})
def test_the_eaters_amount_is_corrected(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- the order is corrected: what the eater had stays ----------

@ANY_MODEL
@_cases({
    "unnamed": ("만두 10개 시켜서 4개 먹었어 아니 12개 시켰어", ("만두", 12, 4, "개")),
    "named-eater": ("만두 10개 시켜서 나는 4개 먹었어 아니 12개 시켰어", ("만두", 12, 4, "개")),
    "shared": ("둘이서 만두 10개 시켜서 나는 4개 먹었어 아니 12개 시켰어", ("만두", 12, 4, "개")),
    "shared-in-total": ("둘이서 만두 10개 시켜서 나는 4개 먹었어 아니 총 12개 시켰어", ("만두", 12, 4, "개")),
    "with-the-dish": ("둘이서 약과 12개 사서 나는 5개 먹었어 아니 약과는 14개 샀어", ("약과", 14, 5, "개")),
    "of-two-foods": ("김밥 2줄이랑 만두 10개 시켜서 나는 만두 4개 먹었어 아니 만두 12개 시켰어", ("김밥", 2, 2, "줄"), ("만두", 12, 4, "개")),
    "shared-evenly": ("둘이서 만두 10개 시켜서 먹었어 아니 12개 시켰어", ("만두", 12, 6, "개")),
    "the-table-ate": ("둘이서 만두 10개 먹었는데 나는 4개 먹었어 아니 12개 시켰어", ("만두", 12, 4, "개")),
    "it-was-ordered": ("만두 10개 시켜서 4개 먹었어 아니 12개 시킨 거였어", ("만두", 12, 4, "개")),
    "then-the-eaters-too": ("만두 10개 시켜서 4개 먹었어 아니 12개 시켰어 아니 5개 먹었어", ("만두", 12, 5, "개")),
})
def test_a_corrected_order_keeps_the_eaters_amount(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- somebody else's count or the leftover is corrected ----------

@ANY_MODEL
@_cases({
    "friend": ("둘이서 만두 10개 시켜서 나는 4개 먹고 친구는 6개 먹었어 아니 친구는 5개 먹었어", ("만두", 10, 4, "개")),
    "friend-after-mine": ("둘이서 만두 10개 시켜서 친구는 6개 먹고 나는 4개 먹었어 아니 친구는 5개 먹었어", ("만두", 10, 4, "개")),
    "leftover": ("만두 10개 시켜서 4개 먹고 6개 남겼어 아니 5개 남겼어", ("만두", 10, 4, "개")),
})
def test_a_correction_about_others_keeps_the_eaters_amount(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- the eater's portion first, then the total or another dish ----------

@ANY_MODEL
@_cases({
    "then-the-order": ("나는 만두 4개 먹었어 둘이서 총 10개 시켰어", ("만두", 10, 4, "개")),
    "then-another-dish": ("나는 만두 4개 먹었고 피자는 둘이서 1판 먹었어", ("만두", 4, 4, "개"), ("피자", 1, 0.5, "판")),
    "then-another-shared-dish": ("나는 만두 4개 먹고 피자 1판은 둘이서 나눠 먹었어", ("만두", 4, 4, "개"), ("피자", 1, 0.5, "판")),
    "revised-next-to-another-dish": ("나는 만두 4개 먹고 피자 1판은 둘이서 나눠 먹었어 아니 만두는 5개 먹었어",
                                     ("만두", 4, 5, "개"), ("피자", 1, 0.5, "판")),
})
def test_the_eaters_portion_before_a_total(parse, model, text, foods):
    _check(parse, model, text, foods)


# ---------- a corrected log is read as one that was written right at once, however that one is read ----------
# Without a model (all of these), or without "나는" (the first three, logged as the order), the sentence on the right is not
# read as `foods` either: that is not about corrections, so only the equality is claimed here.

AT_ONCE = {
    "eaten": ("김밥 2줄이랑 만두 10개 시켜서 만두는 4개 먹고 3개 남겼어 아니 만두는 5개 먹었어",
              "김밥 2줄이랑 만두 10개 시켜서 만두는 5개 먹고 3개 남겼어", ("김밥", 2, 2, "줄"), ("만두", 10, 5, "개")),
    "ordered": ("김밥 2줄이랑 만두 10개 시켜서 만두는 4개 먹었어 아니 만두 12개 시켰어",
                "김밥 2줄이랑 만두 12개 시켜서 만두는 4개 먹었어", ("김밥", 2, 2, "줄"), ("만두", 12, 4, "개")),
    "ordered-in-a-list": ("만두 10개랑 김밥 2줄 시켜서 만두는 4개 먹었어 아니 만두 12개 시켰어",
                          "만두 12개랑 김밥 2줄 시켜서 만두는 4개 먹었어", ("만두", 12, 4, "개"), ("김밥", 2, 2, "줄")),
    "ordered-in-a-list-named-eater": ("만두 10개랑 김밥 2줄 시켜서 나는 만두 4개 먹었어 아니 만두 12개 시켰어",
                                      "만두 12개랑 김밥 2줄 시켜서 나는 만두 4개 먹었어", ("만두", 12, 4, "개"), ("김밥", 2, 2, "줄")),
    "thrown-away": ("약과 12개 샀는데 5개 먹고 4개 버렸어 아니 6개 먹었어", "약과 12개 샀는데 6개 먹고 4개 버렸어", ("약과", 12, 6, "개")),
}


@ANY_MODEL
@pytest.mark.parametrize("text, at_once, foods", [(text, once, foods) for text, once, *foods in AT_ONCE.values()], ids=list(AT_ONCE))
def test_a_corrected_log_reads_like_one_written_right(parse, model, text, at_once, foods):
    assert parse(text, model, foods) == parse(at_once, model, foods)


@pytest.mark.parametrize("model", ["typed-order", "typed-part", "legacy-order", "legacy-part"])
@pytest.mark.parametrize("case", ["ordered-in-a-list-named-eater", "thrown-away"])
def test_a_model_that_knows_the_foods_gets_the_corrected_part(parse, model, case):
    text, _at_once, *foods = AT_ONCE[case]
    _check(parse, model, text, foods)


# ---------- no other count tells the same, or it is open whose it is: the text stays as it was written ----------

@pytest.mark.parametrize("text", [
    "둘이서 만두 10개 시켜서 나는 4개 먹고 친구는 6개 먹었어 아니 5개 먹었어", "만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었나",
    "만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었어?", "만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 더 먹었어",
    "만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹고 싶었어", "만두 10개 시켜서 4개 먹었어 아니 12개 시켰어야 했는데",
    "점심에 만두 10개 시켜서 4개 먹고 저녁에 만두 3개 먹었어 아니 12개 시켰어", "만두 10개 시켜서 4개 먹었어 아니 2인분 시켰어",
    "만두 10개 먹었어 아니 12개 시켰어", "만두 10개 시켜서 4개 먹었어 아니 5개 먹었어",
], ids=["who-had-it", "wondering", "asked", "more", "a-wish", "a-regret", "another-meal", "another-unit", "only-one-count", "the-last-count"])
def test_an_unclear_correction_is_left_to_the_parser(text):
    assert diet_personal.restate_people(text, ["만두", "김밥"]) == text


def test_reading_many_corrections_is_quick():
    names = ["만두", "김밥"]
    diet_personal.restate_people("만두 10개 시켜서 4개 먹고 3개 남겼어 아니 5개 먹었어", names)  # the patterns are built once
    began = time.perf_counter()
    diet_personal.restate_people("둘이서 만두 10개 시켜서 " + "친구는 6개 먹었어 아니 5개 먹었어. " * 60, names)
    assert time.perf_counter() - began < 2.0
