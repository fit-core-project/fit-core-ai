"""A shared dish that is given to the speaker afterwards, read without a model.

"둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라는 내 거였어" names 콜라 twice and logs it once. Public `parse_diet_log` on synthetic
logs, with the LLM down and with an LLM that found nothing; every food search is off. The nutrition must be the one
the same fallback gives for the eaten amount alone, so nothing is divided or multiplied twice.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
THIRD = 1 / 3


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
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
    """Exactly these (name, amount, unit), in this order, each logged as this fallback logs that portion alone: with its
    nutrition, and without a count (None) as it logs "콜라 먹었어"."""
    out = parse(text)
    alones = [parse(f"{name} 먹었어" if amount is None else f"{name} {amount:.4g}{unit} 먹었어") for name, amount, unit in eaten]
    assert all(len(alone) == 1 and name.endswith(alone[0]["food_name"]) for alone, (name, _amount, _unit) in zip(alones, eaten))
    assert [(i["food_name"], i["amount"], i["unit"]) for i in out] == [
        (alone["food_name"], *((alone["amount"], alone["unit"]) if amount is None else (pytest.approx(amount, abs=0.001), unit)))
        for (alone,), (_name, amount, unit) in zip(alones, eaten)]
    for item, (alone,), (name, _amount, _unit) in zip(out, alones, eaten):
        for key in MACRO_KEYS:
            assert item[key] == (alone[key] if alone[key] is None else pytest.approx(alone[key], abs=0.2)), (name, key)


def _cases(cases):
    return pytest.mark.parametrize("text, eaten", [(text, eaten) for text, *eaten in cases.values()], ids=list(cases))


# ---------- "that one was mine" ----------

STATEMENTS = [
    " 아니 샐러드는 내 거였어", " 아니 샐러드는 내 거야", " 아니 샐러드 내 거야", " 아니 샐러드는 내 거", " 아니 샐러드는 내 몫이었어",
    " 아니 사실 샐러드는 내 꺼였어", " 아니 샐러드는 제 거예요", " 아니 샐러드는 내가 먹었어", ". 아니다, 샐러드는 내가 다 먹었어",
    " 아니 샐러드는 제가 먹었어요", " 아니 샐러드는 나만 먹었어", " 아니 샐러드는 혼자 먹었어", ". 샐러드는 나 혼자 먹었어",
    " 아니 샐러드는 내가 먹은 거야", " 아니 내가 샐러드 먹었어", " 아니 나는 샐러드를 다 먹었어", ". 근데 샐러드는 내 거였어",
    " 아 샐러드는 내 거였다", ". 아 맞다 샐러드는 내 거였어", " 아니 샐러드는 전부 내 거였어", " 샐러드 내 거였어", "\n정정할게 샐러드만 내 거였어",
]


@pytest.mark.parametrize("statement", STATEMENTS, ids=map(str, range(len(STATEMENTS))))
def test_the_dish_given_to_the_speaker_is_logged_once_and_whole(parse, statement):
    _check(parse, f"둘이서 피자 1판이랑 샐러드 1접시 먹었어{statement}", ("피자", 0.5, "판"), ("샐러드", 1, "접시"))


@_cases({
    "cans": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라는 내 거였어", ("피자", 0.5, "판"), ("콜라", 2, "캔")),
    "cans-in-the-same-sentence": ("둘이서 피자 1판이랑 콜라 2캔 먹었는데 콜라는 내 거였어", ("피자", 0.5, "판"), ("콜라", 2, "캔")),
    "the-first-dish": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 내 거였어", ("피자", 1, "판"), ("만두", 3, "개")),
    "the-only-dish": ("둘이서 만두 6개 먹었어 아니 만두는 내 거였어", ("만두", 6, "개")),
    "company": ("동생이랑 만두 6개 나눠 먹었어 아니 만두는 내가 다 먹었어", ("만두", 6, "개")),
    "people-last": ("피자 1판이랑 만두 6개 둘이서 먹었어 아니 만두는 내 거였어", ("피자", 0.5, "판"), ("만두", 6, "개")),
    "head-of-a-longer-name": ("둘이서 피자 1판이랑 제로 콜라 2캔 먹었어 아니 콜라는 내 거였어", ("피자", 0.5, "판"), ("제로 콜라", 2, "캔")),
    "name-inside-another": ("둘이서 볶음밥 2인분이랑 밥 1공기 먹었어 아니 밥은 내 거였어", ("볶음밥", 1, "인분"), ("밥", 1, "공기")),
    "one-of-two-alike": ("김치 만두 6개랑 고기 만두 6개 둘이서 먹었어 아니 고기 만두는 내 거였어", ("김치 만두", 3, "개"), ("고기 만두", 6, "개")),
    "ends-like-a-particle": ("둘이서 피자 1판이랑 떡볶이 1인분 먹었어 아니 떡볶이 내가 먹었어", ("피자", 0.5, "판"), ("떡볶이", 1, "인분")),
    "ends-like-all": ("둘이서 피자 1판이랑 사이다 2캔 먹었어 아니 사이다 내가 마셨어", ("피자", 0.5, "판"), ("사이다", 2, "캔")),
    "ends-like-i": ("둘이서 만두 6개랑 바나나 2개 먹었어 아니 바나나 혼자 먹었어", ("만두", 3, "개"), ("바나나", 2, "개")),
    "of-a-named-meal": ("점심에 둘이서 만두 6개 먹고 저녁에 라면 1개 먹었어 아니 점심 만두는 내 거였어", ("만두", 6, "개"), ("라면", 1, "개")),
    "of-the-second-table": ("점심에 둘이서 피자 1판 먹고 저녁에 셋이서 만두 9개 먹었어 아니 만두는 내 거였어", ("피자", 0.5, "판"), ("만두", 9, "개")),
    "before-the-next-meal": ("점심에 둘이서 피자 1판 먹었어 아니 피자는 내 거였어 저녁에 떡볶이 2인분 먹었어",
                             ("피자", 1, "판"), ("떡볶이", 2, "인분")),
    "before-another-shared-dish": ("둘이서 피자 1판이랑 라면 1개 먹었어 아니 라면은 내 거였어. 콜라 1캔은 둘이서 나눠 마셨어",
                                   ("피자", 0.5, "판"), ("라면", 1, "개"), ("콜라", 0.5, "캔")),
    "no-dish-named": ("둘이서 피자 1판 먹었어 아니 내 거였어", ("피자", 1, "판")),
    "everything": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 내가 다 먹었어", ("피자", 1, "판"), ("만두", 6, "개")),
    "both-of-them": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 둘 다 내 거였어", ("피자", 1, "판"), ("만두", 6, "개")),
    "a-list": ("셋이서 피자 1판이랑 만두 6개랑 샐러드 1접시 먹었어 아니 만두랑 샐러드는 내 거였어",
               ("피자", THIRD, "판"), ("만두", 6, "개"), ("샐러드", 1, "접시")),
    "alone": ("친구랑 피자 1판 나눠 먹었어 아니 나 혼자 먹었어", ("피자", 1, "판")),
})
def test_every_way_to_name_the_dish_reaches_the_logged_one(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- with a count ----------

@_cases({
    "count-was-mine": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라 1캔은 내 거였어", ("피자", 0.5, "판"), ("콜라", 1, "캔")),
    "count-in-words": ("둘이서 피자 1판이랑 만두 여섯 개 먹었어 아니 만두 네 개는 내 거였어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "count-then-i": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두 4개는 내가 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "i-then-count": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두는 내가 4개 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "i-first": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 나는 만두 4개 먹었어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "out-of-them": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두 중에 4개는 내 거였어", ("피자", 0.5, "판"), ("만두", 4, "개")),
    "only-so-many": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두는 2개만 내 거였어", ("피자", 0.5, "판"), ("만두", 2, "개")),
    "all-of-them": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두 6개는 내 거였어", ("피자", 0.5, "판"), ("만두", 6, "개")),
    "more-than-was-said": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두 8개는 내가 먹었어", ("피자", 0.5, "판"), ("만두", 8, "개")),
    "mine-and-so-many": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라는 내 거였고 3캔이었어", ("피자", 0.5, "판"), ("콜라", 3, "캔")),
    "mine-then-corrected": ("둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 콜라는 내 거였어 아니 콜라는 1캔이었어", ("피자", 0.5, "판"), ("콜라", 1, "캔")),
    "own-pieces": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자 3조각은 내 거였어", ("피자", 3, "조각"), ("만두", 3, "개")),
    "grams": ("둘이서 닭가슴살 400g 먹었어 아니 닭가슴살 150g은 내 거였어", ("닭가슴살", 150, "g")),
    "no-dish-named": ("둘이서 만두 6개 먹었어 아니 4개는 내 거였어", ("만두", 4, "개")),
    "no-marker": ("둘이서 피자 1판이랑 콜라 2캔 먹었는데 콜라 1캔은 내 거였어", ("피자", 0.5, "판"), ("콜라", 1, "캔")),
    "not-shared": ("만두 6개 먹었어 아니 만두 4개는 내가 먹었어", ("만두", 4, "개")),
})
def test_the_speakers_count_replaces_the_shared_one(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- one dish for the speaker, another for the table ----------

@_cases({
    "mine-and-the-rest-shared": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두는 내 거고 피자만 나눠 먹었어", ("피자", 0.5, "판"), ("만두", 6, "개")),
    "mine-and-another-table": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두는 내 거였고 피자는 셋이서 먹었어", ("피자", THIRD, "판"), ("만두", 6, "개")),
    "shared-and-mine": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 둘이서 먹고 만두는 내가 먹었어", ("피자", 0.5, "판"), ("만두", 6, "개")),
    "first-mine": ("셋이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 내가 먹고 만두는 둘이서 먹었어", ("피자", 1, "판"), ("만두", 3, "개")),
    "shared-and-my-count": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 셋이서 먹고 만두 4개는 내가 먹었어", ("피자", THIRD, "판"), ("만두", 4, "개")),
    "my-count-and-shared": ("둘이서 떡볶이 2인분이랑 김밥 2줄 먹었어 아니 김밥 1줄은 내 거고 떡볶이는 셋이서 먹었어",
                            ("떡볶이", 2 / 3, "인분"), ("김밥", 1, "줄")),
    "mine-and-a-shared-list": ("셋이서 피자 1판이랑 만두 6개랑 샐러드 1접시 먹었어 아니 샐러드는 내 거고 만두랑 피자는 둘이서 먹었어",
                               ("피자", 0.5, "판"), ("만두", 3, "개"), ("샐러드", 1, "접시")),
    "two-tables": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 셋이서 먹고 만두는 넷이서 먹었어", ("피자", THIRD, "판"), ("만두", 1.5, "개")),
    "another-table": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 셋이서 먹었어", ("피자", THIRD, "판"), ("만두", 3, "개")),
    "another-table-no-verb": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 셋이서", ("피자", THIRD, "판"), ("만두", 3, "개")),
    "another-table-and-count": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자 2판은 셋이서 먹었어", ("피자", 2 / 3, "판"), ("만두", 3, "개")),
    "each": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 피자는 셋이서 먹고 만두는 각자 2개씩 먹었어", ("피자", THIRD, "판"), ("만두", 2, "개")),
    "mine-and-a-part": ("둘이서 피자 1판이랑 만두 6개 먹었어 아니 만두는 내가 먹었어 피자는 1/4만 먹었어", ("피자", 0.25, "판"), ("만두", 6, "개")),
})
def test_each_dish_follows_its_own_statement(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- eaten again ----------

@_cases({
    "alone-at-dinner": ("점심에 둘이서 피자 1판 먹고 저녁에 혼자 피자 1판 먹었어", ("피자", 0.5, "판"), ("피자", 1, "판")),
    "first-meal-not-named": ("둘이서 피자 1판 먹고 저녁에 나 혼자 피자 1판 먹었어", ("피자", 0.5, "판"), ("피자", 1, "판")),
    "meals-out-of-order": ("저녁에 둘이서 피자 1판 먹었어. 점심에는 혼자 피자 1판 먹었어", ("피자", 0.5, "판"), ("피자", 1, "판")),
    "alone-said-last": ("점심에 둘이서 피자 1판 먹고 저녁에 피자 1판은 나 혼자 먹었어", ("피자", 0.5, "판"), ("피자", 1, "판")),
    "mine-at-dinner": ("점심에 둘이서 만두 6개 먹고 저녁에 만두 4개는 내가 먹었어", ("만두", 3, "개"), ("만두", 4, "개")),
    "another-dish-alone": ("둘이서 피자 1판 먹고 저녁에 혼자 떡볶이 2인분 먹었어", ("피자", 0.5, "판"), ("떡볶이", 2, "인분")),
    "all-of-the-solo-meal": ("둘이서 피자 1판 먹고 저녁에 혼자 라면 1개 먹고 콜라 1캔 마셨어", ("피자", 0.5, "판"), ("라면", 1, "개"), ("콜라", 1, "캔")),
    "until-the-next-table": ("점심에 둘이서 피자 1판 먹고 저녁에 혼자 라면 1개 먹고 만두 6개 먹었어 야식으로 셋이서 떡볶이 3인분 먹었어",
                             ("피자", 0.5, "판"), ("라면", 1, "개"), ("만두", 6, "개"), ("떡볶이", 1, "인분")),
    "three-meals": ("점심에 둘이서 만두 6개 먹고 저녁에 셋이서 만두 9개 먹고 야식으로 혼자 만두 2개 먹었어",
                    ("만두", 3, "개"), ("만두", 3, "개"), ("만두", 2, "개")),
    "unknown-count-at-dinner": ("점심에 둘이서 만두 6개 먹고 저녁에 만두는 내가 먹었어", ("만두", 3, "개"), ("만두", None, None)),
    "once-more": ("둘이서 피자 1판 먹었어. 피자 2조각은 내가 또 먹었어", ("피자", 0.5, "판"), ("피자", 2, "조각")),
    "more-after-a-marker": ("둘이서 만두 6개 먹었어 아니 만두 2개는 내가 더 먹었어", ("만두", 3, "개"), ("만두", 2, "개")),
    "i-had-more": ("둘이서 만두 6개 먹고 나는 만두 2개 더 먹었어", ("만두", 3, "개"), ("만두", 2, "개")),
    "twice-without-sharing": ("콜라 1캔 마시고 콜라 1캔 마셨어", ("콜라", 1, "캔"), ("콜라", 1, "캔")),
})
def test_a_second_portion_stays_a_second_portion(parse, text, eaten):
    _check(parse, text, *eaten)


# ---------- nothing is made up ----------

@_cases({
    "both-unknown": ("둘이서 피자랑 콜라 먹었어 아니 콜라는 내 거였어", ("피자", 0.5, "인분"), ("콜라", None, None)),
    "count-said-later": ("둘이서 피자랑 콜라 먹었어 아니 콜라 2캔은 내 거였어", ("피자", 0.5, "인분"), ("콜라", 2, "캔")),
    "dish-not-logged-before": ("둘이서 피자 1판 먹었어 아니 콜라는 내 거였어", ("피자", 0.5, "판"), ("콜라", None, None)),
    "refused-before": ("콜라 말고 사이다 1캔 마셨어 아니 콜라는 내가 마셨어", ("사이다", 1, "캔"), ("콜라", None, None)),
    "which-of-two": ("김치 만두 6개랑 고기 만두 6개 둘이서 먹었어 아니 만두는 내 거였어", ("김치 만두", 3, "개"), ("고기 만두", 3, "개")),
})
def test_an_unknown_count_or_dish_stays_unknown(parse, text, eaten):
    _check(parse, text, *eaten)


@pytest.mark.parametrize("remark", [
    "콜라는 내 거였나", "콜라는 내 거였어?", "콜라는 내 거 아니었어", "콜라는 내가 먹었나", "콜라는 내가 먹었어야 했는데", "내 거였어", "콜라는 동생이 마셨어",
], ids=["wondering", "asking", "denied", "wondering-who-ate", "regret", "which-dish", "of-another-person"])
def test_an_unclear_remark_changes_nothing(parse, remark):
    _check(parse, f"둘이서 피자 1판이랑 콜라 2캔 먹었어 아니 {remark}", ("피자", 0.5, "판"), ("콜라", 1, "캔"))


@pytest.mark.parametrize("text", [
    "둘이서 피자 1판이랑 콜라 2캔 먹었어", "셋이서 만두 9개 먹고 라면 1개는 내가 먹었어", "콜라 1캔 마셨어. 콜라는 내가 마셨어",
    "샐러드 1접시는 내 거고 피자 1판은 둘이서 나눠 먹었어", "둘이서 콜라 2캔 마시고 집에 와서 콜라는 내가 마셨어",
    "점심에 둘이서 콜라 2캔 마시고 저녁에 콜라는 내가 마셨어", "둘이서 콜라 2캔 마셨어 아니 콜라는 내가 안 마셨어",
    "둘이서 콜라 두 캔 마셨어 아니 콜라는 내가 먹고 싶었어",
], ids=["no-statement", "own-dish", "not-shared", "first-mention", "elsewhere", "other-meal", "refused", "wish"])
def test_any_other_clause_is_left_as_it_was_written(text):
    names = ["피자", "콜라", "만두", "샐러드"]
    assert diet_personal.restate_who_had(text, names) == text
    assert diet_personal.restate_who_had(text, names, listed=True) == text


# ---------- with a model ----------

@pytest.mark.parametrize("text, amount", [
    ("둘이서 만두 6개 먹었어 아니 나 혼자 먹었어", 6), ("둘이서 만두 6개 먹었어 아니 내가 다 먹었어", 6),
    ("둘이서 만두 6개 먹었어 아니 만두는 내 거였어", 6), ("둘이서 만두 6개 먹었어 아니 만두는 내 거였나", 3),
], ids=["alone", "all", "mine", "wondering"])
def test_a_model_that_logged_the_order_ends_at_the_same_amount(monkeypatch, no_food_search, text, amount):
    _answering(monkeypatch, LLMDietLog(items=[LLMDietItem.model_validate(
        {"eaten": True, "food_name": "만두", "amount": 6, "unit": "개", "protein_g": 12, "carbs_g": 42, "fat_g": 12})]))
    item, = json.loads(diet_parser.parse_diet_log(text))["items"]
    assert (item["amount"], item["unit"], item["protein_g"]) == (amount, "개", pytest.approx(2 * amount))


@pytest.mark.parametrize("text", [
    "둘이서 콜라 2캔 먹었어 " + "아니 콜라는 내 거였어 " * 200, "둘이서 콜라 2캔 " + "콜라는 " * 1000, "가" * 3000 + "는 내가 먹었어",
], ids=["statements", "topics", "long-word"])
def test_reading_who_had_it_is_quick(text):
    diet_personal.restate_who_had("콜라 1캔", ["콜라"])  # the patterns are built once
    began = time.perf_counter()
    diet_personal.restate_who_had(text, ["콜라"])
    assert time.perf_counter() - began < 1.0
